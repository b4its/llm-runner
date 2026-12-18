//! DoLa (Decoding by Contrasting Layers) & Integrated Forward Pipeline.
//!
//! Provides:
//! - `forward_accurate_fast`: single-threaded (1-core PID-1) execution.
//! - `forward_accurate_pipelined`: scoped double-buffered I/O + compute overlap.
//! - `PipelinedRunner`: persistent zero-spawn atomic double-buffered runner for multi-token loops.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use crate::arena::LBA_ALIGN;
use crate::fwht::{fwht_inplace, fwht_inplace_absmax};
use crate::lora::Fp16LoraPatch;
use crate::nvme::{RawBlockEngine, read_lba_into_raw_slot};
use crate::zvc::{QuantizedActI8, zvc_dot_product, zvc_dot_product_vnni};

#[derive(Clone, Debug)]
pub struct LayerPatch {
    pub lba_offset: u64,
    pub compressed_bytes: usize,
    pub scale: f32,
    pub lora: Fp16LoraPatch,
}

#[derive(Clone, Copy, Debug)]
pub struct ForwardStats {
    pub early_exit_logit: f32,
    pub final_logit: f32,
    pub dola_logit: f32,
    pub ssd_bytes_read: u64,
}

/// Single-threaded forward pass (1-core PID-1 mode).
pub fn forward_accurate_fast(
    engine: &mut RawBlockEngine,
    layers: &[LayerPatch],
    hidden: &mut [f32],
    early_exit_layer: usize,
    dola_alpha: f32,
) -> io::Result<ForwardStats> {
    let dim = hidden.len();
    engine.reset_bytes_read();

    let mut early_exit_logit = 0.0f32;
    let mut final_logit = 0.0f32;

    for (i, layer) in layers.iter().enumerate() {
        fwht_inplace(hidden);

        let slot = i % 2;
        let raw_score = engine.eval_ternary_expert(
            slot,
            layer.lba_offset,
            layer.compressed_bytes,
            layer.scale,
            hidden,
            dim,
        )?;

        fwht_inplace(hidden);
        layer.lora.apply(hidden);

        final_logit += raw_score;
        if i == early_exit_layer {
            early_exit_logit = final_logit;
        }
    }

    let dola_logit = final_logit - (dola_alpha * early_exit_logit);

    Ok(ForwardStats {
        early_exit_logit,
        final_logit,
        dola_logit,
        ssd_bytes_read: engine.bytes_read(),
    })
}

/// Pipelined double-buffered forward pass (spawns a scoped I/O worker for a single pass).
pub fn forward_accurate_pipelined(
    engine: &mut RawBlockEngine,
    layers: &[LayerPatch],
    hidden: &mut [f32],
    early_exit_layer: usize,
    dola_alpha: f32,
) -> io::Result<ForwardStats> {
    if layers.is_empty() {
        return Ok(ForwardStats {
            early_exit_logit: 0.0,
            final_logit: 0.0,
            dola_logit: 0.0,
            ssd_bytes_read: 0,
        });
    }

    let dim = hidden.len();
    engine.reset_bytes_read();

    let io_file = engine.try_clone_file()?;
    let (s0_ptr, s0_cap) = engine.slot_raw(0);
    let (s1_ptr, s1_cap) = engine.slot_raw(1);
    let s0_addr = s0_ptr as usize;
    let s1_addr = s1_ptr as usize;

    let (req_tx, req_rx) = mpsc::channel::<Option<(usize, u64, usize)>>();
    let (done_tx, done_rx) = mpsc::channel::<io::Result<(usize, usize, u64)>>();

    let mut early_exit_logit = 0.0f32;
    let mut final_logit = 0.0f32;
    let mut total_bytes_read = 0u64;

    let res: io::Result<()> = std::thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok(Some((slot_id, offset, byte_len))) = req_rx.recv() {
                let (ptr, cap) = if slot_id.is_multiple_of(2) {
                    (s0_addr as *mut u8, s0_cap)
                } else {
                    (s1_addr as *mut u8, s1_cap)
                };
                let r = read_lba_into_raw_slot(&io_file, ptr, cap, offset, byte_len)
                    .map(|(head_pad, aligned)| (slot_id, head_pad, aligned));
                if done_tx.send(r).is_err() {
                    break;
                }
            }
        });

        let _ = req_tx.send(Some((0, layers[0].lba_offset, layers[0].compressed_bytes)));

        for i in 0..layers.len() {
            let (slot_id, head_pad, aligned_bytes) = done_rx
                .recv()
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "I/O worker terminated"))??;
            total_bytes_read += aligned_bytes;

            if i + 1 < layers.len() {
                let next = &layers[i + 1];
                let _ = req_tx.send(Some(((i + 1) % 2, next.lba_offset, next.compressed_bytes)));
            }

            let layer = &layers[i];
            fwht_inplace(hidden);

            let raw_score = if layer.compressed_bytes == 0 {
                0.0
            } else {
                let ptr = if slot_id % 2 == 0 {
                    s0_addr as *const u8
                } else {
                    s1_addr as *const u8
                };
                let payload = unsafe {
                    std::slice::from_raw_parts(ptr.add(head_pad), layer.compressed_bytes)
                };
                zvc_dot_product(payload, hidden, dim, layer.scale)
            };

            fwht_inplace(hidden);
            layer.lora.apply(hidden);

            final_logit += raw_score;
            if i == early_exit_layer {
                early_exit_logit = final_logit;
            }
        }

        let _ = req_tx.send(None);
        Ok(())
    });

    res?;
    engine.add_bytes_read(total_bytes_read);

    Ok(ForwardStats {
        early_exit_logit,
        final_logit,
        dola_logit: final_logit - (dola_alpha * early_exit_logit),
        ssd_bytes_read: engine.bytes_read(),
    })
}

#[repr(align(64))]
struct IoAligned<T>(T);

struct IoShared {
    req_epoch: IoAligned<AtomicU64>,
    done_epoch: IoAligned<AtomicU64>,
    stop: AtomicBool,
    req_slot: AtomicUsize,
    req_offset: AtomicU64,
    req_len: AtomicUsize,
    res_head_pad: AtomicUsize,
    res_aligned: AtomicU64,
    res_ok: AtomicBool,
}

/// Persistent zero-spawn atomic double-buffered runner.
/// Reuses one dedicated I/O worker across all generated tokens without `mpsc` locks or thread spawns.
pub struct PipelinedRunner {
    shared: Arc<IoShared>,
    s0_addr: usize,
    s1_addr: usize,
    next_epoch: u64,
    handle: Option<JoinHandle<()>>,
}

impl PipelinedRunner {
    pub fn new(engine: &RawBlockEngine) -> io::Result<Self> {
        let io_file = engine.try_clone_file()?;
        let (s0_ptr, s0_cap) = engine.slot_raw(0);
        let (s1_ptr, s1_cap) = engine.slot_raw(1);
        let s0_addr = s0_ptr as usize;
        let s1_addr = s1_ptr as usize;

        let shared = Arc::new(IoShared {
            req_epoch: IoAligned(AtomicU64::new(0)),
            done_epoch: IoAligned(AtomicU64::new(0)),
            stop: AtomicBool::new(false),
            req_slot: AtomicUsize::new(0),
            req_offset: AtomicU64::new(0),
            req_len: AtomicUsize::new(0),
            res_head_pad: AtomicUsize::new(0),
            res_aligned: AtomicU64::new(0),
            res_ok: AtomicBool::new(true),
        });

        let st = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            let mut seen = 0u64;
            loop {
                let mut spins = 0u32;
                loop {
                    if st.stop.load(Ordering::Acquire) {
                        return;
                    }
                    let cur = st.req_epoch.0.load(Ordering::Acquire);
                    if cur != seen {
                        seen = cur;
                        break;
                    }
                    if spins < 20_000 {
                        std::hint::spin_loop();
                        spins += 1;
                    } else {
                        thread::yield_now();
                    }
                }

                let slot_id = st.req_slot.load(Ordering::Relaxed);
                let offset = st.req_offset.load(Ordering::Relaxed);
                let byte_len = st.req_len.load(Ordering::Relaxed);
                let (ptr, cap) = if slot_id.is_multiple_of(2) {
                    (s0_addr as *mut u8, s0_cap)
                } else {
                    (s1_addr as *mut u8, s1_cap)
                };

                match read_lba_into_raw_slot(&io_file, ptr, cap, offset, byte_len) {
                    Ok((head_pad, aligned)) => {
                        st.res_head_pad.store(head_pad, Ordering::Relaxed);
                        st.res_aligned.store(aligned, Ordering::Relaxed);
                        st.res_ok.store(true, Ordering::Relaxed);
                    }
                    Err(_) => {
                        st.res_ok.store(false, Ordering::Relaxed);
                    }
                }
                st.done_epoch.0.store(seen, Ordering::Release);
            }
        });

        Ok(Self {
            shared,
            s0_addr,
            s1_addr,
            next_epoch: 1,
            handle: Some(handle),
        })
    }

    #[inline]
    fn issue_read(&mut self, slot_id: usize, offset: u64, byte_len: usize) -> u64 {
        let ep = self.next_epoch;
        self.next_epoch += 1;
        self.shared.req_slot.store(slot_id, Ordering::Relaxed);
        self.shared.req_offset.store(offset, Ordering::Relaxed);
        self.shared.req_len.store(byte_len, Ordering::Relaxed);
        self.shared.req_epoch.0.store(ep, Ordering::Release);
        ep
    }

    #[inline]
    fn wait_read(&self, ep: u64) -> io::Result<(usize, u64)> {
        let mut spins = 0u32;
        while self.shared.done_epoch.0.load(Ordering::Acquire) < ep {
            if spins < 20_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        if !self.shared.res_ok.load(Ordering::Relaxed) {
            return Err(io::Error::other("Async LBA read failed"));
        }
        Ok((
            self.shared.res_head_pad.load(Ordering::Relaxed),
            self.shared.res_aligned.load(Ordering::Relaxed),
        ))
    }

    pub fn forward(
        &mut self,
        engine: &mut RawBlockEngine,
        layers: &[LayerPatch],
        hidden: &mut [f32],
        early_exit_layer: usize,
        dola_alpha: f32,
    ) -> io::Result<ForwardStats> {
        if layers.is_empty() {
            return Ok(ForwardStats {
                early_exit_logit: 0.0,
                final_logit: 0.0,
                dola_logit: 0.0,
                ssd_bytes_read: 0,
            });
        }

        let dim = hidden.len();
        engine.reset_bytes_read();

        let mut early_exit_logit = 0.0f32;
        let mut final_logit = 0.0f32;
        let mut total_bytes_read = 0u64;

        let mut inflight_ep = self.issue_read(0, layers[0].lba_offset, layers[0].compressed_bytes);

        for i in 0..layers.len() {
            let (head_pad, aligned_bytes) = self.wait_read(inflight_ep)?;
            total_bytes_read += aligned_bytes;

            let slot_id = i % 2;
            if i + 1 < layers.len() {
                let next = &layers[i + 1];
                inflight_ep = self.issue_read((i + 1) % 2, next.lba_offset, next.compressed_bytes);
            }

            let layer = &layers[i];
            fwht_inplace(hidden);

            let raw_score = if layer.compressed_bytes == 0 {
                0.0
            } else {
                let ptr = if slot_id == 0 {
                    self.s0_addr as *const u8
                } else {
                    self.s1_addr as *const u8
                };
                let payload = unsafe {
                    std::slice::from_raw_parts(ptr.add(head_pad), layer.compressed_bytes)
                };
                zvc_dot_product(payload, hidden, dim, layer.scale)
            };

            fwht_inplace(hidden);
            layer.lora.apply(hidden);

            final_logit += raw_score;
            if i == early_exit_layer {
                early_exit_logit = final_logit;
            }
        }

        engine.add_bytes_read(total_bytes_read);
        Ok(ForwardStats {
            early_exit_logit,
            final_logit,
            dola_logit: final_logit - (dola_alpha * early_exit_logit),
            ssd_bytes_read: engine.bytes_read(),
        })
    }
}

impl Drop for PipelinedRunner {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.req_epoch.0.fetch_add(1, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn uring_enqueue_layer(
    ring: &mut crate::nvme::uring::IoUringRing,
    engine: &RawBlockEngine,
    fd: std::os::unix::io::RawFd,
    layers: &[LayerPatch],
    idx: usize,
    qd: usize,
    meta: &mut [(usize, usize, usize, u64)],
    ready: &mut [Option<usize>],
) -> io::Result<()> {
    let layer = &layers[idx];
    let slot = idx % qd;
    if layer.compressed_bytes == 0 {
        meta[slot] = (idx, 0, 0, 0);
        ready[slot] = Some(idx);
        return Ok(());
    }
    let sector_offset = layer.lba_offset & !(LBA_ALIGN as u64 - 1);
    let head_pad = (layer.lba_offset - sector_offset) as usize;
    let aligned_len = (head_pad + layer.compressed_bytes + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);
    let (ptr, cap) = engine.ring_slot_raw(slot, qd);
    if aligned_len > cap {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Payload exceeds 4-way io_uring arena slot",
        ));
    }
    if !ring.push_read(fd, sector_offset, ptr, aligned_len as u32, idx as u64) {
        return Err(io::Error::other("io_uring SQ ring full"));
    }
    meta[slot] = (idx, head_pad, layer.compressed_bytes, aligned_len as u64);
    ready[slot] = None;
    Ok(())
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn forward_with_uring_ring(
    ring: &mut crate::nvme::uring::IoUringRing,
    act_q: &mut QuantizedActI8,
    engine: &mut RawBlockEngine,
    layers: &[LayerPatch],
    hidden: &mut [f32],
    early_exit_layer: usize,
    dola_alpha: f32,
    use_vnni: bool,
) -> io::Result<ForwardStats> {
    const QD: usize = 4;
    let dim = hidden.len();
    let fd = engine.raw_fd();
    engine.reset_bytes_read();

    let mut meta = [(0usize, 0usize, 0usize, 0u64); QD];
    let mut ready = [None::<usize>; QD];
    let mut next_submit = 0usize;

    while next_submit < QD.min(layers.len()) {
        uring_enqueue_layer(ring, engine, fd, layers, next_submit, QD, &mut meta, &mut ready)?;
        next_submit += 1;
    }
    let _ = ring.submit_and_wait(0)?;

    let mut early_exit_logit = 0.0f32;
    let mut final_logit = 0.0f32;
    let mut total_bytes_read = 0u64;

    for (i, layer) in layers.iter().enumerate() {
        let slot = i % QD;
        while ready[slot] != Some(i) {
            let _ = ring.submit_and_wait(1)?;
            while let Some((ud, res)) = ring.pop_cqe() {
                if res < 0 {
                    return Err(io::Error::from_raw_os_error(-res));
                }
                let done_i = ud as usize;
                ready[done_i % QD] = Some(done_i);
            }
        }

        let (_, head_pad, byte_len, aligned_bytes) = meta[slot];
        total_bytes_read += aligned_bytes;

        let absmax = fwht_inplace_absmax(hidden);
        let raw_score = if byte_len == 0 {
            0.0
        } else {
            let (ptr, _) = engine.ring_slot_raw(slot, QD);
            let payload = unsafe { std::slice::from_raw_parts(ptr.add(head_pad), byte_len) };
            if use_vnni {
                act_q.quantize_from_f32(hidden, absmax);
                zvc_dot_product_vnni(payload, act_q, dim, layer.scale)
            } else {
                zvc_dot_product(payload, hidden, dim, layer.scale)
            }
        };

        // Enqueue future layer BEFORE running post-dot math so NVMe works during FWHT+LoRA!
        if next_submit < layers.len() {
            uring_enqueue_layer(ring, engine, fd, layers, next_submit, QD, &mut meta, &mut ready)?;
            let _ = ring.submit_and_wait(0)?;
            next_submit += 1;
        }

        fwht_inplace(hidden);
        layer.lora.apply(hidden);

        final_logit += raw_score;
        if i == early_exit_layer {
            early_exit_logit = final_logit;
        }
    }

    engine.add_bytes_read(total_bytes_read);
    Ok(ForwardStats {
        early_exit_logit,
        final_logit,
        dola_logit: final_logit - (dola_alpha * early_exit_logit),
        ssd_bytes_read: engine.bytes_read(),
    })
}

/// Persistent single-core `io_uring` (`QD=4`) runner that reuses one kernel ring and
/// one activation buffer across all generated tokens (0 thread spawns, 0 ring setup overhead).
pub struct IoUringRunner {
    #[cfg(target_os = "linux")]
    ring: Option<crate::nvme::uring::IoUringRing>,
    #[cfg(target_os = "linux")]
    act_q: QuantizedActI8,
}

impl IoUringRunner {
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            ring: crate::nvme::uring::IoUringRing::new(16).ok(),
            #[cfg(target_os = "linux")]
            act_q: QuantizedActI8::from_f32(&[]),
        }
    }

    pub fn forward(
        &mut self,
        engine: &mut RawBlockEngine,
        layers: &[LayerPatch],
        hidden: &mut [f32],
        early_exit_layer: usize,
        dola_alpha: f32,
        use_vnni: bool,
    ) -> io::Result<ForwardStats> {
        if layers.is_empty() {
            return Ok(ForwardStats {
                early_exit_logit: 0.0,
                final_logit: 0.0,
                dola_logit: 0.0,
                ssd_bytes_read: 0,
            });
        }
        #[cfg(target_os = "linux")]
        if let Some(ring) = self.ring.as_mut() {
            return forward_with_uring_ring(
                ring,
                &mut self.act_q,
                engine,
                layers,
                hidden,
                early_exit_layer,
                dola_alpha,
                use_vnni,
            );
        }
        forward_accurate_fast(engine, layers, hidden, early_exit_layer, dola_alpha)
    }
}

impl Default for IoUringRunner {
    fn default() -> Self {
        Self::new()
    }
}

/// Executes a single-core (0 extra OS worker threads!) `io_uring` deep-queue (`QD=4`)
/// NVMe forward pass paired with fused `FWHT + AbsMax -> QuantizedActI8 -> VNNI` or F32 evaluation.
/// Falls back seamlessly to `forward_accurate_fast` on non-Linux targets or restricted kernels.
pub fn forward_io_uring(
    engine: &mut RawBlockEngine,
    layers: &[LayerPatch],
    hidden: &mut [f32],
    early_exit_layer: usize,
    dola_alpha: f32,
    use_vnni: bool,
) -> io::Result<ForwardStats> {
    if layers.is_empty() {
        return Ok(ForwardStats {
            early_exit_logit: 0.0,
            final_logit: 0.0,
            dola_logit: 0.0,
            ssd_bytes_read: 0,
        });
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(mut ring) = crate::nvme::uring::IoUringRing::new(16) {
            let mut act_q = QuantizedActI8::from_f32(&[]);
            return forward_with_uring_ring(
                &mut ring,
                &mut act_q,
                engine,
                layers,
                hidden,
                early_exit_layer,
                dola_alpha,
                use_vnni,
            );
        }
    }

    forward_accurate_fast(engine, layers, hidden, early_exit_layer, dola_alpha)
}
