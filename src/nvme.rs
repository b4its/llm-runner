//! Raw NVMe Block Partition Streaming Engine (Bypass Filesystem / VFS when using raw block devices).
//!
//! Reads 4096-byte LBA-aligned blocks directly into a 2 MB HugePage ping-pong DMA arena
//! using `O_DIRECT` (with automatic fallback for tmpfs/unaligned environments) and evaluates
//! ZVC-compressed ternary experts. Supports both single-threaded and double-buffered
//! pipelined I/O + compute overlap.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

use crate::arena::{HugeArena, LBA_ALIGN};
use crate::zvc::zvc_dot_product;

pub struct RawBlockEngine {
    file: File,
    arena: HugeArena,
    o_direct: bool,
    bytes_read: u64,
}

impl RawBlockEngine {
    /// Opens a raw block partition (e.g. `/dev/nvme0n1p3`) or packed model image file.
    pub fn open<P: AsRef<Path>>(path: P, arena_bytes: usize) -> io::Result<Self> {
        let arena = HugeArena::allocate_with_size(arena_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "Failed to allocate HugeArena"))?;

        let (file, o_direct) = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path.as_ref())
        {
            Ok(f) => (f, true),
            Err(_) => (OpenOptions::new().read(true).open(path.as_ref())?, false),
        };

        Ok(Self {
            file,
            arena,
            o_direct,
            bytes_read: 0,
        })
    }

    #[inline]
    pub fn is_o_direct(&self) -> bool {
        self.o_direct
    }

    #[inline]
    pub fn is_hugepage(&self) -> bool {
        self.arena.is_hugepage()
    }

    #[inline]
    pub fn is_thp(&self) -> bool {
        self.arena.is_thp()
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.arena.is_locked()
    }

    #[inline]
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    #[inline]
    pub fn reset_bytes_read(&mut self) {
        self.bytes_read = 0;
    }

    #[inline]
    pub(crate) fn add_bytes_read(&mut self, n: u64) {
        self.bytes_read += n;
    }

    #[inline]
    pub(crate) fn try_clone_file(&self) -> io::Result<File> {
        self.file.try_clone()
    }

    /// Returns a raw pointer + capacity for a ping-pong slot (`0` or `1`).
    /// Caller must ensure disjoint access between slot 0 and slot 1.
    #[inline]
    pub(crate) fn slot_raw(&self, slot_id: usize) -> (*mut u8, usize) {
        self.arena.sub_slot_raw(slot_id, 2)
    }

    /// Returns a raw pointer + capacity for an N-way ring slot (`0..num_slots`).
    #[inline]
    pub(crate) fn ring_slot_raw(&self, slot_id: usize, num_slots: usize) -> (*mut u8, usize) {
        self.arena.sub_slot_raw(slot_id, num_slots)
    }

    /// Returns the underlying OS file descriptor for `io_uring` / `pread` submission.
    #[inline]
    pub(crate) fn raw_fd(&self) -> std::os::unix::io::RawFd {
        use std::os::unix::io::AsRawFd;
        self.file.as_raw_fd()
    }

    /// Streams a ZVC-compressed ternary expert from `offset` into `slot_id` (0 or 1)
    /// and evaluates its dot product.
    pub fn eval_ternary_expert(
        &mut self,
        slot_id: usize,
        offset: u64,
        byte_len: usize,
        scale: f32,
        activations: &[f32],
        dim: usize,
    ) -> io::Result<f32> {
        if byte_len == 0 {
            return Ok(0.0);
        }

        let sector_offset = offset & !(LBA_ALIGN as u64 - 1);
        let head_pad = (offset - sector_offset) as usize;
        let aligned_len = (head_pad + byte_len + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);

        let slot = self
            .arena
            .ping_pong_slot_mut(slot_id, aligned_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Payload exceeds ping-pong slot"))?;

        let n = self.file.read_at(slot, sector_offset)?;
        if n < head_pad + byte_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Short read from raw block device",
            ));
        }
        self.bytes_read += aligned_len as u64;

        let payload = &slot[head_pad..head_pad + byte_len];
        Ok(zvc_dot_product(payload, activations, dim, scale))
    }
}

/// Reads an LBA-aligned chunk into a raw ping-pong slot buffer.
/// Used by the background I/O prefetcher in `forward_accurate_pipelined`.
pub(crate) fn read_lba_into_raw_slot(
    file: &File,
    slot_ptr: *mut u8,
    slot_cap: usize,
    offset: u64,
    byte_len: usize,
) -> io::Result<(usize, u64)> {
    if byte_len == 0 {
        return Ok((0, 0));
    }
    let sector_offset = offset & !(LBA_ALIGN as u64 - 1);
    let head_pad = (offset - sector_offset) as usize;
    let aligned_len = (head_pad + byte_len + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);
    if aligned_len > slot_cap {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Payload exceeds ping-pong slot",
        ));
    }
    let buf = unsafe { std::slice::from_raw_parts_mut(slot_ptr, aligned_len) };
    let n = file.read_at(buf, sector_offset)?;
    if n < head_pad + byte_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Short read from raw block device",
        ));
    }
    Ok((head_pad, aligned_len as u64))
}

#[cfg(target_os = "linux")]
pub mod uring {
    use std::io;
    use std::os::unix::io::RawFd;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SYS_IO_URING_SETUP: libc::c_long = 425;
    const SYS_IO_URING_ENTER: libc::c_long = 426;
    const IORING_OFF_SQ_RING: libc::off_t = 0;
    const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
    const IORING_OFF_SQES: libc::off_t = 0x1000_0000;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;
    const IORING_ENTER_GETEVENTS: u32 = 1;
    const IORING_OP_READ: u8 = 22;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqRingOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqRingOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqRingOffsets,
        cq_off: IoCqRingOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        addr3: u64,
        __pad2: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    /// Zero-dependency pure-Rust Linux `io_uring` NVMe async submission/completion ring.
    pub struct IoUringRing {
        ring_fd: RawFd,
        sq_ptr: *mut u8,
        sq_mmap_len: usize,
        cq_ptr: *mut u8,
        cq_mmap_len: usize,
        sqes_ptr: *mut IoUringSqe,
        sqes_mmap_len: usize,
        sq_mask: u32,
        cq_mask: u32,
        sq_head_ptr: *const AtomicU32,
        sq_tail_ptr: *mut AtomicU32,
        sq_array_ptr: *mut u32,
        cq_head_ptr: *mut AtomicU32,
        cq_tail_ptr: *const AtomicU32,
        cqes_ptr: *const IoUringCqe,
        pending_sqes: u32,
        sq_entries: u32,
    }

    impl IoUringRing {
        pub fn new(entries: u32) -> io::Result<Self> {
            assert_eq!(std::mem::size_of::<IoUringSqe>(), 64);
            assert_eq!(std::mem::size_of::<IoUringCqe>(), 16);
            assert_eq!(std::mem::size_of::<IoUringParams>(), 120);

            let mut params = IoUringParams::default();
            let fd = unsafe {
                libc::syscall(SYS_IO_URING_SETUP, entries, &mut params as *mut IoUringParams)
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let ring_fd = fd as RawFd;

            let sq_sz = params.sq_off.array as usize
                + (params.sq_entries as usize) * std::mem::size_of::<u32>();
            let cq_sz = params.cq_off.cqes as usize
                + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_mmap_len = if single_mmap { sq_sz.max(cq_sz) } else { sq_sz };

            let sq_ptr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    sq_mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQ_RING,
                )
            };
            if sq_ptr == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                unsafe { libc::close(ring_fd) };
                return Err(err);
            }

            let (cq_ptr, cq_mmap_len) = if single_mmap {
                (sq_ptr as *mut u8, 0)
            } else {
                let p = unsafe {
                    libc::mmap(
                        ptr::null_mut(),
                        cq_sz,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_POPULATE,
                        ring_fd,
                        IORING_OFF_CQ_RING,
                    )
                };
                if p == libc::MAP_FAILED {
                    let err = io::Error::last_os_error();
                    unsafe {
                        libc::munmap(sq_ptr, sq_mmap_len);
                        libc::close(ring_fd);
                    }
                    return Err(err);
                }
                (p as *mut u8, cq_sz)
            };

            let sqes_mmap_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
            let sqes_raw = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    sqes_mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQES,
                )
            };
            if sqes_raw == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                unsafe {
                    if cq_mmap_len > 0 {
                        libc::munmap(cq_ptr as *mut libc::c_void, cq_mmap_len);
                    }
                    libc::munmap(sq_ptr, sq_mmap_len);
                    libc::close(ring_fd);
                }
                return Err(err);
            }

            let sq_u8 = sq_ptr as *mut u8;
            let sq_mask = unsafe { *(sq_u8.add(params.sq_off.ring_mask as usize) as *const u32) };
            let cq_mask = unsafe { *(cq_ptr.add(params.cq_off.ring_mask as usize) as *const u32) };

            Ok(Self {
                ring_fd,
                sq_ptr: sq_u8,
                sq_mmap_len,
                cq_ptr,
                cq_mmap_len,
                sqes_ptr: sqes_raw as *mut IoUringSqe,
                sqes_mmap_len,
                sq_mask,
                cq_mask,
                sq_head_ptr: unsafe { sq_u8.add(params.sq_off.head as usize) as *const AtomicU32 },
                sq_tail_ptr: unsafe { sq_u8.add(params.sq_off.tail as usize) as *mut AtomicU32 },
                sq_array_ptr: unsafe { sq_u8.add(params.sq_off.array as usize) as *mut u32 },
                cq_head_ptr: unsafe { cq_ptr.add(params.cq_off.head as usize) as *mut AtomicU32 },
                cq_tail_ptr: unsafe { cq_ptr.add(params.cq_off.tail as usize) as *const AtomicU32 },
                cqes_ptr: unsafe { cq_ptr.add(params.cq_off.cqes as usize) as *const IoUringCqe },
                pending_sqes: 0,
                sq_entries: params.sq_entries,
            })
        }

        /// Enqueues one `IORING_OP_READ` into the SQ ring without entering the kernel yet.
        pub fn push_read(
            &mut self,
            fd: RawFd,
            offset: u64,
            buf: *mut u8,
            len: u32,
            user_data: u64,
        ) -> bool {
            unsafe {
                let tail = (*self.sq_tail_ptr).load(Ordering::Relaxed);
                let head = (*self.sq_head_ptr).load(Ordering::Acquire);
                if tail.wrapping_sub(head) + self.pending_sqes >= self.sq_entries {
                    return false;
                }
                let next = tail.wrapping_add(self.pending_sqes);
                let idx = (next & self.sq_mask) as usize;
                let sqe = &mut *self.sqes_ptr.add(idx);
                *sqe = IoUringSqe {
                    opcode: IORING_OP_READ,
                    flags: 0,
                    ioprio: 0,
                    fd,
                    off: offset,
                    addr: buf as u64,
                    len,
                    rw_flags: 0,
                    user_data,
                    buf_index: 0,
                    personality: 0,
                    splice_fd_in: 0,
                    addr3: 0,
                    __pad2: 0,
                };
                *self.sq_array_ptr.add(idx) = idx as u32;
                self.pending_sqes += 1;
                true
            }
        }

        /// Flushes pending SQEs and waits for at least `min_complete` CQEs.
        pub fn submit_and_wait(&mut self, min_complete: u32) -> io::Result<u32> {
            let to_submit = self.pending_sqes;
            if to_submit > 0 {
                unsafe {
                    let old_tail = (*self.sq_tail_ptr).load(Ordering::Relaxed);
                    (*self.sq_tail_ptr).store(old_tail.wrapping_add(to_submit), Ordering::Release);
                }
                self.pending_sqes = 0;
            }
            if to_submit == 0 && min_complete == 0 {
                return Ok(0);
            }
            let flags = if min_complete > 0 {
                IORING_ENTER_GETEVENTS
            } else {
                0
            };
            let ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.ring_fd,
                    to_submit,
                    min_complete,
                    flags,
                    ptr::null::<libc::c_void>(),
                    0usize,
                )
            };
            if ret < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(ret as u32)
            }
        }

        /// Pops one completed CQE if available, returning `(user_data, res)`.
        pub fn pop_cqe(&mut self) -> Option<(u64, i32)> {
            unsafe {
                let head = (*self.cq_head_ptr).load(Ordering::Relaxed);
                let tail = (*self.cq_tail_ptr).load(Ordering::Acquire);
                if head == tail {
                    return None;
                }
                let idx = (head & self.cq_mask) as usize;
                let cqe = *self.cqes_ptr.add(idx);
                (*self.cq_head_ptr).store(head.wrapping_add(1), Ordering::Release);
                Some((cqe.user_data, cqe.res))
            }
        }
    }

    impl Drop for IoUringRing {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.sqes_ptr as *mut libc::c_void, self.sqes_mmap_len);
                if self.cq_mmap_len > 0 {
                    libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_mmap_len);
                }
                libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_mmap_len);
                libc::close(self.ring_fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    #[test]
    fn io_uring_ring_reads_exact_lba_chunk() {
        use super::uring::IoUringRing;
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        let path = std::env::temp_dir().join("llmrunner_uring_test.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        let data: Vec<u8> = (0..8192usize).map(|i| (i % 251) as u8).collect();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();

        let rf = std::fs::File::open(&path).unwrap();
        if let Ok(mut ring) = IoUringRing::new(8) {
            let mut buf0 = vec![0u8; 4096];
            let mut buf1 = vec![0u8; 4096];
            assert!(ring.push_read(rf.as_raw_fd(), 0, buf0.as_mut_ptr(), 4096, 10));
            assert!(ring.push_read(rf.as_raw_fd(), 4096, buf1.as_mut_ptr(), 4096, 11));
            ring.submit_and_wait(2).unwrap();
            let mut seen = Vec::new();
            while let Some((ud, res)) = ring.pop_cqe() {
                assert_eq!(res, 4096);
                seen.push(ud);
            }
            seen.sort();
            assert_eq!(seen, vec![10, 11]);
            assert_eq!(buf0, data[..4096]);
            assert_eq!(buf1, data[4096..]);
        }
        let _ = std::fs::remove_file(&path);
    }
}
