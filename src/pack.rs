//! Streaming multi-threaded Surgical GGUF Optimizer (`llmrunner optimize-gguf`).
//!
//! Combines calibrated backbone / MoE tensors from a base GGUF (such as `MaxPerf`)
//! with lossless precision overrides quantized directly from `UD-Q8_K_XL` shards via
//! `libggml-base.so.1` (`ggml_quantize_chunk`), keeping working RAM under ~128 MB.

use std::collections::HashMap;
use std::ffi::{CString, c_int, c_void};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::gguf::{GgmlType, GgufFile, GgufTensorInfo};

const DEFAULT_GGML_BASE_PATH: &str = "/usr/local/lib/ollama/libggml-base.so.1";

#[derive(Clone, Debug)]
pub struct TensorOverrideSpec {
    pub target_type: GgmlType,
    pub source_gguf_index: usize,
}

type FnQuantizeInit = unsafe extern "C" fn(c_int);
type FnQuantizeFree = unsafe extern "C" fn();
type FnQuantizeChunk = unsafe extern "C" fn(
    c_int,
    *const f32,
    *mut c_void,
    i64,
    i64,
    i64,
    *const f32,
) -> usize;

struct GgmlQuantizer {
    handle: *mut c_void,
    quantize_init: FnQuantizeInit,
    quantize_free: FnQuantizeFree,
    quantize_chunk: FnQuantizeChunk,
}

// SAFETY: `libggml-base.so.1` quantize_chunk uses read-only initialized tables + caller buffers.
unsafe impl Send for GgmlQuantizer {}
unsafe impl Sync for GgmlQuantizer {}

impl GgmlQuantizer {
    fn open(lib_path: &str) -> io::Result<Self> {
        let c_path = CString::new(lib_path)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW) };
        if handle.is_null() {
            return Err(io::Error::other(format!(
                "Failed to dlopen {lib_path} for GGML quantization"
            )));
        }

        unsafe {
            let init_sym = libc::dlsym(handle, c"ggml_quantize_init".as_ptr());
            let free_sym = libc::dlsym(handle, c"ggml_quantize_free".as_ptr());
            let chunk_sym = libc::dlsym(handle, c"ggml_quantize_chunk".as_ptr());
            if init_sym.is_null() || free_sym.is_null() || chunk_sym.is_null() {
                libc::dlclose(handle);
                return Err(io::Error::other(
                    "Missing required ggml_quantize_* symbols in libggml-base.so.1",
                ));
            }
            Ok(Self {
                handle,
                quantize_init: std::mem::transmute::<*mut c_void, FnQuantizeInit>(init_sym),
                quantize_free: std::mem::transmute::<*mut c_void, FnQuantizeFree>(free_sym),
                quantize_chunk: std::mem::transmute::<*mut c_void, FnQuantizeChunk>(chunk_sym),
            })
        }
    }

    fn init_type(&self, t: GgmlType) {
        unsafe { (self.quantize_init)(t.to_u32() as c_int) };
    }

    fn quantize_chunk(
        &self,
        t: GgmlType,
        src: &[f32],
        dst: &mut [u8],
        nrows: i64,
        n_per_row: i64,
    ) -> usize {
        unsafe {
            (self.quantize_chunk)(
                t.to_u32() as c_int,
                src.as_ptr(),
                dst.as_mut_ptr() as *mut c_void,
                0,
                nrows,
                n_per_row,
                std::ptr::null(),
            )
        }
    }
}

impl Drop for GgmlQuantizer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.quantize_free)();
                libc::dlclose(self.handle);
            }
        }
    }
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

fn write_string<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

/// Plan controlling optional tensor pruning and metadata updates during GGUF optimization.
#[derive(Clone, Debug, Default)]
pub struct OptimizePlan {
    /// Any tensor whose name starts with one of these prefixes is dropped from the output GGUF.
    pub drop_prefixes: Vec<String>,
    /// If set, trims `*.block_count` -> `N`, `*.nextn_predict_layers` -> `0`, and truncates
    /// per-layer metadata arrays (`*.attention.recurrent_layers`, `*.attention.compress_ratios`) to `N`.
    pub prune_layer_count: Option<u32>,
    /// Optional replacement for `general.name`.
    pub model_name_override: Option<String>,
}

#[derive(Clone)]
struct PlannedTensor {
    info: GgufTensorInfo,
    out_type: GgmlType,
    out_offset: u64,
    out_bytes: u64,
    source_idx: usize,
    needs_requant: bool,
}

fn gguf_elem_size(vtype: u32) -> Option<usize> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn copy_or_skip_kv_val(
    src: &[u8],
    pos: &mut usize,
    vtype: u32,
    out: Option<&mut Vec<u8>>,
) -> io::Result<()> {
    let start = *pos;
    match vtype {
        8 => {
            if *pos + 8 > src.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV string len"));
            }
            let slen = u64::from_le_bytes(src[*pos..*pos + 8].try_into().unwrap()) as usize;
            *pos += 8;
            if *pos + slen > src.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV string body"));
            }
            *pos += slen;
        }
        9 => {
            if *pos + 12 > src.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV array hdr"));
            }
            let etype = u32::from_le_bytes(src[*pos..*pos + 4].try_into().unwrap());
            let cnt = u64::from_le_bytes(src[*pos + 4..*pos + 12].try_into().unwrap());
            *pos += 12;
            if let Some(esz) = gguf_elem_size(etype) {
                let bytes = (cnt as usize) * esz;
                if *pos + bytes > src.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV array body"));
                }
                *pos += bytes;
            } else {
                for _ in 0..cnt {
                    copy_or_skip_kv_val(src, pos, etype, None)?;
                }
            }
        }
        _ => {
            let esz = gguf_elem_size(vtype).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Bad GGUF vtype {vtype}"))
            })?;
            if *pos + esz > src.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV scalar"));
            }
            *pos += esz;
        }
    }
    if let Some(dst) = out {
        dst.extend_from_slice(&src[start..*pos]);
    }
    Ok(())
}

fn rewrite_kv_section(base: &GgufFile, plan: &OptimizePlan) -> io::Result<(usize, Vec<u8>)> {
    let kv_len = (base.kv_bytes_end - 24) as usize;
    let mut raw = vec![0u8; kv_len];
    base.read_raw_bytes_at(24, &mut raw)?;

    if plan.prune_layer_count.is_none() && plan.model_name_override.is_none() {
        return Ok((base.n_kv, raw));
    }

    let mut out = Vec::with_capacity(kv_len + 128);
    let mut pos = 0usize;

    for _ in 0..base.n_kv {
        if pos + 8 > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV key len"));
        }
        let klen = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + klen + 4 > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV key/vtype"));
        }
        let key = String::from_utf8_lossy(&raw[pos..pos + klen]).into_owned();
        pos += klen;
        let vtype = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        pos += 4;

        out.extend_from_slice(&(klen as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&vtype.to_le_bytes());

        if let (Some(name), true) = (&plan.model_name_override, key == "general.name" && vtype == 8) {
            copy_or_skip_kv_val(&raw, &mut pos, vtype, None)?;
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            continue;
        }

        if let Some(target_layers) = plan.prune_layer_count {
            if key.ends_with(".block_count") && vtype == 4 {
                copy_or_skip_kv_val(&raw, &mut pos, vtype, None)?;
                out.extend_from_slice(&target_layers.to_le_bytes());
                continue;
            }
            if key.ends_with(".nextn_predict_layers") && vtype == 4 {
                copy_or_skip_kv_val(&raw, &mut pos, vtype, None)?;
                out.extend_from_slice(&0u32.to_le_bytes());
                continue;
            }
            if (key.ends_with(".attention.recurrent_layers") || key.ends_with(".attention.compress_ratios"))
                && vtype == 9
            {
                let etype = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
                let cnt = u64::from_le_bytes(raw[pos + 4..pos + 12].try_into().unwrap());
                let esz = gguf_elem_size(etype).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Expected fixed-size array element")
                })?;
                let keep = cnt.min(target_layers as u64);
                let data_start = pos + 12;
                let keep_bytes = (keep as usize) * esz;
                let total_bytes = (cnt as usize) * esz;
                if data_start + total_bytes > raw.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "KV array trunc"));
                }
                out.extend_from_slice(&etype.to_le_bytes());
                out.extend_from_slice(&keep.to_le_bytes());
                out.extend_from_slice(&raw[data_start..data_start + keep_bytes]);
                pos = data_start + total_bytes;
                continue;
            }
        }

        copy_or_skip_kv_val(&raw, &mut pos, vtype, Some(&mut out))?;
    }

    Ok((base.n_kv, out))
}

/// Statistics returned after assembling an optimized GGUF file.
#[derive(Clone, Debug)]
pub struct OptimizeSummary {
    pub output_path: PathBuf,
    pub total_tensors: usize,
    pub requantized_tensors: usize,
    pub original_bytes: u64,
    pub output_bytes: u64,
}

/// Re-assembles a GGUF file by copying base tensors cleanly and streaming selected overrides
/// from full-precision source shards (`teacher_paths`) through `ggml_quantize_chunk`.
pub fn optimize_gguf(
    base_path: &Path,
    teacher_paths: &[PathBuf],
    overrides: &HashMap<String, TensorOverrideSpec>,
    output_path: &Path,
    threads: usize,
) -> io::Result<OptimizeSummary> {
    optimize_gguf_with_plan(
        base_path,
        teacher_paths,
        overrides,
        &OptimizePlan::default(),
        output_path,
        threads,
    )
}

/// Re-assembles a GGUF file with optional tensor pruning and metadata updates.
pub fn optimize_gguf_with_plan(
    base_path: &Path,
    teacher_paths: &[PathBuf],
    overrides: &HashMap<String, TensorOverrideSpec>,
    plan: &OptimizePlan,
    output_path: &Path,
    threads: usize,
) -> io::Result<OptimizeSummary> {
    let base = GgufFile::open(base_path)?;
    let mut teachers = Vec::with_capacity(teacher_paths.len());
    for p in teacher_paths {
        teachers.push(GgufFile::open(p)?);
    }

    let needs_quantizer = !overrides.is_empty();
    let quantizer = if needs_quantizer {
        Some(GgmlQuantizer::open(DEFAULT_GGML_BASE_PATH)?)
    } else {
        None
    };

    if let Some(q) = &quantizer {
        let mut inited = Vec::new();
        for spec in overrides.values() {
            let tid = spec.target_type.to_u32();
            if !inited.contains(&tid) {
                q.init_type(spec.target_type);
                inited.push(tid);
            }
        }
    }

    let align = base.alignment.max(32);
    let mut plans = Vec::with_capacity(base.tensors.len());
    let mut cursor = 0u64;
    let mut orig_tensor_bytes = 0u64;
    let mut requant_count = 0usize;

    for t in &base.tensors {
        let orig_sz = t.byte_size().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown GGML block spec for base tensor {} ({:?})", t.name, t.ggml_type),
            )
        })?;
        orig_tensor_bytes += orig_sz;

        if plan.drop_prefixes.iter().any(|p| t.name.starts_with(p)) {
            continue;
        }

        let (out_type, source_idx, needs_requant) = if let Some(ov) = overrides.get(&t.name) {
            if ov.target_type == t.ggml_type && ov.source_gguf_index == usize::MAX {
                (t.ggml_type, usize::MAX, false)
            } else {
                requant_count += 1;
                (ov.target_type, ov.source_gguf_index, true)
            }
        } else {
            (t.ggml_type, usize::MAX, false)
        };

        let (be, bb) = out_type.block_spec().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown output block spec for {} ({:?})", t.name, out_type),
            )
        })?;
        let out_bytes = (t.num_elements() / be) * bb;
        let out_offset = align_up(cursor, align);
        cursor = out_offset + out_bytes;

        plans.push(PlannedTensor {
            info: t.clone(),
            out_type,
            out_offset,
            out_bytes,
            source_idx,
            needs_requant,
        });
    }

    let (n_kv_out, kv_raw) = rewrite_kv_section(&base, plan)?;

    let out_file = File::create(output_path)?;
    let out_fd = out_file.as_raw_fd();
    let est_data_bytes = plans
        .last()
        .map(|p| p.out_offset + p.out_bytes)
        .unwrap_or(0);
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    // 1. Write GGUF v3 Header + patched KVs
    w.write_all(b"GGUF")?;
    w.write_all(&base.version.to_le_bytes())?;
    w.write_all(&(plans.len() as u64).to_le_bytes())?;
    w.write_all(&(n_kv_out as u64).to_le_bytes())?;
    w.write_all(&kv_raw)?;

    let mut hdr_written = 24u64 + kv_raw.len() as u64;

    // 2. Write tensor info entries
    for p in &plans {
        write_string(&mut w, &p.info.name)?;
        let ndims = p.info.dims.len() as u32;
        w.write_all(&ndims.to_le_bytes())?;
        for &d in &p.info.dims {
            w.write_all(&d.to_le_bytes())?;
        }
        w.write_all(&p.out_type.to_u32().to_le_bytes())?;
        w.write_all(&p.out_offset.to_le_bytes())?;
        hdr_written += 8 + p.info.name.len() as u64 + 4 + (ndims as u64) * 8 + 4 + 8;
    }

    let data_offset = align_up(hdr_written, align);
    let hdr_pad = (data_offset - hdr_written) as usize;
    if hdr_pad > 0 {
        let zeros = vec![0u8; hdr_pad];
        w.write_all(&zeros)?;
    }
    w.flush()?;
    #[cfg(target_os = "linux")]
    if data_offset + est_data_bytes > 1024 * 1024 {
        // Pre-allocate contiguous ext4/xfs extents when disk space permits so future reads avoid fragmentation.
        unsafe {
            let _ = libc::posix_fallocate(out_fd, 0, (data_offset + est_data_bytes) as libc::off_t);
        }
    }

    // 3. Stream all tensor data in parallel chunks or zero-copy streaming buffers
    let mut copy_buf = vec![0u8; 8 * 1024 * 1024];
    let mut data_written = 0u64;
    let mut last_fadvise_drop = 0u64;
    let zeros_pad = [0u8; 4096];
    let worker_threads = threads.clamp(1, 8);

    for p in &plans {
        if p.out_offset > data_written {
            let pad_bytes = (p.out_offset - data_written) as usize;
            let mut rem = pad_bytes;
            while rem > 0 {
                let take = rem.min(zeros_pad.len());
                w.write_all(&zeros_pad[..take])?;
                rem -= take;
            }
            data_written = p.out_offset;
        }

        if !p.needs_requant {
            let src_off = base.data_offset + p.info.offset;
            let mut done = 0u64;
            while done < p.out_bytes {
                let step = (p.out_bytes - done).min(copy_buf.len() as u64) as usize;
                base.read_raw_bytes_at(src_off + done, &mut copy_buf[..step])?;
                w.write_all(&copy_buf[..step])?;
                done += step as u64;
            }
            data_written += p.out_bytes;
        } else {
            let teacher = teachers.get(p.source_idx).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Missing teacher shard index {}", p.source_idx),
                )
            })?;
            let src_tensor = teacher.tensor_by_name(&p.info.name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("Tensor {} not found in teacher shard {}", p.info.name, p.source_idx),
                )
            })?;
            let q = quantizer.as_ref().expect("quantizer initialized");
            stream_requantize_tensor(
                teacher,
                src_tensor,
                p.out_type,
                q,
                worker_threads,
                &mut w,
            )?;
            data_written += p.out_bytes;
        }

        // Prevent polluting OS page cache while streaming 12+ GiB
        if data_written - last_fadvise_drop >= 256 * 1024 * 1024 {
            w.flush()?;
            #[cfg(target_os = "linux")]
            unsafe {
                libc::posix_fadvise(
                    out_fd,
                    last_fadvise_drop as libc::off_t,
                    (data_written - last_fadvise_drop) as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            base.advise_dontneed(0, 0);
            for t in &teachers {
                t.advise_dontneed(0, 0);
            }
            last_fadvise_drop = data_written;
        }
    }

    w.flush()?;
    let final_bytes = w.get_ref().metadata()?.len();
    #[cfg(target_os = "linux")]
    unsafe {
        libc::posix_fadvise(out_fd, 0, final_bytes as libc::off_t, libc::POSIX_FADV_DONTNEED);
    }
    base.advise_dontneed(0, 0);
    for t in &teachers {
        t.advise_dontneed(0, 0);
    }

    Ok(OptimizeSummary {
        output_path: output_path.to_path_buf(),
        total_tensors: plans.len(),
        requantized_tensors: requant_count,
        original_bytes: orig_tensor_bytes,
        output_bytes: final_bytes,
    })
}

fn stream_requantize_tensor<W: Write>(
    src_file: &GgufFile,
    src_tensor: &GgufTensorInfo,
    dst_type: GgmlType,
    quantizer: &GgmlQuantizer,
    threads: usize,
    w: &mut W,
) -> io::Result<()> {
    let n_per_row = src_tensor.dims.first().copied().unwrap_or(0);
    if n_per_row == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Zero-width tensor"));
    }
    let total_rows = src_tensor.num_elements() / n_per_row;
    let (src_be, src_bb) = src_tensor.ggml_type.block_spec().ok_or_else(|| {
        io::Error::new(io::ErrorKind::Unsupported, "Unsupported source block spec")
    })?;
    let (dst_be, dst_bb) = dst_type.block_spec().ok_or_else(|| {
        io::Error::new(io::ErrorKind::Unsupported, "Unsupported target block spec")
    })?;
    if !n_per_row.is_multiple_of(src_be) || !n_per_row.is_multiple_of(dst_be) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Row width {n_per_row} not divisible by block size {src_be}/{dst_be}"),
        ));
    }

    let src_row_bytes = ((n_per_row / src_be) * src_bb) as usize;
    let dst_row_bytes = ((n_per_row / dst_be) * dst_bb) as usize;
    let rows_per_subtask = ((262_144u64 / n_per_row).max(256)) as usize;
    let batch_rows = rows_per_subtask * threads;

    let mut raw_batch = vec![0u8; batch_rows * src_row_bytes];
    let mut out_batch = vec![0u8; batch_rows * dst_row_bytes];
    let src_base = src_file.data_offset + src_tensor.offset;

    let mut row_cursor = 0u64;
    while row_cursor < total_rows {
        let rows_this_batch = (total_rows - row_cursor).min(batch_rows as u64) as usize;
        let raw_slice = &mut raw_batch[..rows_this_batch * src_row_bytes];
        src_file.read_raw_bytes_at(src_base + row_cursor * src_row_bytes as u64, raw_slice)?;

        let out_slice = &mut out_batch[..rows_this_batch * dst_row_bytes];
        let sub_rows = rows_this_batch.div_ceil(threads).max(1);
        let src_type = src_tensor.ggml_type;

        let res: io::Result<()> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            let mut raw_rem = &*raw_slice;
            let mut out_rem = &mut *out_slice;
            while !out_rem.is_empty() {
                let take_rows = (out_rem.len() / dst_row_bytes).min(sub_rows);
                let (r_head, r_tail) = raw_rem.split_at(take_rows * src_row_bytes);
                let (o_head, o_tail) = out_rem.split_at_mut(take_rows * dst_row_bytes);
                raw_rem = r_tail;
                out_rem = o_tail;
                handles.push(scope.spawn(move || -> io::Result<()> {
                    let mut f32_tmp = vec![0.0f32; take_rows * (n_per_row as usize)];
                    GgufFile::dequantize_blocks_to_f32(src_type, r_head, &mut f32_tmp)?;
                    let written = quantizer.quantize_chunk(
                        dst_type,
                        &f32_tmp,
                        o_head,
                        take_rows as i64,
                        n_per_row as i64,
                    );
                    if written != o_head.len() {
                        return Err(io::Error::other(format!(
                            "ggml_quantize_chunk returned {written} bytes, expected {}",
                            o_head.len()
                        )));
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| io::Error::other("worker panicked"))??;
            }
            Ok(())
        });
        res?;

        w.write_all(out_slice)?;
        row_cursor += rows_this_batch as u64;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn roundtrip_synthetic_gguf_optimization() -> io::Result<()> {
        let dir = std::env::temp_dir();
        let base_p = dir.join("llmrunner_pack_test_base.gguf");
        let teach_p = dir.join("llmrunner_pack_test_teach.gguf");
        let out_p = dir.join("llmrunner_pack_test_out.gguf");

        // Create tiny synthetic GGUF with 1 F32 tensor + 1 Q8_0 tensor (128 floats)
        let write_tiny = |path: &Path, t1_f32: bool| -> io::Result<()> {
            let mut f = BufWriter::new(File::create(path)?);
            f.write_all(b"GGUF")?;
            f.write_all(&3u32.to_le_bytes())?;
            f.write_all(&1u64.to_le_bytes())?;
            f.write_all(&1u64.to_le_bytes())?;
            // 1 KV: general.architecture = "test"
            let k = "general.architecture";
            f.write_all(&(k.len() as u64).to_le_bytes())?;
            f.write_all(k.as_bytes())?;
            f.write_all(&8u32.to_le_bytes())?;
            let v = "test";
            f.write_all(&(v.len() as u64).to_le_bytes())?;
            f.write_all(v.as_bytes())?;

            let tname = "per_layer_token_embd.weight";
            f.write_all(&(tname.len() as u64).to_le_bytes())?;
            f.write_all(tname.as_bytes())?;
            f.write_all(&2u32.to_le_bytes())?;
            f.write_all(&128u64.to_le_bytes())?;
            f.write_all(&4u64.to_le_bytes())?;
            let tid = if t1_f32 { 0u32 } else { 8u32 };
            f.write_all(&tid.to_le_bytes())?;
            f.write_all(&0u64.to_le_bytes())?;
            let cur = f.stream_position()?;
            let data_off = align_up(cur, 32);
            if data_off > cur {
                f.write_all(&vec![0u8; (data_off - cur) as usize])?;
            }
            if t1_f32 {
                for i in 0..(128 * 4) {
                    f.write_all(&(((i as f32) - 256.0) * 0.01).to_le_bytes())?;
                }
            } else {
                // 16 Q8_0 blocks of 32 elements (4 rows x 128 cols = 512 elems)
                for _b in 0..16 {
                    f.write_all(&0x3C00u16.to_le_bytes())?; // scale = 1.0 in fp16
                    for j in 0..32i8 {
                        f.write_all(&[(j - 16) as u8])?;
                    }
                }
            }
            f.flush()?;
            Ok(())
        };

        use std::io::Seek;
        write_tiny(&base_p, false)?;
        write_tiny(&teach_p, true)?;

        let mut overrides = HashMap::new();
        if Path::new(DEFAULT_GGML_BASE_PATH).exists() {
            overrides.insert(
                "per_layer_token_embd.weight".to_string(),
                TensorOverrideSpec {
                    target_type: GgmlType::Q1_0,
                    source_gguf_index: 0,
                },
            );
        }

        let summary = optimize_gguf(&base_p, std::slice::from_ref(&teach_p), &overrides, &out_p, 2)?;
        let parsed = GgufFile::open(&out_p)?;
        assert_eq!(parsed.arch.as_deref(), Some("test"));
        assert_eq!(parsed.tensors.len(), 1);
        if Path::new(DEFAULT_GGML_BASE_PATH).exists() {
            assert_eq!(summary.requantized_tensors, 1);
            assert_eq!(parsed.tensors[0].ggml_type, GgmlType::Q1_0);
        } else {
            assert_eq!(parsed.tensors[0].ggml_type, GgmlType::Q8_0);
        }

        let _ = std::fs::remove_file(base_p);
        let _ = std::fs::remove_file(teach_p);
        let _ = std::fs::remove_file(out_p);
        Ok(())
    }

    #[test]
    fn prune_layers_and_patch_kv_metadata() -> io::Result<()> {
        use std::io::Seek;
        let dir = std::env::temp_dir();
        let src_p = dir.join("llmrunner_prune_src.gguf");
        let dst_p = dir.join("llmrunner_prune_dst.gguf");

        {
            let mut f = BufWriter::new(File::create(&src_p)?);
            f.write_all(b"GGUF")?;
            f.write_all(&3u32.to_le_bytes())?;
            f.write_all(&2u64.to_le_bytes())?;
            f.write_all(&4u64.to_le_bytes())?;
            let write_kv_hdr = |f: &mut BufWriter<File>, k: &str, vt: u32| -> io::Result<()> {
                f.write_all(&(k.len() as u64).to_le_bytes())?;
                f.write_all(k.as_bytes())?;
                f.write_all(&vt.to_le_bytes())
            };
            write_kv_hdr(&mut f, "general.architecture", 8)?;
            f.write_all(&4u64.to_le_bytes())?;
            f.write_all(b"test")?;
            write_kv_hdr(&mut f, "test.block_count", 4)?;
            f.write_all(&2u32.to_le_bytes())?;
            write_kv_hdr(&mut f, "test.nextn_predict_layers", 4)?;
            f.write_all(&1u32.to_le_bytes())?;
            write_kv_hdr(&mut f, "test.attention.compress_ratios", 9)?;
            f.write_all(&5u32.to_le_bytes())?;
            f.write_all(&2u64.to_le_bytes())?;
            f.write_all(&0i32.to_le_bytes())?;
            f.write_all(&4i32.to_le_bytes())?;

            for (idx, name) in ["blk.0.w", "blk.1.w"].iter().enumerate() {
                f.write_all(&(name.len() as u64).to_le_bytes())?;
                f.write_all(name.as_bytes())?;
                f.write_all(&1u32.to_le_bytes())?;
                f.write_all(&32u64.to_le_bytes())?;
                f.write_all(&0u32.to_le_bytes())?;
                f.write_all(&((idx as u64) * 128).to_le_bytes())?;
            }
            let cur = f.stream_position()?;
            let off = align_up(cur, 32);
            if off > cur {
                f.write_all(&vec![0u8; (off - cur) as usize])?;
            }
            f.write_all(&vec![0u8; 256])?;
            f.flush()?;
        }

        let plan = OptimizePlan {
            drop_prefixes: vec!["blk.1.".to_string()],
            prune_layer_count: Some(1),
            model_name_override: Some("Test-Pruned".to_string()),
        };
        let summary = optimize_gguf_with_plan(&src_p, &[], &HashMap::new(), &plan, &dst_p, 1)?;
        assert_eq!(summary.total_tensors, 1);
        let parsed = GgufFile::open(&dst_p)?;
        assert_eq!(parsed.block_count, Some(1));
        assert_eq!(parsed.tensors.len(), 1);
        assert_eq!(parsed.tensors[0].name, "blk.0.w");

        let _ = std::fs::remove_file(src_p);
        let _ = std::fs::remove_file(dst_p);
        Ok(())
    }
}
