//! Extreme 1-core / 512 MB RAM LLM Runner Kernel & C-ABI FFI.
//!
//! Implements:
//! 1. Fast Walsh-Hadamard Incoherence Rotation (`rust_fwht_inplace`)
//! 2. Pinned Self-Distilled LoRA Residual Patch (`rust_apply_lora_patch`)
//! 3. DoLa Contrastive Layer Decoding (`dola::forward_accurate_fast`)
//! 4. Raw NVMe Block Partition Streaming (`sc_eval_ternary_expert`)
//! 5. 2 MB HugePages (`MAP_HUGETLB`) + Explicit L1/L2 Cache Prefetching (`_mm_prefetch`)
//! 6. Lossless Zero-Run Bitmask Compression (ZVC)

pub mod arena;
pub mod dola;
pub mod fwht;
pub mod gguf;
pub mod kv_cache;
pub mod lora;
pub mod nvme;
pub mod pack;
pub mod serve;
pub mod zvc;

use std::ffi::{CStr, c_char, c_void};
use std::slice;

pub use arena::HugeArena;
pub use dola::{
    ForwardStats, IoUringRunner, LayerPatch, PipelinedRunner, forward_accurate_fast,
    forward_accurate_pipelined, forward_io_uring,
};
pub use fwht::{fwht_inplace, fwht_inplace_absmax};
pub use gguf::{GgmlType, GgufFile, GgufMadvRange, GgufTensorInfo};
pub use kv_cache::StreamingInt4KvCache;
pub use lora::{Fp16LoraMatrixPatch, Fp16LoraPatch, apply_lora_patch_f32};
pub use nvme::RawBlockEngine;
pub use pack::{OptimizePlan, OptimizeSummary, TensorOverrideSpec, optimize_gguf, optimize_gguf_with_plan};
pub use serve::{ReasoningTier, classify_prompt_tier, enhance_chat_request, run_adaptive_proxy};
pub use zvc::{
    QuantizedActI8, Zvc2BitPreparedMatrix, ZvcPreparedMatrix, ZvcSpqrRow, ZvcThreadPool,
    quantize_2bit_zero_skip, quantize_absmean_ternary, zvc_decode, zvc_dot_product,
    zvc_dot_product_vnni, zvc_encode, zvc_matvec_parallel, zvc_matvec_slice,
};

/// Fast Walsh-Hadamard Transform (FWHT) in-place, O(d log d), only ADD/SUB.
/// Eliminates activation outliers before 1.58-bit/2-bit ternary multiplication.
///
/// # Safety
/// `vec_ptr` must be non-null and valid for `len` mutable `f32` reads/writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_fwht_inplace(vec_ptr: *mut f32, len: usize) {
    if vec_ptr.is_null() || len == 0 || (len & (len - 1)) != 0 {
        return;
    }
    // SAFETY: Caller guarantees `vec_ptr` points to `len` valid, exclusively owned f32 elements.
    let data = unsafe { slice::from_raw_parts_mut(vec_ptr, len) };
    fwht_inplace(data);
}

/// Accumulates an F32 Low-Rank Adapter (LoRA Rank <= 32) residual patch pinned in RAM:
/// `hidden += B(A * hidden)` with 0 additional NVMe reads.
///
/// # Safety
/// `hidden`, `lora_a`, and `lora_b` must be valid pointers for `dim`, `dim * rank`,
/// and `rank * dim` elements respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_apply_lora_patch(
    hidden: *mut f32,
    lora_a: *const f32,
    lora_b: *const f32,
    dim: usize,
    rank: usize,
) {
    if hidden.is_null() || lora_a.is_null() || lora_b.is_null() || rank == 0 || rank > 32 || dim == 0 {
        return;
    }
    // SAFETY: Caller guarantees valid slices of length `dim`, `dim * rank`, and `rank * dim`.
    let h_slice = unsafe { slice::from_raw_parts_mut(hidden, dim) };
    let a_mat = unsafe { slice::from_raw_parts(lora_a, dim * rank) };
    let b_mat = unsafe { slice::from_raw_parts(lora_b, rank * dim) };
    apply_lora_patch_f32(h_slice, a_mat, b_mat, dim, rank);
}

/// Opens a `RawBlockEngine` from a C string path and returns an opaque handle.
///
/// # Safety
/// `path` must point to a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_engine_create(path: *const c_char, arena_bytes: usize) -> *mut c_void {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let c_str = unsafe { CStr::from_ptr(path) };
    let Ok(path_str) = c_str.to_str() else {
        return std::ptr::null_mut();
    };
    let bytes = if arena_bytes == 0 {
        arena::DEFAULT_ARENA_BYTES
    } else {
        arena_bytes
    };
    match RawBlockEngine::open(path_str, bytes) {
        Ok(engine) => Box::into_raw(Box::new(engine)) as *mut c_void,
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees a `RawBlockEngine` created by `sc_engine_create`.
///
/// # Safety
/// `engine` must either be null or a pointer returned by `sc_engine_create` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_engine_destroy(engine: *mut c_void) {
    if !engine.is_null() {
        unsafe {
            drop(Box::from_raw(engine as *mut RawBlockEngine));
        }
    }
}

/// Streams a ZVC-compressed ternary expert from raw NVMe LBA into `slot_id` of the HugeArena
/// and computes `scale * dot(weights, activations)`.
///
/// # Safety
/// `engine` must be a valid handle from `sc_engine_create` and `activations` must be
/// valid for `dim` `f32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_eval_ternary_expert(
    engine: *mut c_void,
    slot_id: usize,
    offset: u64,
    byte_len: usize,
    scale: f32,
    activations: *const f32,
    dim: usize,
) -> f32 {
    if engine.is_null() || activations.is_null() || dim == 0 {
        return 0.0;
    }
    let eng = unsafe { &mut *(engine as *mut RawBlockEngine) };
    let act_slice = unsafe { slice::from_raw_parts(activations, dim) };
    eng.eval_ternary_expert(slot_id, offset, byte_len, scale, act_slice, dim)
        .unwrap_or(0.0)
}
