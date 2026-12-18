//! StreamingLLM (Attention Sinks + Sliding Window) + Int4 Packed KV Cache.
//!
//! Keeps memory usage strictly bounded (e.g. a few MB even for infinite-length streams)
//! by retaining `sink_tokens` initial tokens (Xiao et al., 2023) plus a ring buffer
//! of `window_tokens` recent tokens, quantized to packed 4-bit nibbles (2 values/byte)
//! with per-token FP16 scales.
//! Accelerated with AVX-512F+BW nibble unpacking and fused FMA attention loops.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::lora::{f16_to_f32, f32_to_f16};

#[derive(Clone, Debug)]
pub struct StreamingInt4KvCache {
    pub sink_tokens: usize,
    pub window_tokens: usize,
    pub head_dim: usize,
    pub total_seen: usize,
    packed_len: usize,
    // Packed 4-bit K and V values for sink + sliding window slots
    k_data: Vec<u8>,
    v_data: Vec<u8>,
    k_scales: Vec<u16>,
    v_scales: Vec<u16>,
}

impl StreamingInt4KvCache {
    pub fn new(sink_tokens: usize, window_tokens: usize, head_dim: usize) -> Self {
        assert!(head_dim > 0);
        let cap = sink_tokens + window_tokens;
        let packed_len = head_dim.div_ceil(2);
        Self {
            sink_tokens,
            window_tokens,
            head_dim,
            total_seen: 0,
            packed_len,
            k_data: vec![0u8; cap * packed_len],
            v_data: vec![0u8; cap * packed_len],
            k_scales: vec![0u16; cap],
            v_scales: vec![0u16; cap],
        }
    }

    pub fn capacity_tokens(&self) -> usize {
        self.sink_tokens + self.window_tokens
    }

    pub fn active_tokens(&self) -> usize {
        self.total_seen.min(self.capacity_tokens())
    }

    pub fn ram_bytes(&self) -> usize {
        self.k_data.len() + self.v_data.len() + (self.k_scales.len() + self.v_scales.len()) * 2
    }

    fn quantize_pack(src: &[f32], dst: &mut [u8]) -> u16 {
        let absmax = src.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let scale = (absmax / 7.0).max(1e-8);
        let scale_f16 = f32_to_f16(scale);
        let q_scale = f16_to_f32(scale_f16).max(1e-8);
        let inv = 1.0 / q_scale;

        for (i, pair) in src.chunks(2).enumerate() {
            let q0 = ((pair[0] * inv).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
            let q1 = if pair.len() > 1 {
                ((pair[1] * inv).round().clamp(-7.0, 7.0) as i8 + 8) as u8
            } else {
                8
            };
            dst[i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
        scale_f16
    }

    /// Appends one `(k, v)` token vector into either the Attention Sink prefix or the
    /// sliding ring buffer window.
    pub fn push(&mut self, k: &[f32], v: &[f32]) {
        assert_eq!(k.len(), self.head_dim);
        assert_eq!(v.len(), self.head_dim);

        let slot = if self.total_seen < self.sink_tokens {
            self.total_seen
        } else if self.window_tokens > 0 {
            self.sink_tokens + ((self.total_seen - self.sink_tokens) % self.window_tokens)
        } else {
            return;
        };

        let base = slot * self.packed_len;
        self.k_scales[slot] =
            Self::quantize_pack(k, &mut self.k_data[base..base + self.packed_len]);
        self.v_scales[slot] =
            Self::quantize_pack(v, &mut self.v_data[base..base + self.packed_len]);
        self.total_seen += 1;
    }

    /// Computes scaled dot-product attention output over the active StreamingLLM cache slots.
    /// Automatically dispatches to AVX-512F + AVX-512BW when available.
    pub fn attend(&self, query: &[f32], out: &mut [f32]) {
        assert_eq!(query.len(), self.head_dim);
        assert_eq!(out.len(), self.head_dim);

        #[cfg(target_arch = "x86_64")]
        {
            if self.head_dim >= 32
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
            {
                unsafe { self.attend_avx512(query, out) };
                return;
            }
        }
        self.attend_scalar(query, out);
    }

    pub fn attend_scalar(&self, query: &[f32], out: &mut [f32]) {
        assert_eq!(query.len(), self.head_dim);
        assert_eq!(out.len(), self.head_dim);
        out.fill(0.0);

        let n = self.active_tokens();
        if n == 0 {
            return;
        }

        let inv_sqrt_d = 1.0 / (self.head_dim as f32).sqrt();
        let mut scores = vec![0.0f32; n];
        let mut max_s = f32::NEG_INFINITY;

        for (slot, score_slot) in scores.iter_mut().enumerate().take(n) {
            let base = slot * self.packed_len;
            let ks = f16_to_f32(self.k_scales[slot]);
            let k_slice = &self.k_data[base..base + self.packed_len];
            let mut dot = 0.0f32;
            for (i, &byte) in k_slice.iter().enumerate() {
                let d0 = i * 2;
                let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                dot += query[d0] * q0;
                if d0 + 1 < self.head_dim {
                    let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                    dot += query[d0 + 1] * q1;
                }
            }
            let s = dot * ks * inv_sqrt_d;
            *score_slot = s;
            if s > max_s {
                max_s = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);

        for (slot, &score) in scores.iter().enumerate().take(n) {
            let w = score * inv_sum * f16_to_f32(self.v_scales[slot]);
            let base = slot * self.packed_len;
            let v_slice = &self.v_data[base..base + self.packed_len];
            for (i, &byte) in v_slice.iter().enumerate() {
                let d0 = i * 2;
                let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                out[d0] += w * q0;
                if d0 + 1 < self.head_dim {
                    let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                    out[d0 + 1] += w * q1;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn exp_ps_avx512(x: __m512) -> __m512 {
        // Clamp to [-87.0, 0.0]: softmax(s - max_s) guarantees x <= 0 and avoids subnormals.
        let min_x = _mm512_set1_ps(-87.0);
        let zero = _mm512_setzero_ps();
        let xc = _mm512_max_ps(min_x, _mm512_min_ps(zero, x));

        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm512_set1_ps(0.693_145_75);
        let ln2_lo = _mm512_set1_ps(1.428_606_8e-6);

        let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(xc, log2e));
        let f = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, xc));

        // Degree-6 minimax Horner polynomial on [-ln2/2, ln2/2] -> ~1e-7 accuracy
        let mut p = _mm512_set1_ps(0.001_388_889);
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.008_333_334));
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.041_666_668));
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.166_666_67));
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.5));
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0));
        p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0));

        _mm512_scalef_ps(p, k)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn attend_avx512(&self, query: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        let n = self.active_tokens();
        if n == 0 {
            return;
        }

        let inv_sqrt_d = 1.0 / (self.head_dim as f32).sqrt();
        let mut stack_scores = [0.0f32; 4096];
        let mut heap_scores = Vec::new();
        let scores: &mut [f32] = if n <= stack_scores.len() {
            &mut stack_scores[..n]
        } else {
            heap_scores.resize(n, 0.0f32);
            heap_scores.as_mut_slice()
        };

        let mut max_s = f32::NEG_INFINITY;
        let q_ptr = query.as_ptr();
        let mask0f = _mm_set1_epi8(0x0F);
        let bias8 = _mm_set1_epi8(8);

        // Unpack 16 packed bytes (32 int4 elements) into two __m512 f32 vectors
        let pairs_32 = self.head_dim / 32;

        for (slot, score_slot) in scores.iter_mut().enumerate().take(n) {
            let base = slot * self.packed_len;
            let k_ptr = unsafe { self.k_data.as_ptr().add(base) };
            let ks = f16_to_f32(self.k_scales[slot]);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();

            for p in 0..pairs_32 {
                unsafe {
                    let raw = _mm_loadu_si128(k_ptr.add(p * 16) as *const __m128i);
                    let lo = _mm_and_si128(raw, mask0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    let e0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
                    let e1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);

                    let k0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(e0));
                    let k1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(e1));
                    let d = p * 32;
                    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(d)), k0, acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_ptr.add(d + 16)), k1, acc1);
                }
            }
            let mut dot = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            for i in (pairs_32 * 16)..self.packed_len {
                let byte = unsafe { *k_ptr.add(i) };
                let d0 = i * 2;
                let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                dot += unsafe { *q_ptr.add(d0) } * q0;
                if d0 + 1 < self.head_dim {
                    let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                    dot += unsafe { *q_ptr.add(d0 + 1) } * q1;
                }
            }

            let s = dot * ks * inv_sqrt_d;
            *score_slot = s;
            if s > max_s {
                max_s = s;
            }
        }

        // Vectorized 16-wide AVX-512F polynomial exp + reduction (zero libm expf calls!)
        let max_v = _mm512_set1_ps(max_s);
        let mut sum_v = _mm512_setzero_ps();
        let s_ptr = scores.as_mut_ptr();
        let mut si = 0usize;
        while si + 16 <= n {
            unsafe {
                let sv = _mm512_sub_ps(_mm512_loadu_ps(s_ptr.add(si)), max_v);
                let ev = Self::exp_ps_avx512(sv);
                _mm512_storeu_ps(s_ptr.add(si), ev);
                sum_v = _mm512_add_ps(sum_v, ev);
            }
            si += 16;
        }
        let mut sum_exp = _mm512_reduce_add_ps(sum_v);
        while si < n {
            let e = (scores[si] - max_s).exp();
            scores[si] = e;
            sum_exp += e;
            si += 1;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);

        let out_ptr = out.as_mut_ptr();
        for (slot, &score) in scores.iter().enumerate().take(n) {
            let w = score * inv_sum * f16_to_f32(self.v_scales[slot]);
            let w_v = _mm512_set1_ps(w);
            let base = slot * self.packed_len;
            let v_ptr = unsafe { self.v_data.as_ptr().add(base) };

            for p in 0..pairs_32 {
                unsafe {
                    let raw = _mm_loadu_si128(v_ptr.add(p * 16) as *const __m128i);
                    let lo = _mm_and_si128(raw, mask0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    let e0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
                    let e1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);

                    let v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(e0));
                    let v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(e1));
                    let d = p * 32;
                    let o0 = _mm512_fmadd_ps(w_v, v0, _mm512_loadu_ps(out_ptr.add(d)));
                    let o1 = _mm512_fmadd_ps(w_v, v1, _mm512_loadu_ps(out_ptr.add(d + 16)));
                    _mm512_storeu_ps(out_ptr.add(d), o0);
                    _mm512_storeu_ps(out_ptr.add(d + 16), o1);
                }
            }
            for i in (pairs_32 * 16)..self.packed_len {
                let byte = unsafe { *v_ptr.add(i) };
                let d0 = i * 2;
                let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                unsafe { *out_ptr.add(d0) += w * q0 };
                if d0 + 1 < self.head_dim {
                    let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                    unsafe { *out_ptr.add(d0 + 1) += w * q1 };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_int4_kv_preserves_sinks_and_bounds_memory() {
        let head_dim = 64;
        let mut kv = StreamingInt4KvCache::new(4, 16, head_dim);
        // 20 tokens * 64 dims * Int4 K+V < 2 KB!
        assert!(kv.ram_bytes() < 2048);

        for t in 0..100 {
            let k: Vec<f32> = (0..head_dim).map(|d| ((t + d) % 7) as f32 * 0.25).collect();
            let v: Vec<f32> = (0..head_dim).map(|d| ((t * 3 + d) % 5) as f32 * 0.2).collect();
            kv.push(&k, &v);
        }

        assert_eq!(kv.total_seen, 100);
        assert_eq!(kv.active_tokens(), 20);

        let q = vec![0.5f32; head_dim];
        let mut out_simd = vec![0.0f32; head_dim];
        let mut out_scalar = vec![0.0f32; head_dim];
        kv.attend(&q, &mut out_simd);
        kv.attend_scalar(&q, &mut out_scalar);
        assert!(out_simd.iter().all(|x| x.is_finite()));
        for (a, b) in out_simd.iter().zip(out_scalar.iter()) {
            assert!((a - b).abs() < 1e-4, "simd={a}, scalar={b}");
        }
    }
}
