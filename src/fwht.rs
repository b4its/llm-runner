//! Fast Walsh-Hadamard Transform (FWHT) for QuaRot / SpinQuant incoherence rotation.
//!
//! Uses 4x-ILP in-register Radix-16 (Pass 1: h=1,2,4,8 fused across 4 ZMM lanes),
//! followed by 16-register Radix-16 / Radix-8 / Radix-4 stages + fused orthogonal normalization
//! and optional fused absmax reduction on AVX-512F CPUs.
//! Reduces `len = 4096` memory passes from 13 (naive) -> 5 -> 3 passes total.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Performs an orthogonal in-place Fast Walsh-Hadamard Transform (FWHT).
///
/// `data.len()` must be a non-zero power of two (e.g. 4096).
/// Returns `true` if the transform was applied, `false` if `data.len()` is invalid.
#[inline]
pub fn fwht_inplace(data: &mut [f32]) -> bool {
    fwht_inplace_inner(data).is_some()
}

/// Performs FWHT in-place and returns the `absmax` of the rotated vector,
/// fused into the final SIMD pass so downstream INT8 quantization avoids re-reading RAM.
#[inline]
pub fn fwht_inplace_absmax(data: &mut [f32]) -> Option<f32> {
    fwht_inplace_inner(data)
}

#[inline]
fn fwht_inplace_inner(data: &mut [f32]) -> Option<f32> {
    let len = data.len();
    if len == 0 || (len & (len - 1)) != 0 {
        return None;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq") {
            return Some(unsafe { fwht_inplace_avx512(data) });
        }
        if is_x86_feature_detected!("avx2") {
            unsafe { fwht_inplace_avx2(data) };
            let absmax = data.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            return Some(absmax);
        }
    }

    fwht_inplace_scalar(data);
    Some(data.iter().map(|x| x.abs()).fold(0.0f32, f32::max))
}

#[inline]
pub fn fwht_inplace_scalar(data: &mut [f32]) {
    let len = data.len();
    let mut h = 1usize;
    while h < len {
        let step = h * 2;
        for i in (0..len).step_by(step) {
            for j in i..(i + h) {
                let x = data[j];
                let y = data[j + h];
                data[j] = x + y;
                data[j + h] = x - y;
            }
        }
        h = step;
    }

    let inv_sqrt = 1.0f32 / (len as f32).sqrt();
    for v in data.iter_mut() {
        *v *= inv_sqrt;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! bfly512 {
    ($a:expr, $b:expr) => {{
        let sum = _mm512_add_ps($a, $b);
        let dif = _mm512_sub_ps($a, $b);
        $a = sum;
        $b = dif;
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
#[inline]
unsafe fn r16_inreg(v: __m512, neg0: __m512) -> __m512 {
    let s1 = _mm512_permute_ps::<0xB1>(v);
    let v = _mm512_add_ps(_mm512_mask_xor_ps(v, 0xAAAA, v, neg0), s1);
    let s2 = _mm512_permute_ps::<0x4E>(v);
    let v = _mm512_add_ps(_mm512_mask_xor_ps(v, 0xCCCC, v, neg0), s2);
    let s4 = _mm512_shuffle_f32x4::<0xB1>(v, v);
    let v = _mm512_add_ps(_mm512_mask_xor_ps(v, 0xF0F0, v, neg0), s4);
    let s8 = _mm512_shuffle_f32x4::<0x4E>(v, v);
    _mm512_add_ps(_mm512_mask_xor_ps(v, 0xFF00, v, neg0), s8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn fwht_inplace_avx512(data: &mut [f32]) -> f32 {
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let inv_sqrt = 1.0f32 / (len as f32).sqrt();

    if len < 16 {
        let mut h = 1usize;
        while h < len {
            let step = h * 2;
            for i in (0..len).step_by(step) {
                for j in i..(i + h) {
                    unsafe {
                        let x = *ptr.add(j);
                        let y = *ptr.add(j + h);
                        *ptr.add(j) = x + y;
                        *ptr.add(j + h) = x - y;
                    }
                }
            }
            h = step;
        }
        let mut absmax = 0.0f32;
        for i in 0..len {
            unsafe {
                let v = *ptr.add(i) * inv_sqrt;
                *ptr.add(i) = v;
                absmax = absmax.max(v.abs());
            }
        }
        return absmax;
    }

    // Pass 1: Fused Radix-16 in-register butterfly (h = 1, 2, 4, 8), unrolled 4x for ILP
    let neg0 = _mm512_set1_ps(-0.0f32);
    let norm_vec = _mm512_set1_ps(inv_sqrt);
    let mut absmax_v = _mm512_setzero_ps();
    let fuse_norm_in_r16 = len == 16;

    let mut idx = 0usize;
    if !fuse_norm_in_r16 {
        while idx + 64 <= len {
            unsafe {
                let p = ptr.add(idx);
                let v0 = r16_inreg(_mm512_loadu_ps(p), neg0);
                let v1 = r16_inreg(_mm512_loadu_ps(p.add(16)), neg0);
                let v2 = r16_inreg(_mm512_loadu_ps(p.add(32)), neg0);
                let v3 = r16_inreg(_mm512_loadu_ps(p.add(48)), neg0);
                _mm512_storeu_ps(p, v0);
                _mm512_storeu_ps(p.add(16), v1);
                _mm512_storeu_ps(p.add(32), v2);
                _mm512_storeu_ps(p.add(48), v3);
            }
            idx += 64;
        }
    }
    while idx < len {
        unsafe {
            let p = ptr.add(idx);
            let mut v = r16_inreg(_mm512_loadu_ps(p), neg0);
            if fuse_norm_in_r16 {
                v = _mm512_mul_ps(v, norm_vec);
                absmax_v = _mm512_max_ps(absmax_v, _mm512_abs_ps(v));
            }
            _mm512_storeu_ps(p, v);
        }
        idx += 16;
    }

    if fuse_norm_in_r16 {
        return _mm512_reduce_max_ps(absmax_v);
    }

    // Passes 2+: Fused Radix-16 (16 ZMM regs -> 4 stages/pass)
    // E.g. len=4096 runs stages 16->256 (Pass 2) + 256->4096 (Pass 3) = 3 passes total!
    let mut h = 16usize;
    while h * 16 <= len {
        let step16 = h * 16;
        let is_final = step16 == len;
        let mut i = 0usize;
        while i < len {
            let mut j = i;
            let end = i + h;
            while j < end {
                unsafe {
                    let p0 = ptr.add(j);
                    let mut x0 = _mm512_loadu_ps(p0);
                    let mut x1 = _mm512_loadu_ps(p0.add(h));
                    let mut x2 = _mm512_loadu_ps(p0.add(2 * h));
                    let mut x3 = _mm512_loadu_ps(p0.add(3 * h));
                    let mut x4 = _mm512_loadu_ps(p0.add(4 * h));
                    let mut x5 = _mm512_loadu_ps(p0.add(5 * h));
                    let mut x6 = _mm512_loadu_ps(p0.add(6 * h));
                    let mut x7 = _mm512_loadu_ps(p0.add(7 * h));
                    let mut x8 = _mm512_loadu_ps(p0.add(8 * h));
                    let mut x9 = _mm512_loadu_ps(p0.add(9 * h));
                    let mut x10 = _mm512_loadu_ps(p0.add(10 * h));
                    let mut x11 = _mm512_loadu_ps(p0.add(11 * h));
                    let mut x12 = _mm512_loadu_ps(p0.add(12 * h));
                    let mut x13 = _mm512_loadu_ps(p0.add(13 * h));
                    let mut x14 = _mm512_loadu_ps(p0.add(14 * h));
                    let mut x15 = _mm512_loadu_ps(p0.add(15 * h));

                    // Stage a: stride 1
                    bfly512!(x0, x1); bfly512!(x2, x3); bfly512!(x4, x5); bfly512!(x6, x7);
                    bfly512!(x8, x9); bfly512!(x10, x11); bfly512!(x12, x13); bfly512!(x14, x15);
                    // Stage b: stride 2
                    bfly512!(x0, x2); bfly512!(x1, x3); bfly512!(x4, x6); bfly512!(x5, x7);
                    bfly512!(x8, x10); bfly512!(x9, x11); bfly512!(x12, x14); bfly512!(x13, x15);
                    // Stage c: stride 4
                    bfly512!(x0, x4); bfly512!(x1, x5); bfly512!(x2, x6); bfly512!(x3, x7);
                    bfly512!(x8, x12); bfly512!(x9, x13); bfly512!(x10, x14); bfly512!(x11, x15);
                    // Stage d: stride 8
                    bfly512!(x0, x8); bfly512!(x1, x9); bfly512!(x2, x10); bfly512!(x3, x11);
                    bfly512!(x4, x12); bfly512!(x5, x13); bfly512!(x6, x14); bfly512!(x7, x15);

                    if is_final {
                        x0 = _mm512_mul_ps(x0, norm_vec);
                        x1 = _mm512_mul_ps(x1, norm_vec);
                        x2 = _mm512_mul_ps(x2, norm_vec);
                        x3 = _mm512_mul_ps(x3, norm_vec);
                        x4 = _mm512_mul_ps(x4, norm_vec);
                        x5 = _mm512_mul_ps(x5, norm_vec);
                        x6 = _mm512_mul_ps(x6, norm_vec);
                        x7 = _mm512_mul_ps(x7, norm_vec);
                        x8 = _mm512_mul_ps(x8, norm_vec);
                        x9 = _mm512_mul_ps(x9, norm_vec);
                        x10 = _mm512_mul_ps(x10, norm_vec);
                        x11 = _mm512_mul_ps(x11, norm_vec);
                        x12 = _mm512_mul_ps(x12, norm_vec);
                        x13 = _mm512_mul_ps(x13, norm_vec);
                        x14 = _mm512_mul_ps(x14, norm_vec);
                        x15 = _mm512_mul_ps(x15, norm_vec);

                        let m0 = _mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1));
                        let m1 = _mm512_max_ps(_mm512_abs_ps(x2), _mm512_abs_ps(x3));
                        let m2 = _mm512_max_ps(_mm512_abs_ps(x4), _mm512_abs_ps(x5));
                        let m3 = _mm512_max_ps(_mm512_abs_ps(x6), _mm512_abs_ps(x7));
                        let m4 = _mm512_max_ps(_mm512_abs_ps(x8), _mm512_abs_ps(x9));
                        let m5 = _mm512_max_ps(_mm512_abs_ps(x10), _mm512_abs_ps(x11));
                        let m6 = _mm512_max_ps(_mm512_abs_ps(x12), _mm512_abs_ps(x13));
                        let m7 = _mm512_max_ps(_mm512_abs_ps(x14), _mm512_abs_ps(x15));
                        let mx = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
                        let my = _mm512_max_ps(_mm512_max_ps(m4, m5), _mm512_max_ps(m6, m7));
                        absmax_v = _mm512_max_ps(absmax_v, _mm512_max_ps(mx, my));
                    }

                    _mm512_storeu_ps(p0, x0);
                    _mm512_storeu_ps(p0.add(h), x1);
                    _mm512_storeu_ps(p0.add(2 * h), x2);
                    _mm512_storeu_ps(p0.add(3 * h), x3);
                    _mm512_storeu_ps(p0.add(4 * h), x4);
                    _mm512_storeu_ps(p0.add(5 * h), x5);
                    _mm512_storeu_ps(p0.add(6 * h), x6);
                    _mm512_storeu_ps(p0.add(7 * h), x7);
                    _mm512_storeu_ps(p0.add(8 * h), x8);
                    _mm512_storeu_ps(p0.add(9 * h), x9);
                    _mm512_storeu_ps(p0.add(10 * h), x10);
                    _mm512_storeu_ps(p0.add(11 * h), x11);
                    _mm512_storeu_ps(p0.add(12 * h), x12);
                    _mm512_storeu_ps(p0.add(13 * h), x13);
                    _mm512_storeu_ps(p0.add(14 * h), x14);
                    _mm512_storeu_ps(p0.add(15 * h), x15);
                }
                j += 16;
            }
            i += step16;
        }
        h = step16;
    }

    // Fused Radix-8 if 3 stages remain (e.g. len = 128, 2048)
    if h * 8 <= len {
        let step8 = h * 8;
        let is_final = step8 == len;
        let mut i = 0usize;
        while i < len {
            let mut j = i;
            let end = i + h;
            while j < end {
                unsafe {
                    let p0 = ptr.add(j);
                    let mut x0 = _mm512_loadu_ps(p0);
                    let mut x1 = _mm512_loadu_ps(p0.add(h));
                    let mut x2 = _mm512_loadu_ps(p0.add(2 * h));
                    let mut x3 = _mm512_loadu_ps(p0.add(3 * h));
                    let mut x4 = _mm512_loadu_ps(p0.add(4 * h));
                    let mut x5 = _mm512_loadu_ps(p0.add(5 * h));
                    let mut x6 = _mm512_loadu_ps(p0.add(6 * h));
                    let mut x7 = _mm512_loadu_ps(p0.add(7 * h));

                    bfly512!(x0, x1); bfly512!(x2, x3); bfly512!(x4, x5); bfly512!(x6, x7);
                    bfly512!(x0, x2); bfly512!(x1, x3); bfly512!(x4, x6); bfly512!(x5, x7);
                    bfly512!(x0, x4); bfly512!(x1, x5); bfly512!(x2, x6); bfly512!(x3, x7);

                    if is_final {
                        x0 = _mm512_mul_ps(x0, norm_vec);
                        x1 = _mm512_mul_ps(x1, norm_vec);
                        x2 = _mm512_mul_ps(x2, norm_vec);
                        x3 = _mm512_mul_ps(x3, norm_vec);
                        x4 = _mm512_mul_ps(x4, norm_vec);
                        x5 = _mm512_mul_ps(x5, norm_vec);
                        x6 = _mm512_mul_ps(x6, norm_vec);
                        x7 = _mm512_mul_ps(x7, norm_vec);

                        let mx = _mm512_max_ps(
                            _mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1)),
                            _mm512_max_ps(_mm512_abs_ps(x2), _mm512_abs_ps(x3)),
                        );
                        let my = _mm512_max_ps(
                            _mm512_max_ps(_mm512_abs_ps(x4), _mm512_abs_ps(x5)),
                            _mm512_max_ps(_mm512_abs_ps(x6), _mm512_abs_ps(x7)),
                        );
                        absmax_v = _mm512_max_ps(absmax_v, _mm512_max_ps(mx, my));
                    }

                    _mm512_storeu_ps(p0, x0);
                    _mm512_storeu_ps(p0.add(h), x1);
                    _mm512_storeu_ps(p0.add(2 * h), x2);
                    _mm512_storeu_ps(p0.add(3 * h), x3);
                    _mm512_storeu_ps(p0.add(4 * h), x4);
                    _mm512_storeu_ps(p0.add(5 * h), x5);
                    _mm512_storeu_ps(p0.add(6 * h), x6);
                    _mm512_storeu_ps(p0.add(7 * h), x7);
                }
                j += 16;
            }
            i += step8;
        }
        h = step8;
    }

    // Fused Radix-4 if 2 stages remain (e.g. len = 64, 1024)
    if h * 4 <= len {
        let step4 = h * 4;
        let is_final = step4 == len;
        let mut i = 0usize;
        while i < len {
            let mut j = i;
            let end = i + h;
            while j < end {
                unsafe {
                    let p0 = ptr.add(j);
                    let mut x0 = _mm512_loadu_ps(p0);
                    let mut x1 = _mm512_loadu_ps(p0.add(h));
                    let mut x2 = _mm512_loadu_ps(p0.add(2 * h));
                    let mut x3 = _mm512_loadu_ps(p0.add(3 * h));

                    bfly512!(x0, x1);
                    bfly512!(x2, x3);
                    bfly512!(x0, x2);
                    bfly512!(x1, x3);

                    if is_final {
                        x0 = _mm512_mul_ps(x0, norm_vec);
                        x1 = _mm512_mul_ps(x1, norm_vec);
                        x2 = _mm512_mul_ps(x2, norm_vec);
                        x3 = _mm512_mul_ps(x3, norm_vec);
                        let m0 = _mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1));
                        let m1 = _mm512_max_ps(_mm512_abs_ps(x2), _mm512_abs_ps(x3));
                        absmax_v = _mm512_max_ps(absmax_v, _mm512_max_ps(m0, m1));
                    }

                    _mm512_storeu_ps(p0, x0);
                    _mm512_storeu_ps(p0.add(h), x1);
                    _mm512_storeu_ps(p0.add(2 * h), x2);
                    _mm512_storeu_ps(p0.add(3 * h), x3);
                }
                j += 16;
            }
            i += step4;
        }
        h = step4;
    }

    // Final Radix-2 if 1 stage remains (e.g. len = 32, 512)
    if h < len {
        let step = h * 2;
        let mut i = 0usize;
        while i < len {
            let mut j = i;
            let end = i + h;
            while j < end {
                unsafe {
                    let p0 = ptr.add(j);
                    let p1 = ptr.add(j + h);
                    let x = _mm512_loadu_ps(p0);
                    let y = _mm512_loadu_ps(p1);
                    let r0 = _mm512_mul_ps(_mm512_add_ps(x, y), norm_vec);
                    let r1 = _mm512_mul_ps(_mm512_sub_ps(x, y), norm_vec);
                    absmax_v = _mm512_max_ps(absmax_v, _mm512_max_ps(_mm512_abs_ps(r0), _mm512_abs_ps(r1)));
                    _mm512_storeu_ps(p0, r0);
                    _mm512_storeu_ps(p1, r1);
                }
                j += 16;
            }
            i += step;
        }
    }

    _mm512_reduce_max_ps(absmax_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht_inplace_avx2(data: &mut [f32]) {
    let len = data.len();
    let ptr = data.as_mut_ptr();

    let mut h = 1usize;
    while h < len && h < 8 {
        let step = h * 2;
        for i in (0..len).step_by(step) {
            for j in i..(i + h) {
                unsafe {
                    let x = *ptr.add(j);
                    let y = *ptr.add(j + h);
                    *ptr.add(j) = x + y;
                    *ptr.add(j + h) = x - y;
                }
            }
        }
        h = step;
    }

    while h < len {
        let step = h * 2;
        let mut i = 0usize;
        while i < len {
            let mut j = i;
            let end = i + h;
            while j < end {
                unsafe {
                    let p0 = ptr.add(j);
                    let p1 = ptr.add(j + h);
                    let x = _mm256_loadu_ps(p0);
                    let y = _mm256_loadu_ps(p1);
                    _mm256_storeu_ps(p0, _mm256_add_ps(x, y));
                    _mm256_storeu_ps(p1, _mm256_sub_ps(x, y));
                }
                j += 8;
            }
            i += step;
        }
        h = step;
    }

    let inv_sqrt = 1.0f32 / (len as f32).sqrt();
    let scale_vec = _mm256_set1_ps(inv_sqrt);
    let mut idx = 0usize;
    while idx + 8 <= len {
        unsafe {
            let p = ptr.add(idx);
            let v = _mm256_loadu_ps(p);
            _mm256_storeu_ps(p, _mm256_mul_ps(v, scale_vec));
        }
        idx += 8;
    }
    while idx < len {
        unsafe {
            *ptr.add(idx) *= inv_sqrt;
        }
        idx += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_orthogonal_and_self_inverse() {
        let orig = [1.0f32, -2.5, 3.25, 0.5, 16.0, -0.75, 2.0, -1.0];
        let mut v = orig;
        assert!(fwht_inplace(&mut v));

        let e_orig: f32 = orig.iter().map(|x| x * x).sum();
        let e_rot: f32 = v.iter().map(|x| x * x).sum();
        assert!((e_orig - e_rot).abs() < 1e-4);

        let max_rot = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(max_rot < 10.0);

        assert!(fwht_inplace(&mut v));
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "expected {a}, got {b}");
        }
    }

    #[test]
    fn fwht_avx512_matches_scalar_across_powers_of_two() {
        for &len in &[8usize, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
            let orig: Vec<f32> = (0..len).map(|i| ((i % 37) as f32) - 18.0).collect();
            let mut v_simd = orig.clone();
            let mut v_scalar = orig;

            let got_absmax = fwht_inplace_absmax(&mut v_simd).expect("valid power of two");
            fwht_inplace_scalar(&mut v_scalar);
            let exp_absmax = v_scalar.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(
                (got_absmax - exp_absmax).abs() < 1e-4,
                "len={len}: absmax got={got_absmax}, expected={exp_absmax}"
            );

            for (i, (a, b)) in v_simd.iter().zip(v_scalar.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "len={len} idx={i}: simd={a}, scalar={b}");
            }
        }
    }

    #[test]
    fn fwht_preserves_dot_product() {
        let mut a = [10.0f32, -0.5, 0.25, 0.125, -8.0, 1.5, 2.0, -3.0];
        let mut b = [0.5f32, 1.0, -1.0, 2.0, 0.25, -0.5, 1.5, 0.75];
        let dot_before: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

        assert!(fwht_inplace(&mut a));
        assert!(fwht_inplace(&mut b));
        let dot_after: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

        assert!((dot_before - dot_after).abs() < 1e-4);
    }

    #[test]
    fn fwht_rejects_non_power_of_two() {
        let mut v = [1.0f32, 2.0, 3.0];
        assert!(!fwht_inplace(&mut v));
        let mut empty: [f32; 0] = [];
        assert!(!fwht_inplace(&mut empty));
    }
}
