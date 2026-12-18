//! Pinned Self-Distilled LoRA Residual Patch (Rank-8, FP16/F32) kept permanently in RAM.
//!
//! Computes `y += B(A x)` in RAM with 0 additional SSD reads.
//! Automatically uses 16-wide AVX-512 (`_mm512_cvtph_ps` + `_mm512_fmadd_ps`),
//! falling back to 8-wide AVX2+FMA+F16C or portable scalar code.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Converts IEEE 754 binary16 (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    } else if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }

    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Converts `f32` to IEEE 754 binary16 (`u16`).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }

    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Applies an F32 LoRA Rank-`rank` (`rank <= 32`) residual patch in-place: `hidden += B(A * hidden)`.
#[inline]
pub fn apply_lora_patch_f32(
    hidden: &mut [f32],
    lora_a: &[f32],
    lora_b: &[f32],
    dim: usize,
    rank: usize,
) {
    if rank == 0
        || rank > 32
        || hidden.len() < dim
        || lora_a.len() < dim * rank
        || lora_b.len() < rank * dim
    {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { apply_lora_patch_f32_avx512(hidden, lora_a, lora_b, dim, rank) };
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { apply_lora_patch_f32_avx2_fma(hidden, lora_a, lora_b, dim, rank) };
            return;
        }
    }

    let mut latent = [0.0f32; 32];
    for (r, lat) in latent.iter_mut().enumerate().take(rank) {
        let mut sum = 0.0f32;
        let row_offset = r * dim;
        for d in 0..dim {
            sum += hidden[d] * lora_a[row_offset + d];
        }
        *lat = sum;
    }

    for d in 0..dim {
        let mut delta = 0.0f32;
        for (r, &lat) in latent.iter().enumerate().take(rank) {
            delta += lat * lora_b[r * dim + d];
        }
        hidden[d] += delta;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn apply_lora_patch_f32_avx512(
    hidden: &mut [f32],
    lora_a: &[f32],
    lora_b: &[f32],
    dim: usize,
    rank: usize,
) {
    let h_ptr = hidden.as_mut_ptr();
    let a_ptr = lora_a.as_ptr();
    let b_ptr = lora_b.as_ptr();
    let mut latent = [0.0f32; 32];

    for (r, lat) in latent.iter_mut().enumerate().take(rank) {
        let row_ptr = unsafe { a_ptr.add(r * dim) };
        let mut acc = _mm512_setzero_ps();
        let mut d = 0usize;
        while d + 16 <= dim {
            unsafe {
                let hv = _mm512_loadu_ps(h_ptr.add(d));
                let av = _mm512_loadu_ps(row_ptr.add(d));
                acc = _mm512_fmadd_ps(hv, av, acc);
            }
            d += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while d < dim {
            unsafe {
                sum += *h_ptr.add(d) * *row_ptr.add(d);
            }
            d += 1;
        }
        *lat = sum;
    }

    let mut d = 0usize;
    while d + 16 <= dim {
        let mut hv = unsafe { _mm512_loadu_ps(h_ptr.add(d)) };
        for (r, &lat) in latent.iter().enumerate().take(rank) {
            let lv = _mm512_set1_ps(lat);
            let bv = unsafe { _mm512_loadu_ps(b_ptr.add(r * dim + d)) };
            hv = _mm512_fmadd_ps(lv, bv, hv);
        }
        unsafe { _mm512_storeu_ps(h_ptr.add(d), hv) };
        d += 16;
    }
    while d < dim {
        let mut delta = 0.0f32;
        for (r, &lat) in latent.iter().enumerate().take(rank) {
            unsafe {
                delta += lat * *b_ptr.add(r * dim + d);
            }
        }
        unsafe {
            *h_ptr.add(d) += delta;
        }
        d += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_lora_patch_f32_avx2_fma(
    hidden: &mut [f32],
    lora_a: &[f32],
    lora_b: &[f32],
    dim: usize,
    rank: usize,
) {
    let h_ptr = hidden.as_mut_ptr();
    let a_ptr = lora_a.as_ptr();
    let b_ptr = lora_b.as_ptr();
    let mut latent = [0.0f32; 32];

    for (r, lat) in latent.iter_mut().enumerate().take(rank) {
        let row_ptr = unsafe { a_ptr.add(r * dim) };
        let mut acc = _mm256_setzero_ps();
        let mut d = 0usize;
        while d + 8 <= dim {
            unsafe {
                let hv = _mm256_loadu_ps(h_ptr.add(d));
                let av = _mm256_loadu_ps(row_ptr.add(d));
                acc = _mm256_fmadd_ps(hv, av, acc);
            }
            d += 8;
        }
        let mut sum = unsafe { hsum256_ps(acc) };
        while d < dim {
            unsafe {
                sum += *h_ptr.add(d) * *row_ptr.add(d);
            }
            d += 1;
        }
        *lat = sum;
    }

    let mut d = 0usize;
    while d + 8 <= dim {
        let mut hv = unsafe { _mm256_loadu_ps(h_ptr.add(d)) };
        for (r, &lat) in latent.iter().enumerate().take(rank) {
            let lv = _mm256_set1_ps(lat);
            let bv = unsafe { _mm256_loadu_ps(b_ptr.add(r * dim + d)) };
            hv = _mm256_fmadd_ps(lv, bv, hv);
        }
        unsafe { _mm256_storeu_ps(h_ptr.add(d), hv) };
        d += 8;
    }
    while d < dim {
        let mut delta = 0.0f32;
        for (r, &lat) in latent.iter().enumerate().take(rank) {
            unsafe {
                delta += lat * *b_ptr.add(r * dim + d);
            }
        }
        unsafe {
            *h_ptr.add(d) += delta;
        }
        d += 1;
    }
}

/// Pinned FP16 LoRA adapter stored in RAM (~14 MB total across all layers for 35B-A3B Rank-8).
#[derive(Clone, Debug)]
pub struct Fp16LoraPatch {
    pub dim: usize,
    pub rank: usize,
    pub lora_a_f16: Vec<u16>,
    pub lora_b_f16: Vec<u16>,
}

impl Fp16LoraPatch {
    pub fn new(dim: usize, rank: usize, lora_a: &[f32], lora_b: &[f32]) -> Self {
        assert!(rank <= 32);
        assert_eq!(lora_a.len(), dim * rank);
        assert_eq!(lora_b.len(), rank * dim);
        Self {
            dim,
            rank,
            lora_a_f16: lora_a.iter().copied().map(f32_to_f16).collect(),
            lora_b_f16: lora_b.iter().copied().map(f32_to_f16).collect(),
        }
    }

    pub fn ram_bytes(&self) -> usize {
        (self.lora_a_f16.len() + self.lora_b_f16.len()) * std::mem::size_of::<u16>()
    }

    pub fn apply(&self, hidden: &mut [f32]) {
        if hidden.len() < self.dim || self.rank == 0 || self.rank > 32 {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                unsafe { self.apply_avx512(hidden) };
                return;
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
            {
                unsafe { self.apply_avx2_fma_f16c(hidden) };
                return;
            }
        }

        self.apply_scalar(hidden);
    }

    pub fn apply_scalar(&self, hidden: &mut [f32]) {
        let mut latent = [0.0f32; 32];
        for (r, lat) in latent.iter_mut().enumerate().take(self.rank) {
            let mut sum = 0.0f32;
            let row_offset = r * self.dim;
            for (d, &hd) in hidden.iter().enumerate().take(self.dim) {
                sum += hd * f16_to_f32(self.lora_a_f16[row_offset + d]);
            }
            *lat = sum;
        }
        for (d, hd) in hidden.iter_mut().enumerate().take(self.dim) {
            let mut delta = 0.0f32;
            for (r, &lat) in latent.iter().enumerate().take(self.rank) {
                delta += lat * f16_to_f32(self.lora_b_f16[r * self.dim + d]);
            }
            *hd += delta;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn apply_avx512(&self, hidden: &mut [f32]) {
        let dim = self.dim;
        let rank = self.rank;
        let h_ptr = hidden.as_mut_ptr();
        let a_ptr = self.lora_a_f16.as_ptr();
        let b_ptr = self.lora_b_f16.as_ptr();
        let mut latent = [0.0f32; 32];

        // Single-pass Rank-8 accumulation: load `hidden[d..d+16]` ONCE across all 8 ranks
        if rank <= 8 {
            let mut acc = [_mm512_setzero_ps(); 8];
            let mut d = 0usize;
            while d + 16 <= dim {
                unsafe {
                    let hv = _mm512_loadu_ps(h_ptr.add(d));
                    for (r, acc_r) in acc.iter_mut().enumerate().take(rank) {
                        let a_half = _mm256_loadu_si256(a_ptr.add(r * dim + d) as *const __m256i);
                        let av = _mm512_cvtph_ps(a_half);
                        *acc_r = _mm512_fmadd_ps(hv, av, *acc_r);
                    }
                }
                d += 16;
            }
            for (r, lat) in latent.iter_mut().enumerate().take(rank) {
                let mut sum = _mm512_reduce_add_ps(acc[r]);
                let row_ptr = unsafe { a_ptr.add(r * dim) };
                let mut rem = d;
                while rem < dim {
                    unsafe {
                        sum += *h_ptr.add(rem) * f16_to_f32(*row_ptr.add(rem));
                    }
                    rem += 1;
                }
                *lat = sum;
            }

            let mut lv = [_mm512_setzero_ps(); 8];
            for (r, &lat) in latent.iter().enumerate().take(rank) {
                lv[r] = _mm512_set1_ps(lat);
            }
            let mut d = 0usize;
            while d + 16 <= dim {
                let mut hv = unsafe { _mm512_loadu_ps(h_ptr.add(d)) };
                for (r, lvr) in lv.iter().enumerate().take(rank) {
                    let b_half =
                        unsafe { _mm256_loadu_si256(b_ptr.add(r * dim + d) as *const __m256i) };
                    let bv = _mm512_cvtph_ps(b_half);
                    hv = _mm512_fmadd_ps(*lvr, bv, hv);
                }
                unsafe { _mm512_storeu_ps(h_ptr.add(d), hv) };
                d += 16;
            }
            while d < dim {
                let mut delta = 0.0f32;
                for (r, &lat) in latent.iter().enumerate().take(rank) {
                    unsafe {
                        delta += lat * f16_to_f32(*b_ptr.add(r * dim + d));
                    }
                }
                unsafe {
                    *h_ptr.add(d) += delta;
                }
                d += 1;
            }
            return;
        }

        for (r, lat) in latent.iter_mut().enumerate().take(rank) {
            let row_ptr = unsafe { a_ptr.add(r * dim) };
            let mut acc = _mm512_setzero_ps();
            let mut d = 0usize;
            while d + 16 <= dim {
                unsafe {
                    let hv = _mm512_loadu_ps(h_ptr.add(d));
                    let a_half = _mm256_loadu_si256(row_ptr.add(d) as *const __m256i);
                    let av = _mm512_cvtph_ps(a_half);
                    acc = _mm512_fmadd_ps(hv, av, acc);
                }
                d += 16;
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            while d < dim {
                unsafe {
                    sum += *h_ptr.add(d) * f16_to_f32(*row_ptr.add(d));
                }
                d += 1;
            }
            *lat = sum;
        }

        let mut d = 0usize;
        while d + 16 <= dim {
            let mut hv = unsafe { _mm512_loadu_ps(h_ptr.add(d)) };
            for (r, &lat) in latent.iter().enumerate().take(rank) {
                let lv = _mm512_set1_ps(lat);
                let b_half = unsafe { _mm256_loadu_si256(b_ptr.add(r * dim + d) as *const __m256i) };
                let bv = _mm512_cvtph_ps(b_half);
                hv = _mm512_fmadd_ps(lv, bv, hv);
            }
            unsafe { _mm512_storeu_ps(h_ptr.add(d), hv) };
            d += 16;
        }
        while d < dim {
            let mut delta = 0.0f32;
            for (r, &lat) in latent.iter().enumerate().take(rank) {
                unsafe {
                    delta += lat * f16_to_f32(*b_ptr.add(r * dim + d));
                }
            }
            unsafe {
                *h_ptr.add(d) += delta;
            }
            d += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn apply_avx2_fma_f16c(&self, hidden: &mut [f32]) {
        let dim = self.dim;
        let rank = self.rank;
        let h_ptr = hidden.as_mut_ptr();
        let a_ptr = self.lora_a_f16.as_ptr();
        let b_ptr = self.lora_b_f16.as_ptr();
        let mut latent = [0.0f32; 32];

        for (r, lat) in latent.iter_mut().enumerate().take(rank) {
            let row_ptr = unsafe { a_ptr.add(r * dim) };
            let mut acc = _mm256_setzero_ps();
            let mut d = 0usize;
            while d + 8 <= dim {
                unsafe {
                    let hv = _mm256_loadu_ps(h_ptr.add(d));
                    let a_half = _mm_loadu_si128(row_ptr.add(d) as *const __m128i);
                    let av = _mm256_cvtph_ps(a_half);
                    acc = _mm256_fmadd_ps(hv, av, acc);
                }
                d += 8;
            }
            let mut sum = unsafe { hsum256_ps(acc) };
            while d < dim {
                unsafe {
                    sum += *h_ptr.add(d) * f16_to_f32(*row_ptr.add(d));
                }
                d += 1;
            }
            *lat = sum;
        }

        let mut d = 0usize;
        while d + 8 <= dim {
            let mut hv = unsafe { _mm256_loadu_ps(h_ptr.add(d)) };
            for (r, &lat) in latent.iter().enumerate().take(rank) {
                let lv = _mm256_set1_ps(lat);
                let b_half = unsafe { _mm_loadu_si128(b_ptr.add(r * dim + d) as *const __m128i) };
                let bv = _mm256_cvtph_ps(b_half);
                hv = _mm256_fmadd_ps(lv, bv, hv);
            }
            unsafe { _mm256_storeu_ps(h_ptr.add(d), hv) };
            d += 8;
        }
        while d < dim {
            let mut delta = 0.0f32;
            for (r, &lat) in latent.iter().enumerate().take(rank) {
                unsafe {
                    delta += lat * f16_to_f32(*b_ptr.add(r * dim + d));
                }
            }
            unsafe {
                *h_ptr.add(d) += delta;
            }
            d += 1;
        }
    }
}

fn gram_schmidt_rows(rows: &mut [f32], rank: usize, cols: usize) {
    for r in 0..rank {
        let base_r = r * cols;
        for prev in 0..r {
            let base_p = prev * cols;
            let mut dot = 0.0f64;
            for c in 0..cols {
                dot += (rows[base_r + c] as f64) * (rows[base_p + c] as f64);
            }
            for c in 0..cols {
                rows[base_r + c] -= (dot as f32) * rows[base_p + c];
            }
        }
        let mut norm_sq = 0.0f64;
        for c in 0..cols {
            let v = rows[base_r + c] as f64;
            norm_sq += v * v;
        }
        if norm_sq > 1e-18 {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            for c in 0..cols {
                rows[base_r + c] *= inv;
            }
        } else {
            // Deterministic orthogonal fallback axis if column collapsed
            rows[base_r..base_r + cols].fill(0.0);
            if r < cols {
                rows[base_r + r] = 1.0;
            }
        }
    }
}

/// Rectangular Rank-`k` FP16 Low-Rank Matrix Adapter (`[n_rows x in_dim]`) distilled via
/// subspace power iteration (Eckart-Young SVD optimal projection) to recover accuracy of
/// quantized ternary / ZVC expert & projection matrices with 0 additional SSD reads.
#[derive(Clone, Debug)]
pub struct Fp16LoraMatrixPatch {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub lora_a_f16: Vec<u16>,
    pub lora_b_f16: Vec<u16>,
}

impl Fp16LoraMatrixPatch {
    /// Distills optimal Rank-`rank` factors `(A: [rank x in_dim], B: [rank x out_dim])` from
    /// residual matrix `residual_rows` (`out_dim` rows of `in_dim` elements) via `iters`
    /// subspace power iterations.
    pub fn distill_residual_matrix(
        residual_rows: &[f32],
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        iters: usize,
    ) -> Self {
        assert!(rank > 0 && rank <= 32);
        assert_eq!(residual_rows.len(), out_dim * in_dim);

        let mut v_mat = vec![0.0f32; rank * in_dim];
        for r in 0..rank {
            for d in 0..in_dim {
                let phase = ((r + 1) as f32) * ((d as f32) + 0.5) * std::f32::consts::PI
                    / (in_dim as f32);
                v_mat[r * in_dim + d] = phase.cos();
            }
        }
        gram_schmidt_rows(&mut v_mat, rank, in_dim);

        let mut u_mat = vec![0.0f32; rank * out_dim];
        for _ in 0..iters.max(1) {
            u_mat.fill(0.0);
            for row in 0..out_dim {
                let e_row = &residual_rows[row * in_dim..(row + 1) * in_dim];
                for r in 0..rank {
                    let v_row = &v_mat[r * in_dim..(r + 1) * in_dim];
                    let mut s = 0.0f32;
                    for d in 0..in_dim {
                        s += e_row[d] * v_row[d];
                    }
                    u_mat[r * out_dim + row] = s;
                }
            }
            gram_schmidt_rows(&mut u_mat, rank, out_dim);

            v_mat.fill(0.0);
            for row in 0..out_dim {
                let e_row = &residual_rows[row * in_dim..(row + 1) * in_dim];
                for r in 0..rank {
                    let scale = u_mat[r * out_dim + row];
                    let v_dst = &mut v_mat[r * in_dim..(r + 1) * in_dim];
                    for d in 0..in_dim {
                        v_dst[d] += scale * e_row[d];
                    }
                }
            }
            gram_schmidt_rows(&mut v_mat, rank, in_dim);
        }

        // Exact final projection: B = E * V^T ([rank x out_dim])
        let mut b_mat = vec![0.0f32; rank * out_dim];
        for row in 0..out_dim {
            let e_row = &residual_rows[row * in_dim..(row + 1) * in_dim];
            for r in 0..rank {
                let v_row = &v_mat[r * in_dim..(r + 1) * in_dim];
                let mut s = 0.0f32;
                for d in 0..in_dim {
                    s += e_row[d] * v_row[d];
                }
                b_mat[r * out_dim + row] = s;
            }
        }

        Self {
            in_dim,
            out_dim,
            rank,
            lora_a_f16: v_mat.iter().copied().map(f32_to_f16).collect(),
            lora_b_f16: b_mat.iter().copied().map(f32_to_f16).collect(),
        }
    }

    pub fn ram_bytes(&self) -> usize {
        (self.lora_a_f16.len() + self.lora_b_f16.len()) * std::mem::size_of::<u16>()
    }

    /// Accumulates `out += B^T (A x)` in RAM with zero SSD reads, using AVX-512 when available.
    pub fn apply_add(&self, x: &[f32], out: &mut [f32]) {
        if x.len() < self.in_dim || out.len() < self.out_dim || self.rank == 0 || self.rank > 32 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                unsafe { self.apply_add_avx512(x, out) };
                return;
            }
        }
        self.apply_add_scalar(x, out);
    }

    pub fn apply_add_scalar(&self, x: &[f32], out: &mut [f32]) {
        let mut latent = [0.0f32; 32];
        for (r, lat) in latent.iter_mut().enumerate().take(self.rank) {
            let row = &self.lora_a_f16[r * self.in_dim..(r + 1) * self.in_dim];
            let mut sum = 0.0f32;
            for d in 0..self.in_dim {
                sum += x[d] * f16_to_f32(row[d]);
            }
            *lat = sum;
        }
        for (o, dst) in out.iter_mut().enumerate().take(self.out_dim) {
            let mut delta = 0.0f32;
            for (r, &lat) in latent.iter().enumerate().take(self.rank) {
                delta += lat * f16_to_f32(self.lora_b_f16[r * self.out_dim + o]);
            }
            *dst += delta;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn apply_add_avx512(&self, x: &[f32], out: &mut [f32]) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let rank = self.rank;
        let x_ptr = x.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let a_ptr = self.lora_a_f16.as_ptr();
        let b_ptr = self.lora_b_f16.as_ptr();
        let mut latent = [0.0f32; 32];

        if rank <= 8 {
            let mut acc = [_mm512_setzero_ps(); 8];
            let mut d = 0usize;
            while d + 16 <= in_dim {
                unsafe {
                    let xv = _mm512_loadu_ps(x_ptr.add(d));
                    for (r, acc_r) in acc.iter_mut().enumerate().take(rank) {
                        let ah = _mm256_loadu_si256(a_ptr.add(r * in_dim + d) as *const __m256i);
                        *acc_r = _mm512_fmadd_ps(xv, _mm512_cvtph_ps(ah), *acc_r);
                    }
                }
                d += 16;
            }
            for (r, lat) in latent.iter_mut().enumerate().take(rank) {
                let mut sum = _mm512_reduce_add_ps(acc[r]);
                let mut rem = d;
                while rem < in_dim {
                    unsafe {
                        sum += *x_ptr.add(rem) * f16_to_f32(*a_ptr.add(r * in_dim + rem));
                    }
                    rem += 1;
                }
                *lat = sum;
            }

            let mut lv = [_mm512_setzero_ps(); 8];
            for (r, &lat) in latent.iter().enumerate().take(rank) {
                lv[r] = _mm512_set1_ps(lat);
            }
            let mut o = 0usize;
            while o + 16 <= out_dim {
                unsafe {
                    let mut ov = _mm512_loadu_ps(o_ptr.add(o));
                    for (r, lvr) in lv.iter().enumerate().take(rank) {
                        let bh = _mm256_loadu_si256(b_ptr.add(r * out_dim + o) as *const __m256i);
                        ov = _mm512_fmadd_ps(*lvr, _mm512_cvtph_ps(bh), ov);
                    }
                    _mm512_storeu_ps(o_ptr.add(o), ov);
                }
                o += 16;
            }
            while o < out_dim {
                let mut delta = 0.0f32;
                for (r, &lat) in latent.iter().enumerate().take(rank) {
                    unsafe {
                        delta += lat * f16_to_f32(*b_ptr.add(r * out_dim + o));
                    }
                }
                unsafe {
                    *o_ptr.add(o) += delta;
                }
                o += 1;
            }
            return;
        }

        self.apply_add_scalar(x, out);
    }

    /// Reconstructs the dense `[out_dim x in_dim]` matrix approximation for diagnostics.
    pub fn reconstruct_dense(&self) -> Vec<f32> {
        let mut mat = vec![0.0f32; self.out_dim * self.in_dim];
        for r in 0..self.rank {
            for row in 0..self.out_dim {
                let b_val = f16_to_f32(self.lora_b_f16[r * self.out_dim + row]);
                for d in 0..self.in_dim {
                    mat[row * self.in_dim + d] +=
                        b_val * f16_to_f32(self.lora_a_f16[r * self.in_dim + d]);
                }
            }
        }
        mat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip_and_lora_patch() {
        for &val in &[0.0f32, 1.0, -2.5, 0.125, -0.0005, 42.25] {
            let back = f16_to_f32(f32_to_f16(val));
            assert!((val - back).abs() < 0.05, "val={val}, back={back}");
        }

        let dim = 261;
        let rank = 8;
        let a: Vec<f32> = (0..dim * rank).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let b: Vec<f32> = (0..rank * dim).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let patch = Fp16LoraPatch::new(dim, rank, &a, &b);

        let mut h_simd = vec![1.0f32; dim];
        let mut h_scalar = vec![1.0f32; dim];
        patch.apply(&mut h_simd);
        patch.apply_scalar(&mut h_scalar);

        for (x, y) in h_simd.iter().zip(h_scalar.iter()) {
            assert!((x - y).abs() < 1e-3, "simd={x}, scalar={y}");
        }
    }

    #[test]
    fn lora_matrix_distillation_recovers_low_rank_structure() {
        let out_dim = 64;
        let in_dim = 128;
        let rank = 4;
        let mut e = vec![0.0f32; out_dim * in_dim];
        // Synthetic Rank-3 structured residual + mild noise
        for r in 0..out_dim {
            for d in 0..in_dim {
                let c1 = ((r as f32) * 0.2).sin() * ((d as f32) * 0.15).cos();
                let c2 = ((r as f32) * 0.37).cos() * ((d as f32) * 0.23).sin() * 0.7;
                let c3 = if (r + d) % 11 == 0 { 0.05 } else { 0.0 };
                e[r * in_dim + d] = c1 + c2 + c3;
            }
        }
        let patch = Fp16LoraMatrixPatch::distill_residual_matrix(&e, out_dim, in_dim, rank, 4);
        let x: Vec<f32> = (0..in_dim).map(|d| ((d % 17) as f32 - 8.0) * 0.1).collect();

        let mut ref_y = vec![0.0f32; out_dim];
        for r in 0..out_dim {
            ref_y[r] = e[r * in_dim..(r + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(w, xv)| w * xv)
                .sum();
        }
        let mut got_simd = vec![0.0f32; out_dim];
        let mut got_scalar = vec![0.0f32; out_dim];
        patch.apply_add(&x, &mut got_simd);
        patch.apply_add_scalar(&x, &mut got_scalar);

        let err_before: f32 = ref_y.iter().map(|v| v * v).sum();
        let err_after: f32 = ref_y
            .iter()
            .zip(got_simd.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(err_after < err_before * 0.05, "before={err_before}, after={err_after}");
        for (a, b) in got_simd.iter().zip(got_scalar.iter()) {
            assert!((a - b).abs() < 1e-3, "simd={a}, scalar={b}");
        }
    }
}
