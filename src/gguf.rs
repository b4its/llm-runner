//! Minimal zero-copy-metadata GGUF v3 parser & streaming tensor reader.
//!
//! Supports reading metadata and streaming `F32`, `F16`, `Q8_0`, and `BF16` tensors
//! directly from large (40+ GB) GGUF files via `read_exact_at` without `mmap`-ing
//! the entire file into RAM.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::lora::f16_to_f32;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    BF16,
    MXFP4,
    Iq3Xxs,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Q1_0,
    Q2_0,
    Unknown(u32),
}

impl From<u32> for GgmlType {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            18 => Self::Iq3Xxs,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            30 => Self::BF16,
            39 => Self::MXFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            other => Self::Unknown(other),
        }
    }
}

impl GgmlType {
    /// Converts the GGML enum back to its binary GGUF u32 type identifier.
    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq3Xxs => 18,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::BF16 => 30,
            Self::MXFP4 => 39,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::Unknown(v) => v,
        }
    }

    /// Returns `(elements_per_block, bytes_per_block)` for standard GGML types.
    pub fn block_spec(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 256)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Iq4Nl => Some((32, 18)),
            Self::Iq3S => Some((256, 110)),
            Self::Iq2S => Some((256, 82)),
            Self::MXFP4 => Some((32, 17)),
            Self::Q1_0 => Some((128, 18)),
            Self::Q2_0 => Some((64, 18)),
            Self::Unknown(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn byte_size(&self) -> Option<u64> {
        let (be, bb) = self.ggml_type.block_spec()?;
        Some((self.num_elements() / be) * bb)
    }
}

/// Byte region classification inside a GGUF file for smart `madvise` / page-cache warming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgufMadvRange {
    pub file_offset: u64,
    pub len: u64,
    /// `true` = hot dense backbone (`MADV_WILLNEED` + prewarm), `false` = huge sparse (`MADV_RANDOM`)
    pub hot: bool,
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub n_kv: usize,
    pub kv_bytes_end: u64,
    pub data_offset: u64,
    pub arch: Option<String>,
    pub model_name: Option<String>,
    pub block_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub tensors: Vec<GgufTensorInfo>,
    file: File,
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_value<R: Read>(r: &mut R, vtype: u32) -> io::Result<()> {
    match vtype {
        0 | 1 | 7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)
        }
        4..=6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)
        }
        10..=12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)
        }
        8 => {
            let _ = read_string(r)?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            for _ in 0..count {
                skip_value(r, elem_type)?;
            }
            Ok(())
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF value type: {vtype}"),
        )),
    }
}

fn read_scalar_u64<R: Read>(r: &mut R, vtype: u32) -> io::Result<Option<u64>> {
    match vtype {
        4 => Ok(Some(read_u32(r)? as u64)),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(Some(i32::from_le_bytes(b) as u64))
        }
        10 => Ok(Some(read_u64(r)?)),
        _ => {
            skip_value(r, vtype)?;
            Ok(None)
        }
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dequant_f16_avx512(raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            let h = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
            _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(h));
        }
        i += 16;
    }
    while i < n {
        unsafe {
            let bits = u16::from_le_bytes([*src.add(i * 2), *src.add(i * 2 + 1)]);
            *dst.add(i) = f16_to_f32(bits);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dequant_bf16_avx512(raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            let h = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
            let f_bits = _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h));
            _mm512_storeu_ps(dst.add(i), _mm512_castsi512_ps(f_bits));
        }
        i += 16;
    }
    while i < n {
        unsafe {
            let bits = u16::from_le_bytes([*src.add(i * 2), *src.add(i * 2 + 1)]);
            *dst.add(i) = bf16_to_f32(bits);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dequant_q8_0_blocks_avx512(raw: &[u8], out: &mut [f32]) {
    let dst_ptr = out.as_mut_ptr();
    for (b_idx, block) in raw.chunks_exact(34).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dv = _mm512_set1_ps(d);
        unsafe {
            let q_ptr = block.as_ptr().add(2);
            let q0 = _mm_loadu_si128(q_ptr as *const __m128i);
            let q1 = _mm_loadu_si128(q_ptr.add(16) as *const __m128i);
            let f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), dv);
            let f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), dv);
            let base = b_idx * 32;
            _mm512_storeu_ps(dst_ptr.add(base), f0);
            _mm512_storeu_ps(dst_ptr.add(base + 16), f1);
        }
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(256 * 1024, file.try_clone()?);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a GGUF file"));
        }

        let version = read_u32(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGUF version: {version}"),
            ));
        }

        let n_tensors = read_u64(&mut r)? as usize;
        let n_kv = read_u64(&mut r)? as usize;

        let mut arch = None;
        let mut model_name = None;
        let mut block_count = None;
        let mut embedding_length = None;
        let mut expert_count = None;
        let mut expert_used_count = None;
        let mut alignment: u64 = 32;

        for _ in 0..n_kv {
            let key = read_string(&mut r)?;
            let vtype = read_u32(&mut r)?;

            if key == "general.architecture" && vtype == 8 {
                arch = Some(read_string(&mut r)?);
            } else if key == "general.name" && vtype == 8 {
                model_name = Some(read_string(&mut r)?);
            } else if key == "general.alignment" {
                if let Some(a) = read_scalar_u64(&mut r, vtype)? {
                    alignment = a.max(1);
                }
            } else if key.ends_with(".block_count") {
                block_count = read_scalar_u64(&mut r, vtype)?;
            } else if key.ends_with(".embedding_length") {
                embedding_length = read_scalar_u64(&mut r, vtype)?;
            } else if key.ends_with(".expert_count") {
                expert_count = read_scalar_u64(&mut r, vtype)?;
            } else if key.ends_with(".expert_used_count") {
                expert_used_count = read_scalar_u64(&mut r, vtype)?;
            } else {
                skip_value(&mut r, vtype)?;
            }
        }

        let kv_bytes_end = r.stream_position()?;

        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_string(&mut r)?;
            let ndims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(read_u64(&mut r)?);
            }
            let ggml_type = GgmlType::from(read_u32(&mut r)?);
            let offset = read_u64(&mut r)?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let pos = r.stream_position()?;
        let data_offset = (pos + alignment - 1) & !(alignment - 1);

        Ok(Self {
            version,
            alignment,
            n_kv,
            kv_bytes_end,
            data_offset,
            arch,
            model_name,
            block_count,
            embedding_length,
            expert_count,
            expert_used_count,
            tensors,
            file,
        })
    }

    /// Reads exact raw bytes starting at `file_offset` without changing the file cursor.
    pub fn read_raw_bytes_at(&self, file_offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.file.read_exact_at(buf, file_offset)
    }

    /// Advises the OS kernel to drop cached pages in `[offset .. offset + len]` for this file.
    pub fn advise_dontneed(&self, offset: u64, len: u64) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    offset as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    /// Finds tensor metadata by exact tensor name.
    pub fn tensor_by_name(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Dequantizes a block-aligned slice of `F32`, `F16`, `BF16`, or `Q8_0` blocks into `out`.
    pub fn dequantize_blocks_to_f32(
        ggml_type: GgmlType,
        raw: &[u8],
        out: &mut [f32],
    ) -> io::Result<()> {
        match ggml_type {
            GgmlType::F32 => {
                if raw.len() != out.len() * 4 {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "F32 byte length mismatch"));
                }
                for (c, dst) in raw.chunks_exact(4).zip(out.iter_mut()) {
                    *dst = f32::from_le_bytes(c.try_into().unwrap());
                }
                Ok(())
            }
            GgmlType::F16 => {
                if raw.len() != out.len() * 2 {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "F16 byte length mismatch"));
                }
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512f") {
                    unsafe { dequant_f16_avx512(raw, out) };
                    return Ok(());
                }
                for (c, dst) in raw.chunks_exact(2).zip(out.iter_mut()) {
                    *dst = f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(())
            }
            GgmlType::BF16 => {
                if raw.len() != out.len() * 2 {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "BF16 byte length mismatch"));
                }
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512f") {
                    unsafe { dequant_bf16_avx512(raw, out) };
                    return Ok(());
                }
                for (c, dst) in raw.chunks_exact(2).zip(out.iter_mut()) {
                    *dst = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(())
            }
            GgmlType::Q8_0 => {
                if !out.len().is_multiple_of(32) || raw.len() != (out.len() / 32) * 34 {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "Q8_0 byte length mismatch"));
                }
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512f") {
                    unsafe { dequant_q8_0_blocks_avx512(raw, out) };
                    return Ok(());
                }
                for (block, dst_chunk) in raw.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for (q, dst) in block[2..34].iter().zip(dst_chunk.iter_mut()) {
                        *dst = (*q as i8 as f32) * d;
                    }
                }
                Ok(())
            }
            other => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("Unsupported block dequantization type {other:?}"),
            )),
        }
    }

    /// Streams and dequantizes a slice of elements `[elem_start .. elem_start + count]`
    /// from `tensor` into `f32` without loading the whole tensor or file into RAM.
    pub fn read_tensor_f32_slice(
        &self,
        tensor: &GgufTensorInfo,
        elem_start: usize,
        count: usize,
    ) -> io::Result<Vec<f32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let abs_base = self.data_offset + tensor.offset;
        match tensor.ggml_type {
            GgmlType::F32 => {
                let mut raw = vec![0u8; count * 4];
                self.file.read_exact_at(&mut raw, abs_base + (elem_start as u64) * 4)?;
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect())
            }
            GgmlType::F16 => {
                let mut raw = vec![0u8; count * 2];
                self.file.read_exact_at(&mut raw, abs_base + (elem_start as u64) * 2)?;
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx512f") {
                        let mut out = vec![0.0f32; count];
                        unsafe { dequant_f16_avx512(&raw, &mut out) };
                        return Ok(out);
                    }
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect())
            }
            GgmlType::BF16 => {
                let mut raw = vec![0u8; count * 2];
                self.file.read_exact_at(&mut raw, abs_base + (elem_start as u64) * 2)?;
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx512f") {
                        let mut out = vec![0.0f32; count];
                        unsafe { dequant_bf16_avx512(&raw, &mut out) };
                        return Ok(out);
                    }
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect())
            }
            GgmlType::Q8_0 => {
                // Q8_0: 32 elements per 34-byte block (2B f16 scale + 32B i8)
                let first_block = elem_start / 32;
                let last_block = (elem_start + count - 1) / 32;
                let num_blocks = last_block - first_block + 1;
                let mut raw = vec![0u8; num_blocks * 34];
                self.file
                    .read_exact_at(&mut raw, abs_base + (first_block as u64) * 34)?;

                #[cfg(target_arch = "x86_64")]
                {
                    if elem_start.is_multiple_of(32)
                        && count.is_multiple_of(32)
                        && is_x86_feature_detected!("avx512f")
                    {
                        let mut out = vec![0.0f32; count];
                        unsafe { dequant_q8_0_blocks_avx512(&raw, &mut out) };
                        return Ok(out);
                    }
                }

                let mut out = Vec::with_capacity(count);
                let skip_head = elem_start % 32;
                for (b_idx, block) in raw.chunks_exact(34).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let start = if b_idx == 0 { skip_head } else { 0 };
                    for q in &block[2 + start..34] {
                        if out.len() == count {
                            break;
                        }
                        out.push((*q as i8 as f32) * d);
                    }
                }
                Ok(out)
            }
            other => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("Unsupported GGML tensor type {other:?}"),
            )),
        }
    }

    /// Classifies tensors into merged contiguous file-byte ranges:
    /// - `hot = true`: dense backbone, norms, shared experts, attention/DeltaNet, `output.weight`
    /// - `hot = false`: sparse row-lookup tables (`per_layer_token_embd`, `token_embd`) that benefit from `MADV_RANDOM`
    ///
    /// Routed MoE experts are omitted here so `smart_mmu` applies its configured policy (`MADV_RANDOM` by default).
    pub fn classify_madv_ranges(&self) -> Vec<GgufMadvRange> {
        let mut raw: Vec<GgufMadvRange> = self
            .tensors
            .iter()
            .filter_map(|t| {
                let len = t.byte_size()?;
                if len == 0 {
                    return None;
                }
                let is_routed_exp = t.name.contains("exps") && !t.name.contains("shexp");
                if is_routed_exp {
                    return None;
                }
                let is_sparse =
                    t.name.contains("per_layer_token_embd") || t.name == "token_embd.weight";
                Some(GgufMadvRange {
                    file_offset: self.data_offset + t.offset,
                    len,
                    hot: !is_sparse,
                })
            })
            .collect();

        raw.sort_by_key(|r| r.file_offset);
        let mut merged: Vec<GgufMadvRange> = Vec::with_capacity(raw.len());
        for r in raw {
            if let Some(last) = merged.last_mut()
                && last.hot == r.hot
                && r.file_offset <= last.file_offset + last.len + 4096
            {
                let end = (r.file_offset + r.len).max(last.file_offset + last.len);
                last.len = end - last.file_offset;
                continue;
            }
            merged.push(r);
        }
        merged
    }

    /// Advises the OS kernel (`POSIX_FADV_RANDOM` on sparse regions, `POSIX_FADV_WILLNEED` +
    /// parallel `pread` warming on dense hot backbone, skipping pages already in RAM page cache)
    /// and writes a binary `madv` layout map if `plan_out` is provided.
    pub fn prewarm_and_advise(
        &self,
        plan_out: Option<&Path>,
    ) -> io::Result<(u64, u64)> {
        use std::os::unix::io::AsRawFd;

        let file_len = self.file.metadata()?.len();
        let ranges = self.classify_madv_ranges();
        let fd = self.file.as_raw_fd();
        let mmap_guard = MmapGuard::map_read_only(fd, file_len);
        let mut hot_bytes = 0u64;
        let mut cold_bytes = 0u64;

        for r in &ranges {
            if r.hot {
                hot_bytes += r.len;
                #[cfg(target_os = "linux")]
                if !mmap_guard
                    .as_ref()
                    .is_some_and(|m| m.is_range_resident(r.file_offset, r.len))
                {
                    unsafe {
                        libc::posix_fadvise(
                            fd,
                            r.file_offset as libc::off_t,
                            r.len as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );
                    }
                }
            } else {
                cold_bytes += r.len;
                #[cfg(target_os = "linux")]
                unsafe {
                    libc::posix_fadvise(
                        fd,
                        r.file_offset as libc::off_t,
                        r.len as libc::off_t,
                        libc::POSIX_FADV_RANDOM,
                    );
                }
            }
        }

        // Parallel page-cache fault-in of cold spans in the hot dense backbone (~530 MiB)
        let hot_spans: Vec<(u64, u64)> = ranges
            .iter()
            .filter(|r| r.hot)
            .map(|r| (r.file_offset, r.len))
            .collect();
        let _ = warm_spans_parallel(&self.file, mmap_guard.as_ref(), &hot_spans, 4, None);

        if let Some(p) = plan_out {
            use std::io::Write;
            let mut out = File::create(p)?;
            // Magic "MADV" + version 1u32 + data_offset u64 + count u64
            out.write_all(b"MADV")?;
            out.write_all(&1u32.to_le_bytes())?;
            out.write_all(&self.data_offset.to_le_bytes())?;
            out.write_all(&(ranges.len() as u64).to_le_bytes())?;
            for r in &ranges {
                out.write_all(&r.file_offset.to_le_bytes())?;
                out.write_all(&r.len.to_le_bytes())?;
                out.write_all(&(if r.hot { 1u64 } else { 0u64 }).to_le_bytes())?;
            }
            out.flush()?;
        }

        Ok((hot_bytes, cold_bytes))
    }

    /// Discovers split GGUF shards (`-00001-of-NNNNN.gguf` .. `-NNNNN-of-NNNNN.gguf`),
    /// advises `POSIX_FADV_RANDOM` on sparse/PLE regions and `POSIX_FADV_WILLNEED` +
    /// bounded parallel `pread` warming on dense hot backbone regions across all shards,
    /// and writes a v2 `MADV` layout map (with per-shard `ino`) if `plan_out` is provided.
    pub fn prewarm_split_shards(
        first_shard: &Path,
        plan_out: Option<&Path>,
    ) -> io::Result<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::io::AsRawFd;

        let mut shard_paths = Vec::new();
        let name = first_shard
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if let Some(pos) = name.find("-00001-of-") {
            let prefix = &name[..pos];
            let suffix = &name[pos + "-00001-of-".len()..];
            if let Some(total_str) = suffix.strip_suffix(".gguf")
                && let Ok(total) = total_str.parse::<usize>()
                && let Some(parent) = first_shard.parent()
            {
                for idx in 1..=total {
                    let p = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
                    if p.exists() {
                        shard_paths.push(p);
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            shard_paths.push(first_shard.to_path_buf());
        }

        let mem_avail_kb = read_proc_meminfo_kb("MemAvailable:")
            .or_else(|| read_proc_meminfo_kb("MemTotal:"))
            .unwrap_or(0);
        let mut remaining_warm_budget = (mem_avail_kb * 1024 * 60) / 100;

        let mut hot_bytes_total = 0u64;
        let mut cold_bytes_total = 0u64;
        let mut plan_entries: Vec<(u64, u64, u64, bool)> = Vec::new();

        for path in &shard_paths {
            let gguf = Self::open(path)?;
            let meta = gguf.file.metadata()?;
            let file_len = meta.len();
            let ino = meta.ino();
            let fd = gguf.file.as_raw_fd();
            let ranges = gguf.classify_madv_ranges();

            let mut hot_spans = Vec::new();
            for r in &ranges {
                plan_entries.push((ino, r.file_offset, r.len, r.hot));
                if r.hot {
                    hot_bytes_total += r.len;
                    hot_spans.push((r.file_offset, r.len));
                    #[cfg(target_os = "linux")]
                    unsafe {
                        libc::posix_fadvise(
                            fd,
                            r.file_offset as libc::off_t,
                            r.len as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );
                    }
                } else {
                    cold_bytes_total += r.len;
                    #[cfg(target_os = "linux")]
                    unsafe {
                        libc::posix_fadvise(
                            fd,
                            r.file_offset as libc::off_t,
                            r.len as libc::off_t,
                            libc::POSIX_FADV_RANDOM,
                        );
                    }
                }
            }

            if !hot_spans.is_empty() && remaining_warm_budget > 0 {
                let mmap_guard = MmapGuard::map_read_only(fd, file_len);
                let warmed = warm_spans_parallel(
                    &gguf.file,
                    mmap_guard.as_ref(),
                    &hot_spans,
                    2,
                    Some(remaining_warm_budget),
                );
                remaining_warm_budget = remaining_warm_budget.saturating_sub(warmed);
            }
        }

        if let Some(p) = plan_out {
            use std::io::Write;
            let mut out = File::create(p)?;
            // Magic "MADV" + version 2u32 + reserved u64 + count u64
            out.write_all(b"MADV")?;
            out.write_all(&2u32.to_le_bytes())?;
            out.write_all(&0u64.to_le_bytes())?;
            out.write_all(&(plan_entries.len() as u64).to_le_bytes())?;
            for (ino, off, len, hot) in &plan_entries {
                out.write_all(&ino.to_le_bytes())?;
                out.write_all(&off.to_le_bytes())?;
                out.write_all(&len.to_le_bytes())?;
                out.write_all(&(if *hot { 1u64 } else { 0u64 }).to_le_bytes())?;
            }
            out.flush()?;
        }

        Ok((hot_bytes_total, cold_bytes_total))
    }

    /// Background-safe routed-expert warming across split GGUF shards, filling up to 72% of
    /// `MemAvailable` with routed expert weights while leaving headroom for compute & KV cache.
    pub fn prewarm_split_experts(first_shard: &Path) -> io::Result<u64> {
        use std::os::unix::io::AsRawFd;

        let mut shard_paths = Vec::new();
        let name = first_shard
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if let Some(pos) = name.find("-00001-of-") {
            let prefix = &name[..pos];
            let suffix = &name[pos + "-00001-of-".len()..];
            if let Some(total_str) = suffix.strip_suffix(".gguf")
                && let Ok(total) = total_str.parse::<usize>()
                && let Some(parent) = first_shard.parent()
            {
                for idx in 1..=total {
                    let p = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
                    if p.exists() {
                        shard_paths.push(p);
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            shard_paths.push(first_shard.to_path_buf());
        }

        let mem_avail_kb = read_proc_meminfo_kb("MemAvailable:")
            .or_else(|| read_proc_meminfo_kb("MemTotal:"))
            .unwrap_or(0);
        let mut remaining = (mem_avail_kb * 1024 * 72) / 100;
        let mut total_warmed = 0u64;

        for path in &shard_paths {
            if remaining == 0 {
                break;
            }
            let gguf = Self::open(path)?;
            let file_len = gguf.file.metadata()?.len();
            let mut exp_spans: Vec<(u64, u64)> = gguf
                .tensors
                .iter()
                .filter_map(|t| {
                    let is_routed_exp = t.name.contains("exps") && !t.name.contains("shexp");
                    if !is_routed_exp {
                        return None;
                    }
                    let len = t.byte_size()?;
                    (len > 0).then_some((gguf.data_offset + t.offset, len))
                })
                .collect();
            if exp_spans.is_empty() {
                continue;
            }
            exp_spans.sort_by_key(|r| r.0);
            let mmap_guard = MmapGuard::map_read_only(gguf.file.as_raw_fd(), file_len);
            let warmed = warm_spans_parallel(&gguf.file, mmap_guard.as_ref(), &exp_spans, 2, Some(remaining));
            total_warmed += warmed;
            remaining = remaining.saturating_sub(warmed);
        }

        Ok(total_warmed)
    }

    /// Parallelizes cold-cache fault-in of routed MoE expert tensors when the model fits cleanly
    /// inside physical RAM (`<= 84%` of `MemTotal`), skipping ranges already resident via `mincore`
    /// so warm restarts finish in milliseconds, and pins `POSIX_FADV_RANDOM` afterward.
    pub fn prewarm_routed_experts(&self) -> io::Result<(u64, bool)> {
        use std::os::unix::io::AsRawFd;

        let file_bytes = self.file.metadata()?.len();
        let mem_total_kb = read_proc_meminfo_kb("MemTotal:").unwrap_or(0);
        let mem_total_bytes = mem_total_kb * 1024;
        if mem_total_bytes == 0 || file_bytes > (mem_total_bytes * 84) / 100 {
            return Ok((0, false));
        }

        let mut ranges: Vec<(u64, u64)> = self
            .tensors
            .iter()
            .filter_map(|t| {
                let is_routed_exp = t.name.contains("exps") && !t.name.contains("shexp");
                if !is_routed_exp {
                    return None;
                }
                let len = t.byte_size()?;
                if len == 0 {
                    return None;
                }
                Some((self.data_offset + t.offset, len))
            })
            .collect();

        ranges.sort_by_key(|r| r.0);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (off, len) in ranges {
            if let Some(last) = merged.last_mut()
                && off <= last.0 + last.1 + 4096
            {
                let end = (off + len).max(last.0 + last.1);
                last.1 = end - last.0;
                continue;
            }
            merged.push((off, len));
        }

        let fd = self.file.as_raw_fd();
        let mmap_guard = MmapGuard::map_read_only(fd, file_bytes);

        #[cfg(target_os = "linux")]
        for &(off, len) in &merged {
            if !mmap_guard
                .as_ref()
                .is_some_and(|m| m.is_range_resident(off, len))
            {
                unsafe {
                    libc::posix_fadvise(
                        fd,
                        off as libc::off_t,
                        len as libc::off_t,
                        libc::POSIX_FADV_SEQUENTIAL,
                    );
                }
            }
        }

        let anon_limit_kb = (mem_total_kb * 28) / 100;
        let warmed = warm_spans_parallel(
            &self.file,
            mmap_guard.as_ref(),
            &merged,
            4,
            Some(anon_limit_kb),
        );

        #[cfg(target_os = "linux")]
        for &(off, len) in &merged {
            unsafe {
                libc::posix_fadvise(
                    fd,
                    off as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_RANDOM,
                );
            }
        }

        Ok((warmed, true))
    }
}

struct MmapGuard {
    #[cfg(target_os = "linux")]
    ptr: *mut libc::c_void,
    len: u64,
    #[cfg(target_os = "linux")]
    page_size: usize,
}

#[cfg(target_os = "linux")]
unsafe impl Sync for MmapGuard {}
#[cfg(target_os = "linux")]
unsafe impl Send for MmapGuard {}

impl MmapGuard {
    fn map_read_only(fd: std::os::unix::io::RawFd, len: u64) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            if len == 0 {
                return None;
            }
            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_size = if ps > 0 { ps as usize } else { 4096 };
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len as libc::size_t,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return None;
            }
            Some(Self {
                ptr,
                len,
                page_size,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (fd, len);
            None
        }
    }

    fn is_range_resident(&self, off: u64, len: u64) -> bool {
        #[cfg(target_os = "linux")]
        {
            if len == 0 || off >= self.len {
                return true;
            }
            let page = self.page_size as u64;
            let aligned_start = (off / page) * page;
            let end = off.saturating_add(len).min(self.len);
            if end <= aligned_start {
                return true;
            }
            let mut vec = [0u8; 4096];
            let mut cur = aligned_start;
            while cur < end {
                let total_rem_pages = (end - cur).div_ceil(page) as usize;
                let batch_pages = total_rem_pages.min(vec.len());
                let batch_bytes = (batch_pages as u64 * page).min(self.len - cur) as usize;
                let rc = unsafe {
                    libc::mincore(
                        (self.ptr as *const u8).add(cur as usize) as *mut libc::c_void,
                        batch_bytes as libc::size_t,
                        vec.as_mut_ptr(),
                    )
                };
                if rc != 0 || vec[..batch_pages].iter().any(|&b| (b & 1) == 0) {
                    return false;
                }
                cur += batch_pages as u64 * page;
            }
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (off, len);
            false
        }
    }
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::munmap(self.ptr, self.len as libc::size_t);
        }
    }
}

fn warm_spans_parallel(
    file: &File,
    mmap: Option<&MmapGuard>,
    spans: &[(u64, u64)],
    threads: usize,
    anon_limit_kb: Option<u64>,
) -> u64 {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    const CHUNK_BYTES: u64 = 2 * 1024 * 1024;
    let mut work: Vec<(u64, u64)> = Vec::new();
    for &(off, len) in spans {
        let mut done = 0u64;
        while done < len {
            let step = (len - done).min(CHUNK_BYTES);
            work.push((off + done, step));
            done += step;
        }
    }
    if work.is_empty() {
        return 0;
    }

    let next_idx = AtomicUsize::new(0);
    let total_warmed = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let worker_count = threads.max(1).min(work.len());

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                let mut buf = vec![0u8; CHUNK_BYTES as usize];
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    let Some(&(off, len)) = work.get(idx) else {
                        break;
                    };
                    // Check memory pressure every 64 MiB (32 chunks) to avoid /proc/meminfo churn.
                    if idx % 32 == 0
                        && let Some(limit_kb) = anon_limit_kb
                        && read_anon_pressure_kb() > limit_kb
                    {
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                    if mmap.is_some_and(|m| m.is_range_resident(off, len)) {
                        total_warmed.fetch_add(len, Ordering::Relaxed);
                        continue;
                    }
                    let mut done = 0u64;
                    while done < len {
                        let step = (len - done).min(buf.len() as u64) as usize;
                        match file.read_at(&mut buf[..step], off + done) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => done += n as u64,
                        }
                    }
                    total_warmed.fetch_add(done, Ordering::Relaxed);
                }
            });
        }
    });

    total_warmed.load(Ordering::Relaxed)
}

fn read_anon_pressure_kb() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    let mut active_anon = 0u64;
    let mut inactive_anon = 0u64;
    let mut shmem = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Active(anon):") {
            active_anon = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Inactive(anon):") {
            inactive_anon = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Shmem:") {
            shmem = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        }
    }
    active_anon + inactive_anon + shmem
}

fn read_proc_meminfo_kb(field: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}
