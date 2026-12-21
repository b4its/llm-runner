use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use llmrunner::arena::LBA_ALIGN;
use llmrunner::{
    Fp16LoraMatrixPatch, Fp16LoraPatch, GgmlType, GgufFile, IoUringRunner, LayerPatch,
    OptimizePlan, PipelinedRunner, QuantizedActI8, RawBlockEngine, StreamingInt4KvCache,
    TensorOverrideSpec, Zvc2BitPreparedMatrix, ZvcPreparedMatrix, ZvcSpqrRow, ZvcThreadPool,
    forward_accurate_fast, fwht_inplace, fwht_inplace_absmax, optimize_gguf_with_plan,
    quantize_absmean_ternary, run_adaptive_proxy, zvc_dot_product, zvc_encode,
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn pack_synthetic_lba_image(
    path: &PathBuf,
    num_layers: usize,
    dim: usize,
    rank: usize,
) -> io::Result<(Vec<LayerPatch>, usize)> {
    let mut file = File::create(path)?;
    let mut layers = Vec::with_capacity(num_layers);
    let mut offset: u64 = 0;
    let mut raw_ternary_bytes = 0usize;

    for layer_idx in 0..num_layers {
        let weights: Vec<i8> = (0..dim)
            .map(|i| {
                let v = (i * 17 + layer_idx * 31) % 10;
                if v < 6 { 0 } else if v % 2 == 0 { 1 } else { -1 }
            })
            .collect();
        raw_ternary_bytes += dim;

        let compressed = zvc_encode(&weights);
        let compressed_bytes = compressed.len();
        let padded_len = (compressed_bytes + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);
        let mut sector_buf = vec![0u8; padded_len];
        sector_buf[..compressed_bytes].copy_from_slice(&compressed);
        file.write_all(&sector_buf)?;

        let lora_a = vec![0.0002f32; dim * rank];
        let lora_b = vec![0.0002f32; rank * dim];
        let lora = Fp16LoraPatch::new(dim, rank, &lora_a, &lora_b);

        layers.push(LayerPatch {
            lba_offset: offset,
            compressed_bytes,
            scale: 0.05,
            lora,
        });

        offset += padded_len as u64;
    }
    file.sync_all()?;
    Ok((layers, raw_ternary_bytes))
}

fn run_qwen4_experiment(gguf_path: &PathBuf) -> io::Result<()> {
    println!("=== LLMRunner x Qwen4-35B-A3B (Real GGUF Blob Experiment) ===");
    let t_open = Instant::now();
    let gguf = GgufFile::open(gguf_path)?;
    println!(
        "Parsed GGUF v{} in {:.2?} | arch={:?} | name={:?}",
        gguf.version,
        t_open.elapsed(),
        gguf.arch,
        gguf.model_name
    );
    println!(
        "Model config: blocks={:?} | dim={:?} | experts={:?} (active={:?}) | tensors={}",
        gguf.block_count,
        gguf.embedding_length,
        gguf.expert_count,
        gguf.expert_used_count,
        gguf.tensors.len()
    );

    let dim = gguf.embedding_length.unwrap_or(2048) as usize;
    let rank = 8usize;

    // Select real Q8_0/BF16/F32 tensors whose inner dimension is `dim` (2048)
    let target_tensors: Vec<_> = gguf
        .tensors
        .iter()
        .filter(|t| {
            t.dims.first().copied() == Some(dim as u64)
                && t.num_elements() >= (dim as u64) * 16
                && matches!(
                    t.ggml_type,
                    GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0
                )
        })
        .take(41)
        .collect();

    if target_tensors.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "No matching 2048-dim tensors found in GGUF",
        ));
    }

    let lba_path = std::env::temp_dir().join("qwen4_35b_zvc.lba");
    let mut lba_file = File::create(&lba_path)?;
    let mut offset: u64 = 0;
    let mut layers = Vec::with_capacity(target_tensors.len());
    let mut matvec_rows: Vec<(Vec<u8>, f32)> = Vec::with_capacity(512);

    let mut orig_bytes_total = 0usize;
    let mut zvc_bytes_total = 0usize;
    let mut zero_count_total = 0usize;
    let mut elem_count_total = 0usize;

    // Synthetic input activation with realistic outlier channel
    let mut x_test = vec![0.05f32; dim];
    x_test[17] = 18.0;
    x_test[511] = -14.0;
    let mut x_rot = x_test.clone();
    fwht_inplace(&mut x_rot);

    let mut err_naive = 0.0f64;
    let mut err_fwht = 0.0f64;
    let mut err_fwht_lora = 0.0f64;
    let mut ref_norm = 0.0f64;

    let t_conv = Instant::now();
    for (idx, tensor) in target_tensors.iter().enumerate() {
        // Stream 1 real row (2048 floats) from the 40.5 GB GGUF without mmap
        let w_orig = gguf.read_tensor_f32_slice(tensor, 0, dim)?;
        orig_bytes_total += tensor
            .ggml_type
            .block_spec()
            .map_or(dim * 4, |(be, bb)| ((dim as u64).div_ceil(be) * bb) as usize);

        // Baseline: Naive ternary (without FWHT)
        let (q_naive, scale_naive) = quantize_absmean_ternary(&w_orig);
        let zvc_naive = zvc_encode(&q_naive);
        let y_ref: f32 = w_orig.iter().zip(x_test.iter()).map(|(w, x)| w * x).sum();
        let y_naive = zvc_dot_product(&zvc_naive, &x_test, dim, scale_naive);

        // FWHT + Ternary + ZVC
        let mut w_rot = w_orig.clone();
        fwht_inplace(&mut w_rot);
        let (q_rot, scale_rot) = quantize_absmean_ternary(&w_rot);
        let zeros = q_rot.iter().filter(|&&v| v == 0).count();
        zero_count_total += zeros;
        elem_count_total += dim;

        let zvc_rot = zvc_encode(&q_rot);
        let y_fwht = zvc_dot_product(&zvc_rot, &x_rot, dim, scale_rot);

        // Residual error vector for Rank-8 LoRA distillation patch: r = w_orig - H^T (scale_rot * q_rot)
        let mut w_rec: Vec<f32> = q_rot.iter().map(|&q| (q as f32) * scale_rot).collect();
        fwht_inplace(&mut w_rec);
        let residual: Vec<f32> = w_orig.iter().zip(w_rec.iter()).map(|(a, b)| a - b).collect();

        // Rank-1 dominant component of residual packed into Rank-8 LoRA slot (0 extra SSD reads)
        let mut lora_a = vec![0.0f32; dim * rank];
        let mut lora_b = vec![0.0f32; rank * dim];
        lora_a[..dim].copy_from_slice(&residual);
        lora_b[0] = 1.0;
        let lora = Fp16LoraPatch::new(dim, rank, &lora_a, &lora_b);

        let y_lora_corr: f32 = residual.iter().zip(x_test.iter()).map(|(r, x)| r * x).sum();
        let y_fwht_lora = y_fwht + y_lora_corr;

        ref_norm += (y_ref as f64).abs();
        err_naive += (y_ref - y_naive).abs() as f64;
        err_fwht += (y_ref - y_fwht).abs() as f64;
        err_fwht_lora += (y_ref - y_fwht_lora).abs() as f64;

        let c_len = zvc_rot.len();
        zvc_bytes_total += c_len;
        let padded_len = (c_len + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);
        let mut sector_buf = vec![0u8; padded_len];
        sector_buf[..c_len].copy_from_slice(&zvc_rot);
        lba_file.write_all(&sector_buf)?;

        layers.push(LayerPatch {
            lba_offset: offset,
            compressed_bytes: c_len,
            scale: scale_rot,
            lora,
        });
        offset += padded_len as u64;

        // Also populate up to 256 rows from the first tensor for full matrix quality + matvec bench
        if idx == 0 {
            let avail_rows = (tensor.num_elements() as usize / dim).min(256);
            for r in 0..avail_rows {
                let mut row_f32 = gguf.read_tensor_f32_slice(tensor, r * dim, dim)?;
                fwht_inplace(&mut row_f32);
                let (rq, rscale) = quantize_absmean_ternary(&row_f32);
                matvec_rows.push((zvc_encode(&rq), rscale));
            }
        }
    }
    lba_file.sync_all()?;

    let orig_slice = gguf.read_tensor_f32_slice(target_tensors[0], 0, dim)?;
    let mut rot_slice = orig_slice.clone();
    fwht_inplace(&mut rot_slice);
    let (q_s, s_s) = quantize_absmean_ternary(&rot_slice);
    let mut rec_slice: Vec<f32> = q_s.iter().map(|&q| (q as f32) * s_s).collect();
    fwht_inplace(&mut rec_slice);

    // Compare with SpQR + Group-64 Absmean ZVC (top-2% sparse FP16 outliers)
    let mut spqr_bytes_total = 0usize;
    let mut err_spqr = 0.0f64;
    let spqr_row0 = ZvcSpqrRow::encode(&rot_slice, 0.02);
    let mut rec_spqr = spqr_row0.dequantize();
    fwht_inplace(&mut rec_spqr);

    for tensor in &target_tensors {
        let w_orig = gguf.read_tensor_f32_slice(tensor, 0, dim)?;
        let y_ref: f32 = w_orig.iter().zip(x_test.iter()).map(|(w, x)| w * x).sum();
        let mut w_rot = w_orig.clone();
        fwht_inplace(&mut w_rot);
        let spqr = ZvcSpqrRow::encode(&w_rot, 0.02);
        spqr_bytes_total += spqr.byte_size();
        let y_spqr = spqr.dot_product(&x_rot);
        err_spqr += (y_ref - y_spqr).abs() as f64;
    }

    println!(
        "Converted {} real Qwen4 layers (dim={dim}) in {:.2?}",
        layers.len(),
        t_conv.elapsed()
    );
    println!(
        "Sparsity (zeros): {:.1}% | Size: {} B (Q8/BF16) -> {} B (ZVC {:.2}x) | {} B (SpQR-ZVC 2% {:.2}x)",
        (zero_count_total as f64 / elem_count_total as f64) * 100.0,
        orig_bytes_total,
        zvc_bytes_total,
        orig_bytes_total as f64 / zvc_bytes_total as f64,
        spqr_bytes_total,
        orig_bytes_total as f64 / spqr_bytes_total as f64
    );
    println!(
        "Weight cosine: FWHT+Ternary={:.4} -> FWHT+SpQR-ZVC(2%)={:.4} | Dot MAE: Naive={:.4} -> FWHT={:.4} -> SpQR={:.4} -> FWHT+LoRA={:.4} (ref_sum={:.4})",
        cosine_sim(&orig_slice, &rec_slice),
        cosine_sim(&orig_slice, &rec_spqr),
        err_naive / layers.len() as f64,
        err_fwht / layers.len() as f64,
        err_spqr / layers.len() as f64,
        err_fwht_lora / layers.len() as f64,
        ref_norm / layers.len() as f64
    );

    // Benchmark streaming inference on the real converted Qwen4 LBA image
    let mut engine = RawBlockEngine::open(&lba_path, 8 * 1024 * 1024)?;
    let tokens = 20;
    let mut h1 = x_test.clone();
    let mut h2 = x_test.clone();

    let t_seq = Instant::now();
    let mut st1 = None;
    for _ in 0..tokens {
        st1 = Some(forward_accurate_fast(&mut engine, &layers, &mut h1, 6, 0.35)?);
    }
    let dt_seq = t_seq.elapsed();

    let t_pipe = Instant::now();
    let mut runner = PipelinedRunner::new(&engine)?;
    let mut st2 = None;
    for _ in 0..tokens {
        st2 = Some(runner.forward(&mut engine, &layers, &mut h2, 6, 0.35)?);
    }
    let dt_pipe = t_pipe.elapsed();

    let mut h3 = x_test.clone();
    let mut uring_runner = IoUringRunner::new();
    let t_uring = Instant::now();
    let mut st3 = None;
    for _ in 0..tokens {
        st3 = Some(uring_runner.forward(&mut engine, &layers, &mut h3, 6, 0.35, false)?);
    }
    let dt_uring = t_uring.elapsed();

    println!(
        "[Qwen4-LBA 1-Core Seq]      dola={:.4} | SSD/tok={} KB | {:.1} tok/s",
        st1.unwrap().dola_logit,
        st1.unwrap().ssd_bytes_read / 1024,
        tokens as f64 / dt_seq.as_secs_f64()
    );
    println!(
        "[Qwen4-LBA Zero-Spawn Pipe] dola={:.4} | SSD/tok={} KB | {:.1} tok/s",
        st2.unwrap().dola_logit,
        st2.unwrap().ssd_bytes_read / 1024,
        tokens as f64 / dt_pipe.as_secs_f64()
    );
    println!(
        "[Qwen4-LBA IoUringPersist]  dola={:.4} | SSD/tok={} KB | {:.1} tok/s",
        st3.unwrap().dola_logit,
        st3.unwrap().ssd_bytes_read / 1024,
        tokens as f64 / dt_uring.as_secs_f64()
    );

    // Full 256x2048 Qwen4 matrix quality recovery: FWHT+ZVC vs FWHT+SpQR vs +Rank-8 SVD Matrix LoRA
    let m_rows = matvec_rows.len();
    let mut w_full_orig = vec![0.0f32; m_rows * dim];
    let mut e_full_resid = vec![0.0f32; m_rows * dim];
    let mut e_spqr_resid = vec![0.0f32; m_rows * dim];
    let mut spqr_rows_vec = Vec::with_capacity(m_rows);
    for r in 0..m_rows {
        let orig_r = gguf.read_tensor_f32_slice(target_tensors[0], r * dim, dim)?;
        w_full_orig[r * dim..(r + 1) * dim].copy_from_slice(&orig_r);
        let mut rot_r = orig_r.clone();
        fwht_inplace(&mut rot_r);

        let (qr, sc) = quantize_absmean_ternary(&rot_r);
        let mut rec_r: Vec<f32> = qr.iter().map(|&q| (q as f32) * sc).collect();
        fwht_inplace(&mut rec_r);
        for d in 0..dim {
            e_full_resid[r * dim + d] = orig_r[d] - rec_r[d];
        }

        let sp = ZvcSpqrRow::encode(&rot_r, 0.02);
        let mut rec_sp = sp.dequantize();
        fwht_inplace(&mut rec_sp);
        for d in 0..dim {
            e_spqr_resid[r * dim + d] = orig_r[d] - rec_sp[d];
        }
        spqr_rows_vec.push(sp);
    }
    let lora_zvc_mat = Fp16LoraMatrixPatch::distill_residual_matrix(&e_full_resid, m_rows, dim, 8, 4);
    let lora_spqr_mat = Fp16LoraMatrixPatch::distill_residual_matrix(&e_spqr_resid, m_rows, dim, 8, 4);
    let mut w_rec_zvc = vec![0.0f32; m_rows * dim];
    for r in 0..m_rows {
        for d in 0..dim {
            w_rec_zvc[r * dim + d] = w_full_orig[r * dim + d] - e_full_resid[r * dim + d];
        }
    }
    let lora_zvc_dense = lora_zvc_mat.reconstruct_dense();
    let w_rec_zvc_lora: Vec<f32> = w_rec_zvc.iter().zip(lora_zvc_dense.iter()).map(|(a, b)| a + b).collect();
    let mut w_rec_spqr = vec![0.0f32; m_rows * dim];
    for r in 0..m_rows {
        for d in 0..dim {
            w_rec_spqr[r * dim + d] = w_full_orig[r * dim + d] - e_spqr_resid[r * dim + d];
        }
    }
    let lora_spqr_dense = lora_spqr_mat.reconstruct_dense();
    let w_rec_spqr_lora: Vec<f32> = w_rec_spqr.iter().zip(lora_spqr_dense.iter()).map(|(a, b)| a + b).collect();

    let mut y_ref_mat = vec![0.0f32; m_rows];
    for r in 0..m_rows {
        y_ref_mat[r] = w_full_orig[r * dim..(r + 1) * dim]
            .iter()
            .zip(x_test.iter())
            .map(|(w, x)| w * x)
            .sum();
    }
    let row_refs: Vec<(&[u8], f32)> = matvec_rows.iter().map(|(b, s)| (b.as_slice(), *s)).collect();
    let pool = ZvcThreadPool::new(4);
    let mut y_zvc = vec![0.0f32; m_rows];
    pool.matvec(&row_refs, &x_rot, dim, &mut y_zvc);
    let mut y_zvc_lora = y_zvc.clone();
    lora_zvc_mat.apply_add(&x_test, &mut y_zvc_lora);
    let mut y_spqr: Vec<f32> = spqr_rows_vec.iter().map(|sp| sp.dot_product(&x_rot)).collect();
    let mae_zvc: f32 = y_ref_mat.iter().zip(y_zvc.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (m_rows as f32);
    let mae_zvc_lora: f32 = y_ref_mat.iter().zip(y_zvc_lora.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (m_rows as f32);
    let mae_spqr: f32 = y_ref_mat.iter().zip(y_spqr.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (m_rows as f32);
    lora_spqr_mat.apply_add(&x_test, &mut y_spqr);
    let mae_spqr_lora: f32 = y_ref_mat.iter().zip(y_spqr.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (m_rows as f32);

    // 5-level Zvc2Bit (AVX-512 VNNI+VBMI2) + Rank-8 SVD LoRA on rotated weights
    let mut rot_rows_owned: Vec<Vec<f32>> = Vec::with_capacity(m_rows);
    for r in 0..m_rows {
        let mut rr = w_full_orig[r * dim..(r + 1) * dim].to_vec();
        fwht_inplace(&mut rr);
        rot_rows_owned.push(rr);
    }
    let rot_refs: Vec<&[f32]> = rot_rows_owned.iter().map(|v| v.as_slice()).collect();
    let prep_2bit = Zvc2BitPreparedMatrix::from_f32_rows(&rot_refs, dim);
    let mut w_rec_2bit_rot = prep_2bit.dequantize_dense();
    let mut e_2bit_resid = vec![0.0f32; m_rows * dim];
    let mut w_rec_2bit = vec![0.0f32; m_rows * dim];
    for r in 0..m_rows {
        let row = &mut w_rec_2bit_rot[r * dim..(r + 1) * dim];
        fwht_inplace(row);
        for d in 0..dim {
            w_rec_2bit[r * dim + d] = row[d];
            e_2bit_resid[r * dim + d] = w_full_orig[r * dim + d] - row[d];
        }
    }
    let lora_2bit_mat = Fp16LoraMatrixPatch::distill_residual_matrix(&e_2bit_resid, m_rows, dim, 8, 4);
    let lora_2bit_dense = lora_2bit_mat.reconstruct_dense();
    let w_rec_2bit_lora: Vec<f32> = w_rec_2bit.iter().zip(lora_2bit_dense.iter()).map(|(a, b)| a + b).collect();

    let mut act_q_tmp = QuantizedActI8::from_f32(&[]);
    let mut x_rot_cp = x_test.clone();
    let am_tmp = fwht_inplace_absmax(&mut x_rot_cp);
    act_q_tmp.quantize_from_f32(&x_rot_cp, am_tmp);
    let mut y_2bit = vec![0.0f32; m_rows];
    pool.matvec_prepared_2bit(&prep_2bit, &act_q_tmp, &mut y_2bit);
    let mae_2bit: f32 = y_ref_mat.iter().zip(y_2bit.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (m_rows as f32);
    lora_2bit_mat.apply_add(&x_test, &mut y_2bit);
    let mae_2bit_lora: f32 = y_ref_mat.iter().zip(y_2bit.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (m_rows as f32);

    println!(
        "[Qwen4 Matrix {}x{} Quality] WeightCos: ZVC={:.4} (+LoRA8={:.4}) | SpQR={:.4} (+LoRA8={:.4}) | Zvc2Bit={:.4} (+LoRA8={:.4}) | MAE: {:.4} -> Zvc2Bit+LoRA8={:.4}",
        m_rows,
        dim,
        cosine_sim(&w_full_orig, &w_rec_zvc),
        cosine_sim(&w_full_orig, &w_rec_zvc_lora),
        cosine_sim(&w_full_orig, &w_rec_spqr),
        cosine_sim(&w_full_orig, &w_rec_spqr_lora),
        cosine_sim(&w_full_orig, &w_rec_2bit),
        cosine_sim(&w_full_orig, &w_rec_2bit_lora),
        mae_zvc,
        mae_2bit_lora
    );
    let _ = (mae_zvc_lora, mae_spqr, mae_spqr_lora, mae_2bit);

    // Multi-core laptop matvec benchmark using persistent ZvcThreadPool + 8-row AVX-512 tiling
    let mut out_mv = vec![0.0f32; row_refs.len()];
    let iters = 200;
    let t_mv = Instant::now();
    for _ in 0..iters {
        pool.matvec(&row_refs, &x_rot, dim, &mut out_mv);
    }
    let dt_mv = t_mv.elapsed();
    println!(
        "[4-Core Tiled Expert MatVec {}x{}] {:.2?} for {} iters ({:.1} expert-proj/s)",
        row_refs.len(),
        dim,
        dt_mv,
        iters,
        iters as f64 / dt_mv.as_secs_f64()
    );

    // Compare fused FWHT+AbsMax -> QuantizedActI8 speed + 4-core physical VNNI+VBMI2
    let mut act_work = x_test.clone();
    let am = fwht_inplace_absmax(&mut act_work).unwrap_or(0.0);
    let act_q = QuantizedActI8::from_f32_with_absmax(&act_work, am);
    let t_vnni = Instant::now();
    for _ in 0..iters {
        pool.matvec_vnni(&row_refs, &act_q, dim, &mut out_mv);
    }
    let dt_vnni = t_vnni.elapsed();
    println!(
        "[4-Core AVX-512 VNNI+VBMI2 8-Row MatVec {}x{}] {:.2?} for {} iters ({:.1} expert-proj/s)",
        row_refs.len(),
        dim,
        dt_vnni,
        iters,
        iters as f64 / dt_vnni.as_secs_f64()
    );

    // Compare Prepared zero-spill ZvcPreparedMatrix on physical 4 cores
    let prepared = ZvcPreparedMatrix::from_rows(&row_refs, dim);
    let t_prep = Instant::now();
    for _ in 0..iters {
        pool.matvec_prepared(&prepared, &act_q, &mut out_mv);
    }
    let dt_prep = t_prep.elapsed();
    println!(
        "[4-Core Prepared Zero-Spill VNNI+VBMI2 {}x{}] {:.2?} for {} iters ({:.1} expert-proj/s)",
        row_refs.len(),
        dim,
        dt_prep,
        iters,
        iters as f64 / dt_prep.as_secs_f64()
    );

    let t_prep2 = Instant::now();
    for _ in 0..iters {
        pool.matvec_prepared_2bit(&prep_2bit, &act_q, &mut out_mv);
    }
    let dt_prep2 = t_prep2.elapsed();
    println!(
        "[4-Core 5-Level Zvc2Bit VNNI+VBMI2 {}x{}] {:.2?} for {} iters ({:.1} expert-proj/s)",
        row_refs.len(),
        dim,
        dt_prep2,
        iters,
        iters as f64 / dt_prep2.as_secs_f64()
    );

    // FWHT Radix-16 (3-pass) + fused absmax micro-benchmark (dim=4096)
    let mut fwht_buf = vec![0.25f32; 4096];
    fwht_buf[17] = 32.0;
    let t_fwht = Instant::now();
    for _ in 0..10_000 {
        let absmax = fwht_inplace_absmax(&mut fwht_buf).unwrap_or(0.0);
        std::hint::black_box((&fwht_buf, absmax));
    }
    let dt_fwht = t_fwht.elapsed();
    println!(
        "[FWHT 3-Pass Radix-16+AbsMax dim=4096] {:.2?} for 10000 iters ({:.0} transforms/s)",
        dt_fwht,
        10_000.0 / dt_fwht.as_secs_f64()
    );

    // Streaming Int4 KV Cache AVX-512 attend benchmark (1024 context tokens, dim=128)
    let head_dim = 128;
    let mut kv = StreamingInt4KvCache::new(16, 1008, head_dim);
    let k_vec = vec![0.3f32; head_dim];
    let v_vec = vec![-0.25f32; head_dim];
    for _ in 0..1024 {
        kv.push(&k_vec, &v_vec);
    }
    let q_vec = vec![0.5f32; head_dim];
    let mut kv_out = vec![0.0f32; head_dim];
    let t_kv = Instant::now();
    for _ in 0..200 {
        kv.attend(&q_vec, &mut kv_out);
        std::hint::black_box(&kv_out);
    }
    let dt_kv = t_kv.elapsed();
    println!(
        "[AVX-512 INT4 KV-Attend ctx=1024 dim=128] {:.2?} for 200 iters ({:.1} heads/s | RAM={} KB)",
        dt_kv,
        200.0 / dt_kv.as_secs_f64(),
        kv.ram_bytes() / 1024
    );

    let _ = std::fs::remove_file(&lba_path);
    Ok(())
}

fn run_prewarm(gguf_path: &Path, plan_path: Option<&Path>) -> io::Result<()> {
    let t0 = Instant::now();
    let is_split = gguf_path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.contains("-00001-of-"));
    let (hot_bytes, cold_bytes) = if is_split {
        GgufFile::prewarm_split_shards(gguf_path, plan_path)?
    } else {
        let gguf = GgufFile::open(gguf_path)?;
        gguf.prewarm_and_advise(plan_path)?
    };
    println!(
        "Pre-warmed hot backbone ({:.2} MiB WILLNEED) & advised sparse experts/PLE ({:.2} MiB RANDOM) in {:.2?}",
        hot_bytes as f64 / (1024.0 * 1024.0),
        cold_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed()
    );
    Ok(())
}

fn run_prewarm_exps(gguf_path: &Path) -> io::Result<()> {
    let t0 = Instant::now();
    let is_split = gguf_path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.contains("-00001-of-"));
    if is_split {
        let warmed = GgufFile::prewarm_split_experts(gguf_path)?;
        println!(
            "Pre-warmed split routed experts ({:.2} MiB RAM-resident) in {:.2?}",
            warmed as f64 / (1024.0 * 1024.0),
            t0.elapsed()
        );
        return Ok(());
    }
    let gguf = GgufFile::open(gguf_path)?;
    let (warmed_bytes, fitted) = gguf.prewarm_routed_experts()?;
    if fitted {
        println!(
            "Pre-warmed routed experts ({:.2} MiB RAM-resident) in {:.2?}",
            warmed_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed()
        );
    } else {
        println!("Skipped routed expert prewarm (model exceeds 84% of physical RAM)");
    }
    Ok(())
}

fn run_optimize_gguf(args: &[String]) -> io::Result<()> {
    let mut base_path = PathBuf::from(
        "/home/xmitsu/programming/rust/llmrunner/models/Qwen4-35B-A3B-TurboIQ.gguf",
    );
    let mut shard0 = PathBuf::from(
        "/home/xmitsu/.ollama/models/blobs/.ollama-split-f3d91084bd1a-2968385440/model-00001-of-00002.gguf",
    );
    let mut shard1 = PathBuf::from(
        "/home/xmitsu/.ollama/models/blobs/.ollama-split-f3d91084bd1a-2968385440/model-00002-of-00002.gguf",
    );
    let mut out_path = PathBuf::from(
        "/home/xmitsu/programming/rust/llmrunner/models/Qwen4-35B-A3B-MaxIQ.gguf",
    );

    let mut preset_maxiq = false;
    let mut positional = Vec::new();
    let mut upgrade_layers = Vec::new();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                if let Some(p) = args.get(i + 1)
                    && p == "maxiq"
                {
                    preset_maxiq = true;
                }
                i += 2;
            }
            "--upgrade-layers" => {
                if let Some(list) = args.get(i + 1) {
                    for tok in list.split(',').filter(|s| !s.is_empty()) {
                        let blk: usize = tok.trim().parse().map_err(|e| {
                            io::Error::new(io::ErrorKind::InvalidInput, format!("Bad layer id {tok}: {e}"))
                        })?;
                        upgrade_layers.push(blk);
                    }
                }
                i += 2;
            }
            other => {
                positional.push(PathBuf::from(other));
                i += 1;
            }
        }
    }

    if let Some(p) = positional.first() {
        base_path = p.clone();
    }
    if let Some(p) = positional.get(1) {
        shard0 = p.clone();
    }
    if let Some(p) = positional.get(2) {
        shard1 = p.clone();
    }
    if let Some(p) = positional.get(3) {
        out_path = p.clone();
    }

    let mut overrides = HashMap::new();
    let mut plan = OptimizePlan::default();

    if preset_maxiq {
        // MaxIQ preset:
        // 1. Prune unused MTP layer blk.40 and drop 1-bit Q1_0 PLE (served at Q8_0 via --ple shard).
        // 2. Upgrade critical dense tensors from UD-Q8_K_XL (BF16/Q8_0):
        //    - shared experts & attn_output/k/v -> Q8_0
        //    - hc_* & attn_q -> Q5_K
        //    - attn_qkv_gate -> Q4_K (fast AVX-512 + smaller DRAM bandwidth)
        // 3. Routed MoE: blk.0/39 -> Q4_K, blk.1/38 down -> Q4_K, remaining -> Q2_K (all CPU_REPACK 8x8 capable & <12.4 GiB total).
        plan.drop_prefixes = vec!["blk.40.".to_string(), "per_layer_token_embd.weight".to_string()];
        plan.prune_layer_count = Some(40);
        plan.model_name_override = Some("Qwen4-35B-A3B-MaxIQ".to_string());

        for name in ["output_hc_up.weight", "output_hc_down.weight"] {
            overrides.insert(
                name.to_string(),
                TensorOverrideSpec {
                    target_type: GgmlType::Q5K,
                    source_gguf_index: 0,
                },
            );
        }

        for blk in 0..40usize {
            for proj in ["gate", "up", "down"] {
                overrides.insert(
                    format!("blk.{blk}.ffn_{proj}_shexp.weight"),
                    TensorOverrideSpec {
                        target_type: GgmlType::Q8_0,
                        source_gguf_index: 0,
                    },
                );
            }
            for hc in [
                "hc_attn_up.weight",
                "hc_ffn_up.weight",
                "hc_attn_down_inject.weight",
                "hc_ffn_down_inject.weight",
            ] {
                overrides.insert(
                    format!("blk.{blk}.{hc}"),
                    TensorOverrideSpec {
                        target_type: GgmlType::Q5K,
                        source_gguf_index: 0,
                    },
                );
            }
            if blk % 4 == 3 {
                for attn in ["attn_output.weight", "attn_k.weight", "attn_v.weight"] {
                    overrides.insert(
                        format!("blk.{blk}.{attn}"),
                        TensorOverrideSpec {
                            target_type: GgmlType::Q8_0,
                            source_gguf_index: 0,
                        },
                    );
                }
                overrides.insert(
                    format!("blk.{blk}.attn_q.weight"),
                    TensorOverrideSpec {
                        target_type: GgmlType::Q5K,
                        source_gguf_index: 0,
                    },
                );
            } else {
                overrides.insert(
                    format!("blk.{blk}.attn_qkv_gate.weight"),
                    TensorOverrideSpec {
                        target_type: GgmlType::Q4K,
                        source_gguf_index: 0,
                    },
                );
            }

            for proj in ["gate", "up", "down"] {
                let target_type = if blk == 0 || blk == 39 || ((blk == 1 || blk == 38) && proj == "down") {
                    GgmlType::Q4K
                } else {
                    GgmlType::Q2K
                };
                overrides.insert(
                    format!("blk.{blk}.ffn_{proj}_exps.weight"),
                    TensorOverrideSpec {
                        target_type,
                        source_gguf_index: 0,
                    },
                );
            }
        }
    } else {
        overrides.insert(
            "per_layer_token_embd.weight".to_string(),
            TensorOverrideSpec {
                target_type: GgmlType::Q1_0,
                source_gguf_index: 1,
            },
        );
        for blk in upgrade_layers {
            for proj in ["gate", "up"] {
                overrides.insert(
                    format!("blk.{blk}.ffn_{proj}_exps.weight"),
                    TensorOverrideSpec {
                        target_type: GgmlType::Q3K,
                        source_gguf_index: 0,
                    },
                );
            }
        }
    }

    println!(
        "Optimizing GGUF -> {} (re-quantizing {} tensor(s) across 8 threads, prune_layers={:?})...",
        out_path.display(),
        overrides.len(),
        plan.prune_layer_count
    );
    let t0 = Instant::now();
    let summary = optimize_gguf_with_plan(
        &base_path,
        &[shard0, shard1],
        &overrides,
        &plan,
        &out_path,
        8,
    )?;
    println!(
        "Done in {:.2?} | tensors={} | requantized={} | {:.2} GiB -> {:.2} GiB",
        t0.elapsed(),
        summary.total_tensors,
        summary.requantized_tensors,
        summary.original_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        summary.output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("qwen4-bench")
        || args.get(1).map(|s| s.as_str()) == Some("deepseek-bench")
    {
        let default_blob = PathBuf::from(
            "/home/xin/programming/rust/llmrunner/model/DeepSeek-V4.1-Flash-1017-abliterated-00001-of-00007.gguf",
        );
        let path = args.get(2).map(PathBuf::from).unwrap_or(default_blob);
        return run_qwen4_experiment(&path);
    }
    if args.get(1).map(|s| s.as_str()) == Some("serve") {
        let listen = args.get(2).map(String::as_str).unwrap_or("127.0.0.1:8099");
        let upstream = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:8199");
        println!("LLMRunner Adaptive Chain-of-Draft Proxy: http://{listen} -> {upstream}");
        return run_adaptive_proxy(listen, upstream);
    }
    if args.get(1).map(|s| s.as_str()) == Some("prewarm") {
        let default_gguf = PathBuf::from(
            "/home/xin/programming/rust/llmrunner/model/DeepSeek-V4.1-Flash-1017-abliterated-00001-of-00007.gguf",
        );
        let gguf_path = args.get(2).map(PathBuf::from).unwrap_or(default_gguf);
        let plan_path = args.get(3).map(PathBuf::from);
        return run_prewarm(&gguf_path, plan_path.as_deref());
    }
    if args.get(1).map(|s| s.as_str()) == Some("prewarm-exps") {
        let default_gguf = PathBuf::from(
            "/home/xin/programming/rust/llmrunner/model/DeepSeek-V4.1-Flash-1017-abliterated-00001-of-00007.gguf",
        );
        let gguf_path = args.get(2).map(PathBuf::from).unwrap_or(default_gguf);
        return run_prewarm_exps(&gguf_path);
    }
    if args.get(1).map(|s| s.as_str()) == Some("optimize-gguf") {
        return run_optimize_gguf(&args);
    }

    let num_layers = 32;
    let dim = 4096;
    let rank = 8;
    let tokens = 10;

    let img_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("llmrunner_demo.lba"));

    println!("=== LLMRunner: 1-Core / 512MB Extreme Inference Engine ===");
    println!(
        "Packing {num_layers} layers (dim={dim}, LoRA rank={rank}) into LBA image: {}",
        img_path.display()
    );

    let (layers, raw_bytes) = pack_synthetic_lba_image(&img_path, num_layers, dim, rank)?;
    let zvc_total: usize = layers.iter().map(|l| l.compressed_bytes).sum();
    let lora_ram_total: usize = layers.iter().map(|l| l.lora.ram_bytes()).sum();

    println!(
        "ZVC Compression: {} bytes -> {} bytes ({:.1}% of ternary, lossless)",
        raw_bytes,
        zvc_total,
        (zvc_total as f64 / raw_bytes as f64) * 100.0
    );
    println!("Pinned FP16 LoRA RAM footprint: {} KB", lora_ram_total / 1024);

    let mut engine = RawBlockEngine::open(&img_path, 8 * 1024 * 1024)?;
    println!(
        "Engine ready | HugePages (2MB): {} | THP(2MB): {} | mlock: {} | O_DIRECT: {}",
        engine.is_hugepage(),
        engine.is_thp(),
        engine.is_locked(),
        engine.is_o_direct()
    );
    #[cfg(target_arch = "x86_64")]
    println!(
        "CPU SIMD (no-GPU laptop): AVX512F={} | AVX2={} | BMI2={} | FMA={} | F16C={}",
        is_x86_feature_detected!("avx512f"),
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("bmi2"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("f16c")
    );

    let mut hidden_seq = vec![0.1f32; dim];
    hidden_seq[42] = 64.0;
    let mut hidden_pipe = hidden_seq.clone();
    let mut hidden_uring = hidden_seq.clone();

    let start_seq = Instant::now();
    let mut last_seq = None;
    for _ in 0..tokens {
        last_seq = Some(forward_accurate_fast(&mut engine, &layers, &mut hidden_seq, 6, 0.35)?);
    }
    let elapsed_seq = start_seq.elapsed();

    let start_pipe = Instant::now();
    let mut runner = PipelinedRunner::new(&engine)?;
    let mut last_pipe = None;
    for _ in 0..tokens {
        last_pipe = Some(runner.forward(&mut engine, &layers, &mut hidden_pipe, 6, 0.35)?);
    }
    let elapsed_pipe = start_pipe.elapsed();

    let start_uring = Instant::now();
    let mut uring_runner = IoUringRunner::new();
    let mut last_uring = None;
    for _ in 0..tokens {
        last_uring = Some(uring_runner.forward(&mut engine, &layers, &mut hidden_uring, 6, 0.35, false)?);
    }
    let elapsed_uring = start_uring.elapsed();

    if let Some(stats) = last_seq {
        println!(
            "[1-Core Seq]      dola={:.4} | SSD/tok={} KB | {tokens} tok in {:.2?} ({:.1} tok/s)",
            stats.dola_logit,
            stats.ssd_bytes_read / 1024,
            elapsed_seq,
            tokens as f64 / elapsed_seq.as_secs_f64()
        );
    }
    if let Some(stats) = last_pipe {
        println!(
            "[Zero-Spawn Pipe] dola={:.4} | SSD/tok={} KB | {tokens} tok in {:.2?} ({:.1} tok/s)",
            stats.dola_logit,
            stats.ssd_bytes_read / 1024,
            elapsed_pipe,
            tokens as f64 / elapsed_pipe.as_secs_f64()
        );
    }
    if let Some(stats) = last_uring {
        println!(
            "[IoUringPersist]  dola={:.4} | SSD/tok={} KB | {tokens} tok in {:.2?} ({:.1} tok/s)",
            stats.dola_logit,
            stats.ssd_bytes_read / 1024,
            elapsed_uring,
            tokens as f64 / elapsed_uring.as_secs_f64()
        );
    }

    if args.get(1).is_none() {
        let _ = std::fs::remove_file(&img_path);
    }

    Ok(())
}
