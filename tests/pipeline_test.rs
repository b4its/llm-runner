use std::ffi::CString;
use std::fs::File;
use std::io::Write;

use llmrunner::arena::LBA_ALIGN;
use llmrunner::{
    Fp16LoraPatch, IoUringRunner, LayerPatch, PipelinedRunner, RawBlockEngine,
    forward_accurate_fast, forward_accurate_pipelined, forward_io_uring, rust_apply_lora_patch,
    rust_fwht_inplace, sc_engine_create, sc_engine_destroy, sc_eval_ternary_expert, zvc_encode,
};

#[test]
fn end_to_end_ffi_and_pipeline() {
    let dim = 256;
    let rank = 8;
    let num_layers = 8;

    let tmp_path = std::env::temp_dir().join("llmrunner_integration_test.lba");
    let mut file = File::create(&tmp_path).unwrap();
    let mut layers = Vec::new();
    let mut offset = 0u64;

    for l in 0..num_layers {
        let weights: Vec<i8> = (0..dim)
            .map(|i| if (i + l) % 3 == 0 { 1 } else if (i + l) % 5 == 0 { -1 } else { 0 })
            .collect();
        let compressed = zvc_encode(&weights);
        let padded_len = (compressed.len() + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);
        let mut buf = vec![0u8; padded_len];
        buf[..compressed.len()].copy_from_slice(&compressed);
        file.write_all(&buf).unwrap();

        layers.push(LayerPatch {
            lba_offset: offset,
            compressed_bytes: compressed.len(),
            scale: 0.1,
            lora: Fp16LoraPatch::new(dim, rank, &vec![0.01; dim * rank], &vec![0.01; rank * dim]),
        });
        offset += padded_len as u64;
    }
    file.sync_all().unwrap();

    // Test Rust sequential & pipelined pipelines match identically
    let mut engine = RawBlockEngine::open(&tmp_path, 4 * 1024 * 1024).unwrap();
    let mut hidden_seq = vec![1.0f32; dim];
    hidden_seq[0] = 32.0; // outlier
    let mut hidden_pipe = hidden_seq.clone();

    let mut hidden_zero_spawn = vec![1.0f32; dim];
    hidden_zero_spawn[0] = 32.0;

    let stats_seq = forward_accurate_fast(&mut engine, &layers, &mut hidden_seq, 6, 0.3).unwrap();
    let stats_pipe =
        forward_accurate_pipelined(&mut engine, &layers, &mut hidden_pipe, 6, 0.3).unwrap();
    let mut runner = PipelinedRunner::new(&engine).unwrap();
    let stats_zero_spawn = runner
        .forward(&mut engine, &layers, &mut hidden_zero_spawn, 6, 0.3)
        .unwrap();

    let mut hidden_uring = vec![1.0f32; dim];
    hidden_uring[0] = 32.0;
    let stats_uring =
        forward_io_uring(&mut engine, &layers, &mut hidden_uring, 6, 0.3, false).unwrap();

    let mut hidden_uring_vnni = vec![1.0f32; dim];
    hidden_uring_vnni[0] = 32.0;
    let stats_uring_vnni =
        forward_io_uring(&mut engine, &layers, &mut hidden_uring_vnni, 6, 0.3, true).unwrap();

    let mut hidden_uring_persist = vec![1.0f32; dim];
    hidden_uring_persist[0] = 32.0;
    let mut uring_runner = IoUringRunner::new();
    let stats_uring_persist = uring_runner
        .forward(&mut engine, &layers, &mut hidden_uring_persist, 6, 0.3, false)
        .unwrap();

    assert!(stats_seq.ssd_bytes_read > 0);
    assert_eq!(stats_seq.ssd_bytes_read, stats_pipe.ssd_bytes_read);
    assert_eq!(stats_seq.ssd_bytes_read, stats_zero_spawn.ssd_bytes_read);
    assert_eq!(stats_seq.ssd_bytes_read, stats_uring.ssd_bytes_read);
    assert_eq!(stats_seq.ssd_bytes_read, stats_uring_persist.ssd_bytes_read);
    assert!((stats_seq.dola_logit - stats_pipe.dola_logit).abs() < 1e-5);
    assert!((stats_seq.dola_logit - stats_zero_spawn.dola_logit).abs() < 1e-5);
    assert!((stats_seq.dola_logit - stats_uring.dola_logit).abs() < 1e-5);
    assert!((stats_seq.dola_logit - stats_uring_persist.dola_logit).abs() < 1e-5);
    assert!(stats_uring_vnni.dola_logit.is_finite());

    // Test C-ABI FFI functions
    let c_path = CString::new(tmp_path.to_str().unwrap()).unwrap();
    unsafe {
        let ffi_eng = sc_engine_create(c_path.as_ptr(), 4 * 1024 * 1024);
        assert!(!ffi_eng.is_null());

        let mut ffi_hidden = vec![1.0f32; dim];
        rust_fwht_inplace(ffi_hidden.as_mut_ptr(), dim);
        let score = sc_eval_ternary_expert(
            ffi_eng,
            0,
            layers[0].lba_offset,
            layers[0].compressed_bytes,
            layers[0].scale,
            ffi_hidden.as_ptr(),
            dim,
        );
        assert!(score.is_finite());

        rust_fwht_inplace(ffi_hidden.as_mut_ptr(), dim);
        let a = vec![0.01f32; dim * rank];
        let b = vec![0.01f32; rank * dim];
        rust_apply_lora_patch(ffi_hidden.as_mut_ptr(), a.as_ptr(), b.as_ptr(), dim, rank);

        sc_engine_destroy(ffi_eng);
    }
    let _ = std::fs::remove_file(&tmp_path);
}
