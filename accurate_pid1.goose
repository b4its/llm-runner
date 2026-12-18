extern "C" fn rust_fwht_inplace(vec_ptr: *f32, len: usize)
extern "C" fn rust_apply_lora_patch(
    hidden: *f32,
    lora_a: *f32,
    lora_b: *f32,
    dim: usize,
    rank: usize
)
extern "C" fn sc_eval_ternary_expert(
    engine: *void,
    slot_id: usize,
    offset: u64,
    byte_len: usize,
    scale: f32,
    activations: *f32,
    dim: usize
) -> f32

struct LayerPatch:
    lba_offset: u64
    compressed_bytes: usize
    scale: f32
    lora_a: [f32]
    lora_b: [f32]

// Satu siklus token dengan FWHT Incoherence + LoRA Recovery + DoLa Contrastive Logits
fn forward_accurate_fast(
    engine: *void,
    layers: [LayerPatch],
    hidden: mut [f32],
    dola_alpha: f32
) -> f32:
    let dim = hidden.len()
    let early_exit_logit: f32 = 0.0
    let final_logit: f32 = 0.0

    for i in 0..layers.len():
        // 1. Rotasi Hadamard in-place (hilangkan outlier sebelum dot-product terner)
        rust_fwht_inplace(hidden.ptr(), dim)

        // 2. Baca blok terkompresi ZVC dari partisi mentah NVMe ke slot ping-pong
        let slot = i % 2
        let layer = layers[i]
        let raw_score = sc_eval_ternary_expert(
            engine,
            slot,
            layer.lba_offset,
            layer.compressed_bytes,
            layer.scale,
            hidden.ptr(),
            dim
        )

        // 3. Kembalikan ruang vektor & suntikkan koreksi LoRA Rank-8 di RAM (0 baca SSD)
        rust_fwht_inplace(hidden.ptr(), dim)
        rust_apply_lora_patch(
            hidden.ptr(),
            layer.lora_a.ptr(),
            layer.lora_b.ptr(),
            dim,
            8
        )

        final_logit += raw_score
        if i == 6:
            early_exit_logit = final_logit

    // 4. DoLa Contrastive Decoding: kurangi bias lapisan dangkal untuk cegah halusinasi
    return final_logit - (dola_alpha * early_exit_logit)
