#pragma once

#include "common.cuh"

// Fused K-quant (Q4_K / Q5_K / Q6_K) MoE decode engine for sm_60 (GP100):
//   1. ggml_cuda_fn_moe_kq_up:   fuses {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU(SWIGLU)} with in-kernel expert
//                                deduplication across the decode/verify window (n = 1..8), eliminating the
//                                generic DP4A-emulated mul_mat_vec_q_moe fallback on batched decode.
//   2. ggml_cuda_fn_moe_kq_mmid: 4-warp HFMA2 MUL_MAT_ID (down & standalone K-quant MoE, n = 1..8) with in-kernel
//                                expert deduplication, aligned 32-bit Q6_K loads, persistent nsuper == 1 row tiling,
//                                and FP32 per-block (amax, sum) activation records.
// Gated by GGML_CUDA_FN_MOE_KQ (default ON). Zero extra VRAM (reuses ctx.a16_cache_mem).

// W4-K4: Deduplicated unique-expert group for n = 2..8 MoE decode/verify windows (up to 8 pairs packed in 16 B).
struct alignas(16) fn_moe_kq_group {
    int32_t  e;        // expert id (-2 for empty, <0 for skip)
    uint32_t n_m;      // 1..8 active (token, slot) pairs sharing expert e
    uint32_t pairs_lo; // pairs 0..3 packed as 4 x uint8_t
    uint32_t pairs_hi; // pairs 4..7 packed as 4 x uint8_t
};

bool ggml_cuda_fn_moe_kq_enabled();
bool ggml_cuda_fn_moe_kq_dedup_enabled();
bool ggml_cuda_fn_moe_kq_batch_up_enabled();

bool ggml_cuda_fn_moe_kq_up_matches(
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu,
        int device, bool check_batch = true);

void ggml_cuda_fn_moe_kq_up(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);

bool ggml_cuda_fn_moe_kq_mmid_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst);

void ggml_cuda_fn_moe_kq_mmid(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst);
