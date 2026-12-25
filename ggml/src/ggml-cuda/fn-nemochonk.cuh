#pragma once

#include "common-context.cuh"

// Native Planar Dense Engine for Pascal GP100 (sm_60) targeting NemoChonk-Nano-95B-A7B (TP=6)
// and MTP-64k (TP=1): in-place planar weight layouts (P5/Q5_0, P8/Q8_0, P4/Q4_0) plus native
// F16 segments (Q=16, zero repack) with HFMA2 mat-vec kernels for T = 1..FN_MAX_T tokens and
// arbitrary output rows >= 1.
//
// Env kill-switches (all default 1 on sm_60, 0 disables):
//   GGML_CUDA_FN                   - master switch for all planar repacking & dispatch
//   GGML_CUDA_FN_F16               - native F16 (Q=16) weight segments
//   GGML_CUDA_FN_MIXED             - mixed-width multi-segment launches (Q=58/56/9)
//   GGML_CUDA_FN_REORDER           - graph_optimize reordering of same-input MUL_MATs
//   GGML_CUDA_FN_ACT_PRODUCER_FUSE - fold fn_act fp32->fp16 quantization into hot producers

#define FN_MAX_T   8
#define FN_MAX_SEG 6

struct ggml_cuda_fn_act_dst {
    half *  X  = nullptr;
    float * xs = nullptr;
};

static __host__ __device__ __forceinline__ float ggml_cuda_fn_gain(const int n) {
    return 400.0f / (float) n;
}

enum ggml_cuda_fn_plane_kind {
    GGML_CUDA_FN_PLANE_P8 = 0, // Planar Q8_0 (34 B/blk: [QL: 32 B uint8][D: 2 B rel half] + rowscale)
    GGML_CUDA_FN_PLANE_P5 = 1, // Planar Q5_0 (22 B/blk: [QL: 16 B uint2][QH: 4 B uint16][D: 2 B rel half] + rowscale)
    GGML_CUDA_FN_PLANE_P4 = 2, // Planar Q4_0 (18 B/blk: [QL: 16 B uint2][D: 2 B rel half] + rowscale)
};

struct ggml_cuda_fn_nm_plane {
    float *                 rowscale = nullptr;
    ggml_cuda_fn_plane_kind kind     = GGML_CUDA_FN_PLANE_P8;
};

// Master kill-switch (GGML_CUDA_FN, default 1).
bool ggml_cuda_fn_nm_enabled();

// True iff tensor t's device memory has been repacked in-place into planar layout (P5 / P8 / P4).
bool ggml_cuda_fn_nm_planar(const ggml_tensor * t, ggml_cuda_fn_nm_plane * plane = nullptr);

// graph_optimize / pre-capture: pre-allocates ctx.fn_act[0..7] (6144 cols each, capture-safe)
// and repacks eligible Q5_0 / Q8_0 / Q4_0 MUL_MAT weight tensors in-place on ctx.device.
void ggml_cuda_fn_nm_planes_optimize(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph);

// Called when a device buffer [base, base + size) is freed: releases planar entries & rowscale buffers.
void ggml_cuda_fn_nm_planes_release(const void * base, size_t size);

// Activation cache management (called at graph_compute start/end and from ggml_cuda_invalidate_caches_for_node).
void ggml_cuda_fn_act_clear(ggml_backend_cuda_context & ctx);
void ggml_cuda_fn_act_invalidate(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes);
void ggml_cuda_fn_act_clear_just_produced(ggml_backend_cuda_context & ctx);

// Producer-side fn_act folding (GGML_CUDA_FN_ACT_PRODUCER_FUSE, default 1 when GGML_CUDA_FN=1).
// ggml_cuda_fn_act_try_reserve never calls cudaMalloc; succeeds only on sm_60 stream 0 when a pre-allocated
// ctx.fn_act slot fits [ne11 x ne00] and stamps the slot as just_produced until ggml_cuda_fn_act_clear_just_produced.
bool ggml_cuda_fn_act_producer_fuse_enabled();
bool ggml_cuda_fn_act_try_reserve(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src1,
        const void *                data,
        int64_t                     ne00,
        int64_t                     ne11,
        int64_t                     s11,
        half * &                    X_out,
        float * &                   xs_out);

// Dequantizes a planar tensor (P5 / P8 / P4) into contiguous F16 / BF16 / F32 for cuBLAS / prefill batches.
void ggml_cuda_fn_nm_dequantize(const ggml_tensor * src0, void * dst, ggml_type dst_type, cudaStream_t stream);

// Single MUL_MAT on planar (P5 / P8 / P4, n_vec <= 4*FN_MAX_T) or native F16 weights (n_vec <= FN_MAX_T).
bool ggml_cuda_fn_nm_mul_mat_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_fn_nm_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Multi-segment (2..FN_MAX_SEG=6) same-input MUL_MAT run (planar P5/P8/P4 and/or native F16, mixed widths),
// skipping intermediate view/reshape/permute/transpose/none no-ops between MUL_MAT nodes.
// _match returns total node span >= 2 covering cgraph->nodes[i .. i + span - 1] (0 if fewer than 2 MUL_MATs matched).
// _run executes all MUL_MAT nodes in nodes[0 .. n - 1] in one launch (skipping view/no-op entries); caller skips (span - 1) nodes.
int  ggml_cuda_fn_nm_mul_mat_run_match(const ggml_cgraph * cgraph, int i);
void ggml_cuda_fn_nm_mul_mat_run(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);

// graph_optimize: moves same-input planar/F16 MUL_MATs adjacent (up to FN_MAX_SEG=6),
// verifying no data hazards with intermediate nodes and preserving GLU / RELU_SQR / CONCAT fusions.
void ggml_cuda_fn_nm_reorder(ggml_cgraph * cgraph);

// Fused MUL_MAT + [SCALE(inv_limit) -> TANH -> SCALE(limit) ->] RELU -> SQR epilogue (replaces FUSED_MM_Q5/Q4_RELU_SQR).
// Pass inv_limit = 0.0f, limit = 0.0f when softcap is absent.
bool ggml_cuda_fn_mul_mat_relu_sqr_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_fn_mul_mat_relu_sqr(ggml_backend_cuda_context & ctx,
                                   const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                   float inv_limit, float limit);

// Fused MUL_MAT + CONCAT(prefix, mm, dim=0) -> comb in one launch (replaces FUSED_MM_Q5_CONCAT).
bool ggml_cuda_fn_mul_mat_concat_supported(const ggml_tensor * mm, const ggml_tensor * prefix, const ggml_tensor * comb);
void ggml_cuda_fn_mul_mat_concat(ggml_backend_cuda_context & ctx,
                                 const ggml_tensor * mm, const ggml_tensor * prefix, ggml_tensor * comb);
