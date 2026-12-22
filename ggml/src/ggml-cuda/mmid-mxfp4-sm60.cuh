#pragma once

#include "common-context.cuh"

// GP100 (sm_60) HFMA2 MXFP4 MUL_MAT_ID dispatch:
//   - Decode GEMV (dst->ne[2] <= 8, env GGML_CUDA_MMID_MXFP4_VEC_SM60, default 1)
//   - Prefill grouped GEMM (dst->ne[2] > 8, env GGML_CUDA_MMID_MXFP4_GEMM_SM60, default 1)
// Both paths are zero-sync (CUDA graph capturable) and leave weights untouched.
bool ggml_cuda_mmid_mxfp4_sm60_supported(
    const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, const ggml_tensor * dst);

void ggml_cuda_mmid_mxfp4_sm60(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst);

// Fused MXFP4 MUL_MAT_ID + [SCALE(1/limit) -> TANH -> SCALE(limit) ->] RELU -> SQR epilogue.
// Env kill-switch: GGML_CUDA_MMID16_RELU_SQR (default 1, 0 disables).
// When scale_in/scale_out are non-null, validates exact softcap parameters (s_in > 0, s_out > 0, bias == 0).
// When both are null, fuses unclamped max(x, 0)^2.
bool ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(
    const ggml_tensor * mm,
    const ggml_tensor * out,
    const ggml_tensor * scale_in  = nullptr,
    const ggml_tensor * scale_out = nullptr);

void ggml_cuda_mmid_mxfp4_sm60_relu_sqr(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm,
    ggml_tensor * out,
    const ggml_tensor * scale_in  = nullptr,
    const ggml_tensor * scale_out = nullptr);
