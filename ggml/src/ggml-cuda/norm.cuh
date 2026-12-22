#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_pre_add(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               add_tensor,
                                         ggml_tensor *               dst,
                                         ggml_tensor *               mul_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// Fused ADD(a, b) -> RMS_NORM -> MUL(w) [+ optional a16_cache] on F32 ne0 in {768, 3072}, ne1 in 1..8.
// When write_add is true, also writes a + b to add_dst (safe when add_dst aliases a or b exactly).
void ggml_cuda_op_add_rms_norm_mul_a16(ggml_backend_cuda_context & ctx,
                                       ggml_tensor *               add_dst,
                                       const ggml_tensor *         rms_norm,
                                       ggml_tensor *               mul_dst,
                                       bool                        write_add);

// Fused dual F32 RMS_NORM + MUL (each half ne0 == 3072) + CONCAT(dim=0) -> [6144, T] [+ optional a16_cache].
void ggml_cuda_op_dual_rms_norm_mul_concat_a16(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         e_rms,
                                               const ggml_tensor *         e_mul,
                                               const ggml_tensor *         h_rms,
                                               const ggml_tensor *         h_mul,
                                               ggml_tensor *               comb_dst);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
