#pragma once

#include "common-context.cuh"

// Q8_0 mat-vec specialised for sm_60 (GP100): expands int8 weights to half2 with LOP3/PRMT
// magic constants and accumulates with full-rate HFMA2, avoiding the DP4A emulation that the
// generic mmvq path falls back to on Pascal GP100.
// Env kill-switches: GGML_CUDA_MMVQ_A16 (default 1 on sm_60, 0 disables),
//   GGML_CUDA_MMVQ_A16_NW1 (default 1, dispatches nwarps=1 rb4 / rb4-2w kernels on sm_60).
bool ggml_cuda_mul_mat_vec_q8_0_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q8_0_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);

// Q4_0 mat-vec specialised for sm_60 (GP100), sharing the same HFMA2 activation quantizer & cache.
// Env kill-switches: GGML_CUDA_MMVQ_Q4_0_A16 (default 1 on sm_60, 0 disables),
//   GGML_CUDA_A16_Q4_RB4_LARGE (default 0, dispatches nw=1 rb=4 for large Q4_0 outputs).
bool ggml_cuda_mul_mat_vec_q4_0_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q4_0_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);

// Q4_0 HFMA2 mat-vec with fused [softcap ->] relu -> sqr epilogue on sm_60.
// Env kill-switch: GGML_CUDA_A16_Q4_RELU_SQR (default 1, 0 disables).
bool ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        float inv_limit, float limit);

// Q5_0 mat-vec specialised for sm_60 (GP100), sharing the same HFMA2 activation quantizer & cache.
// Env kill-switch: GGML_CUDA_MMVQ_Q5_0_A16 (default 1 on sm_60, 0 disables).
bool ggml_cuda_mul_mat_vec_q5_0_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q5_0_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);

// Q5_0 HFMA2 mat-vec with fused [softcap ->] relu -> sqr epilogue on sm_60.
// Env kill-switches: GGML_CUDA_A16_Q5_RELU_SQR (default 1, 0 disables),
//   GGML_CUDA_A16_Q5_INLINE_X (default 0, 1 enables inline x quantization for ne00 <= 768, ne11 <= 4),
//   GGML_CUDA_A16_Q5_SUBWARP (default 1, 0 disables sub-warp Q5_0 GEMV for K in {256,640,704,768}, ne11 in 1..8),
//   GGML_CUDA_A16_PRODUCER_FUSE (default 1, 0 disables producer-side a16_cache fusion).
bool ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        float inv_limit, float limit);

struct ggml_cuda_a16_dst {
    half2 * aq  = nullptr;
    half2 * ads = nullptr;
};

// Producer-side a16_cache reservation (never calls cudaMalloc or cudaStreamIsCapturing).
// Returns true iff GGML_CUDA_A16_PRODUCER_FUSE and GGML_CUDA_MMVQ_A16_CACHE are enabled on sm_60,
// stream 0 matches, inputs are valid F32 [ne00, ne11] with stride s11, and ctx.a16_cache_mem is
// already pre-allocated large enough. When src1 == nullptr, installs a non-null data-key sentinel
// so consumers match on (data, src1_bytes, stream, aq_size, ads_size, nblocks, ne11, 1, s11, 0).
bool ggml_cuda_a16_producer_fuse_enabled();
bool ggml_cuda_a16_cache_try_reserve(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1, const void * data,
        int64_t ne00, int64_t ne11, int64_t s11,
        half2 * & aq_out, half2 * & ads_out);

// Consumes the thread-local flag set when a fused producer successfully reserved ctx.a16_cache.
// Allows ggml-cuda.cu to avoid immediately invalidating the freshly populated a16_cache entry.
bool ggml_cuda_a16_cache_take_produced(ggml_backend_cuda_context & ctx);

// Bit-exact core of quantize_a16_block<*, 8, 4> operating on 4 F32 elements already in registers.
// Expects 8 consecutive lanes per 32-element block (l = 0..7, gmask = 0xFFu << (lane & ~7)).
static __device__ __forceinline__ void ggml_cuda_a16_quantize_reg4(
        float v0, float v1, float v2, float v3,
        half2 * __restrict__ aq_row, half2 * __restrict__ ads_row,
        const int ib, const int l, const unsigned int gmask) {
#if defined(FP16_AVAILABLE)
    float amax = 0.0f;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
#pragma unroll
    for (int s = 4; s > 0; s >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, s, 8));
    }

    const float id = amax > 0.0f ? 1.0f / amax : 0.0f;

    float sum = 0.0f;
    v0 *= id; sum += v0;
    v1 *= id; sum += v1;
    v2 *= id; sum += v2;
    v3 *= id; sum += v3;
#pragma unroll
    for (int s = 4; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(gmask, sum, s, 8);
    }

    if (l == 0) {
        ads_row[ib] = make_half2(__float2half(amax), __float2half(sum));
    }

    const int off   = l >= 4 ? 1 : 0;
    const int kbase = l & 3;

    half2 * qs = aq_row + ib * 16;
    qs[4 * kbase + 0 + off] = make_half2(__float2half(v0), __float2half(v2));
    qs[4 * kbase + 2 + off] = make_half2(__float2half(v1), __float2half(v3));
#else
    GGML_UNUSED_VARS(v0, v1, v2, v3, aq_row, ads_row, ib, l, gmask);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Q8_0 tiny-M (1 <= ne01 <= 16) matmul specialised for sm_60 (GP100) prefill & decode.
// Env kill-switch: GGML_CUDA_SM60_Q8_SMALL_M (default 1 on sm_60, 0 disables).
bool ggml_cuda_mul_mat_q8_small_m_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_q8_small_m_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);

// Fused dual small-M (1 <= ne01 <= 16 each) Q8_0 prefill matmul (ne11 >= 16) sharing x for sm_60.
// Env kill-switch: GGML_CUDA_FN_DUAL_MM_Q8_0_SMALL_M_PREFILL (default 1 on sm_60, 0 disables).
bool ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60_supported(
        const ggml_tensor * mm0, const ggml_tensor * mm1, int cc);

void ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm0, const ggml_tensor * mm1,
        ggml_tensor * dst0, ggml_tensor * dst1);

// Fused multi (2..4) same-input Q5_0/F16 (ne11 <= 8) or Q4_0/F16 (ne11 <= 4) HFMA2 decode mat-vec for sm_60.
// Env kill-switches: GGML_CUDA_FN_MULTI_MM_DECODE (default 1 on sm_60, 0 disables),
//   GGML_CUDA_A16_MULTI_Q4 (default 1 on sm_60, 0 disables Q4_0/F16 multi-MM fusion),
//   GGML_CUDA_MULTI_MM_F16_SM60 (default 1 on sm_60, 0 falls back to a16 mixed kernel for all-F16 groups).
bool ggml_cuda_mul_mat_vec_q5_0_a16_multi_supported(
        const ggml_tensor * const * mms, int k, int cc);

void ggml_cuda_mul_mat_vec_q5_0_a16_multi(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * mms, int k);

// Fast sm_60 Q8_0 decode GEMV (direct F32 activations, aligned int weight loads + magic-float int8->F32,
// no quantize_row_q8_1 or quantize_a16 launch).
// Env kill-switch: GGML_CUDA_A16_Q8_SM60 (default 1 on sm_60, 0 disables).
bool ggml_cuda_dual_mm_q8_0_decode_sm60_supported(
        const ggml_tensor * mm_a, const ggml_tensor * mm_b, int cc);

void ggml_cuda_op_dual_mm_q8_0_decode_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * mm_b,
        ggml_tensor * dst_a, ggml_tensor * dst_b);

// Fused Q5_0 HFMA2 decode mat-vec + CONCAT(prefix, mm_out, dim=0) -> dst for sm_60 (ne11 <= 8).
// Env kill-switch: GGML_CUDA_FN_Q5_CONCAT (default 1 on sm_60, 0 disables).
bool ggml_cuda_mul_mat_vec_q5_0_a16_concat_supported(
        const ggml_tensor * mm, const ggml_tensor * prefix, const ggml_tensor * comb, int cc);

void ggml_cuda_mul_mat_vec_q5_0_a16_concat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * prefix, ggml_tensor * comb);

// Fast multi-row Q5_K HFMA2 mat-vec for sm_60 (reuses ctx.a16_cache aq/ads across ncols_dst=1..8).
// Env kill-switch: GGML_CUDA_Q5_K_A16=0 disables.
bool ggml_cuda_mul_mat_vec_q5_K_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q5_K_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
