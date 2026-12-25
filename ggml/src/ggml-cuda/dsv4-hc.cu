#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "fn-nemochonk.cuh"
#include "ggml-common.h"
#include "mmvq-f16-sm60.cuh"

static __device__ __forceinline__ uint2 hc_pack_fn_half4(const float4 v, const float s) {
#if defined(FP16_AVAILABLE)
    const half2 h0 = __halves2half2(__float2half_rn(v.x * s), __float2half_rn(v.y * s));
    const half2 h1 = __halves2half2(__float2half_rn(v.z * s), __float2half_rn(v.w * s));
    return make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1));
#else
    GGML_UNUSED_VARS(v, s);
    NO_DEVICE_CODE;
    return make_uint2(0, 0);
#endif
}


static constexpr int DSV4_HC = 4;

static bool dsv4_hc_vec4_enabled() {
    static const bool enabled = getenv("GGML_CUDA_DSV4_HC_VEC4") == nullptr ||
                                atoi(getenv("GGML_CUDA_DSV4_HC_VEC4")) != 0;
    return enabled;
}


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// blockIdx.y = token: no 64-bit division per element (the 1-D kernel below spent its time on them: 0.22 ms per
// call at 1536 tokens for 16 MB of output)
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre_2d(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;

    if (i0 >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// Coalesced float4 DSV4_HC_PRE for hc == 4 (W3-K6): 4x fewer memory transactions, warp-broadcast gates when !gated.
template <bool gated>
static __global__ void __launch_bounds__(128)
dsv4_hc_pre_vec4_f32(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const int64_t n4,
        const int64_t sx1_4,
        const int64_t sx2_4,
        const int64_t sw0,
        const int64_t sw1,
        const int64_t sw2_4,
        const int64_t sd1_4,
        const float   scale) {
    const int64_t i4   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it   = blockIdx.y;
    const int     lane = threadIdx.x & 31;

    float wg0 = 0.0f, wg1 = 0.0f, wg2 = 0.0f, wg3 = 0.0f;
    if constexpr (!gated) {
        const float wl = lane < 4 ? weights[lane * sw0 + it * sw1] : 0.0f;
        wg0 = __shfl_sync(0xffffffff, wl, 0);
        wg1 = __shfl_sync(0xffffffff, wl, 1);
        wg2 = __shfl_sync(0xffffffff, wl, 2);
        wg3 = __shfl_sync(0xffffffff, wl, 3);
    }

    if (i4 >= n4) {
        return;
    }

    const float4 * x_it = ((const float4 *) x) + it * sx2_4 + i4;
    const float4 x0 = __ldg(x_it + 0 * sx1_4);
    const float4 x1 = __ldg(x_it + 1 * sx1_4);
    const float4 x2 = __ldg(x_it + 2 * sx1_4);
    const float4 x3 = __ldg(x_it + 3 * sx1_4);

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (gated) {
        const int64_t sw1_4 = sw1 >> 2;
        const float4 * w_it = ((const float4 *) weights) + it * sw2_4 + i4;
        const float4 w0 = __ldg(w_it + 0 * sw1_4);
        const float4 w1 = __ldg(w_it + 1 * sw1_4);
        const float4 w2 = __ldg(w_it + 2 * sw1_4);
        const float4 w3 = __ldg(w_it + 3 * sw1_4);
        sum.x = x0.x / (1.0f + expf(-w0.x)) + x1.x / (1.0f + expf(-w1.x)) + x2.x / (1.0f + expf(-w2.x)) + x3.x / (1.0f + expf(-w3.x));
        sum.y = x0.y / (1.0f + expf(-w0.y)) + x1.y / (1.0f + expf(-w1.y)) + x2.y / (1.0f + expf(-w2.y)) + x3.y / (1.0f + expf(-w3.y));
        sum.z = x0.z / (1.0f + expf(-w0.z)) + x1.z / (1.0f + expf(-w1.z)) + x2.z / (1.0f + expf(-w2.z)) + x3.z / (1.0f + expf(-w3.z));
        sum.w = x0.w / (1.0f + expf(-w0.w)) + x1.w / (1.0f + expf(-w1.w)) + x2.w / (1.0f + expf(-w2.w)) + x3.w / (1.0f + expf(-w3.w));
    } else {
        sum.x = x0.x * wg0 + x1.x * wg1 + x2.x * wg2 + x3.x * wg3;
        sum.y = x0.y * wg0 + x1.y * wg1 + x2.y * wg2 + x3.y * wg3;
        sum.z = x0.z * wg0 + x1.z * wg1 + x2.z * wg2 + x3.z * wg3;
        sum.w = x0.w * wg0 + x1.w * wg1 + x2.w * wg2 + x3.w * wg3;
    }

    (((float4 *) dst) + it * sd1_4)[i4] = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
}

template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// blockIdx.y = destination stream, blockIdx.z = token: no 64-bit divisions per element (the 1-D kernel below spent
// ~280 instructions per element on three of them and ran at 146 GB/s: 0.97 ms per call at 1536 tokens, 4.6% of
// a prompt ubatch)
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post_3d(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i0   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t idst = blockIdx.y;
    const int64_t it   = blockIdx.z;

    if (i0 >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// Coalesced float4 DSV4_HC_POST for hc == 4, !has_comb (W3-K6):
// fuses idst = 0..3 into one thread so x is loaded once (9 streams vs 12, -25% HBM2 bytes) and warp-broadcasts p[0..3].
template <bool gated>
static __global__ void __launch_bounds__(128)
dsv4_hc_post_vec4_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__ dst,
        const int64_t n4,
        const int64_t sx1_4,
        const int64_t sr1_4,
        const int64_t sr2_4,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sd1_4,
        const int64_t sd2_4,
        const float   gate_scale_in,
        const float   gate_scale_out) {
    const int64_t i4   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it   = blockIdx.y;
    const int     lane = threadIdx.x & 31;

    float p_lane = 0.0f;
    if (lane < 4) {
        p_lane = post[lane * sp0 + it * sp1];
        if constexpr (gated) {
            p_lane = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p_lane))));
        }
    }
    const float p0 = __shfl_sync(0xffffffff, p_lane, 0);
    const float p1 = __shfl_sync(0xffffffff, p_lane, 1);
    const float p2 = __shfl_sync(0xffffffff, p_lane, 2);
    const float p3 = __shfl_sync(0xffffffff, p_lane, 3);

    if (i4 >= n4) {
        return;
    }

    const float4   xv   = __ldg((((const float4 *) x) + it * sx1_4) + i4);
    const float4 * r_it = ((const float4 *) residual) + it * sr2_4 + i4;
    const float4   r0   = __ldg(r_it + 0 * sr1_4);
    const float4   r1   = __ldg(r_it + 1 * sr1_4);
    const float4   r2   = __ldg(r_it + 2 * sr1_4);
    const float4   r3   = __ldg(r_it + 3 * sr1_4);

    float4 * d_it = ((float4 *) dst) + it * sd2_4 + i4;
    d_it[0 * sd1_4] = make_float4(xv.x * p0 + r0.x, xv.y * p0 + r0.y, xv.z * p0 + r0.z, xv.w * p0 + r0.w);
    d_it[1 * sd1_4] = make_float4(xv.x * p1 + r1.x, xv.y * p1 + r1.y, xv.z * p1 + r1.z, xv.w * p1 + r1.w);
    d_it[2 * sd1_4] = make_float4(xv.x * p2 + r2.x, xv.y * p2 + r2.y, xv.z * p2 + r2.z, xv.w * p2 + r2.w);
    d_it[3 * sd1_4] = make_float4(xv.x * p3 + r3.x, xv.y * p3 + r3.y, xv.z * p3 + r3.z, xv.w * p3 + r3.w);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

static bool dsv4_hc_vec4_enabled() {
    static const bool enabled = getenv("GGML_CUDA_DSV4_HC_VEC4") == nullptr ||
                                atoi(getenv("GGML_CUDA_DSV4_HC_VEC4")) != 0;
    return enabled;
}

static bool dsv4_hc_comb_warp_enabled() {
    static const bool enabled = getenv("GGML_CUDA_DSV4_HC_COMB_WARP") == nullptr ||
                                atoi(getenv("GGML_CUDA_DSV4_HC_COMB_WARP")) != 0;
    return enabled;
}

static bool dsv4_hc_rms_mm_enabled() {
    static const bool enabled = getenv("GGML_CUDA_DSV4_HC_RMS_MM") == nullptr ||
                                atoi(getenv("GGML_CUDA_DSV4_HC_RMS_MM")) != 0;
    return enabled;
}

// Warp-parallel 16-lane Sinkhorn for DSV4_HC == 4 (1 warp = 1 token, active lanes 0..15).
static __global__ void __launch_bounds__(32)
dsv4_hc_comb_f32_warp(
        const float * __restrict__ mixes,
        const float * __restrict__ scale,
        const float * __restrict__ base,
        float * __restrict__ dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    const int64_t it = blockIdx.x;
    const int lane = threadIdx.x;
    if (it >= n_tokens || lane >= 16) {
        return;
    }
    constexpr int comb_offset = 2*DSV4_HC;
    const int idst = lane & 3;
    const int isrc = lane >> 2;
    const unsigned mask = 0xFFFFu;

    const float scale_comb = __ldg(scale + 2*ss0);
    float c = __ldg(mixes + (comb_offset + lane)*sm0 + it*sm1) * scale_comb + __ldg(base + (comb_offset + lane)*sb0);

    // Row softmax over idst (lanes differing in bits 0, 1)
    float m = c;
    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
    float e = expf(c - m);
    float rs = e;
    rs += __shfl_xor_sync(mask, rs, 1);
    rs += __shfl_xor_sync(mask, rs, 2);
    c = e * (1.0f / rs) + eps;

    // Initial col norm over isrc (lanes differing in bits 2, 3)
    float cs = c;
    cs += __shfl_xor_sync(mask, cs, 4);
    cs += __shfl_xor_sync(mask, cs, 8);
    c *= 1.0f / (cs + eps);

    for (int32_t i = 1; i < n_iter; ++i) {
        float rsum = c;
        rsum += __shfl_xor_sync(mask, rsum, 1);
        rsum += __shfl_xor_sync(mask, rsum, 2);
        c *= 1.0f / (rsum + eps);

        float csum = c;
        csum += __shfl_xor_sync(mask, csum, 4);
        csum += __shfl_xor_sync(mask, csum, 8);
        c *= 1.0f / (csum + eps);
    }

    dst[idst*sd0 + isrc*sd1 + it*sd2] = c;
}

// Coalesced float4 DSV4_HC_PRE for hc == 4, F32, !gated.
template <bool affine>
static __global__ void __launch_bounds__(128)
dsv4_hc_pre_vec4_f32(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const int64_t n4,
        const int64_t sx1_4,
        const int64_t sx2_4,
        const int64_t sw0,
        const int64_t sw1,
        const int64_t sd1_4,
        const float   scale,
        const float * __restrict__ w_scale_in,
        const float * __restrict__ w_base,
        const float   w_scale_out,
        const float   w_bias_out) {
    const int64_t i4   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it   = blockIdx.y;
    const int     lane = threadIdx.x & 31;

    float wl = 0.0f;
    if (lane < 4) {
        if constexpr (affine) {
            const float v = __ldg(weights + lane * sw0 + it * sw1) * __ldg(w_scale_in) + __ldg(w_base + lane);
            wl = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wl = __ldg(weights + lane * sw0 + it * sw1);
        }
    }
    const float wg0 = __shfl_sync(0xffffffff, wl, 0);
    const float wg1 = __shfl_sync(0xffffffff, wl, 1);
    const float wg2 = __shfl_sync(0xffffffff, wl, 2);
    const float wg3 = __shfl_sync(0xffffffff, wl, 3);

    if (i4 >= n4) {
        return;
    }

    const float4 * x_it = ((const float4 *) x) + it * sx2_4 + i4;
    const float4 x0 = __ldg(x_it + 0 * sx1_4);
    const float4 x1 = __ldg(x_it + 1 * sx1_4);
    const float4 x2 = __ldg(x_it + 2 * sx1_4);
    const float4 x3 = __ldg(x_it + 3 * sx1_4);

    float4 sum;
    sum.x = scale * (x0.x * wg0 + x1.x * wg1 + x2.x * wg2 + x3.x * wg3);
    sum.y = scale * (x0.y * wg0 + x1.y * wg1 + x2.y * wg2 + x3.y * wg3);
    sum.z = scale * (x0.z * wg0 + x1.z * wg1 + x2.z * wg2 + x3.z * wg3);
    sum.w = scale * (x0.w * wg0 + x1.w * wg1 + x2.w * wg2 + x3.w * wg3);

    (((float4 *) dst) + it * sd1_4)[i4] = sum;
}

// Coalesced float4 DSV4_HC_POST for hc == 4, F32.
template <bool has_comb, bool gated>
static __global__ void __launch_bounds__(128)
dsv4_hc_post_vec4_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        float * __restrict__ dst,
        const int64_t n4,
        const int64_t sx1_4,
        const int64_t sr1_4,
        const int64_t sr2_4,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sc0,
        const int64_t sc1,
        const int64_t sc2,
        const int64_t sd1_4,
        const int64_t sd2_4,
        const float   gate_scale_in,
        const float   gate_scale_out) {
    const int64_t i4   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it   = blockIdx.y;
    const int     lane = threadIdx.x & 31;

    float p_l = 0.0f;
    if (lane < 4) {
        float p = __ldg(post + lane * sp0 + it * sp1);
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        p_l = p;
    }
    const float p0 = __shfl_sync(0xffffffff, p_l, 0);
    const float p1 = __shfl_sync(0xffffffff, p_l, 1);
    const float p2 = __shfl_sync(0xffffffff, p_l, 2);
    const float p3 = __shfl_sync(0xffffffff, p_l, 3);

    float c_all[16];
    if constexpr (has_comb) {
        float cl = 0.0f;
        if (lane < 16) {
            const int idst = lane & 3;
            const int isrc = lane >> 2;
            cl = __ldg(comb + idst * sc0 + isrc * sc1 + it * sc2);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            c_all[k] = __shfl_sync(0xffffffff, cl, k);
        }
    }

    if (i4 >= n4) {
        return;
    }

    const float4 xv = __ldg(((const float4 *) x) + it * sx1_4 + i4);
    const float4 * r_it = ((const float4 *) residual) + it * sr2_4 + i4;
    const float4 r0 = __ldg(r_it + 0 * sr1_4);
    const float4 r1 = __ldg(r_it + 1 * sr1_4);
    const float4 r2 = __ldg(r_it + 2 * sr1_4);
    const float4 r3 = __ldg(r_it + 3 * sr1_4);

    float4 * d_it = ((float4 *) dst) + it * sd2_4 + i4;
    const float ps[4] = { p0, p1, p2, p3 };
    const float4 rs[4] = { r0, r1, r2, r3 };
#pragma unroll
    for (int idst = 0; idst < 4; ++idst) {
        float4 o;
        if constexpr (has_comb) {
            const float c0 = c_all[idst + 0];
            const float c1 = c_all[idst + 4];
            const float c2 = c_all[idst + 8];
            const float c3 = c_all[idst + 12];
            const float p  = ps[idst];
            o.x = xv.x * p + r0.x * c0 + r1.x * c1 + r2.x * c2 + r3.x * c3;
            o.y = xv.y * p + r0.y * c0 + r1.y * c1 + r2.y * c2 + r3.y * c3;
            o.z = xv.z * p + r0.z * c0 + r1.z * c1 + r2.z * c2 + r3.z * c3;
            o.w = xv.w * p + r0.w * c0 + r1.w * c1 + r2.w * c2 + r3.w * c3;
        } else {
            const float p = ps[idst];
            const float4 rv = rs[idst];
            o.x = xv.x * p + rv.x;
            o.y = xv.y * p + rv.y;
            o.z = xv.z * p + rv.z;
            o.w = xv.w * p + rv.w;
        }
        d_it[idst * sd1_4] = o;
    }
}

// Fused RMS_NORM([K, T]) + MUL_MAT(W:[K, 24], norm_x) -> [24, T] F32 (2-kernel, tiny pool scratch)
static __global__ void __launch_bounds__(256)
dsv4_hc_rms_mm_part_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__ scratch,
        const int64_t n4,
        const int64_t x_stride4) {
    const int row   = blockIdx.x >> 2;
    const int split = blockIdx.x & 3;
    const int it    = blockIdx.y;
    const int tid   = threadIdx.x;

    const float4 * x4 = ((const float4 *) x) + (int64_t) it * x_stride4;
    const float4 * w4 = ((const float4 *) w) + (int64_t) row * n4;

    const int64_t chunk = (n4 + 3) >> 2;
    const int64_t start = (int64_t) split * chunk;
    const int64_t end   = start + chunk < n4 ? start + chunk : n4;

    float dot = 0.0f;
    float ssq = 0.0f;
    for (int64_t k = start + tid; k < end; k += 256) {
        const float4 xv = __ldg(x4 + k);
        const float4 wv = __ldg(w4 + k);
        dot = fmaf(xv.x, wv.x, dot);
        dot = fmaf(xv.y, wv.y, dot);
        dot = fmaf(xv.z, wv.z, dot);
        dot = fmaf(xv.w, wv.w, dot);
        if (row == 0) {
            ssq = fmaf(xv.x, xv.x, ssq);
            ssq = fmaf(xv.y, xv.y, ssq);
            ssq = fmaf(xv.z, xv.z, ssq);
            ssq = fmaf(xv.w, xv.w, ssq);
        }
    }

    dot = warp_reduce_sum<32>(dot);
    if (row == 0) {
        ssq = warp_reduce_sum<32>(ssq);
    }

    __shared__ float s_dot[8];
    __shared__ float s_ssq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_dot[warp] = dot;
        if (row == 0) {
            s_ssq[warp] = ssq;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float d = lane < 8 ? s_dot[lane] : 0.0f;
        d = warp_reduce_sum<8>(d);
        if (lane == 0) {
            scratch[it * 100 + row * 4 + split] = d;
        }
        if (row == 0) {
            float q = lane < 8 ? s_ssq[lane] : 0.0f;
            q = warp_reduce_sum<8>(q);
            if (lane == 0) {
                scratch[it * 100 + 96 + split] = q;
            }
        }
    }
}

static __global__ void __launch_bounds__(256)
dsv4_hc_rms_mm_part_f16(
        const float * __restrict__ x,
        const half * __restrict__ w,
        float * __restrict__ scratch,
        const int64_t n4,
        const int64_t x_stride4) {
    const int row   = blockIdx.x >> 2;
    const int split = blockIdx.x & 3;
    const int it    = blockIdx.y;
    const int tid   = threadIdx.x;

    const float4 * x4 = ((const float4 *) x) + (int64_t) it * x_stride4;
    const uint2 *  w4 = ((const uint2 *) w)  + (int64_t) row * n4;

    const int64_t chunk = (n4 + 3) >> 2;
    const int64_t start = (int64_t) split * chunk;
    const int64_t end   = start + chunk < n4 ? start + chunk : n4;

    float dot = 0.0f;
    float ssq = 0.0f;
    for (int64_t k = start + tid; k < end; k += 256) {
        const float4 xv = __ldg(x4 + k);
        const uint2 raw = __ldg(w4 + k);
#if defined(FP16_AVAILABLE)
        const float2 w01 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
        dot = fmaf(xv.x, w01.x, dot);
        dot = fmaf(xv.y, w01.y, dot);
        dot = fmaf(xv.z, w23.x, dot);
        dot = fmaf(xv.w, w23.y, dot);
#else
        const half * wh = reinterpret_cast<const half *>(&raw);
        dot = fmaf(xv.x, __half2float(wh[0]), dot);
        dot = fmaf(xv.y, __half2float(wh[1]), dot);
        dot = fmaf(xv.z, __half2float(wh[2]), dot);
        dot = fmaf(xv.w, __half2float(wh[3]), dot);
#endif
        if (row == 0) {
            ssq = fmaf(xv.x, xv.x, ssq);
            ssq = fmaf(xv.y, xv.y, ssq);
            ssq = fmaf(xv.z, xv.z, ssq);
            ssq = fmaf(xv.w, xv.w, ssq);
        }
    }

    dot = warp_reduce_sum<32>(dot);
    if (row == 0) {
        ssq = warp_reduce_sum<32>(ssq);
    }

    __shared__ float s_dot[8];
    __shared__ float s_ssq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_dot[warp] = dot;
        if (row == 0) {
            s_ssq[warp] = ssq;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float d = lane < 8 ? s_dot[lane] : 0.0f;
        d = warp_reduce_sum<8>(d);
        if (lane == 0) {
            scratch[it * 100 + row * 4 + split] = d;
        }
        if (row == 0) {
            float q = lane < 8 ? s_ssq[lane] : 0.0f;
            q = warp_reduce_sum<8>(q);
            if (lane == 0) {
                scratch[it * 100 + 96 + split] = q;
            }
        }
    }
}

static __global__ void __launch_bounds__(32)
dsv4_hc_rms_mm_fin_f32(
        const float * __restrict__ scratch,
        float * __restrict__ dst,
        const int64_t K,
        const float eps) {
    const int it   = blockIdx.x;
    const int lane = threadIdx.x;
    const float * sc = scratch + it * 100;

    const float ssq = sc[96] + sc[97] + sc[98] + sc[99];
    const float inv_rms = rsqrtf(ssq / (float) K + eps);

    if (lane < 24) {
        const float * r = sc + lane * 4;
        dst[it * 24 + lane] = (r[0] + r[1] + r[2] + r[3]) * inv_rms;
    }
}

bool ggml_cuda_dsv4_hc_rms_mm_supported(const ggml_tensor * rms, const ggml_tensor * mm) {
    if (!dsv4_hc_rms_mm_enabled() || rms == nullptr || mm == nullptr) {
        return false;
    }
    if (rms->op != GGML_OP_RMS_NORM || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mm->src[0];
    if (x == nullptr || w == nullptr || mm->src[1] != rms) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) ||
            mm->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(mm)) {
        return false;
    }
    if (x->ne[0] <= 0 || (x->ne[0] % 4) != 0 || w->ne[0] != x->ne[0] || w->ne[1] != 24 ||
            x->ne[1] < 1 || x->ne[1] > 8 || x->ne[2] != 1 || w->ne[2] != 1 || x->ne[3] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (((uintptr_t) x->data & 15) != 0 || (((uintptr_t) w->data & (w->type == GGML_TYPE_F16 ? 7 : 15)) != 0)) {
        return false;
    }
    return true;
}

void ggml_cuda_op_dsv4_hc_rms_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mm) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mm->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int64_t K  = x->ne[0];
    const int64_t n4 = K / 4;
    const int64_t nt = x->ne[1];

    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), (size_t) nt * 100);
    const dim3 grid1(24 * 4, (unsigned int) nt, 1);
    const dim3 block1(256, 1, 1);
    if (w->type == GGML_TYPE_F16) {
        dsv4_hc_rms_mm_part_f16<<<grid1, block1, 0, ctx.stream()>>>(
                (const float *) x->data, (const half *) w->data, scratch.get(), n4, n4);
    } else {
        dsv4_hc_rms_mm_part_f32<<<grid1, block1, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) w->data, scratch.get(), n4, n4);
    }
    dsv4_hc_rms_mm_fin_f32<<<(unsigned int) nt, 32, 0, ctx.stream()>>>(
            scratch.get(), (float *) mm->data, K, eps);
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    if (dsv4_hc_comb_warp_enabled() && n_tokens >= 1 && n_tokens <= 32) {
        dsv4_hc_comb_f32_warp<<<(unsigned int) n_tokens, 32, 0, ctx.stream()>>>(
                (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
                n_tokens,
                nbm0 / sizeof(float), nbm1 / sizeof(float),
                nbs0 / sizeof(float),
                nbb0 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
                eps, n_iter);
        return;
    }

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    if constexpr (std::is_same_v<T, float>) {
        const int64_t sx0 = nbx0 / sizeof(float), sx1 = nbx1 / sizeof(float), sx2 = nbx2 / sizeof(float);
        const int64_t sw0 = nbw0 / sizeof(float), sw1 = nbw1 / sizeof(float), sw2 = nbw2 / sizeof(float);
        const int64_t sd0 = nbd0 / sizeof(float), sd1 = nbd1 / sizeof(float);
        const bool vec4_ok = dsv4_hc_vec4_enabled() && hc == 4 && n_tokens >= 1 && n_tokens <= 65535 &&
            (n_embd % 4) == 0 && sx0 == 1 && sd0 == 1 && (sx1 % 4) == 0 && (sx2 % 4) == 0 && (sd1 % 4) == 0 &&
            (((uintptr_t) x->data) & 0xF) == 0 && (((uintptr_t) dst->data) & 0xF) == 0 &&
            (!gated || (sw0 == 1 && (sw1 % 4) == 0 && (sw2 % 4) == 0 && (((uintptr_t) weights->data) & 0xF) == 0));
        if (vec4_ok) {
            const int64_t n4 = n_embd / 4;
            const dim3 block_dims(128, 1, 1);
            const dim3 grid_dims((n4 + 127) / 128, n_tokens, 1);
            if (gated) {
                dsv4_hc_pre_vec4_f32<true><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n4, sx1 / 4, sx2 / 4, sw0, sw1, sw2 / 4, sd1 / 4, scale);
            } else {
                dsv4_hc_pre_vec4_f32<false><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n4, sx1 / 4, sx2 / 4, sw0, sw1, 0, sd1 / 4, scale);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const int block_size = 256;
    if (n_tokens <= 65535) {
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd + block_size - 1) / block_size, n_tokens, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        GGML_ASSERT(!(gated && affine));
        auto kernel = gated ? dsv4_hc_pre_2d<true, false, T> : (affine ? dsv4_hc_pre_2d<false, true, T> : dsv4_hc_pre_2d<false, false, T>);
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const T *) x->data, (const T *) weights->data, (T *) dst->data,
                n_embd, hc,
                nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
                nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
                nbd0 / sizeof(T), nbd1 / sizeof(T),
                scale);
        return;
    }
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    if constexpr (std::is_same<T, float>::value) {
        if (dsv4_hc_vec4_enabled() && !gated && hc == 4 && (n_embd % 4) == 0 &&
                nbx0 == sizeof(float) && nbd0 == sizeof(float) &&
                (nbx1 % 16) == 0 && (nbx2 % 16) == 0 && (nbd1 % 16) == 0 &&
                ((uintptr_t) x->data & 15) == 0 && ((uintptr_t) dst->data & 15) == 0 &&
                n_tokens >= 1 && n_tokens <= 65535) {
            const int64_t n4 = n_embd / 4;
            const dim3 grid_v((unsigned int) ((n4 + 127) / 128), (unsigned int) n_tokens, 1);
            const dim3 block_v(128, 1, 1);
            auto kv = affine ? dsv4_hc_pre_vec4_f32<true> : dsv4_hc_pre_vec4_f32<false>;
            kv<<<grid_v, block_v, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n4, (int64_t) (nbx1 / 16), (int64_t) (nbx2 / 16),
                    (int64_t) (nbw0 / sizeof(float)), (int64_t) (nbw1 / sizeof(float)),
                    (int64_t) (nbd1 / 16), scale,
                    affine ? (const float *) mul->src[1]->data : nullptr,
                    affine ? (const float *) add->src[1]->data : nullptr,
                    affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f,
                    affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
            return;
        }
    }

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if constexpr (std::is_same_v<T, float>) {
        const int64_t sx0 = nbx0 / sizeof(float), sx1 = nbx1 / sizeof(float);
        const int64_t sr0 = nbr0 / sizeof(float), sr1 = nbr1 / sizeof(float), sr2 = nbr2 / sizeof(float);
        const int64_t sp0 = nbp0 / sizeof(float), sp1 = nbp1 / sizeof(float);
        const int64_t sd0 = nbd0 / sizeof(float), sd1 = nbd1 / sizeof(float), sd2 = nbd2 / sizeof(float);
        const bool vec4_ok = dsv4_hc_vec4_enabled() && comb == nullptr && hc == 4 &&
            n_tokens >= 1 && n_tokens <= 65535 && (n_embd % 4) == 0 &&
            sx0 == 1 && sr0 == 1 && sd0 == 1 &&
            (sx1 % 4) == 0 && (sr1 % 4) == 0 && (sr2 % 4) == 0 && (sd1 % 4) == 0 && (sd2 % 4) == 0 &&
            (((uintptr_t) x->data) & 0xF) == 0 &&
            (((uintptr_t) residual->data) & 0xF) == 0 &&
            (((uintptr_t) dst->data) & 0xF) == 0;
        if (vec4_ok) {
            const int64_t n4 = n_embd / 4;
            const dim3 block_dims(128, 1, 1);
            const dim3 grid_dims((n4 + 127) / 128, n_tokens, 1);
            if (gated) {
                dsv4_hc_post_vec4_f32<true><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data,
                    (float *) dst->data, n4, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sd1 / 4, sd2 / 4,
                    gate_in, gate_out);
            } else {
                dsv4_hc_post_vec4_f32<false><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data,
                    (float *) dst->data, n4, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sd1 / 4, sd2 / 4,
                    gate_in, gate_out);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const int block_size = 256;
    if (n_tokens <= 65535 && hc <= 65535) {
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd + block_size - 1) / block_size, hc, n_tokens);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        auto kernel = comb ? (gated ? dsv4_hc_post_3d<true,  true, T> : dsv4_hc_post_3d<true,  false, T>)
                           : (gated ? dsv4_hc_post_3d<false, true, T> : dsv4_hc_post_3d<false, false, T>);
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const T *) x->data, (const T *) residual->data,
                (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
                n_embd, hc,
                nbx0 / sizeof(T), nbx1 / sizeof(T),
                nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
                nbp0 / sizeof(T), nbp1 / sizeof(T),
                nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
                nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
                gate_in, gate_out);
        return;
    }
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    if constexpr (std::is_same<T, float>::value) {
        if (dsv4_hc_vec4_enabled() && hc == 4 && (n_embd % 4) == 0 &&
                nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float) &&
                (nbx1 % 16) == 0 && (nbr1 % 16) == 0 && (nbr2 % 16) == 0 &&
                (nbd1 % 16) == 0 && (nbd2 % 16) == 0 &&
                ((uintptr_t) x->data & 15) == 0 && ((uintptr_t) residual->data & 15) == 0 &&
                ((uintptr_t) dst->data & 15) == 0 &&
                n_tokens >= 1 && n_tokens <= 65535) {
            const int64_t n4 = n_embd / 4;
            const dim3 grid_v((unsigned int) ((n4 + 127) / 128), (unsigned int) n_tokens, 1);
            const dim3 block_v(128, 1, 1);
            auto kv = comb ? (gated ? dsv4_hc_post_vec4_f32<true,  true> : dsv4_hc_post_vec4_f32<true,  false>)
                           : (gated ? dsv4_hc_post_vec4_f32<false, true> : dsv4_hc_post_vec4_f32<false, false>);
            kv<<<grid_v, block_v, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                    n4, (int64_t) (nbx1 / 16), (int64_t) (nbr1 / 16), (int64_t) (nbr2 / 16),
                    (int64_t) (nbp0 / sizeof(float)), (int64_t) (nbp1 / sizeof(float)),
                    (int64_t) (nbc0 / sizeof(float)), (int64_t) (nbc1 / sizeof(float)), (int64_t) (nbc2 / sizeof(float)),
                    (int64_t) (nbd1 / 16), (int64_t) (nbd2 / 16),
                    gate_in, gate_out);
            return;
        }
    }

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

static __global__ void scale_silu_f32(const float * __restrict__ x, float * __restrict__ dst, const float s, const float b, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i]*s + b;
        dst[i] = v/(1.0f + expf(-v));
    }
}

void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, ggml_tensor * scale, ggml_tensor * silu) {
    const float * p = (const float *) scale->op_params;
    const int64_t n = ggml_nelements(silu);
    scale_silu_f32<<<(n + 255)/256, 256, 0, ctx.stream()>>>((const float *) scale->src[0]->data, (float *) silu->data, p[0], p[1], n);
}


// ============================================================================
// NemoChonk tiny (K, M <= 4) HC MUL_MAT and fused hc_write_mix_add kernels
// ============================================================================

static constexpr int TINY_HC_BLOCK_SIZE = 256;
static constexpr int TINY_HC_WARPS      = TINY_HC_BLOCK_SIZE / 32;
static constexpr int TINY_HC_COLS_WARP  = 32 * 4;
static constexpr int TINY_HC_COLS_BLOCK = TINY_HC_WARPS * TINY_HC_COLS_WARP;
static_assert(TINY_HC_BLOCK_SIZE % 32 == 0, "TINY_HC_BLOCK_SIZE must be a multiple of warp size");

static constexpr int     TINY_HC_SMALL_BLOCK_SIZE = 64;
static constexpr int64_t TINY_HC_SMALL_MAX_N      = 65536;

static bool ggml_cuda_tiny_hc_mm_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_TINY_HC_MM");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_tiny_hc_small_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_TINY_HC_SMALL");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nemochonk_hc_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nemochonk_hc_read_norm_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC_READ_NORM");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nemochonk_hc_read_norm_dual_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC_READ_DUAL");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nemochonk_hc_write_read_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC_WRITE_READ");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_nemochonk_hc_decode_768_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_HC_DECODE_768");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_nemochonk_hc_add_fuse_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_HC_ADD_FUSE");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_nemochonk_gdp_post_norm_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_GDP_POST_NORM");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

template <typename W_T>
static __device__ __forceinline__ float tiny_hc_load_w(const W_T * src0, int idx);

template <>
__device__ __forceinline__ float tiny_hc_load_w<float>(const float * src0, int idx) {
    return src0[idx];
}

template <>
__device__ __forceinline__ float tiny_hc_load_w<half>(const half * src0, int idx) {
    return __half2float(src0[idx]);
}

template <typename W_T>
static __device__ __forceinline__ float tiny_hc_ldg_w(const W_T * src0, int idx);

template <>
__device__ __forceinline__ float tiny_hc_ldg_w<float>(const float * src0, int idx) {
    return __ldg(src0 + idx);
}

template <>
__device__ __forceinline__ float tiny_hc_ldg_w<half>(const half * src0, int idx) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t *>(src0) + idx);
    return __half2float(__ushort_as_half(bits));
}

static __device__ __forceinline__ void hc_mix_add_col(
        float m00, float m10, float m20,
        float m01, float m11, float m21,
        float m02, float m12, float m22,
        float w0,  float w1,  float w2,
        float x0,  float x1,  float x2,
        float u,
        float & y0, float & y1, float & y2) {
    y0 = fmaf(m00, x0, fmaf(m10, x1, fmaf(m20, x2, w0 * u)));
    y1 = fmaf(m01, x0, fmaf(m11, x1, fmaf(m21, x2, w1 * u)));
    y2 = fmaf(m02, x0, fmaf(m12, x1, fmaf(m22, x2, w2 * u)));
}

static __device__ __forceinline__ void hc_mix_col(
        float m00, float m10, float m20,
        float m01, float m11, float m21,
        float m02, float m12, float m22,
        float x0,  float x1,  float x2,
        float & y0, float & y1, float & y2) {
    y0 = fmaf(m00, x0, fmaf(m10, x1, m20 * x2));
    y1 = fmaf(m01, x0, fmaf(m11, x1, m21 * x2));
    y2 = fmaf(m02, x0, fmaf(m12, x1, m22 * x2));
}

// (K=3, M=1): dst[n] = w0*x(0,n) + w1*x(1,n) + w2*x(2,n)
// Fast path uses a 12 KB warp-local shared tile (96 float4s/warp, zero bank conflicts on sm_60)
// so global LDG.E.128 and STG.E.128 transactions are 100% coalesced across each warp.
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_BLOCK_SIZE)
tiny_hc_read_k3_m1(const W_T * src0, const float * src1, float * dst, int64_t N) {
    ggml_cuda_pdl_lc();

    const int     warp_id       = threadIdx.x >> 5;
    const int     lane          = threadIdx.x & 31;
    const int64_t warp_global   = (int64_t) blockIdx.x * TINY_HC_WARPS + warp_id;
    const int64_t warp_col_base = warp_global * TINY_HC_COLS_WARP;
    if (warp_col_base >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float w0 = tiny_hc_load_w(src0, 0);
    const float w1 = tiny_hc_load_w(src0, 1);
    const float w2 = tiny_hc_load_w(src0, 2);

    __shared__ float4 tile[TINY_HC_WARPS][96];

    const bool aligned = ((reinterpret_cast<uintptr_t>(src1) | reinterpret_cast<uintptr_t>(dst)) & static_cast<uintptr_t>(15)) == 0;
    if (aligned && warp_col_base + TINY_HC_COLS_WARP <= N) {
        float4 * s = tile[warp_id];
        const float4 * x4 = reinterpret_cast<const float4 *>(src1);
        float4 *       y4 = reinterpret_cast<float4 *>(dst);

        const int64_t x_base4 = warp_global * 96 + lane;
        s[ 0 + lane] = x4[x_base4 +  0];
        s[32 + lane] = x4[x_base4 + 32];
        s[64 + lane] = x4[x_base4 + 64];
        __syncwarp();

        const float4 v0 = s[3 * lane + 0];
        const float4 v1 = s[3 * lane + 1];
        const float4 v2 = s[3 * lane + 2];

        float4 out;
        out.x = fmaf(w0, v0.x, fmaf(w1, v0.y, w2 * v0.z));
        out.y = fmaf(w0, v0.w, fmaf(w1, v1.x, w2 * v1.y));
        out.z = fmaf(w0, v1.z, fmaf(w1, v1.w, w2 * v2.x));
        out.w = fmaf(w0, v2.y, fmaf(w1, v2.z, w2 * v2.w));

        y4[warp_global * 32 + lane] = out;
    } else {
        const int64_t col_end = warp_col_base + TINY_HC_COLS_WARP < N ? warp_col_base + TINY_HC_COLS_WARP : N;
        for (int64_t n = warp_col_base + lane; n < col_end; n += 32) {
            const int64_t off = n * 3;
            dst[n] = fmaf(w0, src1[off + 0], fmaf(w1, src1[off + 1], w2 * src1[off + 2]));
        }
    }
}

// (K=1, M=3): dst[m + 3*n] = w[m] * src1[n]
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_BLOCK_SIZE)
tiny_hc_write_k1_m3(const W_T * src0, const float * src1, float * dst, int64_t N) {
    ggml_cuda_pdl_lc();

    const int     warp_id       = threadIdx.x >> 5;
    const int     lane          = threadIdx.x & 31;
    const int64_t warp_global   = (int64_t) blockIdx.x * TINY_HC_WARPS + warp_id;
    const int64_t warp_col_base = warp_global * TINY_HC_COLS_WARP;
    if (warp_col_base >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float w0 = tiny_hc_load_w(src0, 0);
    const float w1 = tiny_hc_load_w(src0, 1);
    const float w2 = tiny_hc_load_w(src0, 2);

    __shared__ float4 tile[TINY_HC_WARPS][96];

    const bool aligned = ((reinterpret_cast<uintptr_t>(src1) | reinterpret_cast<uintptr_t>(dst)) & static_cast<uintptr_t>(15)) == 0;
    if (aligned && warp_col_base + TINY_HC_COLS_WARP <= N) {
        float4 * s = tile[warp_id];
        const float4 * x4 = reinterpret_cast<const float4 *>(src1);
        float4 *       y4 = reinterpret_cast<float4 *>(dst);

        const float4 u = x4[warp_global * 32 + lane];

        s[3 * lane + 0] = make_float4(w0 * u.x, w1 * u.x, w2 * u.x, w0 * u.y);
        s[3 * lane + 1] = make_float4(w1 * u.y, w2 * u.y, w0 * u.z, w1 * u.z);
        s[3 * lane + 2] = make_float4(w2 * u.z, w0 * u.w, w1 * u.w, w2 * u.w);
        __syncwarp();

        const int64_t y_base4 = warp_global * 96 + lane;
        y4[y_base4 +  0] = s[ 0 + lane];
        y4[y_base4 + 32] = s[32 + lane];
        y4[y_base4 + 64] = s[64 + lane];
    } else {
        const int64_t col_end = warp_col_base + TINY_HC_COLS_WARP < N ? warp_col_base + TINY_HC_COLS_WARP : N;
        for (int64_t n = warp_col_base + lane; n < col_end; n += 32) {
            const float u = src1[n];
            const int64_t off = n * 3;
            dst[off + 0] = w0 * u;
            dst[off + 1] = w1 * u;
            dst[off + 2] = w2 * u;
        }
    }
}

// (K=3, M=3): dst[m + 3*n] = sum_k src0[k + 3*m] * src1[k + 3*n] (safe in-place when dst == src1)
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_BLOCK_SIZE)
tiny_hc_mix_k3_m3(const W_T * src0, const float * src1, float * dst, int64_t N) {
    ggml_cuda_pdl_lc();

    const int     warp_id       = threadIdx.x >> 5;
    const int     lane          = threadIdx.x & 31;
    const int64_t warp_global   = (int64_t) blockIdx.x * TINY_HC_WARPS + warp_id;
    const int64_t warp_col_base = warp_global * TINY_HC_COLS_WARP;
    if (warp_col_base >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_load_w(src0, 0);
    const float m10 = tiny_hc_load_w(src0, 1);
    const float m20 = tiny_hc_load_w(src0, 2);
    const float m01 = tiny_hc_load_w(src0, 3);
    const float m11 = tiny_hc_load_w(src0, 4);
    const float m21 = tiny_hc_load_w(src0, 5);
    const float m02 = tiny_hc_load_w(src0, 6);
    const float m12 = tiny_hc_load_w(src0, 7);
    const float m22 = tiny_hc_load_w(src0, 8);

    __shared__ float4 tile[TINY_HC_WARPS][96];

    const bool aligned = ((reinterpret_cast<uintptr_t>(src1) | reinterpret_cast<uintptr_t>(dst)) & static_cast<uintptr_t>(15)) == 0;
    if (aligned && warp_col_base + TINY_HC_COLS_WARP <= N) {
        float4 * s = tile[warp_id];
        const float4 * x4 = reinterpret_cast<const float4 *>(src1);
        float4 *       y4 = reinterpret_cast<float4 *>(dst);

        const int64_t base4 = warp_global * 96 + lane;
        s[ 0 + lane] = x4[base4 +  0];
        s[32 + lane] = x4[base4 + 32];
        s[64 + lane] = x4[base4 + 64];
        __syncwarp();

        const float4 v0 = s[3 * lane + 0];
        const float4 v1 = s[3 * lane + 1];
        const float4 v2 = s[3 * lane + 2];

        float4 o0, o1, o2;
        hc_mix_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, v0.x, v0.y, v0.z, o0.x, o0.y, o0.z);
        hc_mix_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, v0.w, v1.x, v1.y, o0.w, o1.x, o1.y);
        hc_mix_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, v1.z, v1.w, v2.x, o1.z, o1.w, o2.x);
        hc_mix_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, v2.y, v2.z, v2.w, o2.y, o2.z, o2.w);

        s[3 * lane + 0] = o0;
        s[3 * lane + 1] = o1;
        s[3 * lane + 2] = o2;
        __syncwarp();

        y4[base4 +  0] = s[ 0 + lane];
        y4[base4 + 32] = s[32 + lane];
        y4[base4 + 64] = s[64 + lane];
    } else {
        const int64_t col_end = warp_col_base + TINY_HC_COLS_WARP < N ? warp_col_base + TINY_HC_COLS_WARP : N;
        for (int64_t n = warp_col_base + lane; n < col_end; n += 32) {
            const int64_t off = n * 3;
            const float x0 = src1[off + 0];
            const float x1 = src1[off + 1];
            const float x2 = src1[off + 2];
            float y0, y1, y2;
            hc_mix_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, x0, x1, x2, y0, y1, y2);
            dst[off + 0] = y0;
            dst[off + 1] = y1;
            dst[off + 2] = y2;
        }
    }
}

// General fallback for any (1 <= K <= 4, 1 <= M <= 4) without runtime-indexed register arrays (STACK=0).
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_BLOCK_SIZE)
tiny_hc_mm_generic(const W_T * src0, const float * src1, float * dst, int K, int M, int64_t N) {
    ggml_cuda_pdl_lc();

    const int64_t n = (int64_t) blockIdx.x * TINY_HC_BLOCK_SIZE + threadIdx.x;
    if (n >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t x_off = n * K;
    const float x0 = (0 < K) ? src1[x_off + 0] : 0.0f;
    const float x1 = (1 < K) ? src1[x_off + 1] : 0.0f;
    const float x2 = (2 < K) ? src1[x_off + 2] : 0.0f;
    const float x3 = (3 < K) ? src1[x_off + 3] : 0.0f;

    const int64_t y_off = n * M;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            const int w_off = m * K;
            float acc = 0.0f;
            if (0 < K) acc = fmaf(tiny_hc_load_w(src0, w_off + 0), x0, acc);
            if (1 < K) acc = fmaf(tiny_hc_load_w(src0, w_off + 1), x1, acc);
            if (2 < K) acc = fmaf(tiny_hc_load_w(src0, w_off + 2), x2, acc);
            if (3 < K) acc = fmaf(tiny_hc_load_w(src0, w_off + 3), x3, acc);
            dst[y_off + m] = acc;
        }
    }
}

// Fused NemoChonk HC write+mix+add: dst = mix @ streams + w @ u (safe in-place when dst == streams).
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_BLOCK_SIZE)
nemochonk_hc_write_mix_add_k3_m3(
        const W_T *   mix_ptr,
        const float * streams,
        const float * w_ptr,
        const float * u_ptr,
        float *       dst,
        int64_t       N) {
    ggml_cuda_pdl_lc();

    const int     warp_id       = threadIdx.x >> 5;
    const int     lane          = threadIdx.x & 31;
    const int64_t warp_global   = (int64_t) blockIdx.x * TINY_HC_WARPS + warp_id;
    const int64_t warp_col_base = warp_global * TINY_HC_COLS_WARP;
    if (warp_col_base >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_ldg_w(mix_ptr, 0);
    const float m10 = tiny_hc_ldg_w(mix_ptr, 1);
    const float m20 = tiny_hc_ldg_w(mix_ptr, 2);
    const float m01 = tiny_hc_ldg_w(mix_ptr, 3);
    const float m11 = tiny_hc_ldg_w(mix_ptr, 4);
    const float m21 = tiny_hc_ldg_w(mix_ptr, 5);
    const float m02 = tiny_hc_ldg_w(mix_ptr, 6);
    const float m12 = tiny_hc_ldg_w(mix_ptr, 7);
    const float m22 = tiny_hc_ldg_w(mix_ptr, 8);

    const float w0 = tiny_hc_ldg_w(w_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_ptr, 2);

    __shared__ float4 tile[TINY_HC_WARPS][96];

    const bool aligned = ((reinterpret_cast<uintptr_t>(streams) |
                           reinterpret_cast<uintptr_t>(u_ptr)   |
                           reinterpret_cast<uintptr_t>(dst)) & static_cast<uintptr_t>(15)) == 0;
    if (aligned && warp_col_base + TINY_HC_COLS_WARP <= N) {
        float4 * s = tile[warp_id];
        const float4 * x4 = reinterpret_cast<const float4 *>(streams);
        const float4 * u4_ptr = reinterpret_cast<const float4 *>(u_ptr);
        float4 *       y4 = reinterpret_cast<float4 *>(dst);

        const float4 u4 = u4_ptr[warp_global * 32 + lane];
        const int64_t base4 = warp_global * 96 + lane;
        s[ 0 + lane] = x4[base4 +  0];
        s[32 + lane] = x4[base4 + 32];
        s[64 + lane] = x4[base4 + 64];
        __syncwarp();

        const float4 v0 = s[3 * lane + 0];
        const float4 v1 = s[3 * lane + 1];
        const float4 v2 = s[3 * lane + 2];

        float4 o0, o1, o2;
        hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v0.x, v0.y, v0.z, u4.x, o0.x, o0.y, o0.z);
        hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v0.w, v1.x, v1.y, u4.y, o0.w, o1.x, o1.y);
        hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v1.z, v1.w, v2.x, u4.z, o1.z, o1.w, o2.x);
        hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v2.y, v2.z, v2.w, u4.w, o2.y, o2.z, o2.w);

        s[3 * lane + 0] = o0;
        s[3 * lane + 1] = o1;
        s[3 * lane + 2] = o2;
        __syncwarp();

        y4[base4 +  0] = s[ 0 + lane];
        y4[base4 + 32] = s[32 + lane];
        y4[base4 + 64] = s[64 + lane];
    } else {
        const int64_t col_end = warp_col_base + TINY_HC_COLS_WARP < N ? warp_col_base + TINY_HC_COLS_WARP : N;
        for (int64_t n = warp_col_base + lane; n < col_end; n += 32) {
            const int64_t off = n * 3;
            const float x0 = streams[off + 0];
            const float x1 = streams[off + 1];
            const float x2 = streams[off + 2];
            const float u  = u_ptr[n];
            float y0, y1, y2;
            hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, x0, x1, x2, u, y0, y1, y2);
            dst[off + 0] = y0;
            dst[off + 1] = y1;
            dst[off + 2] = y2;
        }
    }
}

// Small-N (N <= 65536) decode kernels: blockDim=64, 1 col/thread, 0 B SMEM, STACK=0.
// Saturates GP100 (56 SMs) at T=1..4 (48..192 blocks) without __syncwarp() or shared tiles.
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_SMALL_BLOCK_SIZE)
tiny_hc_read_k3_m1_small(const W_T * src0, const float * src1, float * dst, int64_t N) {
    ggml_cuda_pdl_lc();

    const int64_t n = (int64_t) blockIdx.x * TINY_HC_SMALL_BLOCK_SIZE + threadIdx.x;
    if (n >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float w0 = tiny_hc_ldg_w(src0, 0);
    const float w1 = tiny_hc_ldg_w(src0, 1);
    const float w2 = tiny_hc_ldg_w(src0, 2);

    const int64_t off = n * 3;
    const float x0 = src1[off + 0];
    const float x1 = src1[off + 1];
    const float x2 = src1[off + 2];
    dst[n] = fmaf(w0, x0, fmaf(w1, x1, w2 * x2));
}

template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_SMALL_BLOCK_SIZE)
tiny_hc_write_k1_m3_small(const W_T * src0, const float * src1, float * dst, int64_t N) {
    ggml_cuda_pdl_lc();

    const int64_t n = (int64_t) blockIdx.x * TINY_HC_SMALL_BLOCK_SIZE + threadIdx.x;
    if (n >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float w0 = tiny_hc_ldg_w(src0, 0);
    const float w1 = tiny_hc_ldg_w(src0, 1);
    const float w2 = tiny_hc_ldg_w(src0, 2);

    const float u = src1[n];
    const int64_t off = n * 3;
    dst[off + 0] = w0 * u;
    dst[off + 1] = w1 * u;
    dst[off + 2] = w2 * u;
}

// Safe in-place when dst == src1: loads x0..x2 into registers before writing dst.
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_SMALL_BLOCK_SIZE)
tiny_hc_mix_k3_m3_small(const W_T * src0, const float * src1, float * dst, int64_t N) {
    ggml_cuda_pdl_lc();

    const int64_t n = (int64_t) blockIdx.x * TINY_HC_SMALL_BLOCK_SIZE + threadIdx.x;
    if (n >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_ldg_w(src0, 0);
    const float m10 = tiny_hc_ldg_w(src0, 1);
    const float m20 = tiny_hc_ldg_w(src0, 2);
    const float m01 = tiny_hc_ldg_w(src0, 3);
    const float m11 = tiny_hc_ldg_w(src0, 4);
    const float m21 = tiny_hc_ldg_w(src0, 5);
    const float m02 = tiny_hc_ldg_w(src0, 6);
    const float m12 = tiny_hc_ldg_w(src0, 7);
    const float m22 = tiny_hc_ldg_w(src0, 8);

    const int64_t off = n * 3;
    const float x0 = src1[off + 0];
    const float x1 = src1[off + 1];
    const float x2 = src1[off + 2];

    float y0, y1, y2;
    hc_mix_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, x0, x1, x2, y0, y1, y2);

    dst[off + 0] = y0;
    dst[off + 1] = y1;
    dst[off + 2] = y2;
}

// Safe in-place when dst == streams: loads x0..x2 and u into registers before writing dst.
template <typename W_T>
static __global__ void __launch_bounds__(TINY_HC_SMALL_BLOCK_SIZE)
nemochonk_hc_write_mix_add_k3_m3_small(
        const W_T *   mix_ptr,
        const float * streams,
        const float * w_ptr,
        const float * u_ptr,
        float *       dst,
        int64_t       N) {
    ggml_cuda_pdl_lc();

    const int64_t n = (int64_t) blockIdx.x * TINY_HC_SMALL_BLOCK_SIZE + threadIdx.x;
    if (n >= N) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_ldg_w(mix_ptr, 0);
    const float m10 = tiny_hc_ldg_w(mix_ptr, 1);
    const float m20 = tiny_hc_ldg_w(mix_ptr, 2);
    const float m01 = tiny_hc_ldg_w(mix_ptr, 3);
    const float m11 = tiny_hc_ldg_w(mix_ptr, 4);
    const float m21 = tiny_hc_ldg_w(mix_ptr, 5);
    const float m02 = tiny_hc_ldg_w(mix_ptr, 6);
    const float m12 = tiny_hc_ldg_w(mix_ptr, 7);
    const float m22 = tiny_hc_ldg_w(mix_ptr, 8);

    const float w0 = tiny_hc_ldg_w(w_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_ptr, 2);

    const int64_t off = n * 3;
    const float x0 = streams[off + 0];
    const float x1 = streams[off + 1];
    const float x2 = streams[off + 2];
    const float u  = u_ptr[n];

    float y0, y1, y2;
    hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, x0, x1, x2, u, y0, y1, y2);

    dst[off + 0] = y0;
    dst[off + 1] = y1;
    dst[off + 2] = y2;
}

bool ggml_cuda_tiny_hc_mm_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_tiny_hc_mm_enabled() || src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > 4 || src0->ne[1] < 1 || src0->ne[1] > 4 || src1->ne[1] < 256) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    return src0->ne[0] == src1->ne[0] && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1];
}

template <typename W_T>
static void tiny_hc_mm_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int     K = (int) src0->ne[0];
    const int     M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];

    const W_T *   src0_d = (const W_T *)   src0->data;
    const float * src1_d = (const float *) src1->data;
    float *       dst_d  = (float *)       dst->data;

    const bool use_small = ggml_cuda_tiny_hc_small_enabled() && N <= TINY_HC_SMALL_MAX_N;
    if (use_small) {
        const int64_t blocks = (N + TINY_HC_SMALL_BLOCK_SIZE - 1) / TINY_HC_SMALL_BLOCK_SIZE;
        const dim3 small_block_dims(TINY_HC_SMALL_BLOCK_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params(dim3(static_cast<unsigned int>(blocks), 1, 1), small_block_dims, 0, ctx.stream());
        if (K == 3 && M == 1) {
            ggml_cuda_kernel_launch(tiny_hc_read_k3_m1_small<W_T>, launch_params, src0_d, src1_d, dst_d, N);
            return;
        }
        if (K == 1 && M == 3) {
            ggml_cuda_kernel_launch(tiny_hc_write_k1_m3_small<W_T>, launch_params, src0_d, src1_d, dst_d, N);
            return;
        }
        if (K == 3 && M == 3) {
            ggml_cuda_kernel_launch(tiny_hc_mix_k3_m3_small<W_T>, launch_params, src0_d, src1_d, dst_d, N);
            return;
        }
    }

    const dim3 block_dims(TINY_HC_BLOCK_SIZE, 1, 1);
    if (K == 3 && M == 1) {
        const int64_t blocks = (N + TINY_HC_COLS_BLOCK - 1) / TINY_HC_COLS_BLOCK;
        const ggml_cuda_kernel_launch_params launch_params(dim3(static_cast<unsigned int>(blocks), 1, 1), block_dims, 0, ctx.stream());
        ggml_cuda_kernel_launch(tiny_hc_read_k3_m1<W_T>, launch_params, src0_d, src1_d, dst_d, N);
        return;
    }
    if (K == 1 && M == 3) {
        const int64_t blocks = (N + TINY_HC_COLS_BLOCK - 1) / TINY_HC_COLS_BLOCK;
        const ggml_cuda_kernel_launch_params launch_params(dim3(static_cast<unsigned int>(blocks), 1, 1), block_dims, 0, ctx.stream());
        ggml_cuda_kernel_launch(tiny_hc_write_k1_m3<W_T>, launch_params, src0_d, src1_d, dst_d, N);
        return;
    }
    if (K == 3 && M == 3) {
        const int64_t blocks = (N + TINY_HC_COLS_BLOCK - 1) / TINY_HC_COLS_BLOCK;
        const ggml_cuda_kernel_launch_params launch_params(dim3(static_cast<unsigned int>(blocks), 1, 1), block_dims, 0, ctx.stream());
        ggml_cuda_kernel_launch(tiny_hc_mix_k3_m3<W_T>, launch_params, src0_d, src1_d, dst_d, N);
        return;
    }

    const int64_t blocks = (N + TINY_HC_BLOCK_SIZE - 1) / TINY_HC_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params(dim3(static_cast<unsigned int>(blocks), 1, 1), block_dims, 0, ctx.stream());
    ggml_cuda_kernel_launch(tiny_hc_mm_generic<W_T>, launch_params, src0_d, src1_d, dst_d, K, M, N);
}

void ggml_cuda_tiny_hc_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] >= 1 && src0->ne[0] <= 4 && src0->ne[1] >= 1 && src0->ne[1] <= 4);
    GGML_ASSERT(src0->ne[0] == src1->ne[0] && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1]);
    if (src1->ne[1] <= 0) {
        return;
    }
    switch (src0->type) {
        case GGML_TYPE_F32:
            tiny_hc_mm_launch<float>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            tiny_hc_mm_launch<half>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("unsupported tiny hc mm src0 type: %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_nemochonk_hc_write_mix_add_supported(const ggml_tensor * mm_mix, const ggml_tensor * mm_w, const ggml_tensor * add_dst) {
    if (!ggml_cuda_nemochonk_hc_enabled() || mm_mix == nullptr || mm_w == nullptr || add_dst == nullptr) {
        return false;
    }
    if (mm_mix->op != GGML_OP_MUL_MAT || mm_w->op != GGML_OP_MUL_MAT || add_dst->op != GGML_OP_ADD) {
        return false;
    }
    if (ggml_get_src_scale(mm_mix, 0) != nullptr || ggml_get_src_scale(mm_mix, 1) != nullptr ||
            ggml_get_src_scale(mm_w, 0) != nullptr || ggml_get_src_scale(mm_w, 1) != nullptr) {
        return false;
    }
    const bool order_ok = (add_dst->src[0] == mm_mix && add_dst->src[1] == mm_w) ||
                          (add_dst->src[0] == mm_w   && add_dst->src[1] == mm_mix);
    if (!order_ok) {
        return false;
    }

    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * streams = mm_mix->src[1];
    const ggml_tensor * w       = mm_w->src[0];
    const ggml_tensor * u       = mm_w->src[1];
    if (mix == nullptr || streams == nullptr || w == nullptr || u == nullptr) {
        return false;
    }

    const int64_t N = add_dst->ne[1];
    if (N < 1) {
        return false;
    }
    if (mix->type != GGML_TYPE_F32 && mix->type != GGML_TYPE_F16) {
        return false;
    }
    for (const ggml_tensor * t : { streams, mm_mix, w, u, mm_w, (const ggml_tensor *) add_dst }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    for (const ggml_tensor * t : { mix, streams, mm_mix, w, u, mm_w, (const ggml_tensor *) add_dst }) {
        if (t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
            return false;
        }
    }

    return mix->ne[0] == 3 && mix->ne[1] == 3 &&
           streams->ne[0] == 3 && streams->ne[1] == N &&
           mm_mix->ne[0] == 3 && mm_mix->ne[1] == N &&
           w->ne[0] == 1 && w->ne[1] == 3 &&
           u->ne[0] == 1 && u->ne[1] == N &&
           mm_w->ne[0] == 3 && mm_w->ne[1] == N &&
           add_dst->ne[0] == 3;
}

void ggml_cuda_op_nemochonk_hc_write_mix_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        ggml_tensor * add_dst) {
    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * streams = mm_mix->src[1];
    const ggml_tensor * w       = mm_w->src[0];
    const ggml_tensor * u       = mm_w->src[1];
    const int64_t       N       = add_dst->ne[1];

    GGML_ASSERT(mix->ne[0] == 3 && mix->ne[1] == 3);
    GGML_ASSERT(streams->ne[0] == 3 && streams->ne[1] == N && streams->type == GGML_TYPE_F32);
    GGML_ASSERT(w->ne[0] == 1 && w->ne[1] == 3 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(u->ne[0] == 1 && u->ne[1] == N && u->type == GGML_TYPE_F32);
    GGML_ASSERT(add_dst->ne[0] == 3 && add_dst->type == GGML_TYPE_F32);

    if (N <= 0) {
        return;
    }

    const bool use_small = ggml_cuda_tiny_hc_small_enabled() && N <= TINY_HC_SMALL_MAX_N;
    const int64_t blocks = use_small
            ? (N + TINY_HC_SMALL_BLOCK_SIZE - 1) / TINY_HC_SMALL_BLOCK_SIZE
            : (N + TINY_HC_COLS_BLOCK - 1) / TINY_HC_COLS_BLOCK;
    const dim3 block_dims(use_small ? TINY_HC_SMALL_BLOCK_SIZE : TINY_HC_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(static_cast<unsigned int>(blocks), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    switch (mix->type) {
        case GGML_TYPE_F32:
            if (use_small) {
                ggml_cuda_kernel_launch(nemochonk_hc_write_mix_add_k3_m3_small<float>, launch_params,
                        (const float *) mix->data, (const float *) streams->data,
                        (const float *) w->data, (const float *) u->data,
                        (float *) add_dst->data, N);
            } else {
                ggml_cuda_kernel_launch(nemochonk_hc_write_mix_add_k3_m3<float>, launch_params,
                        (const float *) mix->data, (const float *) streams->data,
                        (const float *) w->data, (const float *) u->data,
                        (float *) add_dst->data, N);
            }
            break;
        case GGML_TYPE_F16:
            if (use_small) {
                ggml_cuda_kernel_launch(nemochonk_hc_write_mix_add_k3_m3_small<half>, launch_params,
                        (const half *) mix->data, (const float *) streams->data,
                        (const float *) w->data, (const float *) u->data,
                        (float *) add_dst->data, N);
            } else {
                ggml_cuda_kernel_launch(nemochonk_hc_write_mix_add_k3_m3<half>, launch_params,
                        (const half *) mix->data, (const float *) streams->data,
                        (const float *) w->data, (const float *) u->data,
                        (float *) add_dst->data, N);
            }
            break;
        default:
            GGML_ABORT("unsupported nemochonk hc mix type: %s", ggml_type_name(mix->type));
    }
}

// ============================================================================
// Fused NemoChonk HC read + RMS norm + weight mul (+ optional q8_1 scratch):
//   dst[tok, c] = rms_norm(w0*s[tok,c,0] + w1*s[tok,c,1] + w2*s[tok,c,2]) * norm[c]
// ============================================================================

struct nemochonk_hc_q8_1_dst {
    block_q8_1 * data;
    int64_t      stride_row;
};

template <typename W_T, int MAX_PASSES, bool do_convert>
static __global__ void __launch_bounds__(256)
nemochonk_hc_read_norm_k3_m1_vec4(
        const W_T *                w_ptr,
        const float *              streams,
        const float *              norm_ptr,
        float *                    dst,
        int64_t                    n_embd,
        int64_t                    norm_s1,
        float                      eps,
        nemochonk_hc_q8_1_dst      q8_dst,
        const ggml_cuda_fn_act_dst fn_dst = {}) {
    ggml_cuda_pdl_lc();

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float w0 = tiny_hc_ldg_w(w_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_ptr, 2);

    __shared__ float4 tile[8][96];
    __shared__ float  s_sum[8];
    __shared__ float  s_amax[8];

    const float4 * x4 = reinterpret_cast<const float4 *>(streams + tok * n_embd * 3);
    const float4 * n4 = reinterpret_cast<const float4 *>(norm_ptr + tok * norm_s1);
    float4 *       y4 = reinterpret_cast<float4 *>(dst + tok * n_embd);

    float4 xs[MAX_PASSES];
    float  sum_sq = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
        if (c_base < n_embd) {
            float4 * s = tile[warp_id];
            const int64_t x_base4 = (c_base >> 2) * 3 + lane;
            s[ 0 + lane] = x4[x_base4 +  0];
            s[32 + lane] = x4[x_base4 + 32];
            s[64 + lane] = x4[x_base4 + 64];
            __syncwarp();

            const float4 v0 = s[3 * lane + 0];
            const float4 v1 = s[3 * lane + 1];
            const float4 v2 = s[3 * lane + 2];
            __syncwarp();

            float4 out;
            out.x = fmaf(w0, v0.x, fmaf(w1, v0.y, w2 * v0.z));
            out.y = fmaf(w0, v0.w, fmaf(w1, v1.x, w2 * v1.y));
            out.z = fmaf(w0, v1.z, fmaf(w1, v1.w, w2 * v2.x));
            out.w = fmaf(w0, v2.y, fmaf(w1, v2.z, w2 * v2.w));
            xs[p] = out;

            sum_sq += out.x * out.x + out.y * out.y + out.z * out.z + out.w * out.w;
        }
    }

    sum_sq = warp_reduce_sum<32>(sum_sq);
    if (lane == 0) {
        s_sum[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = warp_reduce_sum<32>(t);
        if (lane == 0) {
            s_sum[0] = rsqrtf(t / (float) n_embd + eps);
        }
    }
    __syncthreads();

    const float scale = s_sum[0];

    block_q8_1 * q8c = nullptr;
    if constexpr (do_convert) {
        q8c = q8_dst.data + tok * q8_dst.stride_row;
        GGML_UNUSED(fn_dst);
    } else {
        GGML_UNUSED(q8_dst);
    }

    float fn_amax = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
        if (c_base < n_embd) {
            const int64_t c4 = (c_base >> 2) + lane;
            const float4  m  = (norm_s1 == 0) ? __ldg(n4 + c4) : n4[c4];
            const float4  x  = xs[p];
            const float4  r  = make_float4(scale * x.x * m.x,
                                           scale * x.y * m.y,
                                           scale * x.z * m.z,
                                           scale * x.w * m.w);
            y4[c4] = r;

            if constexpr (do_convert) {
                float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
                amax = warp_reduce_max<8>(amax);

                const float  d  = amax / 127.0f;
                const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(r.x / d);
                const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(r.y / d);
                const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(r.z / d);
                const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(r.w / d);
                const int   sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

                block_q8_1 * b = q8c + (c_base >> 5) + (lane >> 3);
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                ((char4 *) b->qs)[lane & 7] = qv;
                if ((lane & 7) == 0) {
                    b->ds = make_half2(d, d * sum);
                }
            } else if (fn_dst.X != nullptr) {
                xs[p]   = r;
                fn_amax = fmaxf(fn_amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
            }
        }
    }

    if constexpr (do_convert) {
        const int n_blocks = (int) (n_embd / QK8_1);
        const int n_padded = (int) (GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1);
        for (int ib = n_blocks + tid; ib < n_padded; ib += 256) {
            block_q8_1 * b = q8c + ib;
            #pragma unroll
            for (int j = 0; j < QK8_1 / 4; ++j) {
                ((int *) b->qs)[j] = 0;
            }
            b->ds = make_half2(0.0f, 0.0f);
        }
    } else if (fn_dst.X != nullptr) {
#if defined(FP16_AVAILABLE)
        fn_amax = warp_reduce_max<32>(fn_amax);
        if (lane == 0) {
            s_amax[warp_id] = fn_amax;
        }
        __syncthreads();
        if (warp_id == 0) {
            float mv = (lane < 8) ? s_amax[lane] : 0.0f;
            mv = warp_reduce_max<32>(mv);
            if (lane == 0) {
                s_amax[0] = mv;
            }
        }
        __syncthreads();
        const float mv   = s_amax[0];
        const float gain = ggml_cuda_fn_gain((int) n_embd);
        const float s    = mv > 0.0f ? gain / mv : 0.0f;
        uint2 * X4 = reinterpret_cast<uint2 *>(fn_dst.X + tok * n_embd);
        #pragma unroll
        for (int p = 0; p < MAX_PASSES; ++p) {
            const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
            if (c_base < n_embd) {
                const int64_t c4 = (c_base >> 2) + lane;
                X4[c4] = hc_pack_fn_half4(xs[p], s);
            }
        }
        if (tid == 0) {
            fn_dst.xs[tok] = mv > 0.0f ? mv / gain : 0.0f;
        }
#else
        GGML_UNUSED(s_amax);
#endif
    }
}

template <typename W_T>
static __global__ void __launch_bounds__(256)
nemochonk_hc_read_norm_k3_m1_generic(
        const W_T *   w_ptr,
        const float * streams,
        const float * norm_ptr,
        float *       dst,
        int64_t       n_embd,
        int64_t       norm_s1,
        float         eps) {
    ggml_cuda_pdl_lc();

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float w0 = tiny_hc_ldg_w(w_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_ptr, 2);

    __shared__ float s_sum[8];

    const float * x_row = streams + tok * n_embd * 3;
    const float * n_row = norm_ptr + tok * norm_s1;
    float *       y_row = dst + tok * n_embd;

    float sum_sq = 0.0f;
    for (int64_t c = tid; c < n_embd; c += 256) {
        const int64_t off = c * 3;
        const float v = fmaf(w0, x_row[off + 0], fmaf(w1, x_row[off + 1], w2 * x_row[off + 2]));
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum<32>(sum_sq);
    if (lane == 0) {
        s_sum[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = warp_reduce_sum<32>(t);
        if (lane == 0) {
            s_sum[0] = rsqrtf(t / (float) n_embd + eps);
        }
    }
    __syncthreads();

    const float scale = s_sum[0];
    for (int64_t c = tid; c < n_embd; c += 256) {
        const int64_t off = c * 3;
        const float v = fmaf(w0, x_row[off + 0], fmaf(w1, x_row[off + 1], w2 * x_row[off + 2]));
        y_row[c] = scale * v * n_row[c];
    }
}

bool ggml_cuda_nemochonk_hc_read_norm_supported(
        const ggml_tensor * mm_node,
        const ggml_tensor * rmsn_node,
        const ggml_tensor * mul_node) {
    if (!ggml_cuda_nemochonk_hc_read_norm_enabled() ||
            mm_node == nullptr || rmsn_node == nullptr || mul_node == nullptr) {
        return false;
    }
    if (mm_node->op != GGML_OP_MUL_MAT || rmsn_node->op != GGML_OP_RMS_NORM || mul_node->op != GGML_OP_MUL) {
        return false;
    }
    if (ggml_get_src_scale(mm_node, 0) != nullptr || ggml_get_src_scale(mm_node, 1) != nullptr) {
        return false;
    }

    const ggml_tensor * w       = mm_node->src[0];
    const ggml_tensor * streams = mm_node->src[1];
    const ggml_tensor * rms_in  = rmsn_node->src[0];
    if (w == nullptr || streams == nullptr || rms_in == nullptr) {
        return false;
    }

    const bool rms_in_ok = (rms_in == mm_node) ||
                           (rms_in->op == GGML_OP_RESHAPE && rms_in->src[0] == mm_node && rms_in->view_offs == 0);
    if (!rms_in_ok) {
        return false;
    }

    const ggml_tensor * norm = nullptr;
    if (mul_node->src[0] == rmsn_node) {
        norm = mul_node->src[1];
    } else if (mul_node->src[1] == rmsn_node) {
        norm = mul_node->src[0];
    } else {
        return false;
    }
    if (norm == nullptr) {
        return false;
    }

    if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) {
        return false;
    }
    for (const ggml_tensor * t : { streams, mm_node, rms_in, rmsn_node, norm, mul_node }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    for (const ggml_tensor * t : { w, streams, mm_node, rms_in, rmsn_node, norm, mul_node }) {
        if (t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
            return false;
        }
    }

    const int64_t n_embd   = rmsn_node->ne[0];
    const int64_t n_tokens = rmsn_node->ne[1];
    if (n_embd < 1 || n_tokens < 1) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rmsn_node->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }

    if (w->ne[0] != 3 || w->ne[1] != 1 ||
            streams->ne[0] != 3 || streams->ne[1] != n_embd * n_tokens ||
            mm_node->ne[0] != 1 || mm_node->ne[1] != n_embd * n_tokens ||
            rms_in->ne[0] != n_embd || rms_in->ne[1] != n_tokens ||
            mul_node->ne[0] != n_embd || mul_node->ne[1] != n_tokens ||
            norm->ne[0] != n_embd || (norm->ne[1] != 1 && norm->ne[1] != n_tokens)) {
        return false;
    }

    if (ggml_cuda_convert_scratch(mul_node) != nullptr) {
        const bool vec4_ok = (n_embd % 128 == 0) && (n_embd <= 4096) && (n_embd % QK8_1 == 0);
        if (!vec4_ok) {
            return false;
        }
    }

    return true;
}

template <typename W_T>
static void nemochonk_hc_read_norm_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const ggml_tensor * streams,
        const ggml_tensor * norm,
        const ggml_tensor * rmsn_node,
        ggml_tensor *       mul_node) {
    const int64_t n_embd   = rmsn_node->ne[0];
    const int64_t n_tokens = rmsn_node->ne[1];
    const int64_t norm_s1  = (norm->ne[1] == 1) ? 0 : n_embd;

    float eps = 0.0f;
    memcpy(&eps, rmsn_node->op_params, sizeof(float));

    const W_T *   w_d   = (const W_T *)   w->data;
    const float * x_d   = (const float *) streams->data;
    const float * n_d   = (const float *) norm->data;
    float *       dst_d = (float *)       mul_node->data;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_d) |
                             reinterpret_cast<uintptr_t>(n_d) |
                             reinterpret_cast<uintptr_t>(dst_d)) & static_cast<uintptr_t>(15)) == 0;
    const bool vec4_ok = aligned16 && (n_embd % 128 == 0) && (n_embd <= 4096);

    const ggml_cuda_kernel_launch_params launch_params(
            dim3(static_cast<unsigned int>(n_tokens), 1, 1), dim3(256, 1, 1), 0, ctx.stream());

    ggml_tensor * scratch = ggml_cuda_convert_scratch(mul_node);
    const bool can_convert = vec4_ok && scratch != nullptr && ctx.curr_stream_no == 0 && (n_embd % QK8_1 == 0);
    if (can_convert) {
        nemochonk_hc_q8_1_dst q8_dst;
        q8_dst.data       = (block_q8_1 *) scratch->data;
        q8_dst.stride_row = GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1;
        if (n_tokens * q8_dst.stride_row * (int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch)) {
            const ggml_cuda_fn_act_dst no_fn = {};
            if (n_embd <= 3072) {
                ggml_cuda_kernel_launch(nemochonk_hc_read_norm_k3_m1_vec4<W_T, 3, true>, launch_params,
                        w_d, x_d, n_d, dst_d, n_embd, norm_s1, eps, q8_dst, no_fn);
            } else {
                ggml_cuda_kernel_launch(nemochonk_hc_read_norm_k3_m1_vec4<W_T, 4, true>, launch_params,
                        w_d, x_d, n_d, dst_d, n_embd, norm_s1, eps, q8_dst, no_fn);
            }
            ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
            return;
        }
    }

    const nemochonk_hc_q8_1_dst no_q8 = { nullptr, 0 };
    if (vec4_ok) {
        ggml_cuda_fn_act_dst fn_dst = {};
        if (n_tokens <= FN_MAX_T && ggml_cuda_fn_act_producer_fuse_enabled()) {
            ggml_cuda_fn_act_try_reserve(
                    ctx, mul_node, dst_d, n_embd, n_tokens,
                    (int64_t) (mul_node->nb[1] / sizeof(float)), fn_dst.X, fn_dst.xs);
        }
        if (n_embd <= 3072) {
            ggml_cuda_kernel_launch(nemochonk_hc_read_norm_k3_m1_vec4<W_T, 3, false>, launch_params,
                    w_d, x_d, n_d, dst_d, n_embd, norm_s1, eps, no_q8, fn_dst);
        } else {
            ggml_cuda_kernel_launch(nemochonk_hc_read_norm_k3_m1_vec4<W_T, 4, false>, launch_params,
                    w_d, x_d, n_d, dst_d, n_embd, norm_s1, eps, no_q8, fn_dst);
        }
        return;
    }

    ggml_cuda_kernel_launch(nemochonk_hc_read_norm_k3_m1_generic<W_T>, launch_params,
            w_d, x_d, n_d, dst_d, n_embd, norm_s1, eps);
}

void ggml_cuda_op_nemochonk_hc_read_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_node,
        const ggml_tensor * rmsn_node,
        ggml_tensor *       mul_node) {
    const ggml_tensor * w       = mm_node->src[0];
    const ggml_tensor * streams = mm_node->src[1];
    const ggml_tensor * norm    = (mul_node->src[0] == rmsn_node) ? mul_node->src[1] : mul_node->src[0];

    if (rmsn_node->ne[1] <= 0) {
        return;
    }

    switch (w->type) {
        case GGML_TYPE_F32:
            nemochonk_hc_read_norm_launch<float>(ctx, w, streams, norm, rmsn_node, mul_node);
            break;
        case GGML_TYPE_F16:
            nemochonk_hc_read_norm_launch<half>(ctx, w, streams, norm, rmsn_node, mul_node);
            break;
        default:
            GGML_ABORT("unsupported nemochonk hc read weight type: %s", ggml_type_name(w->type));
    }
}

// ============================================================================
// Fused dual NemoChonk HC read + RMS norm + weight mul (attn & moe sharing streams):
//   y_a[tok, c] = rms_norm_c(sum_s w_a[s] * streams[tok, c, s], eps_a) * norm_a[tok, c]
//   y_b[tok, c] = rms_norm_c(sum_s w_b[s] * streams[tok, c, s], eps_b) * norm_b[tok, c]
// Reads `streams` ONCE per token block.
// ============================================================================

static __device__ __forceinline__ void nemochonk_hc_store_q8_1_vec4(
        const float4 & r,
        block_q8_1 *   q8c,
        const int64_t  c_base,
        const int      lane) {
    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = warp_reduce_max<8>(amax);

    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(r.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(r.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(r.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(r.w / d);
    const int   sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

    block_q8_1 * b = q8c + (c_base >> 5) + (lane >> 3);
    char4 qv;
    qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
    ((char4 *) b->qs)[lane & 7] = qv;
    if ((lane & 7) == 0) {
        b->ds = make_half2(d, d * sum);
    }
}

static __device__ __forceinline__ void nemochonk_hc_zero_q8_1_pad(
        block_q8_1 *  q8c,
        const int64_t n_embd,
        const int     tid) {
    const int n_blocks = (int) (n_embd / QK8_1);
    const int n_padded = (int) (GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1);
    for (int ib = n_blocks + tid; ib < n_padded; ib += 256) {
        block_q8_1 * b = q8c + ib;
        #pragma unroll
        for (int j = 0; j < QK8_1 / 4; ++j) {
            ((int *) b->qs)[j] = 0;
        }
        b->ds = make_half2(0.0f, 0.0f);
    }
}

template <typename W_T, int MAX_PASSES, bool do_convert>
static __global__ void __launch_bounds__(256)
nemochonk_hc_read_norm_dual_k3_m1_vec4(
        const W_T *                w_a_ptr,
        const W_T *                w_b_ptr,
        const float *              streams,
        const float *              norm_a_ptr,
        const float *              norm_b_ptr,
        float *                    dst_a,
        float *                    dst_b,
        int64_t                    n_embd,
        int64_t                    norm_a_s1,
        int64_t                    norm_b_s1,
        float                      eps_a,
        float                      eps_b,
        nemochonk_hc_q8_1_dst      q8_dst_a,
        nemochonk_hc_q8_1_dst      q8_dst_b,
        const ggml_cuda_fn_act_dst fn_dst_a = {},
        const ggml_cuda_fn_act_dst fn_dst_b = {}) {
    ggml_cuda_pdl_lc();

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float wa0 = tiny_hc_ldg_w(w_a_ptr, 0);
    const float wa1 = tiny_hc_ldg_w(w_a_ptr, 1);
    const float wa2 = tiny_hc_ldg_w(w_a_ptr, 2);
    const float wb0 = tiny_hc_ldg_w(w_b_ptr, 0);
    const float wb1 = tiny_hc_ldg_w(w_b_ptr, 1);
    const float wb2 = tiny_hc_ldg_w(w_b_ptr, 2);

    __shared__ float4 tile[8][96];
    __shared__ float  s_sum_a[8];
    __shared__ float  s_sum_b[8];
    __shared__ float  s_amax_a[8];
    __shared__ float  s_amax_b[8];

    const float4 * x4  = reinterpret_cast<const float4 *>(streams + tok * n_embd * 3);
    const float4 * na4 = reinterpret_cast<const float4 *>(norm_a_ptr + tok * norm_a_s1);
    const float4 * nb4 = reinterpret_cast<const float4 *>(norm_b_ptr + tok * norm_b_s1);
    float4 *       ya4 = reinterpret_cast<float4 *>(dst_a + tok * n_embd);
    float4 *       yb4 = reinterpret_cast<float4 *>(dst_b + tok * n_embd);

    float4 xs_a[MAX_PASSES];
    float4 xs_b[MAX_PASSES];
    float  sum_sq_a = 0.0f;
    float  sum_sq_b = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
        if (c_base < n_embd) {
            float4 * s = tile[warp_id];
            const int64_t x_base4 = (c_base >> 2) * 3 + lane;
            s[ 0 + lane] = x4[x_base4 +  0];
            s[32 + lane] = x4[x_base4 + 32];
            s[64 + lane] = x4[x_base4 + 64];
            __syncwarp();

            const float4 v0 = s[3 * lane + 0];
            const float4 v1 = s[3 * lane + 1];
            const float4 v2 = s[3 * lane + 2];
            __syncwarp();

            float4 oa;
            oa.x = fmaf(wa0, v0.x, fmaf(wa1, v0.y, wa2 * v0.z));
            oa.y = fmaf(wa0, v0.w, fmaf(wa1, v1.x, wa2 * v1.y));
            oa.z = fmaf(wa0, v1.z, fmaf(wa1, v1.w, wa2 * v2.x));
            oa.w = fmaf(wa0, v2.y, fmaf(wa1, v2.z, wa2 * v2.w));
            xs_a[p] = oa;
            sum_sq_a += oa.x * oa.x + oa.y * oa.y + oa.z * oa.z + oa.w * oa.w;

            float4 ob;
            ob.x = fmaf(wb0, v0.x, fmaf(wb1, v0.y, wb2 * v0.z));
            ob.y = fmaf(wb0, v0.w, fmaf(wb1, v1.x, wb2 * v1.y));
            ob.z = fmaf(wb0, v1.z, fmaf(wb1, v1.w, wb2 * v2.x));
            ob.w = fmaf(wb0, v2.y, fmaf(wb1, v2.z, wb2 * v2.w));
            xs_b[p] = ob;
            sum_sq_b += ob.x * ob.x + ob.y * ob.y + ob.z * ob.z + ob.w * ob.w;
        }
    }

    sum_sq_a = warp_reduce_sum<32>(sum_sq_a);
    sum_sq_b = warp_reduce_sum<32>(sum_sq_b);
    if (lane == 0) {
        s_sum_a[warp_id] = sum_sq_a;
        s_sum_b[warp_id] = sum_sq_b;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ta = (lane < 8) ? s_sum_a[lane] : 0.0f;
        float tb = (lane < 8) ? s_sum_b[lane] : 0.0f;
        ta = warp_reduce_sum<32>(ta);
        tb = warp_reduce_sum<32>(tb);
        if (lane == 0) {
            s_sum_a[0] = rsqrtf(ta / (float) n_embd + eps_a);
            s_sum_b[0] = rsqrtf(tb / (float) n_embd + eps_b);
        }
    }
    __syncthreads();

    const float scale_a = s_sum_a[0];
    const float scale_b = s_sum_b[0];

    block_q8_1 * q8a = nullptr;
    block_q8_1 * q8b = nullptr;
    if constexpr (do_convert) {
        q8a = q8_dst_a.data ? (q8_dst_a.data + tok * q8_dst_a.stride_row) : nullptr;
        q8b = q8_dst_b.data ? (q8_dst_b.data + tok * q8_dst_b.stride_row) : nullptr;
        GGML_UNUSED_VARS(fn_dst_a, fn_dst_b);
    } else {
        GGML_UNUSED(q8_dst_a);
        GGML_UNUSED(q8_dst_b);
    }

    float fn_amax_a = 0.0f;
    float fn_amax_b = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
        if (c_base < n_embd) {
            const int64_t c4 = (c_base >> 2) + lane;

            const float4 ma = (norm_a_s1 == 0) ? __ldg(na4 + c4) : na4[c4];
            const float4 xa = xs_a[p];
            const float4 ra = make_float4(scale_a * xa.x * ma.x,
                                          scale_a * xa.y * ma.y,
                                          scale_a * xa.z * ma.z,
                                          scale_a * xa.w * ma.w);
            ya4[c4] = ra;

            const float4 mb = (norm_b_s1 == 0) ? __ldg(nb4 + c4) : nb4[c4];
            const float4 xb = xs_b[p];
            const float4 rb = make_float4(scale_b * xb.x * mb.x,
                                          scale_b * xb.y * mb.y,
                                          scale_b * xb.z * mb.z,
                                          scale_b * xb.w * mb.w);
            yb4[c4] = rb;

            if constexpr (do_convert) {
                if (q8a != nullptr) {
                    nemochonk_hc_store_q8_1_vec4(ra, q8a, c_base, lane);
                }
                if (q8b != nullptr) {
                    nemochonk_hc_store_q8_1_vec4(rb, q8b, c_base, lane);
                }
            } else {
                if (fn_dst_a.X != nullptr) {
                    xs_a[p]   = ra;
                    fn_amax_a = fmaxf(fn_amax_a, fmaxf(fmaxf(fabsf(ra.x), fabsf(ra.y)), fmaxf(fabsf(ra.z), fabsf(ra.w))));
                }
                if (fn_dst_b.X != nullptr) {
                    xs_b[p]   = rb;
                    fn_amax_b = fmaxf(fn_amax_b, fmaxf(fmaxf(fabsf(rb.x), fabsf(rb.y)), fmaxf(fabsf(rb.z), fabsf(rb.w))));
                }
            }
        }
    }

    if constexpr (do_convert) {
        if (q8a != nullptr) {
            nemochonk_hc_zero_q8_1_pad(q8a, n_embd, tid);
        }
        if (q8b != nullptr) {
            nemochonk_hc_zero_q8_1_pad(q8b, n_embd, tid);
        }
    } else if (fn_dst_a.X != nullptr || fn_dst_b.X != nullptr) {
#if defined(FP16_AVAILABLE)
        if (fn_dst_a.X != nullptr) {
            fn_amax_a = warp_reduce_max<32>(fn_amax_a);
            if (lane == 0) {
                s_amax_a[warp_id] = fn_amax_a;
            }
        }
        if (fn_dst_b.X != nullptr) {
            fn_amax_b = warp_reduce_max<32>(fn_amax_b);
            if (lane == 0) {
                s_amax_b[warp_id] = fn_amax_b;
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            if (fn_dst_a.X != nullptr) {
                float ma_v = (lane < 8) ? s_amax_a[lane] : 0.0f;
                ma_v = warp_reduce_max<32>(ma_v);
                if (lane == 0) {
                    s_amax_a[0] = ma_v;
                }
            }
            if (fn_dst_b.X != nullptr) {
                float mb_v = (lane < 8) ? s_amax_b[lane] : 0.0f;
                mb_v = warp_reduce_max<32>(mb_v);
                if (lane == 0) {
                    s_amax_b[0] = mb_v;
                }
            }
        }
        __syncthreads();
        const float gain = ggml_cuda_fn_gain((int) n_embd);
        if (fn_dst_a.X != nullptr) {
            const float ma_v = s_amax_a[0];
            const float sa   = ma_v > 0.0f ? gain / ma_v : 0.0f;
            uint2 * Xa4 = reinterpret_cast<uint2 *>(fn_dst_a.X + tok * n_embd);
            #pragma unroll
            for (int p = 0; p < MAX_PASSES; ++p) {
                const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
                if (c_base < n_embd) {
                    const int64_t c4 = (c_base >> 2) + lane;
                    Xa4[c4] = hc_pack_fn_half4(xs_a[p], sa);
                }
            }
            if (tid == 0) {
                fn_dst_a.xs[tok] = ma_v > 0.0f ? ma_v / gain : 0.0f;
            }
        }
        if (fn_dst_b.X != nullptr) {
            const float mb_v = s_amax_b[0];
            const float sb   = mb_v > 0.0f ? gain / mb_v : 0.0f;
            uint2 * Xb4 = reinterpret_cast<uint2 *>(fn_dst_b.X + tok * n_embd);
            #pragma unroll
            for (int p = 0; p < MAX_PASSES; ++p) {
                const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
                if (c_base < n_embd) {
                    const int64_t c4 = (c_base >> 2) + lane;
                    Xb4[c4] = hc_pack_fn_half4(xs_b[p], sb);
                }
            }
            if (tid == 0) {
                fn_dst_b.xs[tok] = mb_v > 0.0f ? mb_v / gain : 0.0f;
            }
        }
#else
        GGML_UNUSED_VARS(s_amax_a, s_amax_b);
#endif
    }
}

template <typename W_T>
static __global__ void __launch_bounds__(256)
nemochonk_hc_read_norm_dual_k3_m1_generic(
        const W_T *   w_a_ptr,
        const W_T *   w_b_ptr,
        const float * streams,
        const float * norm_a_ptr,
        const float * norm_b_ptr,
        float *       dst_a,
        float *       dst_b,
        int64_t       n_embd,
        int64_t       norm_a_s1,
        int64_t       norm_b_s1,
        float         eps_a,
        float         eps_b) {
    ggml_cuda_pdl_lc();

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float wa0 = tiny_hc_ldg_w(w_a_ptr, 0);
    const float wa1 = tiny_hc_ldg_w(w_a_ptr, 1);
    const float wa2 = tiny_hc_ldg_w(w_a_ptr, 2);
    const float wb0 = tiny_hc_ldg_w(w_b_ptr, 0);
    const float wb1 = tiny_hc_ldg_w(w_b_ptr, 1);
    const float wb2 = tiny_hc_ldg_w(w_b_ptr, 2);

    __shared__ float s_sum_a[8];
    __shared__ float s_sum_b[8];

    const float * x_row  = streams + tok * n_embd * 3;
    const float * na_row = norm_a_ptr + tok * norm_a_s1;
    const float * nb_row = norm_b_ptr + tok * norm_b_s1;
    float *       ya_row = dst_a + tok * n_embd;
    float *       yb_row = dst_b + tok * n_embd;

    float sum_sq_a = 0.0f;
    float sum_sq_b = 0.0f;
    for (int64_t c = tid; c < n_embd; c += 256) {
        const int64_t off = c * 3;
        const float x0 = x_row[off + 0];
        const float x1 = x_row[off + 1];
        const float x2 = x_row[off + 2];
        const float va = fmaf(wa0, x0, fmaf(wa1, x1, wa2 * x2));
        const float vb = fmaf(wb0, x0, fmaf(wb1, x1, wb2 * x2));
        sum_sq_a += va * va;
        sum_sq_b += vb * vb;
    }

    sum_sq_a = warp_reduce_sum<32>(sum_sq_a);
    sum_sq_b = warp_reduce_sum<32>(sum_sq_b);
    if (lane == 0) {
        s_sum_a[warp_id] = sum_sq_a;
        s_sum_b[warp_id] = sum_sq_b;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ta = (lane < 8) ? s_sum_a[lane] : 0.0f;
        float tb = (lane < 8) ? s_sum_b[lane] : 0.0f;
        ta = warp_reduce_sum<32>(ta);
        tb = warp_reduce_sum<32>(tb);
        if (lane == 0) {
            s_sum_a[0] = rsqrtf(ta / (float) n_embd + eps_a);
            s_sum_b[0] = rsqrtf(tb / (float) n_embd + eps_b);
        }
    }
    __syncthreads();

    const float scale_a = s_sum_a[0];
    const float scale_b = s_sum_b[0];
    for (int64_t c = tid; c < n_embd; c += 256) {
        const int64_t off = c * 3;
        const float x0 = x_row[off + 0];
        const float x1 = x_row[off + 1];
        const float x2 = x_row[off + 2];
        const float va = fmaf(wa0, x0, fmaf(wa1, x1, wa2 * x2));
        const float vb = fmaf(wb0, x0, fmaf(wb1, x1, wb2 * x2));
        ya_row[c] = scale_a * va * na_row[c];
        yb_row[c] = scale_b * vb * nb_row[c];
    }
}

bool ggml_cuda_nemochonk_hc_read_norm_dual_supported(
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        const ggml_tensor * mul_a,
        const ggml_tensor * mm_b,
        const ggml_tensor * rmsn_b,
        const ggml_tensor * mul_b) {
    if (!ggml_cuda_nemochonk_hc_read_norm_dual_enabled()) {
        return false;
    }
    if (!ggml_cuda_nemochonk_hc_read_norm_supported(mm_a, rmsn_a, mul_a) ||
            !ggml_cuda_nemochonk_hc_read_norm_supported(mm_b, rmsn_b, mul_b)) {
        return false;
    }
    if (mm_a->src[1] != mm_b->src[1] ||
            mm_a->src[0]->type != mm_b->src[0]->type ||
            rmsn_a->ne[0] != rmsn_b->ne[0] ||
            rmsn_a->ne[1] != rmsn_b->ne[1]) {
        return false;
    }
    return true;
}

template <typename W_T>
static void nemochonk_hc_read_norm_dual_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_a,
        const ggml_tensor * w_b,
        const ggml_tensor * streams,
        const ggml_tensor * norm_a,
        const ggml_tensor * norm_b,
        const ggml_tensor * rmsn_a,
        const ggml_tensor * rmsn_b,
        ggml_tensor *       mul_a,
        ggml_tensor *       mul_b) {
    const int64_t n_embd    = rmsn_a->ne[0];
    const int64_t n_tokens  = rmsn_a->ne[1];
    const int64_t norm_a_s1 = (norm_a->ne[1] == 1) ? 0 : n_embd;
    const int64_t norm_b_s1 = (norm_b->ne[1] == 1) ? 0 : n_embd;

    float eps_a = 0.0f;
    float eps_b = 0.0f;
    memcpy(&eps_a, rmsn_a->op_params, sizeof(float));
    memcpy(&eps_b, rmsn_b->op_params, sizeof(float));

    const W_T *   wa_d    = (const W_T *)   w_a->data;
    const W_T *   wb_d    = (const W_T *)   w_b->data;
    const float * x_d     = (const float *) streams->data;
    const float * na_d    = (const float *) norm_a->data;
    const float * nb_d    = (const float *) norm_b->data;
    float *       dst_a_d = (float *)       mul_a->data;
    float *       dst_b_d = (float *)       mul_b->data;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_d) |
                             reinterpret_cast<uintptr_t>(na_d) |
                             reinterpret_cast<uintptr_t>(nb_d) |
                             reinterpret_cast<uintptr_t>(dst_a_d) |
                             reinterpret_cast<uintptr_t>(dst_b_d)) & static_cast<uintptr_t>(15)) == 0;
    const bool vec4_ok = aligned16 && (n_embd % 128 == 0) && (n_embd <= 4096);

    const ggml_cuda_kernel_launch_params launch_params(
            dim3(static_cast<unsigned int>(n_tokens), 1, 1), dim3(256, 1, 1), 0, ctx.stream());

    nemochonk_hc_q8_1_dst q8_dst_a = { nullptr, 0 };
    nemochonk_hc_q8_1_dst q8_dst_b = { nullptr, 0 };
    ggml_tensor * scratch_a = ggml_cuda_convert_scratch(mul_a);
    ggml_tensor * scratch_b = ggml_cuda_convert_scratch(mul_b);
    if (vec4_ok && ctx.curr_stream_no == 0 && (n_embd % QK8_1 == 0)) {
        const int64_t stride_row = GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1;
        const int64_t need_bytes = n_tokens * stride_row * (int64_t) sizeof(block_q8_1);
        if (scratch_a != nullptr && need_bytes <= (int64_t) ggml_nbytes(scratch_a)) {
            q8_dst_a.data       = (block_q8_1 *) scratch_a->data;
            q8_dst_a.stride_row = stride_row;
        }
        if (scratch_b != nullptr && need_bytes <= (int64_t) ggml_nbytes(scratch_b)) {
            q8_dst_b.data       = (block_q8_1 *) scratch_b->data;
            q8_dst_b.stride_row = stride_row;
        }
    }

    if (q8_dst_a.data != nullptr || q8_dst_b.data != nullptr) {
        const ggml_cuda_fn_act_dst no_fn = {};
        if (n_embd <= 3072) {
            ggml_cuda_kernel_launch(nemochonk_hc_read_norm_dual_k3_m1_vec4<W_T, 3, true>, launch_params,
                    wa_d, wb_d, x_d, na_d, nb_d, dst_a_d, dst_b_d, n_embd, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b, no_fn, no_fn);
        } else {
            ggml_cuda_kernel_launch(nemochonk_hc_read_norm_dual_k3_m1_vec4<W_T, 4, true>, launch_params,
                    wa_d, wb_d, x_d, na_d, nb_d, dst_a_d, dst_b_d, n_embd, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b, no_fn, no_fn);
        }
        if (q8_dst_a.data != nullptr) {
            ctx.convert_scratch_set(scratch_a, n_tokens, GGML_TYPE_Q8_1);
        }
        if (q8_dst_b.data != nullptr) {
            ctx.convert_scratch_set(scratch_b, n_tokens, GGML_TYPE_Q8_1);
        }
        return;
    }

    if (vec4_ok) {
        ggml_cuda_fn_act_dst fn_dst_a = {};
        ggml_cuda_fn_act_dst fn_dst_b = {};
        if (n_tokens <= FN_MAX_T && ggml_cuda_fn_act_producer_fuse_enabled()) {
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(dst_a_d);
            const uintptr_t a1 = a0 + ggml_nbytes(mul_a);
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(dst_b_d);
            const uintptr_t b1 = b0 + ggml_nbytes(mul_b);
            if (!(a0 < b1 && b0 < a1)) {
                ggml_cuda_fn_act_try_reserve(
                        ctx, mul_a, dst_a_d, n_embd, n_tokens,
                        (int64_t) (mul_a->nb[1] / sizeof(float)), fn_dst_a.X, fn_dst_a.xs);
                ggml_cuda_fn_act_try_reserve(
                        ctx, mul_b, dst_b_d, n_embd, n_tokens,
                        (int64_t) (mul_b->nb[1] / sizeof(float)), fn_dst_b.X, fn_dst_b.xs);
            }
        }
        if (n_embd <= 3072) {
            ggml_cuda_kernel_launch(nemochonk_hc_read_norm_dual_k3_m1_vec4<W_T, 3, false>, launch_params,
                    wa_d, wb_d, x_d, na_d, nb_d, dst_a_d, dst_b_d, n_embd, norm_a_s1, norm_b_s1, eps_a, eps_b,
                    q8_dst_a, q8_dst_b, fn_dst_a, fn_dst_b);
        } else {
            ggml_cuda_kernel_launch(nemochonk_hc_read_norm_dual_k3_m1_vec4<W_T, 4, false>, launch_params,
                    wa_d, wb_d, x_d, na_d, nb_d, dst_a_d, dst_b_d, n_embd, norm_a_s1, norm_b_s1, eps_a, eps_b,
                    q8_dst_a, q8_dst_b, fn_dst_a, fn_dst_b);
        }
        return;
    }

    ggml_cuda_kernel_launch(nemochonk_hc_read_norm_dual_k3_m1_generic<W_T>, launch_params,
            wa_d, wb_d, x_d, na_d, nb_d, dst_a_d, dst_b_d, n_embd, norm_a_s1, norm_b_s1, eps_a, eps_b);
}

void ggml_cuda_op_nemochonk_hc_read_norm_dual(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        ggml_tensor *       mul_a,
        const ggml_tensor * mm_b,
        const ggml_tensor * rmsn_b,
        ggml_tensor *       mul_b) {
    const ggml_tensor * w_a     = mm_a->src[0];
    const ggml_tensor * w_b     = mm_b->src[0];
    const ggml_tensor * streams = mm_a->src[1];
    const ggml_tensor * norm_a  = (mul_a->src[0] == rmsn_a) ? mul_a->src[1] : mul_a->src[0];
    const ggml_tensor * norm_b  = (mul_b->src[0] == rmsn_b) ? mul_b->src[1] : mul_b->src[0];

    if (rmsn_a->ne[1] <= 0) {
        return;
    }

    switch (w_a->type) {
        case GGML_TYPE_F32:
            nemochonk_hc_read_norm_dual_launch<float>(ctx, w_a, w_b, streams, norm_a, norm_b, rmsn_a, rmsn_b, mul_a, mul_b);
            break;
        case GGML_TYPE_F16:
            nemochonk_hc_read_norm_dual_launch<half>(ctx, w_a, w_b, streams, norm_a, norm_b, rmsn_a, rmsn_b, mul_a, mul_b);
            break;
        default:
            GGML_ABORT("unsupported nemochonk hc read dual weight type: %s", ggml_type_name(w_a->type));
    }
}

// ============================================================================
// Fused NemoChonk HC write + read(+norm) (single and dual):
//   streams'[tok, c, s] = sum_k mix[s, k] * streams[tok, c, k] + w_wr[s] * u[tok, c]
//   y_a[tok, c] = rms_norm_c(sum_s w_a[s] * streams'[tok, c, s], eps_a) * norm_a[tok, c]
//   y_b[tok, c] = rms_norm_c(sum_s w_b[s] * streams'[tok, c, s], eps_b) * norm_b[tok, c] (if DUAL)
// Stores streams' once (safe in-place when streams_out == streams_in) and computes
// read+norm directly from registers without re-reading streams'.
// ============================================================================

template <typename MIX_T, typename W_T, int MAX_PASSES, bool DUAL, bool do_convert, bool HAS_U2 = false>
static __global__ void __launch_bounds__(256)
nemochonk_hc_write_read_norm_k3_m1_vec4(
        const MIX_T *          mix_ptr,
        const float *          streams_in,
        const float *          w_wr_ptr,
        const float *          u1_ptr,
        const float *          u2_ptr,
        float *                streams_out,
        const W_T *            w_a_ptr,
        const W_T *            w_b_ptr,
        const float *          norm_a_ptr,
        const float *          norm_b_ptr,
        float *                dst_a,
        float *                dst_b,
        int64_t                n_embd,
        int64_t                u1_s1,
        int64_t                u2_s1,
        int64_t                norm_a_s1,
        int64_t                norm_b_s1,
        float                  eps_a,
        float                  eps_b,
        nemochonk_hc_q8_1_dst  q8_dst_a,
        nemochonk_hc_q8_1_dst  q8_dst_b) {
    ggml_cuda_pdl_lc();

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_ldg_w(mix_ptr, 0);
    const float m10 = tiny_hc_ldg_w(mix_ptr, 1);
    const float m20 = tiny_hc_ldg_w(mix_ptr, 2);
    const float m01 = tiny_hc_ldg_w(mix_ptr, 3);
    const float m11 = tiny_hc_ldg_w(mix_ptr, 4);
    const float m21 = tiny_hc_ldg_w(mix_ptr, 5);
    const float m02 = tiny_hc_ldg_w(mix_ptr, 6);
    const float m12 = tiny_hc_ldg_w(mix_ptr, 7);
    const float m22 = tiny_hc_ldg_w(mix_ptr, 8);

    const float w0 = tiny_hc_ldg_w(w_wr_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_wr_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_wr_ptr, 2);

    const float wa0 = tiny_hc_ldg_w(w_a_ptr, 0);
    const float wa1 = tiny_hc_ldg_w(w_a_ptr, 1);
    const float wa2 = tiny_hc_ldg_w(w_a_ptr, 2);

    float wb0 = 0.0f, wb1 = 0.0f, wb2 = 0.0f;
    if constexpr (DUAL) {
        wb0 = tiny_hc_ldg_w(w_b_ptr, 0);
        wb1 = tiny_hc_ldg_w(w_b_ptr, 1);
        wb2 = tiny_hc_ldg_w(w_b_ptr, 2);
    } else {
        GGML_UNUSED(w_b_ptr);
    }

    __shared__ float4 tile[8][96];
    __shared__ float  s_sum_a[8];
    __shared__ float  s_sum_b[DUAL ? 8 : 1];

    const float4 * x4       = reinterpret_cast<const float4 *>(streams_in  + tok * n_embd * 3);
    const float4 * u1_4_ptr = reinterpret_cast<const float4 *>(u1_ptr      + tok * u1_s1);
    const float4 * u2_4_ptr = nullptr;
    if constexpr (HAS_U2) {
        u2_4_ptr = reinterpret_cast<const float4 *>(u2_ptr + tok * u2_s1);
    } else {
        GGML_UNUSED_VARS(u2_ptr, u2_s1);
    }
    float4 *       sy4      = reinterpret_cast<float4 *>      (streams_out + tok * n_embd * 3);
    const float4 * na4      = reinterpret_cast<const float4 *>(norm_a_ptr  + tok * norm_a_s1);
    float4 *       ya4      = reinterpret_cast<float4 *>      (dst_a       + tok * n_embd);

    const float4 * nb4 = nullptr;
    float4 *       yb4 = nullptr;
    if constexpr (DUAL) {
        nb4 = reinterpret_cast<const float4 *>(norm_b_ptr + tok * norm_b_s1);
        yb4 = reinterpret_cast<float4 *>      (dst_b      + tok * n_embd);
    } else {
        GGML_UNUSED(norm_b_ptr);
        GGML_UNUSED(dst_b);
        GGML_UNUSED(norm_b_s1);
        GGML_UNUSED(eps_b);
    }

    float4 xs_a[MAX_PASSES];
    float4 xs_b[DUAL ? MAX_PASSES : 1];
    float  sum_sq_a = 0.0f;
    float  sum_sq_b = 0.0f;

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
        if (c_base < n_embd) {
            float4 * s = tile[warp_id];
            const int64_t c4      = (c_base >> 2) + lane;
            const int64_t x_base4 = (c_base >> 2) * 3 + lane;
            float4        u4      = u1_4_ptr[c4];
            if constexpr (HAS_U2) {
                const float4 b4 = u2_4_ptr[c4];
                u4.x += b4.x;
                u4.y += b4.y;
                u4.z += b4.z;
                u4.w += b4.w;
            }
            s[ 0 + lane] = x4[x_base4 +  0];
            s[32 + lane] = x4[x_base4 + 32];
            s[64 + lane] = x4[x_base4 + 64];
            __syncwarp();

            const float4 v0 = s[3 * lane + 0];
            const float4 v1 = s[3 * lane + 1];
            const float4 v2 = s[3 * lane + 2];

            // Each lane overwrites the exact same s[3*lane+0..2] it just read (strictly disjoint across lanes).
            float4 o0, o1, o2;
            hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v0.x, v0.y, v0.z, u4.x, o0.x, o0.y, o0.z);
            hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v0.w, v1.x, v1.y, u4.y, o0.w, o1.x, o1.y);
            hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v1.z, v1.w, v2.x, u4.z, o1.z, o1.w, o2.x);
            hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v2.y, v2.z, v2.w, u4.w, o2.y, o2.z, o2.w);

            s[3 * lane + 0] = o0;
            s[3 * lane + 1] = o1;
            s[3 * lane + 2] = o2;

            // Compute read+norm projections from registers while STS.128 drains before __syncwarp().
            float4 oa;
            oa.x = fmaf(wa0, o0.x, fmaf(wa1, o0.y, wa2 * o0.z));
            oa.y = fmaf(wa0, o0.w, fmaf(wa1, o1.x, wa2 * o1.y));
            oa.z = fmaf(wa0, o1.z, fmaf(wa1, o1.w, wa2 * o2.x));
            oa.w = fmaf(wa0, o2.y, fmaf(wa1, o2.z, wa2 * o2.w));
            xs_a[p] = oa;
            sum_sq_a += oa.x * oa.x + oa.y * oa.y + oa.z * oa.z + oa.w * oa.w;

            if constexpr (DUAL) {
                float4 ob;
                ob.x = fmaf(wb0, o0.x, fmaf(wb1, o0.y, wb2 * o0.z));
                ob.y = fmaf(wb0, o0.w, fmaf(wb1, o1.x, wb2 * o1.y));
                ob.z = fmaf(wb0, o1.z, fmaf(wb1, o1.w, wb2 * o2.x));
                ob.w = fmaf(wb0, o2.y, fmaf(wb1, o2.z, wb2 * o2.w));
                xs_b[p] = ob;
                sum_sq_b += ob.x * ob.x + ob.y * ob.y + ob.z * ob.z + ob.w * ob.w;
            }
            __syncwarp();

            sy4[x_base4 +  0] = s[ 0 + lane];
            sy4[x_base4 + 32] = s[32 + lane];
            sy4[x_base4 + 64] = s[64 + lane];
            if constexpr (MAX_PASSES > 1) {
                if (p + 1 < MAX_PASSES) {
                    __syncwarp();
                }
            }
        }
    }

    sum_sq_a = warp_reduce_sum<32>(sum_sq_a);
    if constexpr (DUAL) {
        sum_sq_b = warp_reduce_sum<32>(sum_sq_b);
    }
    if (lane == 0) {
        s_sum_a[warp_id] = sum_sq_a;
        if constexpr (DUAL) {
            s_sum_b[warp_id] = sum_sq_b;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float ta = (lane < 8) ? s_sum_a[lane] : 0.0f;
        ta = warp_reduce_sum<32>(ta);
        if constexpr (DUAL) {
            float tb = (lane < 8) ? s_sum_b[lane] : 0.0f;
            tb = warp_reduce_sum<32>(tb);
            if (lane == 0) {
                s_sum_a[0] = rsqrtf(ta / (float) n_embd + eps_a);
                s_sum_b[0] = rsqrtf(tb / (float) n_embd + eps_b);
            }
        } else {
            if (lane == 0) {
                s_sum_a[0] = rsqrtf(ta / (float) n_embd + eps_a);
            }
        }
    }
    __syncthreads();

    const float scale_a = s_sum_a[0];
    const float scale_b = DUAL ? s_sum_b[0] : 0.0f;

    block_q8_1 * q8a = nullptr;
    block_q8_1 * q8b = nullptr;
    if constexpr (do_convert) {
        q8a = q8_dst_a.data ? (q8_dst_a.data + tok * q8_dst_a.stride_row) : nullptr;
        if constexpr (DUAL) {
            q8b = q8_dst_b.data ? (q8_dst_b.data + tok * q8_dst_b.stride_row) : nullptr;
        } else {
            GGML_UNUSED(q8_dst_b);
        }
    } else {
        GGML_UNUSED(q8_dst_a);
        GGML_UNUSED(q8_dst_b);
    }

    #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
        const int64_t c_base = ((int64_t) p * 8 + warp_id) * 128;
        if (c_base < n_embd) {
            const int64_t c4 = (c_base >> 2) + lane;

            const float4 ma = (norm_a_s1 == 0) ? __ldg(na4 + c4) : na4[c4];
            const float4 xa = xs_a[p];
            const float4 ra = make_float4(scale_a * xa.x * ma.x,
                                          scale_a * xa.y * ma.y,
                                          scale_a * xa.z * ma.z,
                                          scale_a * xa.w * ma.w);
            ya4[c4] = ra;

            if constexpr (do_convert) {
                if (q8a != nullptr) {
                    nemochonk_hc_store_q8_1_vec4(ra, q8a, c_base, lane);
                }
            }

            if constexpr (DUAL) {
                const float4 mb = (norm_b_s1 == 0) ? __ldg(nb4 + c4) : nb4[c4];
                const float4 xb = xs_b[p];
                const float4 rb = make_float4(scale_b * xb.x * mb.x,
                                              scale_b * xb.y * mb.y,
                                              scale_b * xb.z * mb.z,
                                              scale_b * xb.w * mb.w);
                yb4[c4] = rb;

                if constexpr (do_convert) {
                    if (q8b != nullptr) {
                        nemochonk_hc_store_q8_1_vec4(rb, q8b, c_base, lane);
                    }
                }
            }
        }
    }

    if constexpr (do_convert) {
        if (q8a != nullptr) {
            nemochonk_hc_zero_q8_1_pad(q8a, n_embd, tid);
        }
        if constexpr (DUAL) {
            if (q8b != nullptr) {
                nemochonk_hc_zero_q8_1_pad(q8b, n_embd, tid);
            }
        }
    }
}

// 24-warp (768-thread) single-pass decode specialization for n_embd == 3072, K == 3, M == 1, !do_convert.
// Each warp owns 128 floats (96 float4s across 3 streams); tile[24][96] + s_sum_a/b = 36,964 / 37,056 B <= 48 KB.
template <typename MIX_T, typename W_T, bool DUAL, bool HAS_U2 = false>
static __global__ void __launch_bounds__(768, 1)
nemochonk_hc_write_read_norm_k3_m1_vec4_decode(
        const MIX_T * mix_ptr,
        const float * streams_in,
        const float * w_wr_ptr,
        const float * u1_ptr,
        const float * u2_ptr,
        float *       streams_out,
        const W_T *   w_a_ptr,
        const W_T *   w_b_ptr,
        const float * norm_a_ptr,
        const float * norm_b_ptr,
        float *       dst_a,
        float *       dst_b,
        int64_t       u1_s1,
        int64_t       u2_s1,
        int64_t       norm_a_s1,
        int64_t       norm_b_s1,
        float                      eps_a,
        float                      eps_b,
        const ggml_cuda_a16_dst    a16_dst_a,
        const ggml_cuda_fn_act_dst fn_dst_a,
        const ggml_cuda_fn_act_dst fn_dst_b) {
    ggml_cuda_pdl_lc();

    constexpr int64_t N_EMBD = 3072;

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_ldg_w(mix_ptr, 0);
    const float m10 = tiny_hc_ldg_w(mix_ptr, 1);
    const float m20 = tiny_hc_ldg_w(mix_ptr, 2);
    const float m01 = tiny_hc_ldg_w(mix_ptr, 3);
    const float m11 = tiny_hc_ldg_w(mix_ptr, 4);
    const float m21 = tiny_hc_ldg_w(mix_ptr, 5);
    const float m02 = tiny_hc_ldg_w(mix_ptr, 6);
    const float m12 = tiny_hc_ldg_w(mix_ptr, 7);
    const float m22 = tiny_hc_ldg_w(mix_ptr, 8);

    const float w0 = tiny_hc_ldg_w(w_wr_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_wr_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_wr_ptr, 2);

    const float wa0 = tiny_hc_ldg_w(w_a_ptr, 0);
    const float wa1 = tiny_hc_ldg_w(w_a_ptr, 1);
    const float wa2 = tiny_hc_ldg_w(w_a_ptr, 2);

    float wb0 = 0.0f, wb1 = 0.0f, wb2 = 0.0f;
    if constexpr (DUAL) {
        wb0 = tiny_hc_ldg_w(w_b_ptr, 0);
        wb1 = tiny_hc_ldg_w(w_b_ptr, 1);
        wb2 = tiny_hc_ldg_w(w_b_ptr, 2);
    } else {
        GGML_UNUSED(w_b_ptr);
    }

    __shared__ float4 tile[24][96];
    __shared__ float  s_sum_a[24];
    __shared__ float  s_sum_b[DUAL ? 24 : 1];
    __shared__ float  s_amax_a[24];
    __shared__ float  s_amax_b[DUAL ? 24 : 1];

    const float4 * x4       = reinterpret_cast<const float4 *>(streams_in  + tok * N_EMBD * 3);
    const float4 * u1_4_ptr = reinterpret_cast<const float4 *>(u1_ptr      + tok * u1_s1);
    const float4 * u2_4_ptr = nullptr;
    if constexpr (HAS_U2) {
        u2_4_ptr = reinterpret_cast<const float4 *>(u2_ptr + tok * u2_s1);
    } else {
        GGML_UNUSED_VARS(u2_ptr, u2_s1);
    }
    float4 *       sy4      = reinterpret_cast<float4 *>      (streams_out + tok * N_EMBD * 3);
    const float4 * na4      = reinterpret_cast<const float4 *>(norm_a_ptr  + tok * norm_a_s1);
    float4 *       ya4      = reinterpret_cast<float4 *>      (dst_a       + tok * N_EMBD);

    const float4 * nb4 = nullptr;
    float4 *       yb4 = nullptr;
    if constexpr (DUAL) {
        nb4 = reinterpret_cast<const float4 *>(norm_b_ptr + tok * norm_b_s1);
        yb4 = reinterpret_cast<float4 *>      (dst_b      + tok * N_EMBD);
    } else {
        GGML_UNUSED(norm_b_ptr);
        GGML_UNUSED(dst_b);
        GGML_UNUSED(norm_b_s1);
        GGML_UNUSED(eps_b);
    }

    const int c_base  = warp_id * 128;
    const int c4      = (c_base >> 2) + lane;
    const int x_base4 = (c_base >> 2) * 3 + lane;
    float4 *  s       = tile[warp_id];

    float4 u4 = __ldg(u1_4_ptr + c4);
    if constexpr (HAS_U2) {
        const float4 b4 = __ldg(u2_4_ptr + c4);
        u4.x += b4.x;
        u4.y += b4.y;
        u4.z += b4.z;
        u4.w += b4.w;
    }
    s[ 0 + lane] = __ldg(x4 + x_base4 +  0);
    s[32 + lane] = __ldg(x4 + x_base4 + 32);
    s[64 + lane] = __ldg(x4 + x_base4 + 64);
    __syncwarp();

    const float4 v0 = s[3 * lane + 0];
    const float4 v1 = s[3 * lane + 1];
    const float4 v2 = s[3 * lane + 2];

    // Each lane overwrites the exact same s[3*lane+0..2] it just read (strictly disjoint across lanes).
    float4 o0, o1, o2;
    hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v0.x, v0.y, v0.z, u4.x, o0.x, o0.y, o0.z);
    hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v0.w, v1.x, v1.y, u4.y, o0.w, o1.x, o1.y);
    hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v1.z, v1.w, v2.x, u4.z, o1.z, o1.w, o2.x);
    hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, v2.y, v2.z, v2.w, u4.w, o2.y, o2.z, o2.w);

    s[3 * lane + 0] = o0;
    s[3 * lane + 1] = o1;
    s[3 * lane + 2] = o2;

    // Compute read+norm projections from registers while STS.128 drains before __syncwarp().
    float4 xs_a;
    xs_a.x = fmaf(wa0, o0.x, fmaf(wa1, o0.y, wa2 * o0.z));
    xs_a.y = fmaf(wa0, o0.w, fmaf(wa1, o1.x, wa2 * o1.y));
    xs_a.z = fmaf(wa0, o1.z, fmaf(wa1, o1.w, wa2 * o2.x));
    xs_a.w = fmaf(wa0, o2.y, fmaf(wa1, o2.z, wa2 * o2.w));
    float sum_sq_a = xs_a.x * xs_a.x + xs_a.y * xs_a.y + xs_a.z * xs_a.z + xs_a.w * xs_a.w;

    float4 xs_b;
    float  sum_sq_b = 0.0f;
    if constexpr (DUAL) {
        xs_b.x = fmaf(wb0, o0.x, fmaf(wb1, o0.y, wb2 * o0.z));
        xs_b.y = fmaf(wb0, o0.w, fmaf(wb1, o1.x, wb2 * o1.y));
        xs_b.z = fmaf(wb0, o1.z, fmaf(wb1, o1.w, wb2 * o2.x));
        xs_b.w = fmaf(wb0, o2.y, fmaf(wb1, o2.z, wb2 * o2.w));
        sum_sq_b = xs_b.x * xs_b.x + xs_b.y * xs_b.y + xs_b.z * xs_b.z + xs_b.w * xs_b.w;
    } else {
        GGML_UNUSED(xs_b);
    }
    __syncwarp();

    sy4[x_base4 +  0] = s[ 0 + lane];
    sy4[x_base4 + 32] = s[32 + lane];
    sy4[x_base4 + 64] = s[64 + lane];

    sum_sq_a = warp_reduce_sum<32>(sum_sq_a);
    if constexpr (DUAL) {
        sum_sq_b = warp_reduce_sum<32>(sum_sq_b);
    }
    if (lane == 0) {
        s_sum_a[warp_id] = sum_sq_a;
        if constexpr (DUAL) {
            s_sum_b[warp_id] = sum_sq_b;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float ta = (lane < 24) ? s_sum_a[lane] : 0.0f;
        ta = warp_reduce_sum<32>(ta);
        if constexpr (DUAL) {
            float tb = (lane < 24) ? s_sum_b[lane] : 0.0f;
            tb = warp_reduce_sum<32>(tb);
            if (lane == 0) {
                s_sum_a[0] = rsqrtf(ta / (float) N_EMBD + eps_a);
                s_sum_b[0] = rsqrtf(tb / (float) N_EMBD + eps_b);
            }
        } else {
            if (lane == 0) {
                s_sum_a[0] = rsqrtf(ta / (float) N_EMBD + eps_a);
            }
        }
    }
    __syncthreads();

    const float scale_a = s_sum_a[0];
    const float scale_b = DUAL ? s_sum_b[0] : 0.0f;

    const float4 ma = (norm_a_s1 == 0) ? __ldg(na4 + c4) : na4[c4];
    const float4 ra = make_float4(scale_a * xs_a.x * ma.x,
                                  scale_a * xs_a.y * ma.y,
                                  scale_a * xs_a.z * ma.z,
                                  scale_a * xs_a.w * ma.w);
    ya4[c4] = ra;

    float4 rb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DUAL) {
        const float4 mb = (norm_b_s1 == 0) ? __ldg(nb4 + c4) : nb4[c4];
        rb = make_float4(scale_b * xs_b.x * mb.x,
                         scale_b * xs_b.y * mb.y,
                         scale_b * xs_b.z * mb.z,
                         scale_b * xs_b.w * mb.w);
        yb4[c4] = rb;
    } else {
        GGML_UNUSED_VARS(fn_dst_b, s_amax_b);
    }

#if defined(FP16_AVAILABLE)
    if (fn_dst_a.X != nullptr || (DUAL && fn_dst_b.X != nullptr)) {
        constexpr float fn_gain = 400.0f / (float) N_EMBD;
        if (fn_dst_a.X != nullptr) {
            float amax_a = fmaxf(fmaxf(fabsf(ra.x), fabsf(ra.y)), fmaxf(fabsf(ra.z), fabsf(ra.w)));
            amax_a = warp_reduce_max<32>(amax_a);
            if (lane == 0) {
                s_amax_a[warp_id] = amax_a;
            }
        }
        if constexpr (DUAL) {
            if (fn_dst_b.X != nullptr) {
                float amax_b = fmaxf(fmaxf(fabsf(rb.x), fabsf(rb.y)), fmaxf(fabsf(rb.z), fabsf(rb.w)));
                amax_b = warp_reduce_max<32>(amax_b);
                if (lane == 0) {
                    s_amax_b[warp_id] = amax_b;
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            if (fn_dst_a.X != nullptr) {
                float ma_v = (lane < 24) ? s_amax_a[lane] : 0.0f;
                ma_v = warp_reduce_max<32>(ma_v);
                if (lane == 0) {
                    s_amax_a[0] = ma_v;
                }
            }
            if constexpr (DUAL) {
                if (fn_dst_b.X != nullptr) {
                    float mb_v = (lane < 24) ? s_amax_b[lane] : 0.0f;
                    mb_v = warp_reduce_max<32>(mb_v);
                    if (lane == 0) {
                        s_amax_b[0] = mb_v;
                    }
                }
            }
        }
        __syncthreads();
        if (fn_dst_a.X != nullptr) {
            const float ma_v = s_amax_a[0];
            const float sa   = ma_v > 0.0f ? fn_gain / ma_v : 0.0f;
            uint2 * Xa4 = reinterpret_cast<uint2 *>(fn_dst_a.X + tok * N_EMBD);
            Xa4[c4] = hc_pack_fn_half4(ra, sa);
            if (tid == 0) {
                fn_dst_a.xs[tok] = ma_v > 0.0f ? ma_v / fn_gain : 0.0f;
            }
        }
        if constexpr (DUAL) {
            if (fn_dst_b.X != nullptr) {
                const float mb_v = s_amax_b[0];
                const float sb   = mb_v > 0.0f ? fn_gain / mb_v : 0.0f;
                uint2 * Xb4 = reinterpret_cast<uint2 *>(fn_dst_b.X + tok * N_EMBD);
                Xb4[c4] = hc_pack_fn_half4(rb, sb);
                if (tid == 0) {
                    fn_dst_b.xs[tok] = mb_v > 0.0f ? mb_v / fn_gain : 0.0f;
                }
            }
        }
    } else if (a16_dst_a.aq != nullptr) {
        const unsigned int gmask = 0xFFu << (lane & ~7);
        ggml_cuda_a16_quantize_reg4(
                ra.x, ra.y, ra.z, ra.w,
                a16_dst_a.aq  + tok * (96 * 16),
                a16_dst_a.ads + tok * 96,
                c4 >> 3, lane & 7, gmask);
    }
#else
    GGML_UNUSED_VARS(a16_dst_a, fn_dst_a, fn_dst_b, s_amax_a, s_amax_b);
#endif
}

template <typename MIX_T, typename W_T, bool DUAL>
static __global__ void __launch_bounds__(256)
nemochonk_hc_write_read_norm_k3_m1_generic(
        const MIX_T * mix_ptr,
        const float * streams_in,
        const float * w_wr_ptr,
        const float * u1_ptr,
        const float * u2_ptr,
        float *       streams_out,
        const W_T *   w_a_ptr,
        const W_T *   w_b_ptr,
        const float * norm_a_ptr,
        const float * norm_b_ptr,
        float *       dst_a,
        float *       dst_b,
        int64_t       n_embd,
        int64_t       u1_s1,
        int64_t       u2_s1,
        int64_t       norm_a_s1,
        int64_t       norm_b_s1,
        float         eps_a,
        float         eps_b) {
    ggml_cuda_pdl_lc();

    const int64_t tok     = blockIdx.x;
    const int     tid     = threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;

    ggml_cuda_pdl_sync();

    const float m00 = tiny_hc_ldg_w(mix_ptr, 0);
    const float m10 = tiny_hc_ldg_w(mix_ptr, 1);
    const float m20 = tiny_hc_ldg_w(mix_ptr, 2);
    const float m01 = tiny_hc_ldg_w(mix_ptr, 3);
    const float m11 = tiny_hc_ldg_w(mix_ptr, 4);
    const float m21 = tiny_hc_ldg_w(mix_ptr, 5);
    const float m02 = tiny_hc_ldg_w(mix_ptr, 6);
    const float m12 = tiny_hc_ldg_w(mix_ptr, 7);
    const float m22 = tiny_hc_ldg_w(mix_ptr, 8);

    const float w0 = tiny_hc_ldg_w(w_wr_ptr, 0);
    const float w1 = tiny_hc_ldg_w(w_wr_ptr, 1);
    const float w2 = tiny_hc_ldg_w(w_wr_ptr, 2);

    const float wa0 = tiny_hc_ldg_w(w_a_ptr, 0);
    const float wa1 = tiny_hc_ldg_w(w_a_ptr, 1);
    const float wa2 = tiny_hc_ldg_w(w_a_ptr, 2);

    float wb0 = 0.0f, wb1 = 0.0f, wb2 = 0.0f;
    if constexpr (DUAL) {
        wb0 = tiny_hc_ldg_w(w_b_ptr, 0);
        wb1 = tiny_hc_ldg_w(w_b_ptr, 1);
        wb2 = tiny_hc_ldg_w(w_b_ptr, 2);
    } else {
        GGML_UNUSED(w_b_ptr);
        GGML_UNUSED(norm_b_ptr);
        GGML_UNUSED(dst_b);
        GGML_UNUSED(norm_b_s1);
        GGML_UNUSED(eps_b);
    }

    __shared__ float s_sum_a[8];
    __shared__ float s_sum_b[DUAL ? 8 : 1];

    const float * x_row  = streams_in  + tok * n_embd * 3;
    const float * u1_row = u1_ptr      + tok * u1_s1;
    const float * u2_row = (u2_ptr != nullptr) ? (u2_ptr + tok * u2_s1) : nullptr;
    float *       sy_row = streams_out + tok * n_embd * 3;
    const float * na_row = norm_a_ptr  + tok * norm_a_s1;
    float *       ya_row = dst_a       + tok * n_embd;
    const float * nb_row = DUAL ? (norm_b_ptr + tok * norm_b_s1) : nullptr;
    float *       yb_row = DUAL ? (dst_b      + tok * n_embd)    : nullptr;

    float sum_sq_a = 0.0f;
    float sum_sq_b = 0.0f;
    for (int64_t c = tid; c < n_embd; c += 256) {
        const int64_t off = c * 3;
        const float x0 = x_row[off + 0];
        const float x1 = x_row[off + 1];
        const float x2 = x_row[off + 2];
        const float u  = (u2_row != nullptr) ? (u1_row[c] + u2_row[c]) : u1_row[c];
        float y0, y1, y2;
        hc_mix_add_col(m00, m10, m20, m01, m11, m21, m02, m12, m22, w0, w1, w2, x0, x1, x2, u, y0, y1, y2);
        sy_row[off + 0] = y0;
        sy_row[off + 1] = y1;
        sy_row[off + 2] = y2;

        const float va = fmaf(wa0, y0, fmaf(wa1, y1, wa2 * y2));
        sum_sq_a += va * va;
        if constexpr (DUAL) {
            const float vb = fmaf(wb0, y0, fmaf(wb1, y1, wb2 * y2));
            sum_sq_b += vb * vb;
        }
    }

    sum_sq_a = warp_reduce_sum<32>(sum_sq_a);
    if constexpr (DUAL) {
        sum_sq_b = warp_reduce_sum<32>(sum_sq_b);
    }
    if (lane == 0) {
        s_sum_a[warp_id] = sum_sq_a;
        if constexpr (DUAL) {
            s_sum_b[warp_id] = sum_sq_b;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float ta = (lane < 8) ? s_sum_a[lane] : 0.0f;
        ta = warp_reduce_sum<32>(ta);
        if constexpr (DUAL) {
            float tb = (lane < 8) ? s_sum_b[lane] : 0.0f;
            tb = warp_reduce_sum<32>(tb);
            if (lane == 0) {
                s_sum_a[0] = rsqrtf(ta / (float) n_embd + eps_a);
                s_sum_b[0] = rsqrtf(tb / (float) n_embd + eps_b);
            }
        } else {
            if (lane == 0) {
                s_sum_a[0] = rsqrtf(ta / (float) n_embd + eps_a);
            }
        }
    }
    __syncthreads();

    const float scale_a = s_sum_a[0];
    const float scale_b = DUAL ? s_sum_b[0] : 0.0f;
    // Pass 2 reads from sy_row (already written in pass 1), which is exact even when streams_out == streams_in.
    for (int64_t c = tid; c < n_embd; c += 256) {
        const int64_t off = c * 3;
        const float y0 = sy_row[off + 0];
        const float y1 = sy_row[off + 1];
        const float y2 = sy_row[off + 2];
        const float va = fmaf(wa0, y0, fmaf(wa1, y1, wa2 * y2));
        ya_row[c] = scale_a * va * na_row[c];
        if constexpr (DUAL) {
            const float vb = fmaf(wb0, y0, fmaf(wb1, y1, wb2 * y2));
            yb_row[c] = scale_b * vb * nb_row[c];
        }
    }
}

static bool nemochonk_hc_u_add_supported(
        const ggml_tensor * u,
        const ggml_tensor * u_add_node,
        const int64_t       n_embd,
        const int64_t       n_tokens) {
    if (!ggml_cuda_nemochonk_hc_add_fuse_enabled() || u == nullptr || u_add_node == nullptr) {
        return false;
    }
    if (u_add_node->op != GGML_OP_ADD || u_add_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!(u == u_add_node ||
            ((u->op == GGML_OP_RESHAPE || u->op == GGML_OP_VIEW) &&
             u->src[0] == u_add_node && u->view_offs == 0))) {
        return false;
    }
    if (u_add_node->nb[0] != sizeof(float) ||
            u_add_node->ne[0] != n_embd || u_add_node->ne[1] != n_tokens ||
            u_add_node->ne[2] != 1 || u_add_node->ne[3] != 1 ||
            !ggml_is_contiguous(u_add_node)) {
        return false;
    }
    const ggml_tensor * u_a = u_add_node->src[0];
    const ggml_tensor * u_b = u_add_node->src[1];
    if (u_a == nullptr || u_b == nullptr) {
        return false;
    }
    for (const ggml_tensor * t : { u_a, u_b }) {
        if (t->type != GGML_TYPE_F32 ||
                t->nb[0] != sizeof(float) || (t->nb[1] % sizeof(float)) != 0 ||
                t->ne[0] != n_embd || t->ne[1] != n_tokens ||
                t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_nemochonk_hc_write_read_norm_supported(
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        const ggml_tensor * add_dst,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        const ggml_tensor * mul_a,
        const ggml_tensor * u_add_node) {
    if (!ggml_cuda_nemochonk_hc_write_read_enabled()) {
        return false;
    }
    if (!ggml_cuda_nemochonk_hc_write_mix_add_supported(mm_mix, mm_w, add_dst) ||
            !ggml_cuda_nemochonk_hc_read_norm_supported(mm_a, rmsn_a, mul_a)) {
        return false;
    }
    if (mm_a->src[1] != add_dst) {
        return false;
    }
    if (u_add_node != nullptr) {
        if (!nemochonk_hc_u_add_supported(mm_w->src[1], u_add_node, rmsn_a->ne[0], rmsn_a->ne[1])) {
            return false;
        }
        // HAS_U2=true vec4 is only instantiated for n_embd <= 3072 (MAX_PASSES=3) to keep STACK=0 on MAX_PASSES=4.
        if (ggml_cuda_convert_scratch(mul_a) != nullptr && rmsn_a->ne[0] > 3072) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_nemochonk_hc_write_read_norm_dual_supported(
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        const ggml_tensor * add_dst,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        const ggml_tensor * mul_a,
        const ggml_tensor * mm_b,
        const ggml_tensor * rmsn_b,
        const ggml_tensor * mul_b,
        const ggml_tensor * u_add_node) {
    if (!ggml_cuda_nemochonk_hc_write_read_enabled()) {
        return false;
    }
    if (!ggml_cuda_nemochonk_hc_write_mix_add_supported(mm_mix, mm_w, add_dst) ||
            !ggml_cuda_nemochonk_hc_read_norm_dual_supported(mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b)) {
        return false;
    }
    if (mm_a->src[1] != add_dst) {
        return false;
    }
    if (u_add_node != nullptr) {
        if (!nemochonk_hc_u_add_supported(mm_w->src[1], u_add_node, rmsn_a->ne[0], rmsn_a->ne[1])) {
            return false;
        }
        if ((ggml_cuda_convert_scratch(mul_a) != nullptr || ggml_cuda_convert_scratch(mul_b) != nullptr) &&
                rmsn_a->ne[0] > 3072) {
            return false;
        }
    }
    return true;
}

template <typename MIX_T, typename W_T, bool DUAL>
static void nemochonk_hc_write_read_norm_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        ggml_tensor *       add_dst,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        ggml_tensor *       mul_a,
        const ggml_tensor * mm_b,
        const ggml_tensor * rmsn_b,
        ggml_tensor *       mul_b,
        const ggml_tensor * u_add_node) {
    const int64_t n_embd   = rmsn_a->ne[0];
    const int64_t n_tokens = rmsn_a->ne[1];
    if (n_tokens <= 0) {
        return;
    }

    const ggml_tensor * mix        = mm_mix->src[0];
    const ggml_tensor * streams_in = mm_mix->src[1];
    const ggml_tensor * w_wr       = mm_w->src[0];
    const ggml_tensor * w_a        = mm_a->src[0];
    const ggml_tensor * norm_a     = (mul_a->src[0] == rmsn_a) ? mul_a->src[1] : mul_a->src[0];
    const int64_t       norm_a_s1  = (norm_a->ne[1] == 1) ? 0 : n_embd;

    const ggml_tensor * w_b       = DUAL ? mm_b->src[0] : nullptr;
    const ggml_tensor * norm_b    = DUAL ? ((mul_b->src[0] == rmsn_b) ? mul_b->src[1] : mul_b->src[0]) : nullptr;
    const int64_t       norm_b_s1 = DUAL ? ((norm_b->ne[1] == 1) ? 0 : n_embd) : 0;

    float eps_a = 0.0f;
    float eps_b = 0.0f;
    memcpy(&eps_a, rmsn_a->op_params, sizeof(float));
    if constexpr (DUAL) {
        memcpy(&eps_b, rmsn_b->op_params, sizeof(float));
    }

    const MIX_T * mix_d   = (const MIX_T *) mix->data;
    const float * xin_d   = (const float *) streams_in->data;
    const float * w_wr_d  = (const float *) w_wr->data;
    // Never dereference mm_w->src[1]->data when u_add_node is fused (the ADD was skipped).
    const float * u1_d    = (u_add_node != nullptr) ? (const float *) u_add_node->src[0]->data : (const float *) mm_w->src[1]->data;
    const float * u2_d    = (u_add_node != nullptr) ? (const float *) u_add_node->src[1]->data : nullptr;
    const int64_t u1_s1   = (u_add_node != nullptr) ? (int64_t) (u_add_node->src[0]->nb[1] / sizeof(float)) : n_embd;
    const int64_t u2_s1   = (u_add_node != nullptr) ? (int64_t) (u_add_node->src[1]->nb[1] / sizeof(float)) : 0;
    const bool    has_u2  = (u2_d != nullptr);
    float *       xout_d  = (float *)       add_dst->data;
    const W_T *   wa_d    = (const W_T *)   w_a->data;
    const W_T *   wb_d    = DUAL ? (const W_T *) w_b->data : nullptr;
    const float * na_d    = (const float *) norm_a->data;
    const float * nb_d    = DUAL ? (const float *) norm_b->data : nullptr;
    float *       dst_a_d = (float *)       mul_a->data;
    float *       dst_b_d = DUAL ? (float *) mul_b->data : nullptr;

    uintptr_t align_mask = reinterpret_cast<uintptr_t>(xin_d)  |
                           reinterpret_cast<uintptr_t>(u1_d)   |
                           reinterpret_cast<uintptr_t>(xout_d) |
                           reinterpret_cast<uintptr_t>(na_d)   |
                           reinterpret_cast<uintptr_t>(dst_a_d);
    if (has_u2) {
        align_mask |= reinterpret_cast<uintptr_t>(u2_d);
    }
    if constexpr (DUAL) {
        align_mask |= reinterpret_cast<uintptr_t>(nb_d) | reinterpret_cast<uintptr_t>(dst_b_d);
    }
    const bool u_stride_aligned = ((u1_s1 & 3) == 0) && (!has_u2 || ((u2_s1 & 3) == 0));
    const bool vec4_ok = ((align_mask & static_cast<uintptr_t>(15)) == 0) &&
                         u_stride_aligned && (n_embd % 128 == 0) && (n_embd <= 4096);
    const bool can_vec4 = vec4_ok && (!has_u2 || n_embd <= 3072);

    const ggml_cuda_kernel_launch_params launch_params(
            dim3(static_cast<unsigned int>(n_tokens), 1, 1), dim3(256, 1, 1), 0, ctx.stream());

    nemochonk_hc_q8_1_dst q8_dst_a  = { nullptr, 0 };
    nemochonk_hc_q8_1_dst q8_dst_b  = { nullptr, 0 };
    ggml_tensor *         scratch_a = ggml_cuda_convert_scratch(mul_a);
    ggml_tensor *         scratch_b = DUAL ? ggml_cuda_convert_scratch(mul_b) : nullptr;
    if (can_vec4 && ctx.curr_stream_no == 0 && (n_embd % QK8_1 == 0)) {
        const int64_t stride_row = GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1;
        const int64_t need_bytes = n_tokens * stride_row * (int64_t) sizeof(block_q8_1);
        if (scratch_a != nullptr && need_bytes <= (int64_t) ggml_nbytes(scratch_a)) {
            q8_dst_a.data       = (block_q8_1 *) scratch_a->data;
            q8_dst_a.stride_row = stride_row;
        }
        if (DUAL && scratch_b != nullptr && need_bytes <= (int64_t) ggml_nbytes(scratch_b)) {
            q8_dst_b.data       = (block_q8_1 *) scratch_b->data;
            q8_dst_b.stride_row = stride_row;
        }
    }

    if (q8_dst_a.data != nullptr || q8_dst_b.data != nullptr) {
        if (has_u2) {
            ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4<MIX_T, W_T, 3, DUAL, true, true>, launch_params,
                    mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                    n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b);
        } else if (n_embd <= 3072) {
            ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4<MIX_T, W_T, 3, DUAL, true, false>, launch_params,
                    mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                    n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b);
        } else {
            ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4<MIX_T, W_T, 4, DUAL, true, false>, launch_params,
                    mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                    n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b);
        }
        if (q8_dst_a.data != nullptr) {
            ctx.convert_scratch_set(scratch_a, n_tokens, GGML_TYPE_Q8_1);
        }
        if (DUAL && q8_dst_b.data != nullptr) {
            ctx.convert_scratch_set(scratch_b, n_tokens, GGML_TYPE_Q8_1);
        }
        return;
    }

    if (can_vec4) {
        if (ggml_cuda_nemochonk_hc_decode_768_enabled() && n_tokens <= 8 && n_embd == 3072) {
            ggml_cuda_a16_dst    a16_dst_a = {};
            ggml_cuda_fn_act_dst fn_dst_a  = {};
            ggml_cuda_fn_act_dst fn_dst_b  = {};
            const bool use_fn = ggml_cuda_fn_act_producer_fuse_enabled();
            const uintptr_t o0 = reinterpret_cast<uintptr_t>(xout_d);
            const uintptr_t o1 = o0 + ggml_nbytes(add_dst);
            if (mul_a->type == GGML_TYPE_F32 && mul_a->ne[0] == 3072 &&
                    mul_a->ne[1] == n_tokens && mul_a->ne[2] == 1 && mul_a->ne[3] == 1 &&
                    ggml_is_contiguous(mul_a)) {
                const uintptr_t a0 = reinterpret_cast<uintptr_t>(dst_a_d);
                const uintptr_t a1 = a0 + ggml_nbytes(mul_a);
                bool no_overlap_a = !(a0 < o1 && o0 < a1);
                if constexpr (DUAL) {
                    const uintptr_t b0 = reinterpret_cast<uintptr_t>(dst_b_d);
                    const uintptr_t b1 = b0 + ggml_nbytes(mul_b);
                    no_overlap_a = no_overlap_a && !(a0 < b1 && b0 < a1);
                }
                if (no_overlap_a) {
                    if (use_fn) {
                        ggml_cuda_fn_act_try_reserve(
                                ctx, mul_a, dst_a_d, n_embd, n_tokens,
                                (int64_t) (mul_a->nb[1] / sizeof(float)),
                                fn_dst_a.X, fn_dst_a.xs);
                    } else {
                        ggml_cuda_a16_cache_try_reserve(
                                ctx, mul_a, dst_a_d, n_embd, n_tokens,
                                (int64_t) (mul_a->nb[1] / sizeof(float)),
                                a16_dst_a.aq, a16_dst_a.ads);
                    }
                }
            }
            if constexpr (DUAL) {
                if (use_fn && mul_b->type == GGML_TYPE_F32 && mul_b->ne[0] == 3072 &&
                        mul_b->ne[1] == n_tokens && mul_b->ne[2] == 1 && mul_b->ne[3] == 1 &&
                        ggml_is_contiguous(mul_b)) {
                    const uintptr_t a0 = reinterpret_cast<uintptr_t>(dst_a_d);
                    const uintptr_t a1 = a0 + ggml_nbytes(mul_a);
                    const uintptr_t b0 = reinterpret_cast<uintptr_t>(dst_b_d);
                    const uintptr_t b1 = b0 + ggml_nbytes(mul_b);
                    if (!(b0 < o1 && o0 < b1) && !(b0 < a1 && a0 < b1)) {
                        ggml_cuda_fn_act_try_reserve(
                                ctx, mul_b, dst_b_d, n_embd, n_tokens,
                                (int64_t) (mul_b->nb[1] / sizeof(float)),
                                fn_dst_b.X, fn_dst_b.xs);
                    }
                }
            }
            const ggml_cuda_kernel_launch_params launch_params_768(
                    dim3(static_cast<unsigned int>(n_tokens), 1, 1), dim3(768, 1, 1), 0, ctx.stream());
            if (has_u2) {
                ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4_decode<MIX_T, W_T, DUAL, true>, launch_params_768,
                        mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                        u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, a16_dst_a, fn_dst_a, fn_dst_b);
            } else {
                ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4_decode<MIX_T, W_T, DUAL, false>, launch_params_768,
                        mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                        u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, a16_dst_a, fn_dst_a, fn_dst_b);
            }
            return;
        }
        if (has_u2) {
            ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4<MIX_T, W_T, 3, DUAL, false, true>, launch_params,
                    mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                    n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b);
        } else if (n_embd <= 3072) {
            ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4<MIX_T, W_T, 3, DUAL, false, false>, launch_params,
                    mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                    n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b);
        } else {
            ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_vec4<MIX_T, W_T, 4, DUAL, false, false>, launch_params,
                    mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
                    n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b, q8_dst_a, q8_dst_b);
        }
        return;
    }

    ggml_cuda_kernel_launch(nemochonk_hc_write_read_norm_k3_m1_generic<MIX_T, W_T, DUAL>, launch_params,
            mix_d, xin_d, w_wr_d, u1_d, u2_d, xout_d, wa_d, wb_d, na_d, nb_d, dst_a_d, dst_b_d,
            n_embd, u1_s1, u2_s1, norm_a_s1, norm_b_s1, eps_a, eps_b);
}

template <bool DUAL>
static void nemochonk_hc_write_read_norm_dispatch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        ggml_tensor *       add_dst,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        ggml_tensor *       mul_a,
        const ggml_tensor * mm_b,
        const ggml_tensor * rmsn_b,
        ggml_tensor *       mul_b,
        const ggml_tensor * u_add_node) {
    const ggml_type mix_t = mm_mix->src[0]->type;
    const ggml_type w_t   = mm_a->src[0]->type;
    if (mix_t == GGML_TYPE_F32 && w_t == GGML_TYPE_F32) {
        nemochonk_hc_write_read_norm_launch<float, float, DUAL>(ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add_node);
    } else if (mix_t == GGML_TYPE_F32 && w_t == GGML_TYPE_F16) {
        nemochonk_hc_write_read_norm_launch<float, half, DUAL>(ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add_node);
    } else if (mix_t == GGML_TYPE_F16 && w_t == GGML_TYPE_F32) {
        nemochonk_hc_write_read_norm_launch<half, float, DUAL>(ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add_node);
    } else if (mix_t == GGML_TYPE_F16 && w_t == GGML_TYPE_F16) {
        nemochonk_hc_write_read_norm_launch<half, half, DUAL>(ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add_node);
    } else {
        GGML_ABORT("unsupported nemochonk hc write+read types: mix=%s w=%s", ggml_type_name(mix_t), ggml_type_name(w_t));
    }
}

void ggml_cuda_op_nemochonk_hc_write_read_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        ggml_tensor *       add_dst,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        ggml_tensor *       mul_a,
        const ggml_tensor * u_add_node) {
    nemochonk_hc_write_read_norm_dispatch<false>(ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, nullptr, nullptr, nullptr, u_add_node);
}

void ggml_cuda_op_nemochonk_hc_write_read_norm_dual(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix,
        const ggml_tensor * mm_w,
        ggml_tensor *       add_dst,
        const ggml_tensor * mm_a,
        const ggml_tensor * rmsn_a,
        ggml_tensor *       mul_a,
        const ggml_tensor * mm_b,
        const ggml_tensor * rmsn_b,
        ggml_tensor *       mul_b,
        const ggml_tensor * u_add_node) {
    nemochonk_hc_write_read_norm_dispatch<true>(ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add_node);
}

// ============================================================================
// Fused NemoChonk GDP post-norm (+ optional strided 3D CONT):
//   u[tok, hd, c]   = x[tok, hd, c] * silu(g[tok, hd, c])
//   dst[tok, hd, c] = rms_norm_v(u[tok, hd, :]) * norm[hd, c]
// ============================================================================

template <bool ALIGN8, int WARPS_PER_BLOCK>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
nemochonk_gdp_post_norm_v64(
        const float *              x_ptr,
        const float *              g_ptr,
        const float * __restrict__ norm_ptr,
        float *                    dst_ptr,
        int64_t                    n_heads,
        int64_t                    total_warps,
        int64_t                    x_s1,
        int64_t                    x_s2,
        int64_t                    g_s1,
        int64_t                    dst_s1,
        float                      eps) {
    ggml_cuda_pdl_lc();

    const int     warp_id     = threadIdx.x >> 5;
    const int     lane        = threadIdx.x & 31;
    const int64_t warp_global = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (warp_global >= total_warps) {
        return;
    }

    const int64_t tok = warp_global / n_heads;
    const int64_t hd  = warp_global - tok * n_heads;

    ggml_cuda_pdl_sync();

    const float * x_row = x_ptr    + tok * x_s2   + hd * x_s1;
    const float * g_row = g_ptr    + tok * g_s1   + hd * 64;
    const float * n_row = norm_ptr                + hd * 64;
    float *       y_row = dst_ptr  + tok * dst_s1 + hd * 64;

    float u0, u1;
    if constexpr (ALIGN8) {
        const float2 xv = reinterpret_cast<const float2 *>(x_row)[lane];
        const float2 gv = reinterpret_cast<const float2 *>(g_row)[lane];
        const float  s0 = gv.x / (1.0f + expf(-gv.x));
        const float  s1 = gv.y / (1.0f + expf(-gv.y));
        u0 = xv.x * s0;
        u1 = xv.y * s1;
    } else {
        const float x0 = x_row[lane];
        const float x1 = x_row[lane + 32];
        const float g0 = g_row[lane];
        const float g1 = g_row[lane + 32];
        u0 = x0 * (g0 / (1.0f + expf(-g0)));
        u1 = x1 * (g1 / (1.0f + expf(-g1)));
    }

    float sum_sq = u0 * u0 + u1 * u1;
    sum_sq = warp_reduce_sum<32>(sum_sq);
    const float scale = rsqrtf(sum_sq * (1.0f / 64.0f) + eps);

    if constexpr (ALIGN8) {
        const float2 nv = reinterpret_cast<const float2 *>(n_row)[lane];
        reinterpret_cast<float2 *>(y_row)[lane] = make_float2(u0 * scale * nv.x, u1 * scale * nv.y);
    } else {
        y_row[lane]      = u0 * scale * n_row[lane];
        y_row[lane + 32] = u1 * scale * n_row[lane + 32];
    }
}

template <int WARPS_PER_BLOCK>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
nemochonk_gdp_post_norm_generic(
        const float *              x_ptr,
        const float *              g_ptr,
        const float * __restrict__ norm_ptr,
        float *                    dst_ptr,
        int64_t                    v,
        int64_t                    n_heads,
        int64_t                    total_warps,
        int64_t                    x_s1,
        int64_t                    x_s2,
        int64_t                    g_s1,
        int64_t                    dst_s1,
        float                      eps) {
    ggml_cuda_pdl_lc();

    const int     warp_id     = threadIdx.x >> 5;
    const int     lane        = threadIdx.x & 31;
    const int64_t warp_global = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (warp_global >= total_warps) {
        return;
    }

    const int64_t tok = warp_global / n_heads;
    const int64_t hd  = warp_global - tok * n_heads;

    ggml_cuda_pdl_sync();

    const float * x_row = x_ptr    + tok * x_s2   + hd * x_s1;
    const float * g_row = g_ptr    + tok * g_s1   + hd * v;
    const float * n_row = norm_ptr                + hd * v;
    float *       y_row = dst_ptr  + tok * dst_s1 + hd * v;

    float sum_sq = 0.0f;
    for (int64_t c = lane; c < v; c += 32) {
        const float g = g_row[c];
        const float u = x_row[c] * (g / (1.0f + expf(-g)));
        sum_sq += u * u;
    }
    sum_sq = warp_reduce_sum<32>(sum_sq);
    const float scale = rsqrtf(sum_sq / (float) v + eps);

    for (int64_t c = lane; c < v; c += 32) {
        const float g = g_row[c];
        const float u = x_row[c] * (g / (1.0f + expf(-g)));
        y_row[c] = u * scale * n_row[c];
    }
}

bool ggml_cuda_nemochonk_gdp_post_norm_supported(
        const ggml_tensor * cont_node,
        const ggml_tensor * x_in,
        const ggml_tensor * silu_node,
        const ggml_tensor * mul0_node,
        const ggml_tensor * rmsn_node,
        const ggml_tensor * mul1_node,
        const ggml_tensor * norm,
        const bool          check_alloc) {
    if (!ggml_cuda_nemochonk_gdp_post_norm_enabled() ||
            x_in == nullptr || silu_node == nullptr || mul0_node == nullptr ||
            rmsn_node == nullptr || mul1_node == nullptr || norm == nullptr) {
        return false;
    }
    if (silu_node->op != GGML_OP_UNARY || ggml_get_unary_op(silu_node) != GGML_UNARY_OP_SILU ||
            mul0_node->op != GGML_OP_MUL || rmsn_node->op != GGML_OP_RMS_NORM || mul1_node->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * g = silu_node->src[0];
    if (g == nullptr) {
        return false;
    }

    const int64_t v        = rmsn_node->ne[0];
    const int64_t n_heads  = rmsn_node->ne[1];
    const int64_t n_tokens = rmsn_node->ne[2];
    if (rmsn_node->ne[3] != 1 || v < 1 || (v % 32) != 0 || n_heads < 1 || n_tokens < 1) {
        return false;
    }
    const int64_t vh = v * n_heads;

    float eps = 0.0f;
    memcpy(&eps, rmsn_node->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }

    const bool mul0_ok = (mul0_node->src[0] == x_in && mul0_node->src[1] == silu_node) ||
                         (mul0_node->src[1] == x_in && mul0_node->src[0] == silu_node);
    if (!mul0_ok) {
        return false;
    }

    const ggml_tensor * rms_in = rmsn_node->src[0];
    const bool rms_in_ok = (rms_in == mul0_node) ||
                           (rms_in != nullptr && rms_in->op == GGML_OP_RESHAPE &&
                            rms_in->src[0] == mul0_node && rms_in->view_src == mul0_node && rms_in->view_offs == 0);
    if (!rms_in_ok) {
        return false;
    }

    const ggml_tensor * mul1_in = (mul1_node->src[0] == norm) ? mul1_node->src[1] :
                                  (mul1_node->src[1] == norm) ? mul1_node->src[0] : nullptr;
    const bool mul1_in_ok = (mul1_in == rmsn_node) ||
                            (mul1_in != nullptr && mul1_in->op == GGML_OP_RESHAPE &&
                             mul1_in->src[0] == rmsn_node && mul1_in->view_src == rmsn_node && mul1_in->view_offs == 0);
    if (!mul1_in_ok) {
        return false;
    }

    for (const ggml_tensor * t : { g, silu_node, x_in, mul0_node, rms_in, rmsn_node, mul1_in, norm, (const ggml_tensor *) mul1_node }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }

    if (rms_in->ne[0] != v || rms_in->ne[1] != n_heads || rms_in->ne[2] != n_tokens || rms_in->ne[3] != 1) {
        return false;
    }
    for (const ggml_tensor * t : { g, silu_node, x_in, mul0_node, mul1_in, (const ggml_tensor *) mul1_node }) {
        if (t->ne[0] != vh || t->ne[1] != n_tokens || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    if (norm->ne[0] != vh || norm->ne[1] != 1 || norm->ne[2] != 1 || norm->ne[3] != 1) {
        return false;
    }

    if (cont_node != nullptr) {
        if (cont_node != x_in || cont_node->op != GGML_OP_CONT || cont_node->src[0] == nullptr) {
            return false;
        }
        const ggml_tensor * x_src = cont_node->src[0];
        if (x_src->type != GGML_TYPE_F32 || x_src->ne[0] != v || x_src->ne[1] != n_heads ||
                x_src->ne[2] != n_tokens || x_src->ne[3] != 1 ||
                x_src->nb[0] != sizeof(float) ||
                (x_src->nb[1] % sizeof(float)) != 0 ||
                (x_src->nb[2] % sizeof(float)) != 0) {
            return false;
        }
    }

    if (check_alloc && ggml_cuda_convert_scratch(mul1_node) != nullptr) {
        return false;
    }

    return true;
}

void ggml_cuda_op_nemochonk_gdp_post_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cont_node,
        const ggml_tensor * x_in,
        const ggml_tensor * silu_node,
        const ggml_tensor * rmsn_node,
        const ggml_tensor * norm,
        ggml_tensor *       mul1_node) {
    const int64_t v           = rmsn_node->ne[0];
    const int64_t n_heads     = rmsn_node->ne[1];
    const int64_t n_tokens    = rmsn_node->ne[2];
    const int64_t total_warps = n_heads * n_tokens;
    if (total_warps <= 0) {
        return;
    }

    float eps = 0.0f;
    memcpy(&eps, rmsn_node->op_params, sizeof(float));

    const ggml_tensor * g     = silu_node->src[0];
    const ggml_tensor * x_src = cont_node != nullptr ? cont_node->src[0] : x_in;

    const float * x_d   = (const float *) x_src->data;
    const float * g_d   = (const float *) g->data;
    const float * n_d   = (const float *) norm->data;
    float *       dst_d = (float *)       mul1_node->data;

    const int64_t x_s1   = (cont_node != nullptr) ? (int64_t) (x_src->nb[1] / sizeof(float)) : v;
    const int64_t x_s2   = (cont_node != nullptr) ? (int64_t) (x_src->nb[2] / sizeof(float)) : v * n_heads;
    const int64_t g_s1   = v * n_heads;
    const int64_t dst_s1 = v * n_heads;

    const bool use_w1 = total_warps <= 256;
    const unsigned int blocks = static_cast<unsigned int>(use_w1 ? total_warps : ((total_warps + 3) / 4));
    const dim3 grid_dims(blocks, 1, 1);
    const dim3 block_dims(use_w1 ? 32 : 128, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    if (v == 64) {
        const bool align8 = (((reinterpret_cast<uintptr_t>(x_d) |
                               reinterpret_cast<uintptr_t>(g_d) |
                               reinterpret_cast<uintptr_t>(n_d) |
                               reinterpret_cast<uintptr_t>(dst_d)) & static_cast<uintptr_t>(7)) == 0) &&
                            ((x_s1 | x_s2 | g_s1 | dst_s1) & 1) == 0;
        if (use_w1) {
            if (align8) {
                ggml_cuda_kernel_launch(nemochonk_gdp_post_norm_v64<true, 1>, launch_params,
                        x_d, g_d, n_d, dst_d, n_heads, total_warps, x_s1, x_s2, g_s1, dst_s1, eps);
            } else {
                ggml_cuda_kernel_launch(nemochonk_gdp_post_norm_v64<false, 1>, launch_params,
                        x_d, g_d, n_d, dst_d, n_heads, total_warps, x_s1, x_s2, g_s1, dst_s1, eps);
            }
        } else {
            if (align8) {
                ggml_cuda_kernel_launch(nemochonk_gdp_post_norm_v64<true, 4>, launch_params,
                        x_d, g_d, n_d, dst_d, n_heads, total_warps, x_s1, x_s2, g_s1, dst_s1, eps);
            } else {
                ggml_cuda_kernel_launch(nemochonk_gdp_post_norm_v64<false, 4>, launch_params,
                        x_d, g_d, n_d, dst_d, n_heads, total_warps, x_s1, x_s2, g_s1, dst_s1, eps);
            }
        }
        return;
    }

    if (use_w1) {
        ggml_cuda_kernel_launch(nemochonk_gdp_post_norm_generic<1>, launch_params,
                x_d, g_d, n_d, dst_d, v, n_heads, total_warps, x_s1, x_s2, g_s1, dst_s1, eps);
    } else {
        ggml_cuda_kernel_launch(nemochonk_gdp_post_norm_generic<4>, launch_params,
                x_d, g_d, n_d, dst_d, v, n_heads, total_warps, x_s1, x_s2, g_s1, dst_s1, eps);
    }
}

// ============================================================================
// Fused NemoChonk GDP r=3 prologue (d=128, v=64, r=3):
// Replaces ~12 tiny kernels (concat3, rms_norm_scale, pad, unary, add, mul, clamp)
// with a single warp-per-(tok, head) launch.
// ============================================================================

bool ggml_cuda_nemochonk_gdp_prep_r3_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_GDP_PREP_R3") == nullptr || atoi(getenv("GGML_CUDA_FN_GDP_PREP_R3")) != 0;
    return enabled;
}

template <int WARPS_PER_BLOCK, bool ALIGN16>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
nemochonk_gdp_prep_r3_f32(
        const float * __restrict__ mixed,
        const float * __restrict__ beta_mm,
        const float * __restrict__ alpha_mm,
        const float * __restrict__ dt_b,
        const float * __restrict__ ssm_a,
        float * __restrict__ q_dst,
        float * __restrict__ k_dst,
        float * __restrict__ v_dst,
        float * __restrict__ g_dst,
        float * __restrict__ b_dst,
        const int64_t h,
        const int64_t total_warps,
        const int64_t mixed_s1,
        const int64_t beta_s1,
        const int64_t alpha_s1,
        const int64_t q_off,
        const int64_t k_off0, const int64_t k_off1, const int64_t k_off2,
        const int64_t v_off0, const int64_t v_off1, const int64_t v_off2,
        const int64_t b_off0, const int64_t b_off1, const int64_t b_off2,
        const float eps_q, const float q_scale,
        const float eps_k, const float k_scale,
        const int has_clamp, const float clamp_min, const float clamp_max) {
    const int     wid  = threadIdx.x >> 5;
    const int     lane = threadIdx.x & 31;
    const int64_t wg   = (int64_t) blockIdx.x * WARPS_PER_BLOCK + wid;
    if (wg >= total_warps) {
        return;
    }

    const int64_t tok = wg / h;
    const int64_t hd  = wg - tok * h;

    const float * m_row = mixed + tok * mixed_s1;
    const int64_t base_qk = (tok * 3 * h + hd) * 128;
    const int64_t step_qk = h * 128;

    // 1) q: zero pad ri=0,1; l2_norm(q) -> ri=2
    {
        const float * qp = m_row + q_off + hd * 128;
        float4 qv;
        if constexpr (ALIGN16) {
            qv = ((const float4 *) qp)[lane];
        } else {
            qv = make_float4(qp[lane * 4 + 0], qp[lane * 4 + 1], qp[lane * 4 + 2], qp[lane * 4 + 3]);
        }
        float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        sq = warp_reduce_sum<32>(sq);
        const float rms = rsqrtf(sq / 128.0f + eps_q);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 qo = make_float4((rms * qv.x) * q_scale, (rms * qv.y) * q_scale, (rms * qv.z) * q_scale, (rms * qv.w) * q_scale);
        if constexpr (ALIGN16) {
            ((float4 *) (q_dst + base_qk + 0 * step_qk))[lane] = z4;
            ((float4 *) (q_dst + base_qk + 1 * step_qk))[lane] = z4;
            ((float4 *) (q_dst + base_qk + 2 * step_qk))[lane] = qo;
        } else {
            float * d0 = q_dst + base_qk + 0 * step_qk + lane * 4;
            float * d1 = q_dst + base_qk + 1 * step_qk + lane * 4;
            float * d2 = q_dst + base_qk + 2 * step_qk + lane * 4;
            d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 0.0f;
            d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f;
            d2[0] = qo.x; d2[1] = qo.y; d2[2] = qo.z; d2[3] = qo.w;
        }
    }

    // 2) k: ri=0,1,2 l2_norm
    const int64_t k_offs[3] = { k_off0, k_off1, k_off2 };
#pragma unroll
    for (int ri = 0; ri < 3; ++ri) {
        const float * kp = m_row + k_offs[ri] + hd * 128;
        float4 kv;
        if constexpr (ALIGN16) {
            kv = ((const float4 *) kp)[lane];
        } else {
            kv = make_float4(kp[lane * 4 + 0], kp[lane * 4 + 1], kp[lane * 4 + 2], kp[lane * 4 + 3]);
        }
        float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        sq = warp_reduce_sum<32>(sq);
        const float rms = rsqrtf(sq / 128.0f + eps_k);
        const float4 ko = make_float4((rms * kv.x) * k_scale, (rms * kv.y) * k_scale, (rms * kv.z) * k_scale, (rms * kv.w) * k_scale);
        if constexpr (ALIGN16) {
            ((float4 *) (k_dst + base_qk + ri * step_qk))[lane] = ko;
        } else {
            float * dk = k_dst + base_qk + ri * step_qk + lane * 4;
            dk[0] = ko.x; dk[1] = ko.y; dk[2] = ko.z; dk[3] = ko.w;
        }
    }

    // 3) v: ri=0,1,2 copy (64 floats = 2 floats/lane)
    const int64_t base_v = (tok * 3 * h + hd) * 64;
    const int64_t step_v = h * 64;
    const int64_t v_offs[3] = { v_off0, v_off1, v_off2 };
#pragma unroll
    for (int ri = 0; ri < 3; ++ri) {
        const float * vp = m_row + v_offs[ri] + hd * 64;
        if constexpr (ALIGN16) {
            ((float2 *) (v_dst + base_v + ri * step_v))[lane] = ((const float2 *) vp)[lane];
        } else {
            float * dv = v_dst + base_v + ri * step_v + lane * 2;
            dv[0] = vp[lane * 2 + 0];
            dv[1] = vp[lane * 2 + 1];
        }
    }

    // 4) beta: sigmoid -> ri=0,1,2
    const int64_t base_gb = tok * 3 * h + hd;
    if (lane < 3) {
        const int64_t b_off = (lane == 0) ? b_off0 : (lane == 1 ? b_off1 : b_off2);
        const float bv = beta_mm[tok * beta_s1 + b_off + hd];
        b_dst[base_gb + lane * h] = 1.0f / (1.0f + expf(-bv));
    }

    // 5) g: softplus(alpha + dt_b) * ssm_a -> optional clamp -> ri=0; zero pad ri=1,2
    if (lane == 0) {
        const float av = alpha_mm[tok * alpha_s1 + hd] + dt_b[hd];
        const float sp = (av > 20.0f) ? av : log1pf(expf(av));
        float gv = sp * ssm_a[hd];
        if (has_clamp) {
            gv = fminf(fmaxf(gv, clamp_min), clamp_max);
        }
        g_dst[base_gb + 0 * h] = gv;
        g_dst[base_gb + 1 * h] = 0.0f;
        g_dst[base_gb + 2 * h] = 0.0f;
    }
}

void ggml_cuda_op_nemochonk_gdp_prep_r3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mixed,
        const ggml_tensor * beta_mm,
        const ggml_tensor * alpha_mm,
        const ggml_tensor * dt_b,
        const ggml_tensor * ssm_a,
        const int64_t q_off,
        const int64_t k_off0, const int64_t k_off1, const int64_t k_off2,
        const int64_t v_off0, const int64_t v_off1, const int64_t v_off2,
        const int64_t b_off0, const int64_t b_off1, const int64_t b_off2,
        const float eps_q, const float q_scale,
        const float eps_k, const float k_scale,
        const bool has_clamp, const float clamp_min, const float clamp_max,
        ggml_tensor * q_dst,
        ggml_tensor * k_dst,
        ggml_tensor * v_dst,
        ggml_tensor * g_dst,
        ggml_tensor * b_dst) {
    const int64_t h           = q_dst->ne[1];
    const int64_t n_tokens    = q_dst->ne[3];
    const int64_t total_warps = h * n_tokens;
    if (total_warps <= 0) {
        return;
    }

    const int64_t mixed_s1 = (int64_t) (mixed->nb[1] / sizeof(float));
    const int64_t beta_s1  = (int64_t) (beta_mm->nb[1] / sizeof(float));
    const int64_t alpha_s1 = (int64_t) (alpha_mm->nb[1] / sizeof(float));

    const float * mixed_d = (const float *) mixed->data;
    const float * beta_d  = (const float *) beta_mm->data;
    const float * alpha_d = (const float *) alpha_mm->data;
    const float * dt_b_d  = (const float *) dt_b->data;
    const float * ssm_a_d = (const float *) ssm_a->data;
    float * q_d = (float *) q_dst->data;
    float * k_d = (float *) k_dst->data;
    float * v_d = (float *) v_dst->data;
    float * g_d = (float *) g_dst->data;
    float * b_d = (float *) b_dst->data;

    const bool align16 =
        (((reinterpret_cast<uintptr_t>(mixed_d) |
           reinterpret_cast<uintptr_t>(q_d) |
           reinterpret_cast<uintptr_t>(k_d) |
           reinterpret_cast<uintptr_t>(v_d)) & static_cast<uintptr_t>(15)) == 0) &&
        ((mixed_s1 | q_off | k_off0 | k_off1 | k_off2 | v_off0 | v_off1 | v_off2) & 3) == 0;

    const bool use_w1 = total_warps <= 16;
    const unsigned int blocks = static_cast<unsigned int>(use_w1 ? total_warps : ((total_warps + 3) / 4));
    const dim3 grid_dims(blocks, 1, 1);
    const dim3 block_dims(use_w1 ? 32 : 128, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    if (use_w1) {
        if (align16) {
            ggml_cuda_kernel_launch(nemochonk_gdp_prep_r3_f32<1, true>, launch_params,
                mixed_d, beta_d, alpha_d, dt_b_d, ssm_a_d, q_d, k_d, v_d, g_d, b_d,
                h, total_warps, mixed_s1, beta_s1, alpha_s1,
                q_off, k_off0, k_off1, k_off2, v_off0, v_off1, v_off2, b_off0, b_off1, b_off2,
                eps_q, q_scale, eps_k, k_scale, (int) has_clamp, clamp_min, clamp_max);
        } else {
            ggml_cuda_kernel_launch(nemochonk_gdp_prep_r3_f32<1, false>, launch_params,
                mixed_d, beta_d, alpha_d, dt_b_d, ssm_a_d, q_d, k_d, v_d, g_d, b_d,
                h, total_warps, mixed_s1, beta_s1, alpha_s1,
                q_off, k_off0, k_off1, k_off2, v_off0, v_off1, v_off2, b_off0, b_off1, b_off2,
                eps_q, q_scale, eps_k, k_scale, (int) has_clamp, clamp_min, clamp_max);
        }
    } else {
        if (align16) {
            ggml_cuda_kernel_launch(nemochonk_gdp_prep_r3_f32<4, true>, launch_params,
                mixed_d, beta_d, alpha_d, dt_b_d, ssm_a_d, q_d, k_d, v_d, g_d, b_d,
                h, total_warps, mixed_s1, beta_s1, alpha_s1,
                q_off, k_off0, k_off1, k_off2, v_off0, v_off1, v_off2, b_off0, b_off1, b_off2,
                eps_q, q_scale, eps_k, k_scale, (int) has_clamp, clamp_min, clamp_max);
        } else {
            ggml_cuda_kernel_launch(nemochonk_gdp_prep_r3_f32<4, false>, launch_params,
                mixed_d, beta_d, alpha_d, dt_b_d, ssm_a_d, q_d, k_d, v_d, g_d, b_d,
                h, total_warps, mixed_s1, beta_s1, alpha_s1,
                q_off, k_off0, k_off1, k_off2, v_off0, v_off1, v_off2, b_off0, b_off1, b_off2,
                eps_q, q_scale, eps_k, k_scale, (int) has_clamp, clamp_min, clamp_max);
        }
    }
}
