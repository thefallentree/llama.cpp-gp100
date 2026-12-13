#include "common.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"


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
template <bool gated, typename T>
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

template <bool gated, typename T>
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
        float   scale) {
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
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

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
        auto kernel = gated ? dsv4_hc_pre_2d<true, T> : dsv4_hc_pre_2d<false, T>;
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

    auto kernel = gated ? dsv4_hc_pre<true, T> : dsv4_hc_pre<false, T>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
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
