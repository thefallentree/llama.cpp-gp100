#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

static bool ssm_conv_scalar_enabled() {
    static const bool enabled = getenv("GGML_CUDA_SSM_CONV_SCALAR") == nullptr ||
                                atoi(getenv("GGML_CUDA_SSM_CONV_SCALAR")) != 0;
    return enabled;
}

// Register-scalar 32-thread CTA specialization for d_conv == 4 decode/verify windows (W3-K4):
//   - eliminates dynamic register array indexing x[(i + j) % 4] & win[k] (STACK = 0, 0 local-memory STL/LDL);
//   - 32 threads/CTA launches 4x more CTAs (64 CTAs for d_inner = 2048 across 56 GP100 SMs vs 16 CTAs at 128 threads).
template <bool apply_silu, size_t split_d_inner, int N_T>
static __global__ void __launch_bounds__(split_d_inner, 16)
ssm_conv_scalar_d4_f32(
        const float * __restrict__ src0, const float * __restrict__ src1, const float * __restrict__ bias,
        const int src0_nb1, const int src0_nb2, const int src1_nb1,
        float * __restrict__ dst, const int dst_nb0, const int dst_nb1, const int dst_nb2,
        const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_row = w_block + tid * stride_w;
    const float   w0 = w_row[0], w1 = w_row[1], w2 = w_row[2], w3 = w_row[3];
    const float   b  = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    const float * x_row = x_block + tid * stride_x;
    float h0 = x_row[0], h1 = x_row[1], h2 = x_row[2];

    if constexpr (N_T > 0) {
#pragma unroll
        for (int i = 0; i < N_T; ++i) {
            const float xi   = x_row[i + 3];
            float       sumf = 0.0f;
            sumf += h0 * w0;
            sumf += h1 * w1;
            sumf += h2 * w2;
            sumf += xi * w3;
            sumf += b;
            y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
            h0 = h1;
            h1 = h2;
            h2 = xi;
        }
    } else {
        for (int64_t i = 0; i < n_t; ++i) {
            const float xi   = x_row[i + 3];
            float       sumf = 0.0f;
            sumf += h0 * w0;
            sumf += h1 * w1;
            sumf += h2 * w2;
            sumf += xi * w3;
            sumf += b;
            y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
            h0 = h1;
            h1 = h2;
            h2 = xi;
        }
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// W4-K2: piggybacked rs_replay GET_ROWS copy executed by extra CTAs (bidy >= args.conv_blocks_y).
static __device__ __forceinline__ void ssm_conv_exec_rep_gather(
        const ggml_cuda_ssm_conv_state & args, const int bidx, const int bidy, const int tid, const int nthr) {
    const int r_cta = bidy - args.conv_blocks_y;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < args.n_rep && r_cta >= args.rep[k].cta_begin && r_cta < args.rep[k].cta_begin + args.rep[k].cta_count) {
            const ggml_cuda_ssm_conv_rep_gather & g = args.rep[k];
            const int     part  = r_cta - g.cta_begin;
            const int     npart = g.cta_count;
            const int64_t row   = (int64_t) g.rows[bidx];
            const float * src   = g.src + row * g.src_s1;
            float *       dst   = g.dst + (int64_t) bidx * g.dst_s1;
            const int64_t ne00  = g.ne00;
            const bool aligned4 = (ne00 & 3) == 0 && (g.src_s1 & 3) == 0 && (g.dst_s1 & 3) == 0 &&
                                  (((uintptr_t) src) & 15) == 0 && (((uintptr_t) dst) & 15) == 0;
            if (aligned4) {
                const int64_t  n4 = ne00 >> 2;
                const float4 * s4 = (const float4 *) src;
                float4 *       d4 = (float4 *) dst;
                for (int64_t i = (int64_t) part * nthr + tid; i < n4; i += (int64_t) npart * nthr) {
                    d4[i] = s4[i];
                }
            } else {
                for (int64_t i = (int64_t) part * nthr + tid; i < ne00; i += (int64_t) npart * nthr) {
                    dst[i] = src[i];
                }
            }
            return;
        }
    }
}

// the arithmetic of ssm_conv_f32<true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    if (args.n_rep > 0 && bidy >= args.conv_blocks_y) {
        ggml_cuda_pdl_sync();
        ssm_conv_exec_rep_gather(args, bidx, bidy, tid, (int) split_d_inner);
        return;
    }

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

template <size_t split_d_inner, int N_T>
static __global__ void __launch_bounds__(split_d_inner, 16)
ssm_conv_state_scalar_f32(
        const ggml_cuda_ssm_conv_state args, const float * __restrict__ w_ptr, const int src1_nb1,
        float * __restrict__ dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int     tid  = threadIdx.x;
    const int     bidx = blockIdx.x;
    const int     bidy = blockIdx.y;
    if (args.n_rep > 0 && bidy >= args.conv_blocks_y) {
        ssm_conv_exec_rep_gather(args, bidx, bidy, tid, (int) split_d_inner);
        return;
    }
    const int64_t c    = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_row   = w_ptr + ((size_t) bidy * split_d_inner + tid) * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    const float w0 = w_row[0], w1 = w_row[1], w2 = w_row[2], w3 = w_row[3];

    const int64_t jc0 = args.cols ? args.cols[bidx * args.cols_ss + 0] : 0;
    const int64_t jc1 = args.cols ? args.cols[bidx * args.cols_ss + 1] : 1;
    const int64_t jc2 = args.cols ? args.cols[bidx * args.cols_ss + 2] : 2;
    const float win0 = s_seq[jc0 * args.state_sj];
    const float win1 = s_seq[jc1 * args.state_sj];
    const float win2 = s_seq[jc2 * args.state_sj];

    float h0 = win0, h1 = win1, h2 = win2;
    if constexpr (N_T > 0) {
#pragma unroll
        for (int i = 0; i < N_T; ++i) {
            const float xi   = x_seq[i * args.x_st];
            float       sumf = 0.0f;
            sumf += h0 * w0;
            sumf += h1 * w1;
            sumf += h2 * w2;
            sumf += xi * w3;
            y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
            h0 = h1;
            h1 = h2;
            h2 = xi;
        }
    } else {
        for (int64_t i = 0; i < n_t; ++i) {
            const float xi   = x_seq[i * args.x_st];
            float       sumf = 0.0f;
            sumf += h0 * w0;
            sumf += h1 * w1;
            sumf += h2 * w2;
            sumf += xi * w3;
            y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
            h0 = h1;
            h1 = h2;
            h2 = xi;
        }
    }

    float *       store  = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t nt_eff = N_T > 0 ? N_T : n_t;
    const int64_t first  = 3 + nt_eff - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; ++k) {
        const int64_t idx = first + k;
        const float   val = idx == 0 ? win0 : (idx == 1 ? win1 : (idx == 2 ? win2 : x_seq[(idx - 3) * args.x_st]));
        store[k * args.store_sj] = val;
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    if (ssm_conv_scalar_enabled() && nc == 4 && n_t >= 1 && n_t <= 32 && (nr % 32) == 0) {
        GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
        GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
        GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));
        constexpr int threads_s = 32;
        ggml_cuda_ssm_conv_state args_l = args;
        args_l.conv_blocks_y = (int) (nr / threads_s);
        const dim3 blocks_s(n_s, (unsigned int) (args_l.conv_blocks_y + args_l.rep_ctas), 1);
        cudaStream_t stream = ctx.stream();
        const float * w_d   = (const float *) conv_w->data;
        float *       dst_d = (float *) silu_dst->data;
        switch (n_t) {
            case 1:
                ssm_conv_state_scalar_f32<threads_s, 1><<<blocks_s, threads_s, 0, stream>>>(
                    args_l, w_d, (int) conv_w->nb[1], dst_d, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
                break;
            case 2:
                ssm_conv_state_scalar_f32<threads_s, 2><<<blocks_s, threads_s, 0, stream>>>(
                    args_l, w_d, (int) conv_w->nb[1], dst_d, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
                break;
            case 3:
                ssm_conv_state_scalar_f32<threads_s, 3><<<blocks_s, threads_s, 0, stream>>>(
                    args_l, w_d, (int) conv_w->nb[1], dst_d, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
                break;
            case 4:
                ssm_conv_state_scalar_f32<threads_s, 4><<<blocks_s, threads_s, 0, stream>>>(
                    args_l, w_d, (int) conv_w->nb[1], dst_d, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
                break;
            default:
                ssm_conv_state_scalar_f32<threads_s, 0><<<blocks_s, threads_s, 0, stream>>>(
                    args_l, w_d, (int) conv_w->nb[1], dst_d, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
                break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    ggml_cuda_ssm_conv_state args_l = args;
    args_l.conv_blocks_y = (int) (nr / threads);
    const dim3 blocks(n_s, (unsigned int) (args_l.conv_blocks_y + args_l.rep_ctas), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args_l, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    if (ssm_conv_scalar_enabled() && nc == 4 && n_t >= 1 && n_t <= 8 && (nr % 32) == 0) {
        constexpr int threads_s = 32;
        const dim3 blocks_s(n_s, nr / threads_s, 1);
        switch (n_t) {
            case 1:
                ssm_conv_scalar_d4_f32<apply_silu, threads_s, 1><<<blocks_s, threads_s, 0, stream>>>(
                    src0, src1, bias, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
                break;
            case 2:
                ssm_conv_scalar_d4_f32<apply_silu, threads_s, 2><<<blocks_s, threads_s, 0, stream>>>(
                    src0, src1, bias, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
                break;
            case 3:
                ssm_conv_scalar_d4_f32<apply_silu, threads_s, 3><<<blocks_s, threads_s, 0, stream>>>(
                    src0, src1, bias, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
                break;
            case 4:
                ssm_conv_scalar_d4_f32<apply_silu, threads_s, 4><<<blocks_s, threads_s, 0, stream>>>(
                    src0, src1, bias, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
                break;
            default:
                ssm_conv_scalar_d4_f32<apply_silu, threads_s, 0><<<blocks_s, threads_s, 0, stream>>>(
                    src0, src1, bias, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
                break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}
