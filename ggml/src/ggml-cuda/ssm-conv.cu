#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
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
// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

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
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block =
        (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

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
            smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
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
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

static bool ggml_cuda_ssm_conv_hist_fast_enabled() {
    static const bool enabled = getenv("GGML_CUDA_SSM_CONV_HIST_FAST") == nullptr || atoi(getenv("GGML_CUDA_SSM_CONV_HIST_FAST")) != 0;
    return enabled;
}

bool ggml_cuda_ssm_conv_concat3_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_SSM_CONV_CONCAT3") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_SSM_CONV_CONCAT3")) != 0;
    return enabled;
}

template <bool HAS_SEG3>
static __device__ __forceinline__ void ssm_conv_resolve_x_seq(
        const ggml_cuda_ssm_conv_state<float> & args, const int bidx, const int64_t c,
        const float * & x_seq, int64_t & x_st) {
    if constexpr (HAS_SEG3) {
        const float * xp;
        int64_t       x_ss;
        int64_t       cl;
        if (c < args.x_seg_c[0]) {
            xp   = args.x_seg[0];
            x_st = args.x_seg_st[0];
            x_ss = args.x_seg_ss[0];
            cl   = c;
        } else if (c < args.x_seg_c[0] + args.x_seg_c[1]) {
            xp   = args.x_seg[1];
            x_st = args.x_seg_st[1];
            x_ss = args.x_seg_ss[1];
            cl   = c - args.x_seg_c[0];
        } else {
            xp   = args.x_seg[2];
            x_st = args.x_seg_st[2];
            x_ss = args.x_seg_ss[2];
            cl   = c - args.x_seg_c[0] - args.x_seg_c[1];
        }
        x_seq = xp + (int64_t) bidx * x_ss + cl;
    } else {
        x_seq = args.x + (int64_t) bidx * args.x_ss + c;
        x_st  = args.x_st;
    }
}

// Piggybacked rs_replay GET_ROWS copy executed by extra CTAs (bidy >= args.conv_blocks_y).
template <typename T>
static __device__ __forceinline__ void ssm_conv_exec_rep_gather(
        const ggml_cuda_ssm_conv_state<T> & args, const int bidx, const int bidy, const int tid, const int nthr) {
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
                    d4[i] = __ldg(&s4[i]);
                }
            } else {
                for (int64_t i = (int64_t) part * nthr + tid; i < ne00; i += (int64_t) npart * nthr) {
                    dst[i] = __ldg(&src[i]);
                }
            }
            return;
        }
    }
}

// the arithmetic of ssm_conv<float, true, ...>, column k of [window | x] is read from where it is stored
static constexpr int64_t conv_state_seg = 64;

template <typename T, size_t split_d_inner, size_t d_conv, bool HAS_SEG3 = false>
static __global__ void ssm_conv_state(const ggml_cuda_ssm_conv_state<T> args, const float * w_ptr, const int src1_nb1,
                                      T * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    if (args.n_rep > 0 && bidy >= args.conv_blocks_y) {
        if (blockIdx.z == 0) {
            ggml_cuda_pdl_sync();
            ssm_conv_exec_rep_gather(args, bidx, bidy, tid, (int) split_d_inner);
        }
        return;
    }

    const int64_t t_begin = (int64_t) blockIdx.z * conv_state_seg;
    const int64_t t_end   = min(n_t, t_begin + conv_state_seg);
    if (t_begin >= n_t) {
        return;
    }

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const T *     x_seq   = args.x + bidx * args.x_ss + c;
    int64_t       x_st    = args.x_st;
    if constexpr (std::is_same_v<T, float>) {
        ssm_conv_resolve_x_seq<HAS_SEG3>(args, bidx, c, x_seq, x_st);
    }

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // only tile 0 reads window columns, and reads them before writing the state store
    float win[d_conv - 1];
    if (t_begin == 0) {
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
            win[j] = ggml_cuda_cast<float>(ggml_cuda_cast<T>(s_seq[jc * args.state_sj]));
        }
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : ggml_cuda_cast<float>(x_seq[(k - ((int64_t) d_conv - 1)) * x_st]);
    };

    const float b = 0.0f;

    for (int64_t i = t_begin; i < t_end; i++) {
        float sumf = 0.0f;

        if (i == t_begin) {
            for (size_t j = 0; j < d_conv; j++) {
                x[(i + j) % d_conv] = col(i + j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(ggml_cuda_op_silu_single(sumf));
    }

    if (t_begin > 0) {
        return;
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
        const ggml_cuda_ssm_conv_state<float> args, const float * __restrict__ w_ptr, const int src1_nb1,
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


// Fast d_conv=4 FUSED_SSM_CONV_HIST/STATE kernel: coalesced float4 __ldg weights,
// hoisted window/input loads, straight-line exact FMAs (STACK:0), and zero-reread state store.
template <size_t split_d_inner, int fixed_nt, bool HAS_SEG3 = false>
static __global__ void __launch_bounds__(split_d_inner)
ssm_conv_state_f32_fast(const ggml_cuda_ssm_conv_state<float> args, const float * __restrict__ w_ptr, const int src1_nb1,
                        float * __restrict__ dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    if (args.n_rep > 0 && bidy >= args.conv_blocks_y) {
        ggml_cuda_pdl_sync();
        ssm_conv_exec_rep_gather(args, bidx, bidy, tid, (int) split_d_inner);
        return;
    }

    const int64_t c        = (int64_t) bidy * split_d_inner + tid;
    const int     stride_w = src1_nb1 / sizeof(float);
    const int     stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = nullptr;
    int64_t       x_st    = 0;
    ssm_conv_resolve_x_seq<HAS_SEG3>(args, bidx, c, x_seq, x_st);

    ggml_cuda_pdl_sync();

    float w0, w1, w2, w3;
    if (stride_w == 4 && (reinterpret_cast<uintptr_t>(w_block) & 15u) == 0u) {
        const float4 wv = __ldg(reinterpret_cast<const float4 *>(w_block) + tid);
        w0 = wv.x;
        w1 = wv.y;
        w2 = wv.z;
        w3 = wv.w;
    } else {
        const float * wc = w_block + tid * stride_w;
        w0 = __ldg(wc + 0);
        w1 = __ldg(wc + 1);
        w2 = __ldg(wc + 2);
        w3 = __ldg(wc + 3);
    }

    int64_t jc0 = 0, jc1 = 1, jc2 = 2;
    if (args.cols) {
        const int32_t * cols_seq = args.cols + bidx * args.cols_ss;
        jc0 = __ldg(cols_seq + 0);
        jc1 = __ldg(cols_seq + 1);
        jc2 = __ldg(cols_seq + 2);
    }
    // Note: do NOT use __ldg on s_seq because args.store may alias args.state.
    const float win0 = s_seq[jc0 * args.state_sj];
    const float win1 = s_seq[jc1 * args.state_sj];
    const float win2 = s_seq[jc2 * args.state_sj];

    auto eval_conv = [&](float a, float b, float cv, float d) -> float {
        float sumf = 0.0f;
        sumf += a  * w0;
        sumf += b  * w1;
        sumf += cv * w2;
        sumf += d  * w3;
        return ggml_cuda_op_silu_single(sumf);
    };

    float * store = args.store + bidx * args.store_ss + c * args.store_sc;

    if constexpr (fixed_nt == 1) {
        const float x0 = __ldg(x_seq);
        y_block[tid] = eval_conv(win0, win1, win2, x0);
        if (args.n_dst == 3) {
            store[0 * args.store_sj] = win1;
            store[1 * args.store_sj] = win2;
            store[2 * args.store_sj] = x0;
        } else if (args.n_dst == 4) {
            store[0 * args.store_sj] = win0;
            store[1 * args.store_sj] = win1;
            store[2 * args.store_sj] = win2;
            store[3 * args.store_sj] = x0;
        } else {
            const int64_t first = 4 - args.n_dst;
            for (int64_t k = 0; k < args.n_dst; k++) {
                const int64_t idx = first + k;
                store[k * args.store_sj] = idx == 0 ? win0 : (idx == 1 ? win1 : (idx == 2 ? win2 : x0));
            }
        }
    } else if constexpr (fixed_nt == 2) {
        const float x0 = __ldg(x_seq + 0 * x_st);
        const float x1 = __ldg(x_seq + 1 * x_st);
        y_block[0 * stride_y + tid] = eval_conv(win0, win1, win2, x0);
        y_block[1 * stride_y + tid] = eval_conv(win1, win2, x0,   x1);
        if (args.n_dst == 3) {
            store[0 * args.store_sj] = win2;
            store[1 * args.store_sj] = x0;
            store[2 * args.store_sj] = x1;
        } else if (args.n_dst == 4) {
            store[0 * args.store_sj] = win1;
            store[1 * args.store_sj] = win2;
            store[2 * args.store_sj] = x0;
            store[3 * args.store_sj] = x1;
        } else {
            const int64_t first = 5 - args.n_dst;
            for (int64_t k = 0; k < args.n_dst; k++) {
                const int64_t idx = first + k;
                store[k * args.store_sj] = idx < 3 ? (idx == 0 ? win0 : (idx == 1 ? win1 : win2))
                                                   : (idx == 3 ? x0 : x1);
            }
        }
    } else if constexpr (fixed_nt == 3) {
        const float x0 = __ldg(x_seq + 0 * x_st);
        const float x1 = __ldg(x_seq + 1 * x_st);
        const float x2 = __ldg(x_seq + 2 * x_st);
        y_block[0 * stride_y + tid] = eval_conv(win0, win1, win2, x0);
        y_block[1 * stride_y + tid] = eval_conv(win1, win2, x0,   x1);
        y_block[2 * stride_y + tid] = eval_conv(win2, x0,   x1,   x2);
        if (args.n_dst == 3) {
            store[0 * args.store_sj] = x0;
            store[1 * args.store_sj] = x1;
            store[2 * args.store_sj] = x2;
        } else if (args.n_dst == 4) {
            store[0 * args.store_sj] = win2;
            store[1 * args.store_sj] = x0;
            store[2 * args.store_sj] = x1;
            store[3 * args.store_sj] = x2;
        } else {
            const int64_t first = 6 - args.n_dst;
            for (int64_t k = 0; k < args.n_dst; k++) {
                const int64_t idx = first + k;
                store[k * args.store_sj] = idx < 3 ? (idx == 0 ? win0 : (idx == 1 ? win1 : win2))
                                                   : (idx == 3 ? x0 : (idx == 4 ? x1 : x2));
            }
        }
    } else if constexpr (fixed_nt == 4) {
        const float x0 = __ldg(x_seq + 0 * x_st);
        const float x1 = __ldg(x_seq + 1 * x_st);
        const float x2 = __ldg(x_seq + 2 * x_st);
        const float x3 = __ldg(x_seq + 3 * x_st);
        y_block[0 * stride_y + tid] = eval_conv(win0, win1, win2, x0);
        y_block[1 * stride_y + tid] = eval_conv(win1, win2, x0,   x1);
        y_block[2 * stride_y + tid] = eval_conv(win2, x0,   x1,   x2);
        y_block[3 * stride_y + tid] = eval_conv(x0,   x1,   x2,   x3);
        if (args.n_dst == 3) {
            store[0 * args.store_sj] = x1;
            store[1 * args.store_sj] = x2;
            store[2 * args.store_sj] = x3;
        } else if (args.n_dst == 4) {
            store[0 * args.store_sj] = x0;
            store[1 * args.store_sj] = x1;
            store[2 * args.store_sj] = x2;
            store[3 * args.store_sj] = x3;
        } else {
            const int64_t first = 7 - args.n_dst;
            for (int64_t k = 0; k < args.n_dst; k++) {
                const int64_t idx = first + k;
                store[k * args.store_sj] = idx < 3 ? (idx == 0 ? win0 : (idx == 1 ? win1 : win2))
                                                   : (idx == 3 ? x0 : (idx == 4 ? x1 : (idx == 5 ? x2 : x3)));
            }
        }
    } else {
        float a = win0;
        float b = win1;
        float cv = win2;
        for (int64_t i = 0; i < n_t; i++) {
            const float d = __ldg(x_seq + i * x_st);
            y_block[i * stride_y + tid] = eval_conv(a, b, cv, d);
            a = b;
            b = cv;
            cv = d;
        }
        if (args.n_dst == 3) {
            store[0 * args.store_sj] = a;
            store[1 * args.store_sj] = b;
            store[2 * args.store_sj] = cv;
        } else {
            const int64_t first = 3 + n_t - args.n_dst;
            for (int64_t k = 0; k < args.n_dst; k++) {
                const int64_t idx = first + k;
                store[k * args.store_sj] = idx < 3 ? (idx == 0 ? win0 : (idx == 1 ? win1 : win2))
                                                   : __ldg(x_seq + (idx - 3) * x_st);
            }
        }
    }
}

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    if constexpr (std::is_same_v<T, float>) {
    if (ssm_conv_scalar_enabled() && !ggml_cuda_ssm_conv_hist_fast_enabled() &&
        args.x != nullptr && args.x_seg[0] == nullptr && args.n_rep == 0 &&
        nc == 4 && n_t >= 1 && n_t <= 32 && (nr % 32) == 0) {
        GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
        GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
        GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));
        constexpr int threads_s = 32;
        ggml_cuda_ssm_conv_state<float> args_l = args;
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
    }

    const int threads = 128;

    GGML_ASSERT(nc == 4 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(n_t <= conv_state_seg || args.n_dst <= n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->nb[0] == sizeof(T));

    if constexpr (std::is_same_v<T, float>) {
    const bool has_seg3 = args.x_seg[0] != nullptr;
    if (has_seg3) {
        GGML_ASSERT(args.x_seg[1] != nullptr);
        GGML_ASSERT(args.x_seg_c[0] >= 0 && args.x_seg_c[1] >= 0 && args.x_seg_c[2] >= 0);
        GGML_ASSERT(args.x_seg_c[0] + args.x_seg_c[1] + args.x_seg_c[2] == nr);
        GGML_ASSERT(args.x_seg_c[2] == 0 || args.x_seg[2] != nullptr);
    } else {
        GGML_ASSERT(args.x != nullptr);
    }

    if (!ggml_cuda_ssm_conv_hist_fast_enabled() || n_t > 32) {
        const int threads = 128;
        ggml_cuda_ssm_conv_state<float> args_l = args;
        args_l.conv_blocks_y = (int) (nr / threads);
        const dim3 blocks(n_s, (unsigned int) (args_l.conv_blocks_y + args_l.rep_ctas),
                          (unsigned int) ((n_t + conv_state_seg - 1) / conv_state_seg));
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        if (has_seg3) {
            ggml_cuda_kernel_launch(ssm_conv_state<float, threads, 4, true>, launch_params, args_l, (const float *) conv_w->data, (int) conv_w->nb[1],
                                    (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
        } else {
            ggml_cuda_kernel_launch(ssm_conv_state<float, threads, 4, false>, launch_params, args_l, (const float *) conv_w->data, (int) conv_w->nb[1],
                                    (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
        }
        return;
    }

    auto launch_fast = [&](auto threads_tag) {
        constexpr int threads = decltype(threads_tag)::value;
        ggml_cuda_ssm_conv_state<float> args_l = args;
        args_l.conv_blocks_y = (int) (nr / threads);
        if (args_l.n_rep > 0 && threads < 128) {
            constexpr int rep_mul = 128 / threads;
            int cta_cur = 0;
            for (int k = 0; k < args_l.n_rep; ++k) {
                args_l.rep[k].cta_begin  = cta_cur;
                args_l.rep[k].cta_count *= rep_mul;
                cta_cur += args_l.rep[k].cta_count;
            }
            args_l.rep_ctas = cta_cur;
        }
        const dim3 blocks(n_s, (unsigned int) (args_l.conv_blocks_y + args_l.rep_ctas), 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        const float * w_d = (const float *) conv_w->data;
        float *       y_d = (float *) silu_dst->data;
        const int     w_nb1 = (int) conv_w->nb[1];
        const int     y_nb1 = (int) silu_dst->nb[1];
        const int     y_nb2 = (int) silu_dst->nb[2];
        auto launch_seg = [&](auto seg_tag) {
            constexpr bool seg3 = decltype(seg_tag)::value;
            switch (n_t) {
                case 1: ggml_cuda_kernel_launch(ssm_conv_state_f32_fast<threads, 1, seg3>, launch_params, args_l, w_d, w_nb1, y_d, y_nb1, y_nb2, n_t); break;
                case 2: ggml_cuda_kernel_launch(ssm_conv_state_f32_fast<threads, 2, seg3>, launch_params, args_l, w_d, w_nb1, y_d, y_nb1, y_nb2, n_t); break;
                case 3: ggml_cuda_kernel_launch(ssm_conv_state_f32_fast<threads, 3, seg3>, launch_params, args_l, w_d, w_nb1, y_d, y_nb1, y_nb2, n_t); break;
                case 4: ggml_cuda_kernel_launch(ssm_conv_state_f32_fast<threads, 4, seg3>, launch_params, args_l, w_d, w_nb1, y_d, y_nb1, y_nb2, n_t); break;
                default: ggml_cuda_kernel_launch(ssm_conv_state_f32_fast<threads, 0, seg3>, launch_params, args_l, w_d, w_nb1, y_d, y_nb1, y_nb2, n_t); break;
            }
        };
        if (has_seg3) {
            launch_seg(std::true_type{});
        } else {
            launch_seg(std::false_type{});
        }
    };

    if (nr <= 4096) {
        if (args.n_rep > 0) {
            launch_fast(std::integral_constant<int, 64>{});
        } else {
            launch_fast(std::integral_constant<int, 32>{});
        }
    } else {
        launch_fast(std::integral_constant<int, 128>{});
    }
    } else {
    const dim3 blocks(n_s, nr / threads, (n_t + conv_state_seg - 1) / conv_state_seg);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state<T, threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (T *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
    }
}

bool ggml_cuda_ssm_conv_prefill_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_SSM_CONV_PREFILL") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_SSM_CONV_PREFILL")) != 0;
    return enabled;
}

// Coalesced 2D prefill d_conv=4 FUSED_SSM_CONV_PREFILL kernel:
// 1 thread per channel, 0 SMEM, weights loaded once per thread, optional tail store from the last tile.
template <int BLOCK_C, int TILE_T, bool HAS_STORE>
static __global__ void __launch_bounds__(BLOCK_C, 16)
ssm_conv_prefill_f32(const ggml_cuda_ssm_conv_prefill args, const float * __restrict__ w_ptr, const int64_t w_sc,
                     float * __restrict__ y_ptr, const int64_t y_st, const int64_t y_ss, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int64_t c = (int64_t) blockIdx.x * BLOCK_C + threadIdx.x;
    const int64_t s = (int64_t) blockIdx.z;

    const float * w_block = w_ptr + (int64_t) blockIdx.x * BLOCK_C * w_sc;

    ggml_cuda_pdl_sync();

    float w0, w1, w2, w3;
    if (w_sc == 4 && (reinterpret_cast<uintptr_t>(w_block) & 15u) == 0u) {
        const float4 wv = __ldg(reinterpret_cast<const float4 *>(w_block) + threadIdx.x);
        w0 = wv.x;
        w1 = wv.y;
        w2 = wv.z;
        w3 = wv.w;
    } else {
        const float * wc = w_block + (int64_t) threadIdx.x * w_sc;
        w0 = __ldg(wc + 0);
        w1 = __ldg(wc + 1);
        w2 = __ldg(wc + 2);
        w3 = __ldg(wc + 3);
    }

    const float * prefix_seq = args.prefix + s * args.p_ss + c;
    const float * x_seq      = args.x + s * args.x_ss + c;
    float *       y_seq      = y_ptr + s * y_ss + c;

    const int p_st  = (int) args.p_st;
    const int x_st  = (int) args.x_st;
    const int y_sti = (int) y_st;
    const int nt    = (int) n_t;
    const int t0    = (int) blockIdx.y * TILE_T;
    const int t_end = t0 + TILE_T < nt ? t0 + TILE_T : nt;

    float a, b, cv;
    if (t0 == 0) {
        a  = __ldg(prefix_seq + 0 * p_st);
        b  = __ldg(prefix_seq + 1 * p_st);
        cv = __ldg(prefix_seq + 2 * p_st);
    } else {
        const float * x_prev = x_seq + (int64_t) (t0 - 3) * x_st;
        a  = __ldg(x_prev);
        b  = __ldg(x_prev + x_st);
        cv = __ldg(x_prev + 2 * x_st);
    }

    const float * x_p = x_seq + (int64_t) t0 * x_st;
    float *       y_p = y_seq + (int64_t) t0 * y_sti;
    const int     steps = t_end - t0;
    for (int i = 0; i < steps; ++i) {
        const float d = __ldg(x_p);
        float sumf = 0.0f;
        sumf += a  * w0;
        sumf += b  * w1;
        sumf += cv * w2;
        sumf += d  * w3;
        *y_p = ggml_cuda_op_silu_single(sumf);
        x_p += x_st;
        y_p += y_sti;
        a  = b;
        b  = cv;
        cv = d;
    }

    if constexpr (HAS_STORE) {
        if (t_end == nt) {
            float * store_seq = args.store + s * args.store_ss + c;
            const int st_st = (int) args.store_st;
            if (args.n_dst == 3) {
                store_seq[0 * st_st] = a;
                store_seq[1 * st_st] = b;
                store_seq[2 * st_st] = cv;
            } else if (args.n_dst == 2) {
                store_seq[0 * st_st] = b;
                store_seq[1 * st_st] = cv;
            } else if (args.n_dst == 1) {
                store_seq[0 * st_st] = cv;
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_prefill(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_prefill & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    GGML_ASSERT(nc == 4 && nr % 64 == 0 && n_t >= 1);
    GGML_ASSERT(args.n_dst >= 0 && args.n_dst <= 3);
    GGML_ASSERT((args.n_dst == 0) == (args.store == nullptr));
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));
    GGML_ASSERT(conv_w->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(silu_dst->nb[1] % sizeof(float) == 0 && silu_dst->nb[2] % sizeof(float) == 0);

    constexpr int BLOCK_C = 64;
    constexpr int TILE_T  = 64;
    const dim3 blocks((unsigned int) (nr / BLOCK_C), (unsigned int) ((n_t + TILE_T - 1) / TILE_T), (unsigned int) n_s);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, BLOCK_C, 0, ctx.stream());
    const float * w_d  = (const float *) conv_w->data;
    const int64_t w_sc = (int64_t) (conv_w->nb[1] / sizeof(float));
    float *       y_d  = (float *) silu_dst->data;
    const int64_t y_st = (int64_t) (silu_dst->nb[1] / sizeof(float));
    const int64_t y_ss = (int64_t) (silu_dst->nb[2] / sizeof(float));
    if (args.store != nullptr) {
        ggml_cuda_kernel_launch(ssm_conv_prefill_f32<BLOCK_C, TILE_T, true>, launch_params,
                                args, w_d, w_sc, y_d, y_st, y_ss, n_t);
    } else {
        ggml_cuda_kernel_launch(ssm_conv_prefill_f32<BLOCK_C, TILE_T, false>, launch_params,
                                args, w_d, w_sc, y_d, y_st, y_ss, n_t);
    }
}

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

template void ggml_cuda_op_ssm_conv_state<float>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<float> &, const ggml_tensor *, ggml_tensor *);
template void ggml_cuda_op_ssm_conv_state<nv_bfloat16>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<nv_bfloat16> &, const ggml_tensor *, ggml_tensor *);

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, float>) {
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

    }
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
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
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
