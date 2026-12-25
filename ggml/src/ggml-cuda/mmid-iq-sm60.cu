// IQ2_S / IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M MUL_MAT_ID mat-vec for decode batches on sm_60 (GP100): the hot pairs of Project Maya's files.
//
// GP100 has no DP4A, so the generic mmvq kernels emulate every int8 dot product and every __vcmpne4 / __vsub4 of the sign
// decode. Here a grid word's bytes stay where they are: masked into half subnormals, OR'ed with the half2 sign masks of a
// shared table (by the group's sign byte), multiplied with HFMA2 against the activation pairs of the Q2_K kernel's converted
// rows (mmid-kq-sm60.cu, one conversion per src1 shared by gate and up). The math of one lane is in mmid-iq-sm60-math.cuh,
// which a CPU test also compiles (runs/fn-m2/mayam/iq_harness.cpp).
//
// A warp handles 8 rows, 4 lanes per row: lane l reads the 64 weights 64l..64l+63 of every super-block of its row, so the
// block bytes are read once. One blockIdx.y per (token, expert) slot, as in the Q2_K mat-vec.

#include "mmid-iq-sm60.cuh"
#include "common-arch.cuh"
#include "common-reduce.cuh"
#include "mmid-kq-sm60.cuh"
#include "mmid-f16-sm60.cuh"
#include "mmvq.cuh"
#include "unary.cuh"

#include "mmid-iq-sm60-math.cuh"

#include <atomic>

// IQ_T: 0 = IQ2_S, 1 = IQ3_XXS, 2 = IQ3_S, 3 = IQ2_XXS, 4 = IQ2_XS, 5 = IQ1_S, 6 = IQ1_M. A pair c = (token t, used expert s) per blockIdx.y; a pair whose expert is not in w
// (e >= n_hot) is skipped by the whole block.
template <int IQ_T, int NWARPS = KQ_NWARPS>
static __global__ void __launch_bounds__(WARP_SIZE*NWARPS, 8)
mmid_iq_vec(
        const char * __restrict__ w, const char * __restrict__ x,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nsb, const int ne01, const int64_t nb01, const int64_t nb02,
        const int ne11, const int n_used, const int si1, const int n_hot, const int64_t dst_nb1, const int64_t dst_nb2,
        const int half_mask) {
#if defined(FP16_AVAILABLE)
    constexpr int ROWS = 8*NWARPS;
    const int c = blockIdx.y;
    const int t = c / n_used;
    const int s = c % n_used;
    if (ids[t*si1 + s] < 0) {
        const int row0 = blockIdx.x*ROWS + threadIdx.y*8 + (threadIdx.x >> 2);
        if ((threadIdx.x & 3) == 0 && row0 < ne01) {
            *((float *) ((char *) dst + (int64_t) t*dst_nb2 + (int64_t) s*dst_nb1) + row0) = 0.0f;
        }
        return;
    }
    // the half2 sign masks by sign byte (IQ2_S, IQ3_S) or by the 7-bit sign index (IQ3_XXS, IQ2_XXS, IQ2_XS); IQ1_S and IQ1_M have no signs
    constexpr bool sgn7      = IQ_T == 1 || IQ_T == 3 || IQ_T == 4;
    constexpr int  n_sgn     = IQ_T >= 5 ? 0 : sgn7 ? 128 : 256;
    constexpr int  sgn_alloc = n_sgn > 0 ? n_sgn : 1;
    __shared__ uint4 sgn[sgn_alloc];
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    for (int i = tid; i < n_sgn; i += WARP_SIZE*NWARPS) {
        sgn[i] = iq_sign_masks(sgn7 ? (uint32_t) ksigns_iq2xs[i] : (uint32_t) i);
    }
    if (n_sgn > 0) {
        __syncthreads();
    }
    const void * grid = IQ_T == 0 ? (const void *) iq2s_grid   : IQ_T == 1 ? (const void *) iq3xxs_grid :
                        IQ_T == 2 ? (const void *) iq3s_grid   : IQ_T == 3 ? (const void *) iq2xxs_grid :
                        IQ_T == 4 ? (const void *) iq2xs_grid  :             (const void *) iq1s_grid_gpu;   // IQ1_S, IQ1_M
    float sum;
    int row0;
    {
        int t_out, s_out;
        if (!iq_vec_lane<IQ_T, ROWS>(w, x, ids, blockIdx.x, c, threadIdx.y, threadIdx.x, nsb, ne01, nb01, nb02,
                ne11, n_used, si1, n_hot, sgn, grid, sum, t_out, s_out, row0, half_mask)) {
            return;
        }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    if ((threadIdx.x & 3) == 0 && row0 < ne01) {
        *((float *) ((char *) dst + (int64_t) t*dst_nb2 + (int64_t) s*dst_nb1) + row0) = sum;
    }
#else
    GGML_UNUSED_VARS(w, x, ids, dst, nsb, ne01, nb01, nb02, ne11, n_used, si1, n_hot, dst_nb1, dst_nb2, half_mask);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

static int mmid_iq_type(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ2_S:   return 0;
        case GGML_TYPE_IQ3_XXS: return 1;
        case GGML_TYPE_IQ3_S:   return 2;
        case GGML_TYPE_IQ2_XXS: return 3;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 6;
        default:                return -1;
    }
}

bool ggml_cuda_mmid_vec_iq_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_MMID_IQ_SM60") == nullptr || atoi(getenv("GGML_CUDA_MMID_IQ_SM60")) != 0;
    if (!enabled || ids == nullptr) {
        return false;
    }
    if (mmid_iq_type(src0->type) < 0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    // decode batches only; every (token, expert) pair is one blockIdx.y
    if (dst->ne[2] > MMVQ_MAX_BATCH_SIZE || ids->ne[0]*ids->ne[1] > 65535 || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] % 256 != 0 || src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1] || src1->ne[2] != ids->ne[1]) {
        return false;
    }
    // the blocks (82 / 98 / 110 / 66 / 74 / 50 / 56 bytes) are read 2-byte aligned and realigned into words
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] % 2 != 0 || src0->nb[2] % 2 != 0 || (uintptr_t) src0->data % 2 != 0) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || src1->nb[2] % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0) {
        return false;
    }
    return true;
}

static thread_local bool g_last_hit = false;

bool ggml_cuda_mmid_vec_iq_sm60_last_hit() {
    return g_last_hit;
}

// GGML_CUDA_MMID_IQ_SM60_STATS=n: log the first n dispatches, then one line per 1000 with the totals
static void mmid_iq_log(const ggml_tensor * src0, const ggml_tensor * ids, const ggml_tensor * dst, const int nsb, const bool hit) {
    static const int n_log = getenv("GGML_CUDA_MMID_IQ_SM60_STATS") != nullptr ? atoi(getenv("GGML_CUDA_MMID_IQ_SM60_STATS")) : 0;
    if (n_log <= 0) {
        return;
    }
    static std::atomic<int64_t> n_calls { 0 }, n_hits { 0 }, n_pairs { 0 };
    const int64_t i = n_calls.fetch_add(1);
    n_hits  += hit ? 1 : 0;
    n_pairs += ids->ne[0]*ids->ne[1];
    if (i < n_log) {
        GGML_LOG_WARN("mmid-iq-sm60: %-26s %s %s tokens %d used %d n_hot %d ne01 %d nsb %d | %s\n", dst->name, ggml_type_name(src0->type),
                      ggml_cuda_mmid_cold(dst) ? "cold-tagged" : "plain", (int) ids->ne[1], (int) ids->ne[0], (int) src0->ne[2], (int) src0->ne[1],
                      nsb, hit ? "cache hit" : "converted");
    } else if (i % 1000 == 0) {
        GGML_LOG_WARN("mmid-iq-sm60: %lld dispatches, %lld cache hits, %lld pairs\n", (long long) i, (long long) n_hits.load(), (long long) n_pairs.load());
    }
}

struct mmid_iq_grp_buf {
    int32_t n_grp;
    int32_t n_zero;
    int32_t expert[64];
    int16_t pairs[64][2];
    int8_t  count[64];
    int16_t zero_pairs[64];
};

static __global__ void mmid_iq_group_pairs(
        const int32_t * __restrict__ ids, const int n_tokens, const int n_used,
        const int si1, const int n_hot, mmid_iq_grp_buf * __restrict__ buf) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_exp[64];
    __shared__ int16_t s_pairs[64][2];
    __shared__ int8_t  s_cnt[64];
    __shared__ int16_t s_zero[64];
    __shared__ int32_t s_ng, s_nz;

    const int tid   = threadIdx.x;
    const int n_all = n_tokens * n_used;
    for (int c = tid; c < n_all; c += WARP_SIZE) {
        const int t = c / n_used;
        const int s = c % n_used;
        s_ids[c] = ids[t * si1 + s];
    }
    __syncwarp();

    if (tid == 0) {
        int ng = 0;
        int nz = 0;
        for (int c = 0; c < n_all; ++c) {
            const int e = s_ids[c];
            if (e < 0) {
                s_zero[nz++] = (int16_t) c;
                continue;
            }
            if (e >= n_hot) {
                continue;
            }
            int found = -1;
            for (int g = 0; g < ng; ++g) {
                if (s_exp[g] == e && s_cnt[g] < 2) {
                    found = g;
                    break;
                }
            }
            if (found >= 0) {
                s_pairs[found][1] = (int16_t) c;
                s_cnt[found]      = 2;
            } else {
                s_exp[ng]      = e;
                s_pairs[ng][0] = (int16_t) c;
                s_cnt[ng]      = 1;
                ++ng;
            }
        }
        s_ng = ng;
        s_nz = nz;
        buf->n_grp  = ng;
        buf->n_zero = nz;
    }
    __syncwarp();

    const int ng = s_ng;
    const int nz = s_nz;
    for (int g = tid; g < ng; g += WARP_SIZE) {
        buf->expert[g]   = s_exp[g];
        buf->count[g]    = s_cnt[g];
        buf->pairs[g][0] = s_pairs[g][0];
        if (s_cnt[g] > 1) {
            buf->pairs[g][1] = s_pairs[g][1];
        }
    }
    for (int z = tid; z < nz; z += WARP_SIZE) {
        buf->zero_pairs[z] = s_zero[z];
    }
}

static int mmid_iq_half_mask(const ggml_tensor * src1, const int nsb) {
    if (nsb == 2 && src1 != nullptr && src1->op == GGML_OP_PAD &&
            ggml_get_op_params_i32(src1, 9) == 0x33383445) {
        const int lp0 = ggml_get_op_params_i32(src1, 0);
        const int rp0 = ggml_get_op_params_i32(src1, 1);
        if (lp0 == 0 && rp0 == 128) {
            return 1;
        }
        if (lp0 == 128 && rp0 == 0) {
            return 2;
        }
    }
    return 0;
}

template <int IQ_T, int NWARPS>
static __global__ void __launch_bounds__(WARP_SIZE * NWARPS, NWARPS == 1 ? 12 : 3)
mmid_iq_vec_grp(
        const char * __restrict__ w, const char * __restrict__ x,
        const mmid_iq_grp_buf * __restrict__ buf, float * __restrict__ dst,
        const int nsb, const int ne01, const int64_t nb01, const int64_t nb02,
        const int ne11, const int n_used, const int64_t dst_nb1, const int64_t dst_nb2,
        const int half_mask) {
#if defined(FP16_AVAILABLE)
    constexpr int ROWS = 8 * NWARPS;
    const int g = blockIdx.y;
    const int ng = buf->n_grp;
    const int row0 = blockIdx.x * ROWS + threadIdx.y * 8 + (threadIdx.x >> 2);
    if (g >= ng) {
        const int zi = g - ng;
        if (zi < buf->n_zero && (threadIdx.x & 3) == 0 && row0 < ne01) {
            const int c = buf->zero_pairs[zi];
            const int t = c / n_used;
            const int s = c % n_used;
            *((float *) ((char *) dst + (int64_t) t * dst_nb2 + (int64_t) s * dst_nb1) + row0) = 0.0f;
        }
        return;
    }

    constexpr int  n_sgn     = IQ_T == 6 ? 0 : 128;
    constexpr int  sgn_alloc = n_sgn > 0 ? n_sgn : 1;
    __shared__ uint4 sgn[sgn_alloc];
    if constexpr (n_sgn > 0) {
        const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        for (int i = tid; i < n_sgn; i += WARP_SIZE * NWARPS) {
            sgn[i] = iq_sign_masks((uint32_t) ksigns_iq2xs[i]);
        }
        __syncthreads();
    }

    const int e   = buf->expert[g];
    const int cnt = buf->count[g];
    const int row = row0 < ne01 ? row0 : ne01 - 1;
    const char * wr = w + (int64_t) e * nb02 + (int64_t) row * nb01;
    const int l = threadIdx.x & 3;
    const void * grid = IQ_T == 3 ? (const void *) iq2xxs_grid :
                        IQ_T == 4 ? (const void *) iq2xs_grid  :
                                    (const void *) iq1s_grid_gpu;

    int16_t ps[2];
    int ts[2], ss[2];
    const char * xr[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        if (m < cnt) {
            ps[m] = buf->pairs[g][m];
            ts[m] = ps[m] / n_used;
            ss[m] = ps[m] % n_used;
            const int r = ts[m] * ne11 + ss[m] % ne11;
            xr[m] = x + (int64_t) r * nsb * KQ_REC_BYTES;
        }
    }

    if (cnt == 1) {
        float s0 = IQ_T == 3 ? iq2xxs_lane(wr, nsb, l, xr[0], sgn, (const uint64_t *) grid, half_mask) :
                   IQ_T == 4 ? iq2xs_lane (wr, nsb, l, xr[0], sgn, (const uint64_t *) grid, half_mask) :
                               iq1m_lane  (wr, nsb, l, xr[0], (const uint32_t *) grid, half_mask);
        s0 += __shfl_xor_sync(0xffffffff, s0, 1);
        s0 += __shfl_xor_sync(0xffffffff, s0, 2);
        if ((threadIdx.x & 3) == 0 && row0 < ne01) {
            *((float *) ((char *) dst + (int64_t) ts[0] * dst_nb2 + (int64_t) ss[0] * dst_nb1) + row0) = s0;
        }
    } else {
        const char * xk[2] = { xr[0], xr[1] };
        float sum[2];
        if constexpr (IQ_T == 3) {
            iq2xxs_lane_grp<2>(wr, nsb, l, xk, sgn, (const uint64_t *) grid, sum, half_mask);
        } else if constexpr (IQ_T == 4) {
            iq2xs_lane_grp<2>(wr, nsb, l, xk, sgn, (const uint64_t *) grid, sum, half_mask);
        } else {
            iq1m_lane_grp<2>(wr, nsb, l, xk, (const uint32_t *) grid, sum, half_mask);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            sum[m] += __shfl_xor_sync(0xffffffff, sum[m], 1);
            sum[m] += __shfl_xor_sync(0xffffffff, sum[m], 2);
            if ((threadIdx.x & 3) == 0 && row0 < ne01) {
                *((float *) ((char *) dst + (int64_t) ts[m] * dst_nb2 + (int64_t) ss[m] * dst_nb1) + row0) = sum[m];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x, buf, dst, nsb, ne01, nb01, nb02, ne11, n_used, dst_nb1, dst_nb2, half_mask);
    NO_DEVICE_CODE;
#endif
}

static mmid_iq_grp_buf * mmid_iq_get_grp_buf(int dev, cudaStream_t stream) {
    static mmid_iq_grp_buf * bufs[GGML_CUDA_MAX_DEVICES] = {};
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    if (bufs[dev] == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        if (cudaMalloc(&bufs[dev], sizeof(mmid_iq_grp_buf)) != cudaSuccess) {
            bufs[dev] = nullptr;
            return nullptr;
        }
    }
    return bufs[dev];
}

void ggml_cuda_mmid_vec_iq_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int64_t ne01   = src0->ne[1];
    const int64_t ne11   = src1->ne[1];
    const int64_t ne12   = src1->ne[2];
    const int     n_used = ids->ne[0];
    const int     nsb       = src0->ne[0]/256;
    const int     si1       = ids->nb[1]/sizeof(int32_t);
    const int     iq_t      = mmid_iq_type(src0->type);
    const int     half_mask = mmid_iq_half_mask(src1, nsb);

    bool hit = false;
    const char * x = ggml_cuda_mmid_kq_rows(ctx, src1, nsb, hit);
    g_last_hit = hit;
    mmid_iq_log(src0, ids, dst, nsb, hit);

    static const bool allow_grp = getenv("GGML_CUDA_MMID_IQ_GRP") == nullptr || atoi(getenv("GGML_CUDA_MMID_IQ_GRP")) != 0;
    if (allow_grp && ne12 >= 2 && ne12 * n_used <= 64 && (iq_t == 3 || iq_t == 4 || iq_t == 6)) {
        if (mmid_iq_grp_buf * grp_buf = mmid_iq_get_grp_buf(ctx.device, stream)) {
            const int n_all_pairs = (int) (ne12 * n_used);
            const int n_hot_cur   = (int) src0->ne[2];
            const bool grp_hit = ctx.mmid_iq_grp_ids == ids &&
                                 ctx.mmid_iq_grp_ids_data == ids->data &&
                                 ctx.mmid_iq_grp_nhot == n_hot_cur &&
                                 ctx.mmid_iq_grp_n_all == n_all_pairs;
            if (!grp_hit) {
                mmid_iq_group_pairs<<<1, WARP_SIZE, 0, stream>>>(
                        (const int32_t *) ids->data, (int) ne12, n_used, si1, n_hot_cur, grp_buf);
                ctx.mmid_iq_grp_ids      = ids;
                ctx.mmid_iq_grp_ids_data = ids->data;
                ctx.mmid_iq_grp_nhot     = n_hot_cur;
                ctx.mmid_iq_grp_n_all    = n_all_pairs;
            }
            const bool grp_1w = ne01 <= 512;
            if (grp_1w) {
                const dim3 grid((ne01 + 7) / 8, ne12 * n_used, 1);
                const dim3 block(WARP_SIZE, 1, 1);
#define MMID_IQ_GRP_1W(T) mmid_iq_vec_grp<T, 1><<<grid, block, 0, stream>>>( \
                        (const char *) src0->data, x, grp_buf, (float *) dst->data, nsb, (int) ne01, \
                        src0->nb[1], src0->nb[2], (int) ne11, n_used, dst->nb[1], dst->nb[2], half_mask)
                if (iq_t == 3)      { MMID_IQ_GRP_1W(3); }
                else if (iq_t == 4) { MMID_IQ_GRP_1W(4); }
                else                { MMID_IQ_GRP_1W(6); }
#undef MMID_IQ_GRP_1W
            } else {
                const dim3 grid((ne01 + KQ_ROWS - 1) / KQ_ROWS, ne12 * n_used, 1);
                const dim3 block(WARP_SIZE, KQ_NWARPS, 1);
#define MMID_IQ_GRP_NW(T) mmid_iq_vec_grp<T, KQ_NWARPS><<<grid, block, 0, stream>>>( \
                        (const char *) src0->data, x, grp_buf, (float *) dst->data, nsb, (int) ne01, \
                        src0->nb[1], src0->nb[2], (int) ne11, n_used, dst->nb[1], dst->nb[2], half_mask)
                if (iq_t == 3)      { MMID_IQ_GRP_NW(3); }
                else if (iq_t == 4) { MMID_IQ_GRP_NW(4); }
                else                { MMID_IQ_GRP_NW(6); }
#undef MMID_IQ_GRP_NW
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    static const bool allow_1w = getenv("GGML_CUDA_MMID_IQ_1W") == nullptr || atoi(getenv("GGML_CUDA_MMID_IQ_1W")) != 0;
    const bool use_1w = allow_1w && (ne12 * n_used * ((ne01 + KQ_ROWS - 1) / KQ_ROWS)) < 112;
    if (use_1w) {
        const dim3 grid((ne01 + 7)/8, ne12*n_used, 1);
        const dim3 block(WARP_SIZE, 1, 1);
#define MMID_IQ_LAUNCH_1W(T) mmid_iq_vec<T, 1><<<grid, block, 0, stream>>>( \
                (const char *) src0->data, x, (const int32_t *) ids->data, (float *) dst->data, nsb, (int) ne01, \
                src0->nb[1], src0->nb[2], (int) ne11, n_used, si1, (int) src0->ne[2], dst->nb[1], dst->nb[2], half_mask)
        switch (iq_t) {
            case 0:  MMID_IQ_LAUNCH_1W(0); break;
            case 1:  MMID_IQ_LAUNCH_1W(1); break;
            case 2:  MMID_IQ_LAUNCH_1W(2); break;
            case 3:  MMID_IQ_LAUNCH_1W(3); break;
            case 4:  MMID_IQ_LAUNCH_1W(4); break;
            case 5:  MMID_IQ_LAUNCH_1W(5); break;
            default: MMID_IQ_LAUNCH_1W(6); break;
        }
#undef MMID_IQ_LAUNCH_1W
    } else {
        const dim3 grid((ne01 + KQ_ROWS - 1)/KQ_ROWS, ne12*n_used, 1);
        const dim3 block(WARP_SIZE, KQ_NWARPS, 1);
#define MMID_IQ_LAUNCH(T) mmid_iq_vec<T, KQ_NWARPS><<<grid, block, 0, stream>>>( \
                (const char *) src0->data, x, (const int32_t *) ids->data, (float *) dst->data, nsb, (int) ne01, \
                src0->nb[1], src0->nb[2], (int) ne11, n_used, si1, (int) src0->ne[2], dst->nb[1], dst->nb[2], half_mask)
        switch (mmid_iq_type(src0->type)) {
            case 0:  MMID_IQ_LAUNCH(0); break;
            case 1:  MMID_IQ_LAUNCH(1); break;
            case 2:  MMID_IQ_LAUNCH(2); break;
            case 3:  MMID_IQ_LAUNCH(3); break;
            case 4:  MMID_IQ_LAUNCH(4); break;
            case 5:  MMID_IQ_LAUNCH(5); break;
            default: MMID_IQ_LAUNCH(6); break;
        }
#undef MMID_IQ_LAUNCH
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int IQ_T, int NWARPS>
static __global__ void __launch_bounds__(WARP_SIZE * NWARPS, NWARPS == 1 ? 12 : 3)
mmid_iq_vec_grp_gate_up_glu(
        const char * __restrict__ w_gate, const char * __restrict__ w_up,
        const char * __restrict__ x, const mmid_iq_grp_buf * __restrict__ buf,
        float * __restrict__ dst, const int nsb, const int ne01,
        const int64_t g_nb01, const int64_t g_nb02,
        const int64_t u_nb01, const int64_t u_nb02,
        const int ne11, const int n_used, const int64_t dst_nb1, const int64_t dst_nb2,
        const ggml_glu_op glu_op, const float glu_limit,
        const int pad_left, const int pad_right) {
#if defined(FP16_AVAILABLE)
    constexpr int ROWS = 8 * NWARPS;
    const int g = blockIdx.y;
    const int ng = buf->n_grp;
    const int row0 = blockIdx.x * ROWS + threadIdx.y * 8 + (threadIdx.x >> 2);
    const int pad_n = pad_left + pad_right;
    const int pad_off = pad_left == 0 ? ne01 : 0;
    if (g >= ng) {
        const int zi = g - ng;
        if (zi < buf->n_zero && (threadIdx.x & 3) == 0) {
            const int c = buf->zero_pairs[zi];
            const int t = c / n_used;
            const int s = c % n_used;
            float * drow = (float *) ((char *) dst + (int64_t) t * dst_nb2 + (int64_t) s * dst_nb1);
            if (row0 < ne01) {
                drow[pad_left + row0] = 0.0f;
            }
            if (row0 < pad_n) {
                drow[pad_off + row0] = 0.0f;
            }
        }
        return;
    }

    constexpr int  n_sgn     = IQ_T == 6 ? 0 : 128;
    constexpr int  sgn_alloc = n_sgn > 0 ? n_sgn : 1;
    __shared__ uint4 sgn[sgn_alloc];
    if constexpr (n_sgn > 0) {
        const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        for (int i = tid; i < n_sgn; i += WARP_SIZE * NWARPS) {
            sgn[i] = iq_sign_masks((uint32_t) ksigns_iq2xs[i]);
        }
        __syncthreads();
    }

    const int e   = buf->expert[g];
    const int cnt = buf->count[g];
    const int row = row0 < ne01 ? row0 : ne01 - 1;
    const char * wg = w_gate + (int64_t) e * g_nb02 + (int64_t) row * g_nb01;
    const char * wu = w_up   + (int64_t) e * u_nb02 + (int64_t) row * u_nb01;
    const int l = threadIdx.x & 3;
    const void * grid = IQ_T == 3 ? (const void *) iq2xxs_grid :
                        IQ_T == 4 ? (const void *) iq2xs_grid  :
                                    (const void *) iq1s_grid_gpu;

    int16_t ps[2];
    int ts[2], ss[2];
    const char * xr[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        if (m < cnt) {
            ps[m] = buf->pairs[g][m];
            ts[m] = ps[m] / n_used;
            ss[m] = ps[m] % n_used;
            const int r = ts[m] * ne11 + ss[m] % ne11;
            xr[m] = x + (int64_t) r * nsb * KQ_REC_BYTES;
        }
    }

    if (cnt == 1) {
        float gs = IQ_T == 3 ? iq2xxs_lane(wg, nsb, l, xr[0], sgn, (const uint64_t *) grid) :
                   IQ_T == 4 ? iq2xs_lane (wg, nsb, l, xr[0], sgn, (const uint64_t *) grid) :
                               iq1m_lane  (wg, nsb, l, xr[0], (const uint32_t *) grid);
        gs += __shfl_xor_sync(0xffffffff, gs, 1);
        gs += __shfl_xor_sync(0xffffffff, gs, 2);

        float us = IQ_T == 3 ? iq2xxs_lane(wu, nsb, l, xr[0], sgn, (const uint64_t *) grid) :
                   IQ_T == 4 ? iq2xs_lane (wu, nsb, l, xr[0], sgn, (const uint64_t *) grid) :
                               iq1m_lane  (wu, nsb, l, xr[0], (const uint32_t *) grid);
        us += __shfl_xor_sync(0xffffffff, us, 1);
        us += __shfl_xor_sync(0xffffffff, us, 2);

        if ((threadIdx.x & 3) == 0) {
            float * drow = (float *) ((char *) dst + (int64_t) ts[0] * dst_nb2 + (int64_t) ss[0] * dst_nb1);
            if (row0 < ne01) {
                drow[pad_left + row0] = ggml_cuda_op_glu_single(glu_op, gs, us, glu_limit);
            }
            if (row0 < pad_n) {
                drow[pad_off + row0] = 0.0f;
            }
        }
    } else {
        const char * xk[2] = { xr[0], xr[1] };
        float gsum[2];
        if constexpr (IQ_T == 3) {
            iq2xxs_lane_grp<2>(wg, nsb, l, xk, sgn, (const uint64_t *) grid, gsum);
        } else if constexpr (IQ_T == 4) {
            iq2xs_lane_grp<2>(wg, nsb, l, xk, sgn, (const uint64_t *) grid, gsum);
        } else {
            iq1m_lane_grp<2>(wg, nsb, l, xk, (const uint32_t *) grid, gsum);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            gsum[m] += __shfl_xor_sync(0xffffffff, gsum[m], 1);
            gsum[m] += __shfl_xor_sync(0xffffffff, gsum[m], 2);
        }

        float usum[2];
        if constexpr (IQ_T == 3) {
            iq2xxs_lane_grp<2>(wu, nsb, l, xk, sgn, (const uint64_t *) grid, usum);
        } else if constexpr (IQ_T == 4) {
            iq2xs_lane_grp<2>(wu, nsb, l, xk, sgn, (const uint64_t *) grid, usum);
        } else {
            iq1m_lane_grp<2>(wu, nsb, l, xk, (const uint32_t *) grid, usum);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            usum[m] += __shfl_xor_sync(0xffffffff, usum[m], 1);
            usum[m] += __shfl_xor_sync(0xffffffff, usum[m], 2);
            if ((threadIdx.x & 3) == 0) {
                float * drow = (float *) ((char *) dst + (int64_t) ts[m] * dst_nb2 + (int64_t) ss[m] * dst_nb1);
                if (row0 < ne01) {
                    drow[pad_left + row0] = ggml_cuda_op_glu_single(glu_op, gsum[m], usum[m], glu_limit);
                }
                if (row0 < pad_n) {
                    drow[pad_off + row0] = 0.0f;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_gate, w_up, x, buf, dst, nsb, ne01, g_nb01, g_nb02, u_nb01, u_nb02,
                     ne11, n_used, dst_nb1, dst_nb2, glu_op, glu_limit, pad_left, pad_right);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_mmid_iq_gate_up_glu_supported(
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, const ggml_tensor * pad) {
    static const bool enabled = getenv("GGML_CUDA_MMID_IQ_FUSE_GLU") == nullptr ||
                                atoi(getenv("GGML_CUDA_MMID_IQ_FUSE_GLU")) != 0;
    if (!enabled || gate == nullptr || up == nullptr || glu == nullptr) {
        return false;
    }
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up || glu->src[2] != nullptr) {
        return false;
    }
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (gate->src[1] != up->src[1] || gate->src[2] != up->src[2]) {
        return false;
    }
    const ggml_tensor * wg  = gate->src[0];
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * x   = gate->src[1];
    const ggml_tensor * ids = gate->src[2];
    if (wg == nullptr || wu == nullptr || x == nullptr || ids == nullptr) {
        return false;
    }
    const int iq_t = mmid_iq_type(wg->type);
    if (iq_t != 3 && iq_t != 4 && iq_t != 6) {
        return false;
    }
    if (wu->type != wg->type || !ggml_are_same_shape(wg, wu)) {
        return false;
    }
    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, glu)) {
        return false;
    }
    if (!ggml_is_contiguous(glu) || glu->nb[0] != sizeof(float) ||
            glu->nb[1] % sizeof(float) != 0 || glu->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if ((!ggml_cuda_mmid_cold(gate) && ggml_get_src_scale(gate, 0) != nullptr) ||
        (!ggml_cuda_mmid_cold(up)   && ggml_get_src_scale(up, 0)   != nullptr)) {
        return false;
    }
    if (!ggml_cuda_mmid_vec_iq_sm60_supported(wg, x, ids, gate) ||
            !ggml_cuda_mmid_vec_iq_sm60_supported(wu, x, ids, up)) {
        return false;
    }
    const int64_t ne12   = x->ne[2];
    const int64_t n_used = ids->ne[0];
    if (ne12 < 1 || ne12 > 8 || n_used > 16 || ne12 * n_used > 64) {
        return false;
    }
    if (gate->data == nullptr || up->data == nullptr || glu->data == nullptr ||
            wg->data == nullptr || wu->data == nullptr || x->data == nullptr || ids->data == nullptr) {
        return false;
    }
    if (pad != nullptr) {
        if (pad->op != GGML_OP_PAD || ggml_get_op_params_i32(pad, 9) != 0x33383445 ||
                pad->src[0] != glu || pad->type != GGML_TYPE_F32 || pad->data == nullptr) {
            return false;
        }
        const int lp0 = ggml_get_op_params_i32(pad, 0);
        const int rp0 = ggml_get_op_params_i32(pad, 1);
        if (!((lp0 == 0 && rp0 == 128) || (lp0 == 128 && rp0 == 0))) {
            return false;
        }
        if (pad->ne[0] != glu->ne[0] + lp0 + rp0 || pad->ne[1] != glu->ne[1] ||
                pad->ne[2] != glu->ne[2] || pad->ne[3] != glu->ne[3]) {
            return false;
        }
        if (!ggml_is_contiguous(pad) || pad->nb[0] != sizeof(float) ||
                pad->nb[1] % sizeof(float) != 0 || pad->nb[2] % sizeof(float) != 0) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_mmid_iq_gate_up_glu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu, ggml_tensor * pad) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * wg  = gate->src[0];
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * x   = gate->src[1];
    const ggml_tensor * ids = gate->src[2];

    const int64_t ne01   = wg->ne[1];
    const int64_t ne11   = x->ne[1];
    const int64_t ne12   = x->ne[2];
    const int     n_used = (int) ids->ne[0];
    const int     nsb    = (int) (wg->ne[0] / 256);
    const int     si1    = (int) (ids->nb[1] / sizeof(int32_t));
    const int     iq_t   = mmid_iq_type(wg->type);

    bool hit = false;
    const char * xr = ggml_cuda_mmid_kq_rows(ctx, x, nsb, hit);
    g_last_hit = hit;

    mmid_iq_grp_buf * grp_buf = mmid_iq_get_grp_buf(ctx.device, stream);
    GGML_ASSERT(grp_buf != nullptr);

    const int n_all_pairs = (int) (ne12 * n_used);
    const int n_hot_cur   = (int) wg->ne[2];
    const bool grp_hit = ctx.mmid_iq_grp_ids == ids &&
                         ctx.mmid_iq_grp_ids_data == ids->data &&
                         ctx.mmid_iq_grp_nhot == n_hot_cur &&
                         ctx.mmid_iq_grp_n_all == n_all_pairs;
    if (!grp_hit) {
        mmid_iq_group_pairs<<<1, WARP_SIZE, 0, stream>>>(
                (const int32_t *) ids->data, (int) ne12, n_used, si1, n_hot_cur, grp_buf);
        ctx.mmid_iq_grp_ids      = ids;
        ctx.mmid_iq_grp_ids_data = ids->data;
        ctx.mmid_iq_grp_nhot     = n_hot_cur;
        ctx.mmid_iq_grp_n_all    = n_all_pairs;
    }

    const ggml_glu_op glu_op    = ggml_get_glu_op(glu);
    const float       glu_limit = ggml_get_op_params_f32(glu, 3);
    ggml_tensor *     dst_t     = pad != nullptr ? pad : glu;
    const int         pad_left  = pad != nullptr ? ggml_get_op_params_i32(pad, 0) : 0;
    const int         pad_right = pad != nullptr ? ggml_get_op_params_i32(pad, 1) : 0;
    const bool        grp_1w    = ne01 <= 512;
    if (grp_1w) {
        const dim3 grid((unsigned int) ((ne01 + 7) / 8), (unsigned int) (ne12 * n_used), 1);
        const dim3 block(WARP_SIZE, 1, 1);
#define MMID_IQ_GUG_1W(T) mmid_iq_vec_grp_gate_up_glu<T, 1><<<grid, block, 0, stream>>>( \
                (const char *) wg->data, (const char *) wu->data, xr, grp_buf, (float *) dst_t->data, \
                nsb, (int) ne01, wg->nb[1], wg->nb[2], wu->nb[1], wu->nb[2], \
                (int) ne11, n_used, dst_t->nb[1], dst_t->nb[2], glu_op, glu_limit, pad_left, pad_right)
        if (iq_t == 3)      { MMID_IQ_GUG_1W(3); }
        else if (iq_t == 4) { MMID_IQ_GUG_1W(4); }
        else                { MMID_IQ_GUG_1W(6); }
#undef MMID_IQ_GUG_1W
    } else {
        const dim3 grid((unsigned int) ((ne01 + KQ_ROWS - 1) / KQ_ROWS), (unsigned int) (ne12 * n_used), 1);
        const dim3 block(WARP_SIZE, KQ_NWARPS, 1);
#define MMID_IQ_GUG_NW(T) mmid_iq_vec_grp_gate_up_glu<T, KQ_NWARPS><<<grid, block, 0, stream>>>( \
                (const char *) wg->data, (const char *) wu->data, xr, grp_buf, (float *) dst_t->data, \
                nsb, (int) ne01, wg->nb[1], wg->nb[2], wu->nb[1], wu->nb[2], \
                (int) ne11, n_used, dst_t->nb[1], dst_t->nb[2], glu_op, glu_limit, pad_left, pad_right)
        if (iq_t == 3)      { MMID_IQ_GUG_NW(3); }
        else if (iq_t == 4) { MMID_IQ_GUG_NW(4); }
        else                { MMID_IQ_GUG_NW(6); }
#undef MMID_IQ_GUG_NW
    }
    CUDA_CHECK(cudaGetLastError());
}
