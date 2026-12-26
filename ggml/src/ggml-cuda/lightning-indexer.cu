#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <type_traits>

// the mask of key i_kv for a token: the F16 row M (added), or the I32 range R = {lo, hi} (0 inside, -inf outside)
static __device__ __forceinline__ float lightning_indexer_mask(const half * M, const int32_t * R, const int i_kv) {
    if (R != nullptr) {
        return i_kv >= R[0] && i_kv < R[1] ? 0.0f : -INFINITY;
    }
    return __half2float(M[i_kv]);
}


#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>

static std::atomic<int32_t> g_kv_valid_hint{0};

extern "C" void ggml_cuda_set_kv_valid_hint(int32_t n_kv_valid) {
    g_kv_valid_hint.store(n_kv_valid > 0 ? n_kv_valid : 0, std::memory_order_release);
}

extern "C" int32_t ggml_cuda_get_kv_valid_hint(void) {
    return g_kv_valid_hint.load(std::memory_order_acquire);
}

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


static __device__ __forceinline__ float li_add_mask(float score, half mv) {
#if defined(__CUDA_ARCH__)
    const unsigned short bits = __half_as_ushort(mv);
    return ((bits & 0x7FFFu) >= 0x7C00u) ? __half2float(mv) : (score + __half2float(mv));
#else
    return score + __half2float(mv);
#endif
}

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half    * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            const int32_t * r_base   = R == nullptr ? nullptr : (const int32_t *) ((const char *) R + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float         * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = li_add_mask(score_shared[i_kv_local], lightning_indexer_mask(m_base, r_base, i_kv));
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half *    m_base = (const half *)    ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            const int32_t * r_base = R == nullptr ? nullptr : (const int32_t *) ((const char *) R + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = li_add_mask(dst_shared[tid], lightning_indexer_mask(m_base, r_base, i_kv));
        }
    }
}

// A decode window (NT tokens of up to 8) against f16 keys: a thread per key walks its key row once for every
// (token, head) with the queries as shared memory broadcasts, so no key is read twice and no dot product crosses
// threads. 4 heads of 128.
#define LIGHTNING_INDEXER_LANES_KEYS 256

template <int NT>
static __global__ void __launch_bounds__(LIGHTNING_INDEXER_LANES_KEYS, 2)
lightning_indexer_kernel_lanes(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    constexpr int NH = 4;
    constexpr int D  = 128;
    __shared__ float4 s_q[NT*NH][D/4];
    __shared__ float  s_w[NT*NH];
    const int i_stream = blockIdx.y;
    const int tid      = threadIdx.x;
    for (int e = tid; e < NT*NH*(D/4); e += blockDim.x) {
        const int th = e/(D/4);
        const int t  = th/NH;
        const int h  = th - t*NH;
        s_q[th][e - th*(D/4)] = *(const float4 *) ((const char *) Q + t*nbq2 + h*nbq1 + i_stream*nbq3 + (e - th*(D/4))*sizeof(float4));
    }
    if (tid < NT*NH) {
        const int t = tid/NH;
        s_w[tid] = *(const float *) ((const char *) W + t*nbw1 + i_stream*nbw3 + (tid - t*NH)*sizeof(float));
    }
    __syncthreads();
    const int64_t i_kv = (int64_t) blockIdx.x*blockDim.x + tid;
    if (i_kv >= n_kv) {
        return;
    }
    const uint4 * kr = (const uint4 *) (K + i_kv*nbk2 + i_stream*nbk3);
    float acc[NT*NH];
#pragma unroll
    for (int th = 0; th < NT*NH; ++th) {
        acc[th] = 0.0f;
    }
#pragma unroll 4
    for (int i = 0; i < D/8; ++i) {
        const uint4  u  = kr[i];
        const float2 k0 = __half22float2(*(const half2 *) &u.x);
        const float2 k1 = __half22float2(*(const half2 *) &u.y);
        const float2 k2 = __half22float2(*(const half2 *) &u.z);
        const float2 k3 = __half22float2(*(const half2 *) &u.w);
#pragma unroll
        for (int th = 0; th < NT*NH; ++th) {
            const float4 q0 = s_q[th][2*i];
            const float4 q1 = s_q[th][2*i + 1];
            acc[th] += k0.x*q0.x + k0.y*q0.y + k1.x*q0.z + k1.y*q0.w + k2.x*q1.x + k2.y*q1.y + k3.x*q1.z + k3.y*q1.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float v = acc[t*NH + h];
            score += (v > 0.0f ? v : 0.0f)*s_w[t*NH + h];
        }
        const half *    m_base = (const half *)    ((const char *) M + t*nbm1 + (i_stream % nem3)*nbm3);
        const int32_t * r_base = R == nullptr ? nullptr : (const int32_t *) ((const char *) R + t*nbm1 + (i_stream % nem3)*nbm3);
        *(float *) ((char *) dst + t*nb1 + i_stream*nb3 + i_kv*sizeof(float)) = score + lightning_indexer_mask(m_base, r_base, i_kv);
    }
}

// The many-head indexer (32 or 64 heads of 128) on hardware without tensor cores (sm_60): a block scores 256 keys
// against NT tokens (1..8) for every head. A lane owns 4 keys x a 32-dim slice of the keys, widened to float once
// (so the hot loop has no conversion, which is quarter rate on Pascal) and kept in registers; the queries of 4 heads
// x NT tokens are staged in shared memory per pass (padded so that the 4 d-slices of a row sit in distinct banks:
// the 128-bit loads are broadcasts) and prefetched into registers during the previous pass. Per (token, head) a lane
// does 128 FMAs, then a 3-shuffle transpose-reduce over the 4 d-slice lanes leaves the full dot product of key ds in
// lane ds (the lane holds the keys [ds, ds^2, ds^1, ds^3], so no selects are needed), followed by ReLU x weight.
// Same FP32 products as the vec kernel, summed in another order.
#define LIGHTNING_INDEXER_REG_HP      4   // heads per pass
#define LIGHTNING_INDEXER_REG_QS      36  // floats per staged d-slice (32 + 4 of padding)

template <int NT, int NH, int WARPS, ggml_type TYPE_K>
static __global__ void __launch_bounds__(WARPS*32, 8/WARPS)
lightning_indexer_kernel_reg(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    constexpr int THREADS = WARPS*32;
    constexpr int KEYS    = WARPS*32; // keys per block
    constexpr int HP      = LIGHTNING_INDEXER_REG_HP;
    constexpr int NQ      = HP*NT*64/THREADS; // float2 of a query pass per thread
    static_assert((HP*NT*64) % THREADS == 0, "the query pass must split evenly over the threads");
    constexpr int QS      = LIGHTNING_INDEXER_REG_QS;
    constexpr int D       = 128;
    constexpr int DS      = D/4;   // dims per slice
    static_assert(NH % HP == 0, "head passes must cover the heads");
    static_assert(TYPE_K == GGML_TYPE_F16 || TYPE_K == GGML_TYPE_F32, "reg kernel takes F16 or F32 keys");

    __shared__ float q_s[HP][NT][4*QS];
    __shared__ float w_s[NT][NH];

    const int tid      = threadIdx.x;
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int kg       = lane >> 2;  // key group of 4 within the warp
    const int ds       = lane & 3;   // d-slice
    const int i_stream = blockIdx.z;
    const int t0       = blockIdx.y * NT;
    const int key0     = blockIdx.x*KEYS + warp*32 + kg*4;

    for (int i = tid; i < NT*NH; i += THREADS) {
        const int t = i / NH;
        const int h = i - t*NH;
        w_s[t][h] = t0 + t < n_batch ? *(const float *) ((const char *) W + (size_t) (t0 + t)*nbw1 + (size_t) i_stream*nbw3 + h*sizeof(float)) : 0.0f;
    }

    // the key slices: slot i holds key key0 + (ds ^ perm[i]), perm = {0, 2, 1, 3}
    float k_reg[4][DS];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        constexpr int perm[4] = {0, 2, 1, 3};
        const int key = key0 + (ds ^ perm[i]);
        if (key < n_kv) {
            const char * row = K + (size_t) key*nbk2 + (size_t) i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                const uint4 * src = (const uint4 *) (row + ds*DS*sizeof(half));
#pragma unroll
                for (int j = 0; j < DS/8; ++j) {
                    const uint4  u  = src[j];
                    const float2 f0 = __half22float2(*(const half2 *) &u.x);
                    const float2 f1 = __half22float2(*(const half2 *) &u.y);
                    const float2 f2 = __half22float2(*(const half2 *) &u.z);
                    const float2 f3 = __half22float2(*(const half2 *) &u.w);
                    k_reg[i][8*j + 0] = f0.x; k_reg[i][8*j + 1] = f0.y;
                    k_reg[i][8*j + 2] = f1.x; k_reg[i][8*j + 3] = f1.y;
                    k_reg[i][8*j + 4] = f2.x; k_reg[i][8*j + 5] = f2.y;
                    k_reg[i][8*j + 6] = f3.x; k_reg[i][8*j + 7] = f3.y;
                }
            } else {
                const float4 * src = (const float4 *) (row + ds*DS*sizeof(float));
#pragma unroll
                for (int j = 0; j < DS/4; ++j) {
                    const float4 f = src[j];
                    k_reg[i][4*j + 0] = f.x; k_reg[i][4*j + 1] = f.y;
                    k_reg[i][4*j + 2] = f.z; k_reg[i][4*j + 3] = f.w;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < DS; ++j) {
                k_reg[i][j] = 0.0f;
            }
        }
    }

    // the queries of a pass: HP x NT rows of 64 float2, NQ float2 per thread
    float2 q_pre[NQ];
    auto load_q = [&](const int h0) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int i = tid + j*THREADS;
            const int h = i / (NT*64);
            const int r = (i / 64) % NT;
            const int c = i % 64;
            q_pre[j] = t0 + r < n_batch ?
                *(const float2 *) ((const char *) Q + (size_t) (h0 + h)*nbq1 + (size_t) (t0 + r)*nbq2 + (size_t) i_stream*nbq3 + c*sizeof(float2)) :
                make_float2(0.0f, 0.0f);
        }
    };
    auto store_q = [&]() {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int i = tid + j*THREADS;
            const int h = i / (NT*64);
            const int r = (i / 64) % NT;
            const int c = i % 64;
            *(float2 *) &q_s[h][r][(c/16)*QS + (c%16)*2] = q_pre[j];
        }
    };

    float score[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        score[t] = 0.0f;
    }

    load_q(0);

    for (int h0 = 0; h0 < NH; h0 += HP) {
        if (h0 > 0) {
            __syncthreads(); // the previous pass is fully consumed before its queries are replaced
        }
        store_q();
        __syncthreads();
        if (h0 + HP < NH) {
            load_q(h0 + HP);
        }

#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll 1
        for (int h = 0; h < HP; ++h) {
            const float4 * qp = (const float4 *) &q_s[h][t][ds*QS];

            // the whole query slice is requested before the first FMA so that the shared loads overlap the FMAs
            float4 q4[DS/4];
#pragma unroll
            for (int j = 0; j < DS/4; ++j) {
                q4[j] = qp[j];
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < DS/4; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = fmaf(k_reg[i][4*j + 0], q4[j].x, acc[i]);
                    acc[i] = fmaf(k_reg[i][4*j + 1], q4[j].y, acc[i]);
                    acc[i] = fmaf(k_reg[i][4*j + 2], q4[j].z, acc[i]);
                    acc[i] = fmaf(k_reg[i][4*j + 3], q4[j].w, acc[i]);
                }
            }

            // transpose-reduce over the 4 d-slice lanes: lane ds ends with the full sum of key key0 + ds
            const float b0 = acc[0] + __shfl_xor_sync(0xffffffff, acc[2], 1);
            const float b1 = acc[1] + __shfl_xor_sync(0xffffffff, acc[3], 1);
            const float s  = b0 + __shfl_xor_sync(0xffffffff, b1, 2);

            score[t] = fmaf(fmaxf(s, 0.0f), w_s[t][h0 + h], score[t]);
        }
        }
    }

    const int key = key0 + ds;
    if (key >= n_kv) {
        return;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t0 + t < n_batch) {
            const half *    m_base = (const half *)    ((const char *) M + (size_t) (t0 + t)*nbm1 + (size_t) (i_stream % nem3)*nbm3);
            const int32_t * r_base = R == nullptr ? nullptr : (const int32_t *) ((const char *) R + (size_t) (t0 + t)*nbm1 + (size_t) (i_stream % nem3)*nbm3);
            *(float *) ((char *) dst + (size_t) (t0 + t)*nb1 + (size_t) i_stream*nb3 + key*sizeof(float)) = score[t] + lightning_indexer_mask(m_base, r_base, key);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half *    m_base = (const half *)    ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    const int32_t * r_base = R == nullptr ? nullptr : (const int32_t *) ((const char *) R + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = li_add_mask(score[j], lightning_indexer_mask(m_base, r_base, i_kv));
        }
    }
}

// The prompt-batch path of the 4-head indexer over a long context: the per-head scores of a chunk of tokens are a cuBLAS
// GEMM [n_kv x chunk] = K^T Q_h into a temp (the keys widened to F32 once per call, or an F16 GEMM: see the mode), then
// one epilogue kernel does ReLU x weight x head sum + mask. The FP32 products are the tile kernel's, summed in another
// order; the F16 modes round the queries (and in mode 2 the sums) to half.
//   GGML_CUDA_LI_GEMM        0 = off (the tile kernel), 1 = SGEMM on F32 keys (default), 2 = HGEMM (F16 in/out/accumulate),
//                            3 = F16 inputs, F32 accumulate and output
//   GGML_CUDA_LI_GEMM_CHUNK  tokens per GEMM chunk (default 256)
//   GGML_CUDA_LI_GEMM_TEMP_MB  the pool temp that bounds the keys per GEMM block (default 32: 4 x chunk x kv_block x 4 B
//                            <= 32 MiB, i.e. 8192 keys per block at 256 tokens; the widened F16 keys of a block add
//                            kv_block x 512 B). One temp of [n_kv x chunk] per head (256 MiB at 65536 pooled keys) ran the
//                            255K state out of VRAM in cudaGraphInstantiate (PP5_PROGRESS.md).
//   GGML_CUDA_LI_GEMM_MIN_KV / _MIN_BATCH  the smallest n_kv / n_batch that take this path (default 8192 / 64)
struct lightning_indexer_gemm_cfg {
    int mode;
    int chunk;
    int temp_mb;
    int min_kv;
    int min_batch;
};

static const lightning_indexer_gemm_cfg & lightning_indexer_gemm_config() {
    static const lightning_indexer_gemm_cfg cfg = [] {
        auto geti = [](const char * name, int def) {
            const char * e = getenv(name);
            return e != nullptr ? atoi(e) : def;
        };
        lightning_indexer_gemm_cfg c;
        c.mode      = geti("GGML_CUDA_LI_GEMM", 1);
        c.chunk     = std::max(8, geti("GGML_CUDA_LI_GEMM_CHUNK", 256));
        c.temp_mb   = std::max(1, geti("GGML_CUDA_LI_GEMM_TEMP_MB", 32));
        c.min_kv    = geti("GGML_CUDA_LI_GEMM_MIN_KV", 8192);
        c.min_batch = std::max(1, geti("GGML_CUDA_LI_GEMM_MIN_BATCH", 64));
        return c;
    }();
    return cfg;
}

// dst[t][s] = sum_h w[t][h] * max(0, tmp[h][t][s]) + mask(t, s) for the chunk's tokens; a thread owns 4 consecutive keys
template <typename T>
static __global__ void __launch_bounds__(256)
lightning_indexer_gemm_epilogue(
        const T * __restrict__ tmp, const float * W, const half * M, const int32_t * R, float * dst,
        const int n_kv, const int s_off, const int n_blk, const int ldt, const int64_t strideh, const int t0,
        const size_t nb1, const size_t nbw1, const size_t nbm1) {
    constexpr int NH = 4;
    const int tc = blockIdx.y;
    const int t  = t0 + tc;
    const int sb = 4*((int) blockIdx.x*blockDim.x + threadIdx.x); // key within the block
    if (sb >= n_blk) {
        return;
    }
    const int s0 = s_off + sb;                                     // absolute key
    const float * w  = (const float *) ((const char *) W + (size_t) t*nbw1);
    float wh[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        wh[h] = w[h];
    }
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        const T * row = tmp + h*strideh + (int64_t) tc*ldt + sb;
        float v[4];
        if constexpr (std::is_same<T, float>::value) {
            const float4 f = *(const float4 *) row;
            v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
        } else {
            const uint2  u  = *(const uint2 *) row;
            const float2 a  = __half22float2(*(const half2 *) &u.x);
            const float2 b  = __half22float2(*(const half2 *) &u.y);
            v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = fmaf(fmaxf(v[j], 0.0f), wh[h], acc[j]);
        }
    }
    float * d = (float *) ((char *) dst + (size_t) t*nb1);
    if (R != nullptr) {
        const int32_t * r = (const int32_t *) ((const char *) R + (size_t) t*nbm1);
        const int lo = r[0], hi = r[1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = s0 + j;
            acc[j] += s >= lo && s < hi ? 0.0f : -INFINITY;
        }
    } else {
        const half * m = (const half *) ((const char *) M + (size_t) t*nbm1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (s0 + j < n_kv) {
                acc[j] += __half2float(m[s0 + j]);
            }
        }
    }
    if (s0 + 3 < n_kv && ((uintptr_t) (d + s0) & 15) == 0) {
        *(float4 *) (d + s0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (s0 + j < n_kv) {
                d[s0 + j] = acc[j];
            }
        }
    }
}

// the GEMM path applies: 4 heads of 128, F16 or F32 keys with contiguous rows, contiguous queries per head, a big enough batch
static bool lightning_indexer_gemm_applies(const ggml_tensor * q, const ggml_tensor * k, int n_batch, int n_kv) {
    const lightning_indexer_gemm_cfg & cfg = lightning_indexer_gemm_config();
    if (cfg.mode <= 0 || cfg.mode > 3) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) {
        return false;
    }
    if (n_batch < cfg.min_batch || n_kv < cfg.min_kv) {
        return false;
    }
    if (k->nb[2] != 128*ggml_type_size(k->type)) {
        return false;
    }
    if (q->nb[1] != 128*sizeof(float) || q->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (cfg.mode != 1 && (q->nb[2] != 4*q->nb[1] || k->type != GGML_TYPE_F16)) {
        // the F16 modes take F16 keys and convert the queries as one contiguous [128 x 4 x n_batch] block
        return false;
    }
    return true;
}

static void ggml_cuda_lightning_indexer_gemm(ggml_backend_cuda_context & ctx,
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        const ggml_type type_K, const int n_stream, const int n_batch, const int n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const int64_t nem3) {
    const lightning_indexer_gemm_cfg & cfg = lightning_indexer_gemm_config();
    cudaStream_t stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    constexpr int NH = 4;
    constexpr int D  = 128;

    const int chunk = std::min(cfg.chunk, n_batch);
    // keys per GEMM block: the temp of 4 heads x chunk tokens x block keys stays within GGML_CUDA_LI_GEMM_TEMP_MB
    const size_t elt = cfg.mode == 2 ? sizeof(half) : sizeof(float);
    int kv_block = (int) std::min<int64_t>(n_kv, ((int64_t) cfg.temp_mb*1048576)/((int64_t) NH*chunk*elt));
    kv_block = std::max(256, kv_block & ~255);
    kv_block = std::min(kv_block, (n_kv + 3) & ~3);
    const int ldt   = (kv_block + 3) & ~3; // 16-byte aligned temp rows
    const int64_t strideh = (int64_t) chunk*ldt;

    // the temp: F32 for modes 1 and 3, F16 for mode 2
    ggml_cuda_pool_alloc<float> tmp_f32(ctx.pool());
    ggml_cuda_pool_alloc<half>  tmp_f16(ctx.pool());
    ggml_cuda_pool_alloc<float> k_f32(ctx.pool());
    ggml_cuda_pool_alloc<half>  q_f16(ctx.pool());
    if (cfg.mode == 2) {
        tmp_f16.alloc(NH*strideh);
    } else {
        tmp_f32.alloc(NH*strideh);
    }
    if (cfg.mode == 1 && type_K == GGML_TYPE_F16) {
        k_f32.alloc((size_t) kv_block*D);
    }
    if (cfg.mode != 1) {
        q_f16.alloc((size_t) n_batch*NH*D);
    }

    const float one_f = 1.0f, zero_f = 0.0f;
    const half  one_h = __float2half(1.0f), zero_h = __float2half(0.0f);

    for (int i_stream = 0; i_stream < n_stream; ++i_stream) {
        const char  * k_s = K + (size_t) i_stream*nbk3;
        const float * q_s = (const float *) ((const char *) Q + (size_t) i_stream*nbq3);
        const float * w_s = (const float *) ((const char *) W + (size_t) i_stream*nbw3);
        const half    * m_s = M == nullptr ? nullptr : (const half    *) ((const char *) M + (size_t) (i_stream % nem3)*nbm3);
        const int32_t * r_s = R == nullptr ? nullptr : (const int32_t *) ((const char *) R + (size_t) (i_stream % nem3)*nbm3);
        float * dst_s = (float *) ((char *) dst + (size_t) i_stream*nb3);

        if (cfg.mode != 1) {
            ggml_get_to_fp16_cuda(GGML_TYPE_F32)(q_s, q_f16.get(), (int64_t) n_batch*NH*D, stream);
        }

        for (int s_off = 0; s_off < n_kv; s_off += kv_block) {
        const int n_blk = std::min(kv_block, n_kv - s_off);
        // the A operand: [D x n_blk] column-major keys of the block, op(A) = A^T
        const void * a_ptr = k_s + (size_t) s_off*D*ggml_type_size(type_K);
        if (cfg.mode == 1 && type_K == GGML_TYPE_F16) {
            ggml_get_to_fp32_cuda(GGML_TYPE_F16)(a_ptr, k_f32.get(), (int64_t) n_blk*D, stream);
            a_ptr = k_f32.get();
        }

        for (int t0 = 0; t0 < n_batch; t0 += chunk) {
            const int nt = std::min(chunk, n_batch - t0);
            for (int h = 0; h < NH; ++h) {
                if (cfg.mode == 1) {
                    // B = Q_h: [D x nt] column-major with the token stride, C = [n_blk x nt]
                    const float * b_ptr = (const float *) ((const char *) q_s + (size_t) t0*nbq2 + (size_t) h*nbq1);
                    CUBLAS_CHECK(cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_blk, nt, D,
                            &one_f, (const float *) a_ptr, D,
                                    b_ptr, (int) (nbq2/sizeof(float)),
                            &zero_f, tmp_f32.get() + h*strideh, ldt));
                } else {
                    const half * b_ptr = q_f16.get() + (size_t) t0*NH*D + (size_t) h*D;
                    if (cfg.mode == 2) {
                        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                n_blk, nt, D,
                                &one_h, a_ptr, CUDA_R_16F, D,
                                        b_ptr, CUDA_R_16F, NH*D,
                                &zero_h, tmp_f16.get() + h*strideh, CUDA_R_16F, ldt,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
                    } else {
                        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                n_blk, nt, D,
                                &one_f, a_ptr, CUDA_R_16F, D,
                                        b_ptr, CUDA_R_16F, NH*D,
                                &zero_f, tmp_f32.get() + h*strideh, CUDA_R_32F, ldt,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            }
            const dim3 block(256, 1, 1);
            const dim3 grid((unsigned) ((n_blk + 4*256 - 1)/(4*256)), (unsigned) nt, 1);
            if (cfg.mode == 2) {
                lightning_indexer_gemm_epilogue<half><<<grid, block, 0, stream>>>(
                    tmp_f16.get(), w_s, m_s, r_s, dst_s, n_kv, s_off, n_blk, ldt, strideh, t0, nb1, nbw1, nbm1);
            } else {
                lightning_indexer_gemm_epilogue<float><<<grid, block, 0, stream>>>(
                    tmp_f32.get(), w_s, m_s, r_s, dst_s, n_kv, s_off, n_blk, ldt, strideh, t0, nb1, nbw1, nbm1);
            }
        }
        }
    }
}

// the register kernel takes the many-head cases on hardware without tensor cores: F16 or F32 keys with 16-byte aligned
// rows and queries; GGML_CUDA_LI_REG=0 falls back to the vec kernel
static bool lightning_indexer_reg_applies(const ggml_tensor * q, const ggml_tensor * k) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_LI_REG");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->nb[2] % 16 != 0 || k->nb[3] % 16 != 0 || ((uintptr_t) k->data & 15) != 0) {
        return false;
    }
    if (q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0 || ((uintptr_t) q->data & 15) != 0) {
        return false;
    }
    return true;
}

template <int NT, int NH, int WARPS>
static void lightning_indexer_reg_launch_w(ggml_backend_cuda_context & ctx,
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        const ggml_type type_K, const int n_stream, const int n_batch, const int n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const int64_t nem3) {
    const dim3 block(WARPS*32, 1, 1);
    const dim3 grid((unsigned) ((n_kv + WARPS*32 - 1)/(WARPS*32)), (unsigned) ((n_batch + NT - 1)/NT), (unsigned) n_stream);
    if (type_K == GGML_TYPE_F16) {
        lightning_indexer_kernel_reg<NT, NH, WARPS, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
            Q, K, W, M, R, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
    } else {
        lightning_indexer_kernel_reg<NT, NH, WARPS, GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
            Q, K, W, M, R, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
    }
}

// small token counts (decode windows) take 128-key blocks: two blocks per SM and twice the blocks for the small grid;
// larger ones take 256-key blocks, where the query prefetch of 128 threads would spill (NT=8: STACK 144, 125 vs 81 ms)
template <int NT, int NH>
static void lightning_indexer_reg_launch(ggml_backend_cuda_context & ctx,
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        const ggml_type type_K, const int n_stream, const int n_batch, const int n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const int64_t nem3) {
    lightning_indexer_reg_launch_w<NT, NH, (NT <= 4 ? 4 : 8)>(ctx, Q, K, W, M, R, dst, type_K, n_stream, n_batch, n_kv,
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
}

template <int NH>
static void lightning_indexer_reg(ggml_backend_cuda_context & ctx,
        const float * Q, const char * K, const float * W, const half * M, const int32_t * R, float * dst,
        const ggml_type type_K, const int n_stream, const int n_batch, const int n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const int64_t nem3) {
#define LIGHTNING_INDEXER_REG_CASE(nt)                                                                          \
        case nt:                                                                                                 \
            lightning_indexer_reg_launch<nt, NH>(ctx, Q, K, W, M, R, dst, type_K, n_stream, n_batch, n_kv,        \
                nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);                           \
            break;
    switch (std::min(n_batch, 8)) {
        LIGHTNING_INDEXER_REG_CASE(1)
        LIGHTNING_INDEXER_REG_CASE(2)
        LIGHTNING_INDEXER_REG_CASE(3)
        LIGHTNING_INDEXER_REG_CASE(4)
        LIGHTNING_INDEXER_REG_CASE(5)
        LIGHTNING_INDEXER_REG_CASE(6)
        LIGHTNING_INDEXER_REG_CASE(7)
        LIGHTNING_INDEXER_REG_CASE(8)
        default: GGML_ABORT("fatal error");
    }
#undef LIGHTNING_INDEXER_REG_CASE
}


// Power-of-2 row scale for Pascal sm_60 HFMA2 dot products:
// eliminates FP16 overflow/underflow for any finite row while introducing zero mantissa rounding
// error and avoiding divisions. For amax == 0 or non-finite, returns inv = 0 and scale = 0.
static __device__ __forceinline__ void li_pow2_scale(const float amax, float & inv, float & scale) {
    if (amax > 0.0f && isfinite(amax)) {
        const int biased = (int) ((__float_as_uint(amax) >> 23) & 0xffu);
        const int e = max(-126, min(126, biased - 127));
        inv   = __uint_as_float((uint32_t) (127 - e) << 23);
        scale = __uint_as_float((uint32_t) (127 + e) << 23);
    } else {
        inv   = 0.0f;
        scale = 0.0f;
    }
}

// Pascal sm_60 HFMA2 tile kernel:
// HFMA2 runs at 2x FFMA (8x F2F) on GP100. Both K and Q rows are normalized by exact power-of-2
// factors so |q|, |k| < 2 (<= 4 for amax >= 1.7e38). Each 16-half2 chunk accumulates in dual
// half2 lanes (2x ILP, max |sum| < 512 << 65504) and reduces low+high before a single F2F flush,
// yielding 32x fewer F2F instructions than lightning_indexer_kernel_tile with ~4.9e-7 worst-case NMSE.
//
// SMEM (WARPS_PER_BLOCK=8, K_VECS_PER_BLOCK=64, N_EMBD=128, N_HEAD=4):
//   TPB=16, HEADS_PER_PASS=2: k_shared[64][65] + q_shared[2][16][65] + scales/weights = 25.6 KB (2 blks/SM)
//   TPB=8,  HEADS_PER_PASS=4: k_shared[64][65] + q_shared[4][8][65]  + scales/weights = 25.5 KB (2 blks/SM)
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K, int TOKENS_PER_BLOCK>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * WARP_SIZE, 2)
lightning_indexer_kernel_tile_sm60(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        int causal_skip
    ) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = TOKENS_PER_BLOCK >= 16 ? (N_HEAD < 2 ? N_HEAD : 2) : (N_HEAD < 4 ? N_HEAD : 4);
    constexpr int CHUNK_H2          = 32;

    static_assert(WARP_SIZE == 32, "sm_60 tile kernel assumes 32-lane warps");
    static_assert(N_EMBD == WARP_SIZE * 4, "sm_60 tile kernel assumes 1 float4 per lane");
    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");
    static_assert(N_EMBD_H2 % CHUNK_H2 == 0, "N_EMBD_H2 must be divisible by CHUNK_H2");
    static_assert(CHUNK_H2 % 2 == 0, "CHUNK_H2 must be even for dual accumulators");

    const int i_lane      = threadIdx.x;
    const int i_warp      = threadIdx.y;
    const int tid         = i_warp * WARP_SIZE + i_lane;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // Early-exit when the entire [TOKENS_PER_BLOCK x K_VECS_PER_BLOCK] mask tile is non-finite (e.g. causal future).
    if (causal_skip) {
        bool all_masked = true;
        constexpr int MASK_ELEMS = TOKENS_PER_BLOCK * K_VECS_PER_BLOCK;
        for (int idx = tid; idx < MASK_ELEMS; idx += THREADS_PER_BLOCK) {
            const int r  = idx / K_VECS_PER_BLOCK;
            const int c  = idx % K_VECS_PER_BLOCK;
            const int ib = start_batch + r;
            const int ik = start_kv + c;
            if (ib < n_batch && ik < n_kv) {
                const half mv = ((const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3))[ik];
                if (isfinite(__half2float(mv))) {
                    all_masked = false;
                }
            }
        }
        if (__syncthreads_and(all_masked)) {
            for (int idx = tid; idx < MASK_ELEMS; idx += THREADS_PER_BLOCK) {
                const int r  = idx / K_VECS_PER_BLOCK;
                const int c  = idx % K_VECS_PER_BLOCK;
                const int ib = start_batch + r;
                const int ik = start_kv + c;
                if (ib < n_batch && ik < n_kv) {
                    const half mv = ((const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3))[ik];
                    float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
                    dst_base[ik] = __half2float(mv);
                }
            }
            return;
        }
    }

    // +1 half2 padding avoids bank conflicts across consecutive keys and half-warp token pairs
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ half2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float k_scale[K_VECS_PER_BLOCK];
    __shared__ float q_scale[HEADS_PER_PASS][TOKENS_PER_BLOCK];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage K rows (1 warp per row) and record exact power-of-2 row scales
    for (int r = i_warp; r < K_VECS_PER_BLOCK; r += WARPS_PER_BLOCK) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                const float2 f0 = __half22float2(((const half2 *) k_row)[2*i_lane + 0]);
                const float2 f1 = __half22float2(((const half2 *) k_row)[2*i_lane + 1]);
                v = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else if constexpr (TYPE_K == GGML_TYPE_F32) {
                v = ((const float4 *) k_row)[i_lane];
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_row, &v, i_lane * 4);
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<WARP_SIZE>(amax);
        float inv, scale;
        li_pow2_scale(amax, inv, scale);
        if (i_lane == 0) {
            k_scale[r] = scale;
        }
        if (inv > 0.0f) {
            k_shared[r][2*i_lane + 0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
            k_shared[r][2*i_lane + 1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
        } else {
            const half2 hzero = __float2half2_rn(0.0f);
            k_shared[r][2*i_lane + 0] = hzero;
            k_shared[r][2*i_lane + 1] = hzero;
        }
    }

    // phase 2 - stage head weights, tokens past n_batch are zero
    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float score[KEYS_PER_THREAD];
#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        score[j] = 0.0f;
    }

    constexpr int N_Q_ROWS = HEADS_PER_PASS * TOKENS_PER_BLOCK;

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage Q rows (1 warp per row) and record exact power-of-2 row scales
        for (int qr = i_warp; qr < N_Q_ROWS; qr += WARPS_PER_BLOCK) {
            const int h = qr / TOKENS_PER_BLOCK;
            const int r = qr % TOKENS_PER_BLOCK;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + i_lane*sizeof(float4));
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<WARP_SIZE>(amax);
            float inv, scale;
            li_pow2_scale(amax, inv, scale);
            if (i_lane == 0) {
                q_scale[h][r] = scale;
            }
            if (inv > 0.0f) {
                q_shared[h][r][2*i_lane + 0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
                q_shared[h][r][2*i_lane + 1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
            } else {
                const half2 hzero = __float2half2_rn(0.0f);
                q_shared[h][r][2*i_lane + 0] = hzero;
                q_shared[h][r][2*i_lane + 1] = hzero;
            }
        }

        __syncthreads();

        // phase 4 - chunked dual-accumulator HFMA2 dot products with 1 F2F flush per 16 half2s
        float qk[HEADS_PER_PASS][KEYS_PER_THREAD];
#pragma unroll
        for (int h = 0; h < HEADS_PER_PASS; ++h) {
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                qk[h][j] = 0.0f;
            }
        }

#pragma unroll 1
        for (int c0 = 0; c0 < N_EMBD_H2; c0 += CHUNK_H2) {
            const half2 hzero = __float2half2_rn(0.0f);
            half2 acc0[HEADS_PER_PASS][KEYS_PER_THREAD];
            half2 acc1[HEADS_PER_PASS][KEYS_PER_THREAD];
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    acc0[h][j] = hzero;
                    acc1[h][j] = hzero;
                }
            }
#pragma unroll
            for (int dc = 0; dc < CHUNK_H2; dc += 2) {
                half2 k0[KEYS_PER_THREAD];
                half2 k1[KEYS_PER_THREAD];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    const int krow = kl + j*KEY_LANES;
                    k0[j] = k_shared[krow][c0 + dc + 0];
                    k1[j] = k_shared[krow][c0 + dc + 1];
                }
#pragma unroll
                for (int h = 0; h < HEADS_PER_PASS; ++h) {
                    const half2 q0 = q_shared[h][tl][c0 + dc + 0];
                    const half2 q1 = q_shared[h][tl][c0 + dc + 1];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        acc0[h][j] = __hfma2(k0[j], q0, acc0[h][j]);
                        acc1[h][j] = __hfma2(k1[j], q1, acc1[h][j]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    const half2 s = __hadd2(acc0[h][j], acc1[h][j]);
                    qk[h][j] += __half2float(__hadd(__low2half(s), __high2half(s)));
                }
            }
        }

        // rescale, ReLU, and weight immediately so only score[KEYS_PER_THREAD] persists across passes
#pragma unroll
        for (int h = 0; h < HEADS_PER_PASS; ++h) {
            const float qs = q_scale[h][tl];
            const float w  = w_shared[h0 + h][tl];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                const float dot = qk[h][j] * (qs * k_scale[kl + j*KEY_LANES]);
                score[j] += fmaxf(dot, 0.0f) * w;
            }
        }
    }

    // phase 5 - add mask and write coalesced outputs
    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = li_add_mask(score[j], m_base[i_kv]);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_stream, n_batch, n_kv,
        nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, causal_skip);
    NO_DEVICE_CODE;
#endif
}

// Specialized single-pass Pascal sm_60 decode lightning indexer v2 for Q8_0 keys (N_EMBD=128, N_HEAD=4).
// Uses coalesced uint4 SMEM bulk loads + 4-thread-per-key subwarps (1 Q8_0 block/thread, 2 shuffles/dot),
// mantissa-trick dequant (0x4B000080u), and live clamping via __ldcg(d_kv_valid_hint).
template <int MAX_T>
static __global__ void __launch_bounds__(256, 2)
lightning_indexer_kernel_decode_q8_sm60(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        int n_batch, int n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3,
        const int32_t * __restrict__ d_kv_valid_hint,
        int32_t skip_le
    ) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int K_VECS_PER_BLOCK = 64;
    constexpr int N_HEAD           = 4;
    constexpr int HEADS_PER_PASS   = (MAX_T <= 4) ? 4 : 2;
    constexpr int K_BYTES_ROW      = 4 * (int) sizeof(block_q8_0); // 136 B

    const int tid      = threadIdx.x;
    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;
    const int i_stream = blockIdx.z;

    const int hint    = d_kv_valid_hint ? __ldcg(d_kv_valid_hint) : 0;
    if (skip_le > 0 && hint > 0 && hint <= skip_le) {
        return;
    }
    const int n_valid = (hint > 0 && hint < n_kv) ? hint : n_kv;

    if (start_kv >= n_valid) {
        const int kv_end = min(K_VECS_PER_BLOCK, n_kv - start_kv);
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_batch) {
                float * dst_base = (float *) ((char *) dst + t * nb1 + i_stream * nb3);
                for (int kv = tid; kv < kv_end; kv += 256) {
                    dst_base[start_kv + kv] = -INFINITY;
                }
            }
        }
        return;
    }

    const int n_rows_blk = min(K_VECS_PER_BLOCK, n_valid - start_kv);

    __shared__ __align__(16) uint4 k_raw_sh[(K_VECS_PER_BLOCK * K_BYTES_ROW) / 16]; // 544 uint4 = 8,704 B
    __shared__ __align__(16) float q_sh[MAX_T][N_HEAD][128];
    __shared__ float w_sh[MAX_T][N_HEAD];

    // Coalesced uint4 bulk load of all valid Q8_0 key rows in this block
    const int row_bytes = n_rows_blk * K_BYTES_ROW;
    const int n_u4      = row_bytes >> 4;
    const char * k_base = K + (size_t) start_kv * nbk2 + (size_t) i_stream * nbk3;
    const uint4 * k_u4  = (const uint4 *) k_base;
    for (int u = tid; u < n_u4; u += 256) {
        k_raw_sh[u] = __ldg(&k_u4[u]);
    }
    if ((row_bytes & 8) != 0 && tid == 0) {
        const uint32_t * k_tail = (const uint32_t *) (k_base + ((size_t) n_u4 << 4));
        uint32_t * sh_tail = (uint32_t *) &k_raw_sh[n_u4];
        sh_tail[0] = __ldg(&k_tail[0]);
        sh_tail[1] = __ldg(&k_tail[1]);
    }

    // Stage Q [MAX_T][4][128] as float4 (zero bank conflicts on broadcast reads)
    for (int idx = tid; idx < MAX_T * N_HEAD * 32; idx += 256) {
        const int t = idx >> 7;
        const int h = (idx >> 5) & 3;
        const int l = idx & 31;
        float4 * q_dst = (float4 *) &q_sh[t][h][l * 4];
        if (t < n_batch) {
            *q_dst = *(const float4 *) ((const char *) Q + h * nbq1 + t * nbq2 + i_stream * nbq3 + l * sizeof(float4));
        } else {
            *q_dst = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (tid < MAX_T * N_HEAD) {
        const int t = tid >> 2;
        const int h = tid & 3;
        w_sh[t][h] = (t < n_batch) ? ((const float *) ((const char *) W + t * nbw1 + i_stream * nbw3))[h] : 0.0f;
    }
    __syncthreads();

    const int key_l = tid >> 2; // 0..63
    const int blk   = tid & 3;  // 0..3 (one 32-elem block_q8_0 per thread)
    const bool valid_key = (key_l < n_rows_blk);
    const int ik = start_kv + key_l;

    const uint16_t * blk_u16 = (const uint16_t *) k_raw_sh + key_l * 68 + blk * 17;
    const float d = valid_key ? __half2float(__ushort_as_half(blk_u16[0])) : 0.0f;

    // Dequantize the 32 int8 values once via mantissa trick into local float registers?
    // Keep live in 2 passes if MAX_T==6, otherwise iterate j=0..7 and dot against all active heads/tokens.
    float tot[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        tot[t] = 0.0f;
    }

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        float dot[MAX_T][HEADS_PER_PASS];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
#pragma unroll
            for (int hp = 0; hp < HEADS_PER_PASS; ++hp) {
                dot[t][hp] = 0.0f;
            }
        }

        if (valid_key) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w0 = blk_u16[1 + 2 * j];
                const uint32_t w1 = blk_u16[2 + 2 * j];
                const float k0 = __uint_as_float((w0 & 0xffu) ^ 0x4B000080u) - 8388736.0f;
                const float k1 = __uint_as_float((w0 >> 8)    ^ 0x4B000080u) - 8388736.0f;
                const float k2 = __uint_as_float((w1 & 0xffu) ^ 0x4B000080u) - 8388736.0f;
                const float k3 = __uint_as_float((w1 >> 8)    ^ 0x4B000080u) - 8388736.0f;
                const int q_off = blk * 32 + j * 4;
#pragma unroll
                for (int hp = 0; hp < HEADS_PER_PASS; ++hp) {
                    const int h = h0 + hp;
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        const float4 qv = *(const float4 *) &q_sh[t][h][q_off];
                        dot[t][hp] = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, fmaf(qv.w, k3, dot[t][hp]))));
                    }
                }
            }
        }

#pragma unroll
        for (int hp = 0; hp < HEADS_PER_PASS; ++hp) {
            const int h = h0 + hp;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                float s = dot[t][hp] * d;
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if (valid_key && blk == 0 && t < n_batch) {
                    tot[t] += fmaxf(s, 0.0f) * w_sh[t][h];
                }
            }
        }
    }

    if (blk == 0 && ik < n_kv) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_batch) {
                float * dst_base = (float *) ((char *) dst + t * nb1 + i_stream * nb3);
                if (valid_key) {
                    const half * m_base = (const half *) ((const char *) M + t * nbm1 + (i_stream % nem3) * nbm3);
                    dst_base[ik] = li_add_mask(tot[t], m_base[ik]);
                } else {
                    dst_base[ik] = -INFINITY;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, d_kv_valid_hint);
    NO_DEVICE_CODE;
#endif
}

// Register-tiled 64x64 Pascal sm_60 HFMA2 kernel for n_embd=128, n_head=4, n_batch>=64:
//   - block(16, 16) = 256 threads (tx covers 4 keys tx+16*j, ty covers 4 tokens ty+16*i -> 4x4 scores/thread)
//   - k_sh[64][66] (16,896 B) + q_sh[64][34] (8,704 B) + scales/inv (768 B) + w_sh[4][64] (1,024 B) = 27,392 B
//     -> 2 blocks/SM on GP100 (54.8 KB < 64 KB)
//   - LDS.64 (uint2) loads with +2 half2 row padding give conflict-free half-warp broadcasts and 32 HFMA2 per 8 LDS.64.
//   - Exact power-of-2 full-row Q/K scaling and CHUNK_H2=32 FP32 flush match lightning_indexer_kernel_tile_sm60 precision.
template <ggml_type TYPE_K>
static __global__ void __launch_bounds__(256, 2)
lightning_indexer_kernel_tile64_sm60(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        int causal_skip
    ) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int TOKENS_PER_BLOCK  = 64;
    constexpr int K_VECS_PER_BLOCK  = 64;
    constexpr int N_EMBD            = 128;
    constexpr int N_HEAD            = 4;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int CHUNK_H2          = 32;
    constexpr int WARPS_PER_BLOCK   = 8;
    constexpr int THREADS_PER_BLOCK = 256;

    const int tx          = threadIdx.x; // 0..15 (keys tx + 16*j)
    const int ty          = threadIdx.y; // 0..15 (tokens ty + 16*i)
    const int tid         = ty * 16 + tx;
    const int i_lane      = tid & 31;
    const int i_warp      = tid >> 5;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    if (causal_skip) {
        bool all_masked = true;
        constexpr int MASK_ELEMS = TOKENS_PER_BLOCK * K_VECS_PER_BLOCK;
        for (int idx = tid; idx < MASK_ELEMS; idx += THREADS_PER_BLOCK) {
            const int r  = idx >> 6;
            const int c  = idx & 63;
            const int ib = start_batch + r;
            const int ik = start_kv + c;
            if (ib < n_batch && ik < n_kv) {
                const half mv = ((const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3))[ik];
                if ((__half_as_ushort(mv) & 0x7FFFu) < 0x7C00u) {
                    all_masked = false;
                }
            }
        }
        if (__syncthreads_and(all_masked)) {
            for (int idx = tid; idx < MASK_ELEMS; idx += THREADS_PER_BLOCK) {
                const int r  = idx >> 6;
                const int c  = idx & 63;
                const int ib = start_batch + r;
                const int ik = start_kv + c;
                if (ib < n_batch && ik < n_kv) {
                    const half mv = ((const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3))[ik];
                    float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
                    dst_base[ik] = __half2float(mv);
                }
            }
            return;
        }
    }

    __shared__ __align__(8) half2 k_sh[K_VECS_PER_BLOCK][N_EMBD_H2 + 2]; // 16,896 B
    __shared__ __align__(8) half2 q_sh[TOKENS_PER_BLOCK][CHUNK_H2 + 2];  //  8,704 B
    __shared__ float k_scale[K_VECS_PER_BLOCK];                          //    256 B
    __shared__ float q_scale[TOKENS_PER_BLOCK];                          //    256 B
    __shared__ float q_inv[TOKENS_PER_BLOCK];                            //    256 B
    __shared__ float w_sh[N_HEAD][TOKENS_PER_BLOCK];                     //  1,024 B

    // stage K rows (1 warp per row) once and record exact power-of-2 row scales
    for (int r = i_warp; r < K_VECS_PER_BLOCK; r += WARPS_PER_BLOCK) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                const float2 f0 = __half22float2(((const half2 *) k_row)[2*i_lane + 0]);
                const float2 f1 = __half22float2(((const half2 *) k_row)[2*i_lane + 1]);
                v = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else if constexpr (TYPE_K == GGML_TYPE_F32) {
                v = ((const float4 *) k_row)[i_lane];
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_row, &v, i_lane * 4);
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<WARP_SIZE>(amax);
        float inv, scale;
        li_pow2_scale(amax, inv, scale);
        if (i_lane == 0) {
            k_scale[r] = scale;
        }
        if (inv > 0.0f) {
            k_sh[r][2*i_lane + 0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
            k_sh[r][2*i_lane + 1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
        } else {
            const half2 hzero = __float2half2_rn(0.0f);
            k_sh[r][2*i_lane + 0] = hzero;
            k_sh[r][2*i_lane + 1] = hzero;
        }
    }

    // stage all 4 x 64 = 256 head weights
    {
        const int h = tid >> 6;
        const int r = tid & 63;
        w_sh[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    float score[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            score[i][j] = 0.0f;
        }
    }

    const int half_w = i_lane >> 4;
    const int col_l  = i_lane & 15;

#pragma unroll 1
    for (int h = 0; h < N_HEAD; ++h) {
        // Compute full 128-dim power-of-2 Q row scale/inv and populate the c0=0 half of q_sh.
        for (int qr = i_warp; qr < TOKENS_PER_BLOCK; qr += WARPS_PER_BLOCK) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + qr < n_batch) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + qr)*nbq2 + i_stream*nbq3 + i_lane*sizeof(float4));
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<WARP_SIZE>(amax);
            float inv, scale;
            li_pow2_scale(amax, inv, scale);
            if (i_lane == 0) {
                q_scale[qr] = scale;
                q_inv[qr]   = inv;
            }
            if (i_lane < 16) {
                if (inv > 0.0f) {
                    q_sh[qr][2*i_lane + 0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
                    q_sh[qr][2*i_lane + 1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
                } else {
                    const half2 hzero = __float2half2_rn(0.0f);
                    q_sh[qr][2*i_lane + 0] = hzero;
                    q_sh[qr][2*i_lane + 1] = hzero;
                }
            }
        }

        float qk[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qk[i][j] = 0.0f;
            }
        }

#pragma unroll
        for (int c0 = 0; c0 < N_EMBD_H2; c0 += CHUNK_H2) {
            if (c0 > 0) {
                // Reload c0=32 slice (dims 64..127) with 2 half-warps per iteration (100% active lanes).
                for (int qr = i_warp * 2 + half_w; qr < TOKENS_PER_BLOCK; qr += WARPS_PER_BLOCK * 2) {
                    const float inv = q_inv[qr];
                    if (inv > 0.0f && start_batch + qr < n_batch) {
                        const float4 v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + qr)*nbq2 + i_stream*nbq3 + (16 + col_l)*sizeof(float4));
                        q_sh[qr][2*col_l + 0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
                        q_sh[qr][2*col_l + 1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
                    } else {
                        const half2 hzero = __float2half2_rn(0.0f);
                        q_sh[qr][2*col_l + 0] = hzero;
                        q_sh[qr][2*col_l + 1] = hzero;
                    }
                }
            }
            __syncthreads();

            const half2 hzero = __float2half2_rn(0.0f);
            half2 acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = hzero;
                }
            }
#pragma unroll
            for (int dc = 0; dc < CHUNK_H2; dc += 2) {
                uint2 k_u2[4];
                uint2 q_u2[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    k_u2[j] = *(const uint2 *) &k_sh[tx + 16*j][c0 + dc];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    q_u2[i] = *(const uint2 *) &q_sh[ty + 16*i][dc];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const half2 q0 = *(const half2 *) &q_u2[i].x;
                    const half2 q1 = *(const half2 *) &q_u2[i].y;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const half2 k0 = *(const half2 *) &k_u2[j].x;
                        const half2 k1 = *(const half2 *) &k_u2[j].y;
                        acc[i][j] = __hfma2(k0, q0, acc[i][j]);
                        acc[i][j] = __hfma2(k1, q1, acc[i][j]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    qk[i][j] += __half2float(__hadd(__low2half(acc[i][j]), __high2half(acc[i][j])));
                }
            }
            if (c0 == 0) {
                __syncthreads();
            }
        }

        float qs[4], wv[4], ks[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = q_scale[ty + 16*i];
            wv[i] = w_sh[h][ty + 16*i];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ks[j] = k_scale[tx + 16*j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float dot = qk[i][j] * (qs[i] * ks[j]);
                score[i][j] += fmaxf(dot, 0.0f) * wv[i];
            }
        }
        // Wait for all threads to finish reading q_sh, q_inv, and q_scale before next head overwrites them.
        if (h + 1 < N_HEAD) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ib = start_batch + ty + 16*i;
        if (ib < n_batch) {
            const half * m_base = (const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ik = start_kv + tx + 16*j;
                if (ik < n_kv) {
                    dst_base[ik] = li_add_mask(score[i][j], m_base[ik]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_stream, n_batch, n_kv,
        nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, causal_skip);
    NO_DEVICE_CODE;
#endif
}

// --- B7.4a Pascal sm_60 cuBLAS lightning-indexer path (head_dim=128, n_head=4, type_K=F16, n_stream=1) ---

static __global__ void li_sm60_fill_mask_kernel(
        const half * __restrict__ M,
        float * __restrict__ dst,
        int n_batch,
        int n_kv,
        size_t nbm1,
        size_t nb1) {
    const int ib = blockIdx.y;
    if (ib >= n_batch) {
        return;
    }
    const half * m_row = (const half *) ((const char *) M + (size_t) ib * nbm1);
    float * dst_row    = (float *) ((char *) dst + (size_t) ib * nb1);
    const bool vec4_ok = ((n_kv & 3) == 0) && ((nbm1 & 7) == 0) && ((nb1 & 15) == 0) &&
                         (((uintptr_t) M & 7) == 0) && (((uintptr_t) dst & 15) == 0);
    if (vec4_ok) {
        const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int ik = idx4 << 2;
        if (ik < n_kv) {
            const uint2 m_u2 = ((const uint2 *) m_row)[idx4];
            const half2 h0 = *reinterpret_cast<const half2 *>(&m_u2.x);
            const half2 h1 = *reinterpret_cast<const half2 *>(&m_u2.y);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            ((float4 *) dst_row)[idx4] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    } else {
        const int ik = blockIdx.x * blockDim.x + threadIdx.x;
        if (ik < n_kv) {
            dst_row[ik] = __half2float(m_row[ik]);
        }
    }
}

// Packs Q[128, 4, chunk_rows] F32 -> Q_f16[128, 4 * chunk_rows] F16 with exact power-of-2 row scaling.
// Grid: (4 * chunk_rows), Block: 32 (1 warp per 128-elem row).
static __global__ void li_sm60_pack_q_kernel(
        const float * __restrict__ Q,
        half * __restrict__ Q_f16,
        float * __restrict__ q_scale,
        size_t nbq1,
        size_t nbq2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    const int col  = blockIdx.x;
    const int h    = col & 3;
    const int t    = col >> 2;
    const int lane = threadIdx.x;
    const float4 v = *(const float4 *) ((const char *) Q + (size_t) t * nbq2 + (size_t) h * nbq1 + (size_t) lane * sizeof(float4));
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<32>(amax);
    float inv, scale;
    li_pow2_scale(amax, inv, scale);
    if (lane == 0) {
        q_scale[col] = scale;
    }
    half2 * out = (half2 *) (Q_f16 + (size_t) col * 128);
    if (inv > 0.0f) {
        out[2 * lane + 0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
        out[2 * lane + 1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
    } else {
        const half2 hzero = __float2half2_rn(0.0f);
        out[2 * lane + 0] = hzero;
        out[2 * lane + 1] = hzero;
    }
#else
    GGML_UNUSED_VARS(Q, Q_f16, q_scale, nbq1, nbq2);
    NO_DEVICE_CODE;
#endif
}

// Scales K[128, n_kv_eff] F16 -> K_scaled[128, n_kv_eff] F16 with exact power-of-2 row scaling (for CUBLAS_COMPUTE_16F).
// Grid: ((n_kv_eff + 7) / 8), Block: (32, 8).
static __global__ void li_sm60_scale_k_kernel(
        const half * __restrict__ K,
        half * __restrict__ K_scaled,
        float * __restrict__ k_scale,
        int n_kv_eff,
        size_t nbk2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    const int lane = threadIdx.x;
    const int i_kv = blockIdx.x * blockDim.y + threadIdx.y;
    if (i_kv >= n_kv_eff) {
        return;
    }
    const half2 * k_row = (const half2 *) ((const char *) K + (size_t) i_kv * nbk2);
    const float2 f0 = __half22float2(k_row[2 * lane + 0]);
    const float2 f1 = __half22float2(k_row[2 * lane + 1]);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = warp_reduce_max<32>(amax);
    float inv, scale;
    li_pow2_scale(amax, inv, scale);
    if (lane == 0) {
        k_scale[i_kv] = scale;
    }
    half2 * out = (half2 *) (K_scaled + (size_t) i_kv * 128);
    if (inv > 0.0f) {
        out[2 * lane + 0] = __float22half2_rn(make_float2(f0.x * inv, f0.y * inv));
        out[2 * lane + 1] = __float22half2_rn(make_float2(f1.x * inv, f1.y * inv));
    } else {
        const half2 hzero = __float2half2_rn(0.0f);
        out[2 * lane + 0] = hzero;
        out[2 * lane + 1] = hzero;
    }
#else
    GGML_UNUSED_VARS(K, K_scaled, k_scale, n_kv_eff, nbk2);
    NO_DEVICE_CODE;
#endif
}

template <typename qk_t, bool USE_K_SCALE>
static __global__ void li_sm60_epilogue_kernel(
        const qk_t * __restrict__ qk,
        const float * __restrict__ q_scale,
        const float * __restrict__ k_scale,
        const float * __restrict__ W,
        const half * __restrict__ M,
        float * __restrict__ dst,
        int chunk_rows,
        int n_kv,
        int n_kv_eff,
        size_t nbw1,
        size_t nbm1,
        size_t nb1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    const int t = blockIdx.y;
    if (t >= chunk_rows) {
        return;
    }
    const half * m_row   = (const half *) ((const char *) M + (size_t) t * nbm1);
    float *      dst_row = (float *) ((char *) dst + (size_t) t * nb1);

    const bool vec4_ok = ((n_kv & 3) == 0) && ((n_kv_eff & 3) == 0) &&
                         ((nbm1 & 7) == 0) && ((nb1 & 15) == 0) &&
                         (((uintptr_t) M & 7) == 0) && (((uintptr_t) dst & 15) == 0);

    const float * w_row = (const float *) ((const char *) W + (size_t) t * nbw1);
    const float w0 = w_row[0], w1 = w_row[1], w2 = w_row[2], w3 = w_row[3];
    const float qs0 = q_scale[4 * t + 0];
    const float qs1 = q_scale[4 * t + 1];
    const float qs2 = q_scale[4 * t + 2];
    const float qs3 = q_scale[4 * t + 3];

    if (vec4_ok) {
        const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int ik   = idx4 << 2;
        if (ik >= n_kv) {
            return;
        }
        const uint2 m_u2 = ((const uint2 *) m_row)[idx4];
        const half2 m01 = *reinterpret_cast<const half2 *>(&m_u2.x);
        const half2 m23 = *reinterpret_cast<const half2 *>(&m_u2.y);
        if (ik >= n_kv_eff) {
            const float2 f0 = __half22float2(m01);
            const float2 f1 = __half22float2(m23);
            ((float4 *) dst_row)[idx4] = make_float4(f0.x, f0.y, f1.x, f1.y);
            return;
        }

        const size_t c0 = (size_t) (4 * t + 0) * n_kv_eff;
        const size_t c1 = (size_t) (4 * t + 1) * n_kv_eff;
        const size_t c2 = (size_t) (4 * t + 2) * n_kv_eff;
        const size_t c3 = (size_t) (4 * t + 3) * n_kv_eff;

        float4 q0, q1, q2, q3;
        if constexpr (std::is_same_v<qk_t, float>) {
            q0 = ((const float4 *) (qk + c0))[idx4];
            q1 = ((const float4 *) (qk + c1))[idx4];
            q2 = ((const float4 *) (qk + c2))[idx4];
            q3 = ((const float4 *) (qk + c3))[idx4];
        } else {
            const uint2 u0 = ((const uint2 *) (qk + c0))[idx4];
            const uint2 u1 = ((const uint2 *) (qk + c1))[idx4];
            const uint2 u2 = ((const uint2 *) (qk + c2))[idx4];
            const uint2 u3 = ((const uint2 *) (qk + c3))[idx4];
            const float2 a0 = __half22float2(*reinterpret_cast<const half2 *>(&u0.x));
            const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&u0.y));
            q0 = make_float4(a0.x, a0.y, b0.x, b0.y);
            const float2 a1 = __half22float2(*reinterpret_cast<const half2 *>(&u1.x));
            const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&u1.y));
            q1 = make_float4(a1.x, a1.y, b1.x, b1.y);
            const float2 a2 = __half22float2(*reinterpret_cast<const half2 *>(&u2.x));
            const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&u2.y));
            q2 = make_float4(a2.x, a2.y, b2.x, b2.y);
            const float2 a3 = __half22float2(*reinterpret_cast<const half2 *>(&u3.x));
            const float2 b3 = __half22float2(*reinterpret_cast<const half2 *>(&u3.y));
            q3 = make_float4(a3.x, a3.y, b3.x, b3.y);
        }

        const float4 ks = USE_K_SCALE
            ? ((const float4 *) k_scale)[idx4]
            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

        const float s0 = fmaxf(q0.x * (qs0 * ks.x), 0.0f) * w0
                       + fmaxf(q1.x * (qs1 * ks.x), 0.0f) * w1
                       + fmaxf(q2.x * (qs2 * ks.x), 0.0f) * w2
                       + fmaxf(q3.x * (qs3 * ks.x), 0.0f) * w3;
        const float s1 = fmaxf(q0.y * (qs0 * ks.y), 0.0f) * w0
                       + fmaxf(q1.y * (qs1 * ks.y), 0.0f) * w1
                       + fmaxf(q2.y * (qs2 * ks.y), 0.0f) * w2
                       + fmaxf(q3.y * (qs3 * ks.y), 0.0f) * w3;
        const float s2 = fmaxf(q0.z * (qs0 * ks.z), 0.0f) * w0
                       + fmaxf(q1.z * (qs1 * ks.z), 0.0f) * w1
                       + fmaxf(q2.z * (qs2 * ks.z), 0.0f) * w2
                       + fmaxf(q3.z * (qs3 * ks.z), 0.0f) * w3;
        const float s3 = fmaxf(q0.w * (qs0 * ks.w), 0.0f) * w0
                       + fmaxf(q1.w * (qs1 * ks.w), 0.0f) * w1
                       + fmaxf(q2.w * (qs2 * ks.w), 0.0f) * w2
                       + fmaxf(q3.w * (qs3 * ks.w), 0.0f) * w3;

        ((float4 *) dst_row)[idx4] = make_float4(
            li_add_mask(s0, __low2half(m01)),
            li_add_mask(s1, __high2half(m01)),
            li_add_mask(s2, __low2half(m23)),
            li_add_mask(s3, __high2half(m23)));
    } else {
        const int ik = blockIdx.x * blockDim.x + threadIdx.x;
        if (ik >= n_kv) {
            return;
        }
        const half mv = m_row[ik];
        if (ik >= n_kv_eff) {
            dst_row[ik] = __half2float(mv);
            return;
        }
        const float ks = USE_K_SCALE ? k_scale[ik] : 1.0f;
        float q0, q1, q2, q3;
        if constexpr (std::is_same_v<qk_t, float>) {
            q0 = qk[(size_t) (4 * t + 0) * n_kv_eff + ik];
            q1 = qk[(size_t) (4 * t + 1) * n_kv_eff + ik];
            q2 = qk[(size_t) (4 * t + 2) * n_kv_eff + ik];
            q3 = qk[(size_t) (4 * t + 3) * n_kv_eff + ik];
        } else {
            q0 = __half2float(qk[(size_t) (4 * t + 0) * n_kv_eff + ik]);
            q1 = __half2float(qk[(size_t) (4 * t + 1) * n_kv_eff + ik]);
            q2 = __half2float(qk[(size_t) (4 * t + 2) * n_kv_eff + ik]);
            q3 = __half2float(qk[(size_t) (4 * t + 3) * n_kv_eff + ik]);
        }
        const float s = fmaxf(q0 * (qs0 * ks), 0.0f) * w0
                      + fmaxf(q1 * (qs1 * ks), 0.0f) * w1
                      + fmaxf(q2 * (qs2 * ks), 0.0f) * w2
                      + fmaxf(q3 * (qs3 * ks), 0.0f) * w3;
        dst_row[ik] = li_add_mask(s, mv);
    }
#else
    GGML_UNUSED_VARS(qk, q_scale, k_scale, W, M, dst, chunk_rows, n_kv, n_kv_eff, nbw1, nbm1, nb1);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_lightning_indexer_sm60_cublas(
        ggml_backend_cuda_context & ctx,
        const float * q_d,
        const char  * k_d,
        const float * w_d,
        const half  * m_d,
        float       * dst_d,
        int n_batch,
        int n_kv,
        size_t nb1,
        size_t nbq1, size_t nbq2,
        size_t nbk2,
        size_t nbw1,
        size_t nbm1) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool use_kv_clamp = []() {
        const char * v = getenv("GGML_CUDA_INDEXER_SM60_KV_CLAMP");
        return v == nullptr || atoi(v) != 0;
    }();
    static const bool use_fp16_out = []() {
        const char * v = getenv("GGML_CUDA_INDEXER_SM60_CUBLAS_FP16");
        return v == nullptr || atoi(v) != 0;
    }();

    if (n_batch < 32 || n_kv <= 0) {
        return false;
    }
    if ((nbk2 & 1) != 0 || ((uintptr_t) k_d & 1) != 0) {
        return false;
    }
    if (use_fp16_out && ((nbk2 & 3) != 0 || ((uintptr_t) k_d & 3) != 0)) {
        return false;
    }
    if ((nbq1 & 15) != 0 || (nbq2 & 15) != 0 || ((uintptr_t) q_d & 15) != 0) {
        return false;
    }
    const int64_t ldk = (int64_t) (nbk2 / sizeof(half));
    if (ldk < 128 || ldk > INT_MAX) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    int n_kv_eff = n_kv;
    if (use_kv_clamp && cap_status == cudaStreamCaptureStatusNone) {
        const int hint = ggml_cuda_get_kv_valid_hint();
        if (hint > 0 && hint < n_kv) {
            if (hint <= 2048) {
                const bool vec4_ok = ((n_kv & 3) == 0) && ((nbm1 & 7) == 0) && ((nb1 & 15) == 0) &&
                                     (((uintptr_t) m_d & 7) == 0) && (((uintptr_t) dst_d & 15) == 0);
                const int elems = vec4_ok ? (n_kv >> 2) : n_kv;
                dim3 grid((elems + 255) / 256, n_batch);
                li_sm60_fill_mask_kernel<<<grid, 256, 0, stream>>>(m_d, dst_d, n_batch, n_kv, nbm1, nb1);
                return true;
            }
            n_kv_eff = (int) std::min<int64_t>(n_kv, ((int64_t) hint + 7) & ~7LL);
        }
    }

    constexpr size_t max_qk_bytes = 64ull * 1024 * 1024;
    const size_t bytes_per_row = (size_t) n_kv_eff * 4 * (use_fp16_out ? sizeof(half) : sizeof(float));
    if (bytes_per_row > max_qk_bytes) {
        return false;
    }
    const int chunk_rows_max = (int) std::min<int64_t>(192, std::min<int64_t>(n_batch, (int64_t) (max_qk_bytes / bytes_per_row)));
    if (chunk_rows_max < 1) {
        return false;
    }

    cublasHandle_t cublas_h = ctx.cublas_handle();
    const bool epi_vec4 = ((n_kv & 3) == 0) && ((n_kv_eff & 3) == 0) &&
                          ((nbm1 & 7) == 0) && ((nb1 & 15) == 0) &&
                          (((uintptr_t) m_d & 7) == 0) && (((uintptr_t) dst_d & 15) == 0);
    const int epi_elems = epi_vec4 ? (n_kv >> 2) : n_kv;

    ggml_cuda_pool_alloc<half>  q_f16_alloc(ctx.pool(), (size_t) chunk_rows_max * 4 * 128);
    ggml_cuda_pool_alloc<float> q_scale_alloc(ctx.pool(), (size_t) chunk_rows_max * 4);

    ggml_cuda_pool_alloc<half>  k_scaled_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float> k_scale_alloc(ctx.pool());
    ggml_cuda_pool_alloc<half>  qk_h16_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float> qk_f32_alloc(ctx.pool());

    if (use_fp16_out) {
        k_scaled_alloc.alloc((size_t) n_kv_eff * 128);
        k_scale_alloc.alloc((size_t) n_kv_eff);
        qk_h16_alloc.alloc((size_t) n_kv_eff * 4 * chunk_rows_max);
        dim3 bk(32, 8);
        dim3 gk((n_kv_eff + 7) / 8);
        li_sm60_scale_k_kernel<<<gk, bk, 0, stream>>>((const half *) k_d, k_scaled_alloc.get(), k_scale_alloc.get(), n_kv_eff, nbk2);
    } else {
        qk_f32_alloc.alloc((size_t) n_kv_eff * 4 * chunk_rows_max);
    }

    const float f_one = 1.0f, f_zero = 0.0f;
    const half  h_one = __float2half(1.0f), h_zero = __float2half(0.0f);

    for (int row_off = 0; row_off < n_batch; row_off += chunk_rows_max) {
        const int cur_rows = std::min(chunk_rows_max, n_batch - row_off);
        const float * q_cur   = (const float *) ((const char *) q_d   + (size_t) row_off * nbq2);
        const float * w_cur   = (const float *) ((const char *) w_d   + (size_t) row_off * nbw1);
        const half  * m_cur   = (const half  *) ((const char *) m_d   + (size_t) row_off * nbm1);
        float       * dst_cur = (float       *) ((char       *) dst_d + (size_t) row_off * nb1);

        li_sm60_pack_q_kernel<<<cur_rows * 4, 32, 0, stream>>>(q_cur, q_f16_alloc.get(), q_scale_alloc.get(), nbq1, nbq2);

        cublasStatus_t st;
        if (use_fp16_out) {
            const int gemm_m = n_kv_eff;
            const int gemm_n = cur_rows * 4;
            cublasGemmAlgo_t algo;
            if (gemm_m <= 4096) {
                algo = gemm_n <= 512 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_ALGO3;
            } else if (gemm_m <= 8192) {
                algo = gemm_n <= 256 ? CUBLAS_GEMM_DEFAULT : (gemm_n <= 512 ? CUBLAS_GEMM_ALGO2 : CUBLAS_GEMM_ALGO1);
            } else if (gemm_m <= 16384) {
                algo = gemm_n <= 256 ? CUBLAS_GEMM_ALGO2 : CUBLAS_GEMM_ALGO3;
            } else {
                algo = CUBLAS_GEMM_ALGO3;
            }
            st = cublasGemmEx(
                cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                gemm_m, gemm_n, 128,
                &h_one,  k_scaled_alloc.get(), CUDA_R_16F, 128,
                         q_f16_alloc.get(),    CUDA_R_16F, 128,
                &h_zero, qk_h16_alloc.get(),   CUDA_R_16F, gemm_m,
                CUBLAS_COMPUTE_16F, algo);
            if ((st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_ARCH_MISMATCH) && algo != CUBLAS_GEMM_DEFAULT) {
                st = cublasGemmEx(
                    cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    gemm_m, gemm_n, 128,
                    &h_one,  k_scaled_alloc.get(), CUDA_R_16F, 128,
                             q_f16_alloc.get(),    CUDA_R_16F, 128,
                    &h_zero, qk_h16_alloc.get(),   CUDA_R_16F, gemm_m,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
            }
        } else {
            st = cublasGemmEx(
                cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                n_kv_eff, cur_rows * 4, 128,
                &f_one,  (const half *) k_d, CUDA_R_16F, (int) ldk,
                         q_f16_alloc.get(),  CUDA_R_16F, 128,
                &f_zero, qk_f32_alloc.get(), CUDA_R_32F, n_kv_eff,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        dim3 grid_epi((epi_elems + 255) / 256, cur_rows);
        if (use_fp16_out) {
            li_sm60_epilogue_kernel<half, true><<<grid_epi, 256, 0, stream>>>(
                qk_h16_alloc.get(), q_scale_alloc.get(), k_scale_alloc.get(),
                w_cur, m_cur, dst_cur, cur_rows, n_kv, n_kv_eff, nbw1, nbm1, nb1);
        } else {
            li_sm60_epilogue_kernel<float, false><<<grid_epi, 256, 0, stream>>>(
                qk_f32_alloc.get(), q_scale_alloc.get(), nullptr,
                w_cur, m_cur, dst_cur, cur_rows, n_kv, n_kv_eff, nbw1, nbm1, nb1);
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1);
    return false;
#endif
}

#define LIGHTNING_INDEXER_SM60_T64_CASE(K, type_K)                                                   \
    if (K->type == (type_K)) {                                                                       \
        lightning_indexer_kernel_tile64_sm60<type_K><<<grid, block64, 0, ctx.stream()>>>(            \
            q_d, k_d, w_d, m_d, dst_d,                                                               \
            n_stream, n_batch, n_kv,                                                                 \
            nb1, nb2, nb3,                                                                           \
            nbq1, nbq2, nbq3,                                                                        \
            nbk1, nbk2, nbk3,                                                                        \
            nbw1, nbw2, nbw3,                                                                        \
            nbm1, nbm2, nbm3,                                                                        \
            nem3,                                                                                    \
            sm60_causal_skip                                                                         \
        );                                                                                           \
    } else

#define LIGHTNING_INDEXER_SM60_T64_DISPATCH()                           \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_F16)                   \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_Q4_0)                  \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_Q4_1)                  \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_Q5_0)                  \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_Q5_1)                  \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_Q8_0)                  \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_F8_E4M3)               \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_BF16)                  \
    LIGHTNING_INDEXER_SM60_T64_CASE(k, GGML_TYPE_F32)                   \
    GGML_ABORT("fatal error")

#define LIGHTNING_INDEXER_SM60_CASE(n_embd, n_head, K, type_K, tpb)                                  \
    if (K->type == (type_K)) {                                                                       \
        lightning_indexer_kernel_tile_sm60<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K, tpb> \
            <<<grid, block, 0, ctx.stream()>>>(                                                      \
            q_d, k_d, w_d, m_d, dst_d,                                                               \
            n_stream, n_batch, n_kv,                                                                 \
            nb1, nb2, nb3,                                                                           \
            nbq1, nbq2, nbq3,                                                                        \
            nbk1, nbk2, nbk3,                                                                        \
            nbw1, nbw2, nbw3,                                                                        \
            nbm1, nbm2, nbm3,                                                                        \
            nem3,                                                                                    \
            sm60_causal_skip                                                                         \
        );                                                                                           \
    } else

#define LIGHTNING_INDEXER_SM60_DISPATCH(tpb)                            \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_F16,     tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_Q4_0,    tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_Q4_1,    tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_Q5_0,    tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_Q5_1,    tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_Q8_0,    tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_F8_E4M3, tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_BF16,    tpb)      \
    LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_F32,     tpb)      \
    GGML_ABORT("fatal error")

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, r_d, dst_d,                                                 \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

static void ggml_cuda_lightning_indexer_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q,
        const ggml_tensor * k,
        const ggml_tensor * w,
        const ggml_tensor * m,
        ggml_tensor * dst,
        int64_t row_start,
        int64_t row_count,
        int32_t skip_if_valid_le = 0) {
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = (int) row_count;
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *) ((const char *)   q->data + (size_t) row_start * nbq2);
    const char  *   k_d = (const char  *)                   k->data;
    const float *   w_d = (const float *) ((const char *)   w->data + (size_t) row_start * nbw1);
    const half    *   m_d = m->type == GGML_TYPE_F16 ? (const half    *) ((const char *) m->data + (size_t) row_start * nbm1) : nullptr;
    const int32_t *   r_d = m->type == GGML_TYPE_I32 ? (const int32_t *) ((const char *) m->data + (size_t) row_start * nbm1) : nullptr;
    float         * dst_d = (      float *) ((      char *) dst->data + (size_t) row_start * nb1);

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else if (lightning_indexer_reg_applies(q, k)) {
            // no tensor cores: the register kernel, keys in registers and no cross-lane dot products
            lightning_indexer_reg<64>(ctx, q_d, k_d, w_d, m_d, r_d, dst_d, k->type, n_stream, n_batch, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else if (lightning_indexer_reg_applies(q, k)) {
            // no tensor cores: the register kernel, keys in registers and no cross-lane dot products
            lightning_indexer_reg<32>(ctx, q_d, k_d, w_d, m_d, r_d, dst_d, k->type, n_stream, n_batch, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch <= 8 && k->type == GGML_TYPE_F16 && nbk2 % 16 == 0 && nbq1 % 16 == 0 && ((uintptr_t) k_d & 15) == 0 && ((uintptr_t) q_d & 15) == 0) {
        // a decode window: a thread per key, the keys read once for every token
        const dim3 block(LIGHTNING_INDEXER_LANES_KEYS, 1, 1);
        const dim3 grid((unsigned) ((n_kv + LIGHTNING_INDEXER_LANES_KEYS - 1)/LIGHTNING_INDEXER_LANES_KEYS), (unsigned) n_stream, 1);
#define LIGHTNING_INDEXER_LANES_CASE(nt)                                                        \
        case nt:                                                                                 \
            lightning_indexer_kernel_lanes<nt><<<grid, block, 0, ctx.stream()>>>(                \
                q_d, k_d, w_d, m_d, r_d, dst_d, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3,    \
                nbw1, nbw3, nbm1, nbm3, nem3);                                                   \
            break;
        switch (n_batch) {
            LIGHTNING_INDEXER_LANES_CASE(1)
            LIGHTNING_INDEXER_LANES_CASE(2)
            LIGHTNING_INDEXER_LANES_CASE(3)
            LIGHTNING_INDEXER_LANES_CASE(4)
            LIGHTNING_INDEXER_LANES_CASE(5)
            LIGHTNING_INDEXER_LANES_CASE(6)
            LIGHTNING_INDEXER_LANES_CASE(7)
            LIGHTNING_INDEXER_LANES_CASE(8)
            default: GGML_ABORT("fatal error");
        }
#undef LIGHTNING_INDEXER_LANES_CASE
    } else if (n_embd == 128 && n_head == 4 && lightning_indexer_gemm_applies(q, k, n_batch, n_kv) &&
            !([&]() {
                static const bool li_sm60_cublas_pref =
                    (getenv("GGML_CUDA_INDEXER_SM60") == nullptr || atoi(getenv("GGML_CUDA_INDEXER_SM60")) != 0) &&
                    (getenv("GGML_CUDA_INDEXER_SM60_CUBLAS") == nullptr || atoi(getenv("GGML_CUDA_INDEXER_SM60_CUBLAS")) != 0);
                return li_sm60_cublas_pref &&
                    GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610 &&
                    n_batch >= 32 && n_stream == 1 && k->type == GGML_TYPE_F16 && k->ne[1] == 1 &&
                    q->ne[3] == 1 && k->ne[3] == 1 && w->ne[3] == 1 && m->ne[3] == 1 && dst->ne[3] == 1 &&
                    m_d != nullptr && r_d == nullptr;
            }())) {
        // a prompt batch over a long context: cuBLAS GEMM per head + fused epilogue
        ggml_cuda_lightning_indexer_gemm(ctx, q_d, k_d, w_d, m_d, r_d, dst_d, k->type, n_stream, n_batch, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;
        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);

        static const bool sm60_enabled = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60");
            return v == nullptr || atoi(v) != 0;
        }();
        static const int sm60_causal_skip = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_CAUSAL_SKIP");
            return (v == nullptr || atoi(v) != 0) ? 1 : 0;
        }();
        static const bool sm60_cublas_enabled = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_CUBLAS");
            return v == nullptr || atoi(v) != 0;
        }();
        static const bool sm60_tile64_enabled = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_TILE64");
            return v == nullptr || atoi(v) != 0;
        }();
        static const int sm60_tpb = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_TPB");
            if (v == nullptr) {
                return 16;
            }
            return atoi(v) == 8 ? 8 : 16;
        }();

        if (sm60_enabled && m_d != nullptr && r_d == nullptr && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610) {
            if (sm60_cublas_enabled && n_batch >= 32 && n_stream == 1 &&
                    k->type == GGML_TYPE_F16 && k->ne[1] == 1 &&
                    q->ne[3] == 1 && k->ne[3] == 1 && w->ne[3] == 1 && m->ne[3] == 1 && dst->ne[3] == 1) {
                if (ggml_cuda_lightning_indexer_sm60_cublas(
                        ctx, q_d, k_d, w_d, m_d, dst_d,
                        n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1)) {
                    return;
                }
            }
            if (sm60_tile64_enabled && n_batch >= 64) {
                constexpr int TPB = 64;
                int num_batch_blocks = (n_batch + TPB - 1) / TPB;
                dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
                dim3 block64(16, 16);
                LIGHTNING_INDEXER_SM60_T64_DISPATCH();
            } else if (sm60_tpb == 16 && n_batch >= 16) {
                constexpr int TPB = 16;
                int num_batch_blocks = (n_batch + TPB - 1) / TPB;
                dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
                LIGHTNING_INDEXER_SM60_DISPATCH(TPB);
            } else {
                constexpr int TPB = 8;
                int num_batch_blocks = (n_batch + TPB - 1) / TPB;
                dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
                LIGHTNING_INDEXER_SM60_DISPATCH(TPB);
            }
        } else {
            int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
            dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4) {
        static const bool sm60_enabled = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60");
            return v == nullptr || atoi(v) != 0;
        }();
        static const int sm60_causal_skip = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_CAUSAL_SKIP");
            return (v == nullptr || atoi(v) != 0) ? 1 : 0;
        }();
        static const bool sm60_dec_q8_enabled = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_DEC_Q8");
            return v == nullptr || atoi(v) != 0;
        }();
        static const bool sm60_kv_clamp_enabled = []() {
            const char * v = getenv("GGML_CUDA_INDEXER_SM60_KV_CLAMP");
            return v == nullptr || atoi(v) != 0;
        }();
        if (sm60_enabled && m_d != nullptr && r_d == nullptr && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610) {
            if (sm60_dec_q8_enabled && k->type == GGML_TYPE_Q8_0 && n_batch >= 1 && n_batch <= 6 &&
                    nbk2 == 4 * sizeof(block_q8_0) && ((uintptr_t) k_d & 15) == 0 && (nbk3 & 15) == 0 &&
                    (nbq1 & 15) == 0 && (nbq2 & 15) == 0 && ((uintptr_t) q_d & 15) == 0 &&
                    (nbm1 & 1) == 0 && (nb1 & 3) == 0) {
                const int32_t * d_kv_hint = nullptr;
                if (sm60_kv_clamp_enabled) {
                    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess) {
                        if (cap_status == cudaStreamCaptureStatusNone) {
                            ctx.sync_kv_valid_hint_async(ctx.stream());
                        }
                        d_kv_hint = ctx.get_d_kv_valid_hint();
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                static const bool sm60_skip_le_enabled = []() {
                    const char * v = getenv("GGML_CUDA_INDEXER_SM60_SKIP_LE_TOPK");
                    return v == nullptr || atoi(v) != 0;
                }();
                const int32_t skip_le = (sm60_skip_le_enabled && skip_if_valid_le > 0 && d_kv_hint != nullptr) ? skip_if_valid_le : 0;
                constexpr int K_VECS_PER_BLOCK = 64;
                dim3 block(256);
                dim3 grid((n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK, 1, n_stream);
                if (n_batch == 1) {
                    lightning_indexer_kernel_decode_q8_sm60<1><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, d_kv_hint, skip_le);
                } else if (n_batch == 2) {
                    lightning_indexer_kernel_decode_q8_sm60<2><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, d_kv_hint, skip_le);
                } else if (n_batch <= 4) {
                    lightning_indexer_kernel_decode_q8_sm60<4><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, d_kv_hint, skip_le);
                } else {
                    lightning_indexer_kernel_decode_q8_sm60<6><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, d_kv_hint, skip_le);
                }
                return;
            }
            if (n_batch >= 5 && k->type == GGML_TYPE_F16) {
                constexpr int WARPS_PER_BLOCK = 8;
                constexpr int K_VECS_PER_BLOCK = 64;
                constexpr int TPB = 8;
                dim3 block(32, WARPS_PER_BLOCK);
                int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
                int num_batch_blocks = (n_batch + TPB - 1) / TPB;
                dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
                LIGHTNING_INDEXER_SM60_CASE(128, 4, k, GGML_TYPE_F16, TPB)
                GGML_ABORT("fatal error");
            }
            if (n_batch >= 2) {
                constexpr int WARPS_PER_BLOCK = 8;
                constexpr int K_VECS_PER_BLOCK = 64;
                constexpr int TPB = 4;
                dim3 block(32, WARPS_PER_BLOCK);
                int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
                int num_batch_blocks = (n_batch + TPB - 1) / TPB;
                dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
                LIGHTNING_INDEXER_SM60_DISPATCH(TPB);
            } else {
                // a batch smaller than a token tile, use vector kernel
                constexpr int K_VECS_PER_WARP = 8;
                constexpr int WARPS_PER_BLOCK = 8;
                constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

                dim3 block(32, WARPS_PER_BLOCK);
                int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
                dim3 grid(num_kv_blocks, n_batch, n_stream);

                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
                GGML_ABORT("fatal error");
            }
        } else {
            // a batch smaller than a token tile, use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else {
        GGML_ABORT("fatal error");
    }
}

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int32_t skip_if_valid_le) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32);

    // input tensor rows must be contiguous
    GGML_ASSERT(q->nb[0] == ggml_type_size(q->type));
    GGML_ASSERT(k->nb[0] == ggml_type_size(k->type));
    GGML_ASSERT(w->nb[0] == ggml_type_size(w->type));
    GGML_ASSERT(m->nb[0] == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] <= dst->nb[1]);
    GGML_ASSERT(dst->nb[1] <= dst->nb[2]);
    GGML_ASSERT(dst->nb[2] <= dst->nb[3]);

    ggml_cuda_lightning_indexer_launch(ctx, q, k, w, m, dst, 0, q->ne[2], skip_if_valid_le);
}

bool ggml_cuda_op_lightning_indexer_slice(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int64_t row_start, int64_t row_count, int32_t skip_if_valid_le) {
    if (dst == nullptr) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr) {
        return false;
    }
    if (dst->ne[2] != 1 || dst->ne[3] != 1 ||
            q->ne[3] != 1 || k->ne[3] != 1 || w->ne[3] != 1 || m->ne[3] != 1) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || (m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32)) {
        return false;
    }
    if (row_start < 0 || row_count <= 0 ||
            row_start + row_count > q->ne[2] ||
            row_start + row_count > w->ne[1] ||
            row_start + row_count > m->ne[1] ||
            row_start + row_count > dst->ne[1]) {
        return false;
    }
    if (q->nb[0] != ggml_type_size(q->type) ||
            k->nb[0] != ggml_type_size(k->type) ||
            w->nb[0] != ggml_type_size(w->type) ||
            m->nb[0] != ggml_type_size(m->type) ||
            dst->nb[0] != sizeof(float) ||
            dst->nb[0] > dst->nb[1] || dst->nb[1] > dst->nb[2] || dst->nb[2] > dst->nb[3]) {
        return false;
    }
    if (!ggml_cuda_lightning_indexer_supported(ggml_cuda_get_device(), dst)) {
        return false;
    }
    ggml_cuda_lightning_indexer_launch(ctx, q, k, w, m, dst, row_start, row_count, skip_if_valid_le);
    return true;
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
