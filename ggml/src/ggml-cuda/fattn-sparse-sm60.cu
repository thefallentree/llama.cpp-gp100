#include "common-reduce.cuh"
#include "fattn-common.cuh"
#include "fattn-sparse-sm60.cuh"
#include "lightning-indexer.cuh"
#include "convert.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

// Sparse attention for Pascal sm_60 (no tensor cores, F2F f16->f32 conversion at 1/4 of the FFMA rate):
// a block takes one query and HB heads of one kv head and walks the query's visible rows (the mask compaction's
// index list, <= n_kv_max) in chunks of 16. The 16 gathered rows are converted once and kept in shared memory as
// FP32 for both the scores and the values (when K == V the same rows serve both; otherwise the V rows replace K
// after the scores). K/V rows are read in their cache type: f16 rows are converted from the gather registers, q8_0
// rows are staged raw in shared memory and dequantized from there, so nothing beyond the selected rows is touched.
// All arithmetic is FP32, STACK=0.
//
// Supported specializations:
//   - D=256, HB=16, RC=16, NT=256, PS=20 (NemoChonk MQA top-2048 indexer layers; kv_same=false or true)
//       s_k[16][256] float = 16 KB, s_raw[272] uint4 = 4.25 KB, s_p[16][20] float = 1.25 KB -> 21.75 KB total
//       (<= 32 KB/block, __launch_bounds__(256, 2))
//   - D=256, HB=8, RC=16, NT=256, PS=12 (NemoChonk MQA TP=2, gqa=8; kv_same=false or true)
//       s_k[16][256] float = 16 KB, s_raw[272] uint4 = 4.25 KB, s_p[16][12] float = 0.75 KB -> 21.2 KB total
//       (<= 32 KB/block, __launch_bounds__(256, 2))
//   - D=256, HB=4, RC=16, NT=256, PS=6  (TP=6 / arbitrary gqa >= 1 not divisible by 8 or 16; per-KV-head masked groups)
//       s_k[16][256] float = 16 KB, s_raw[272] uint4 = 4.25 KB, s_p[16][6] float = 0.375 KB -> 20.7 KB total
//       (HFMA2 variants use half2 s_k_h2[16][128] = 8 KB -> ~8.6-14.9 KB total; GGML_CUDA_FA_SPARSE_SM60_HFMA2=1)
//   - D=512, HB=32, RC=16, NT=256, PS=40 (DS4.1-style MLA; kv_same=true or false)
//       s_k[16][512] float = 32 KB, s_raw[544] uint4 = 8.5 KB, s_p[16][40] float = 2.5 KB -> 43.4 KB total
//       (__launch_bounds__(256, 1))
#define FSS_RC  16   // rows per chunk
#define FSS_NT  256  // threads

#define FSS256_D       256
#define FSS256_HB      16
#define FSS256_PS      20  // 16-byte aligned (80 B); gcd(20,32)=4 avoids bank conflicts across 8 rows x 2 heads
#define FSS256_HB8     8
#define FSS256_PS8     12  // 16-byte aligned (48 B); gcd(12,32)=4 matches FSS256_PS and keeps s_p[r] + pv_hg*4 16-B aligned
#define FSS256_HB4     4
#define FSS256_PS4     6   // 8-byte aligned (24 B); gcd(6,32)=2 avoids bank conflicts in softmax & aligns float2 PV
#define FSS256_Q8_ROW  (FSS256_D/QK8_0*(int) sizeof(block_q8_0)) // 272 bytes per q8_0 row
#define FSS256_Q8_U4   (FSS_RC*FSS256_Q8_ROW/16)                 // 272 uint4 per chunk

#define FSS512_D       512
#define FSS512_HB      32
#define FSS512_PS      40  // 16-byte aligned (160 B)
#define FSS512_Q8_ROW  (FSS512_D/QK8_0*(int) sizeof(block_q8_0)) // 544 bytes per q8_0 row
#define FSS512_Q8_U4   (FSS_RC*FSS512_Q8_ROW/16)                 // 544 uint4 per chunk

struct fattn_sparse_sm60_args {
    const char *    Q;      // f32, strides in bytes
    int64_t         nbq1, nbq2, nbq3;
    const char *    K;      // f16 or q8_0 rows
    int64_t         nbk1, nbk2, nbk3;
    const char *    V;      // same type as K
    int64_t         nbv1, nbv2, nbv3;
    const half *    mask;
    int64_t         sm1, sm3; // elements
    const int32_t * idx;    // [seq][query][n_kv_max]
    const int32_t * counts; // [seq][query]
    const float *   sinks;  // [n_head] or nullptr
    float *         dst;    // [DV][n_head][n_q][n_seq]
    float *         part;   // n_split > 1: per block the unnormalized O[HB][D], then m[HB], l[HB]
    int             n_split; // blocks per (query, head group): each takes cpb chunks of the row list
    int             cpb;
    int             n_q;
    int             n_head;
    int             n_kv_max;
    int             gqa;
    int             kv_same;
    float           scale;
};

static __device__ __forceinline__ void fss_cvt8(const uint4 u, float4 & lo, float4 & hi) {
    const float2 a = __half22float2(*(const half2 *) &u.x);
    const float2 b = __half22float2(*(const half2 *) &u.y);
    const float2 c = __half22float2(*(const half2 *) &u.z);
    const float2 d = __half22float2(*(const half2 *) &u.w);
    lo = make_float4(a.x, a.y, b.x, b.y);
    hi = make_float4(c.x, c.y, d.x, d.y);
}

static __device__ __forceinline__ int fss_row_id(const int32_t * idx, const int count, const int rsel) {
    const int id = rsel < count ? idx[rsel] : -1;
    return id >= 0 ? id : 0; // a dead row reads row 0, its score is -inf
}

// =================================================================================================
// D = 256, HB = 16 specialization (NemoChonk MQA top-2048 indexer layers)
// =================================================================================================

// f16 rows: 256 halves = 512 B = 32 uint4 per row; 16 rows = 512 uint4 -> 2 uint4 per thread.
// Piece i is row (tid >> 5) + 8*i, uint4 column (tid & 31): each warp reads one full row coalesced.
static __device__ __forceinline__ void fss_gather_f16_d256(
        const char * base, const int64_t nb1, const int32_t * idx, const int count, const int c, const int tid, uint4 (&v)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = fss_row_id(idx, count, c*FSS_RC + (tid >> 5) + 8*i);
        v[i] = __ldg((const uint4 *) (base + (int64_t) id*nb1) + (tid & 31));
    }
}

static __device__ __forceinline__ void fss_store_rows_f16_d256(float (* s_k)[FSS256_D], const uint4 (&v)[2], const int tid) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r  = (tid >> 5) + 8*i;
        const int qd = tid & 31;
        float4 lo, hi;
        fss_cvt8(v[i], lo, hi);
        *(float4 *) (s_k[r] + 8*qd)     = lo;
        *(float4 *) (s_k[r] + 8*qd + 4) = hi;
    }
}

// q8_0 rows: 16 rows x 272 B = 16 x 17 uint4 = 272 uint4 per chunk -> up to 2 uint4 per thread.
static __device__ __forceinline__ void fss_gather_q8_d256(
        const char * base, const int64_t nb1, const int32_t * idx, const int count, const int c, const int tid, uint4 (&v)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = tid + FSS_NT*i;
        if (p < FSS256_Q8_U4) {
            const int r  = p / (FSS256_Q8_ROW/16);
            const int u  = p - r*(FSS256_Q8_ROW/16);
            const int id = fss_row_id(idx, count, c*FSS_RC + r);
            v[i] = __ldg((const uint4 *) (base + (int64_t) id*nb1) + u);
        }
    }
}

static __device__ __forceinline__ void fss_stage_q8_d256(uint4 * s_raw, const uint4 (&v)[2], const int tid) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = tid + FSS_NT*i;
        if (p < FSS256_Q8_U4) {
            s_raw[p] = v[i];
        }
    }
}

// 16 rows x 8 blocks = 128 q8_0 blocks per chunk -> 2 threads per block (half-block hblk = tid & 1).
// Each thread dequantizes 16 values (4 float4), avoiding I2F via the 2^23 + 128 mantissa trick.
static __device__ __forceinline__ void fss_dequant_q8_d256(float (* s_k)[FSS256_D], const uint4 * s_raw, const int tid) {
    const int r    = tid >> 4;        // 0..15
    const int b    = (tid >> 1) & 7;  // 0..7
    const int hblk = tid & 1;         // 0..1 (16 values each)
    const uint16_t * src = (const uint16_t *) s_raw + r*(FSS256_Q8_ROW/2) + b*((int) sizeof(block_q8_0)/2);
    const float d   = __half2float(__ushort_as_half(src[0]));
    const float off = -8388736.0f*d; // (2^23 + 128) d
    float * dst = s_k[r] + QK8_0*b;
#pragma unroll
    for (int t = 0; t < QK8_0/8; ++t) {
        const int j = hblk*4 + ((t + b) & 3);
        const uint32_t w0 = src[1 + 2*j];
        const uint32_t w1 = src[2 + 2*j];
        float4 f;
        f.x = fmaf(__uint_as_float((w0 & 0xff) ^ 0x4B000080u), d, off);
        f.y = fmaf(__uint_as_float((w0 >> 8)   ^ 0x4B000080u), d, off);
        f.z = fmaf(__uint_as_float((w1 & 0xff) ^ 0x4B000080u), d, off);
        f.w = fmaf(__uint_as_float((w1 >> 8)   ^ 0x4B000080u), d, off);
        *(float4 *) (dst + 4*j) = f;
    }
}

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 2)
fattn_sparse_sm60_d256(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) float s_k[FSS_RC][FSS256_D];          // 16 KB
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];   // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) float s_p[FSS_RC][FSS256_PS];         // 1.25 KB
    __shared__ float s_m[FSS256_HB];
    __shared__ float s_l[FSS256_HB];
    __shared__ float s_alpha[FSS256_HB];
    __shared__ float s_mv[FSS_RC];

    const int tid   = threadIdx.x;
    const int q     = blockIdx.x;
    const int hg    = blockIdx.y;
    const int seq   = blockIdx.z / a.n_split;
    const int split = blockIdx.z - seq*a.n_split;
    const int h0    = hg*FSS256_HB;
    const int kvh   = h0 / a.gqa;

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS256_HB) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    // values: 4 heads x 4 columns per thread (16 regs total)
    const int pv_hg = tid >> 6;  // 0..3 -> heads 4*pv_hg .. 4*pv_hg+3
    const int pv_dg = tid & 63;  // 0..63 -> columns 4*pv_dg .. 4*pv_dg+3
    float o[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[h][i] = 0.0f;
        }
    }

    // scores: warp w owns heads 2w .. 2w+1, lane l owns float4 columns l and l+32 (256 dims total);
    // register slot (8*hs + rs) holds (head = 2w + (hs ^ qk_hx), row = 8p + (rs ^ qk_rx)).
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    const int qk_hx = qk_l >> 4;
    const int qk_rx = (qk_l >> 1) & 7;
    float4 qr[2][2];
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        const char * Qh = Qb + (int64_t) (2*qk_w + (hs ^ qk_hx))*a.nbq2;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            qr[hs][k] = __ldg((const float4 *) Qh + qk_l + 32*k);
        }
    }

    uint4 kpre[2];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            fss_dequant_q8_d256(s_k, s_raw, tid);
        } else {
            fss_store_rows_f16_d256(s_k, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[2];
        if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

        // 2 passes of 8 rows x 2 heads = 16 accumulators per lane
#pragma unroll 1
        for (int p = 0; p < FSS_RC/8; ++p) {
            float acc[16];
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                acc[s] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 2) {
                    const float4 kq0 = *(const float4 *) (s_k[8*p + ((r0 + 0) ^ qk_rx)] + 4*(qk_l + 32*k));
                    const float4 kq1 = *(const float4 *) (s_k[8*p + ((r0 + 1) ^ qk_rx)] + 4*(qk_l + 32*k));
#pragma unroll
                    for (int hs = 0; hs < 2; ++hs) {
                        acc[8*hs + r0 + 0] += qr[hs][k].x*kq0.x + qr[hs][k].y*kq0.y + qr[hs][k].z*kq0.z + qr[hs][k].w*kq0.w;
                        acc[8*hs + r0 + 1] += qr[hs][k].x*kq1.x + qr[hs][k].y*kq1.y + qr[hs][k].z*kq1.z + qr[hs][k].w*kq1.w;
                    }
                }
            }
            // butterfly: lane bit 4 <-> slot bit 3 (head), bits 3..1 <-> slot bits 2..0 (row)
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if ((qk_l & 1) == 0) {
                const int r = 8*p + qk_rx;
                s_p[r][2*qk_w + qk_hx] = acc[0]*a.scale + s_mv[r];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                uint4 vraw[2];
                fss_gather_q8_d256(Vb, a.nbv1, idx, count, c, tid, vraw);
                fss_stage_q8_d256(s_raw, vraw, tid);
                __syncthreads();
                fss_dequant_q8_d256(s_k, s_raw, tid);
            } else {
                fss_store_rows_f16_d256(s_k, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax: 16 lanes per head, 1 row per lane
        {
            const int h   = tid >> 4;
            const int l16 = tid & 15;
            const float v = s_p[l16][h];
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            float p = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p     = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            s_p[l16][h] = p;
            if (l16 == 0) {
                s_alpha[h] = alpha;
                s_l[h]     = s_l[h]*alpha + l;
                s_m[h]     = m_new;
            }
        }
        __syncthreads();

        // values
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float alpha = s_alpha[pv_hg*4 + h];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[h][i] *= alpha;
            }
        }
#pragma unroll 4
        for (int r = 0; r < FSS_RC; ++r) {
            const float4 p4 = *(const float4 *) (s_p[r] + pv_hg*4);
            const float4 v4 = *(const float4 *) (s_k[r] + 4*pv_dg);
            const float p[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                o[h][0] += p[h]*v4.x;
                o[h][1] += p[h]*v4.y;
                o[h][2] += p[h]*v4.z;
                o[h][3] += p[h]*v4.w;
            }
        }
        if constexpr (q8) {
            // every thread passed this chunk's dequantization: staging takes the next K rows
            if (c + 1 < c1) {
                fss_stage_q8_d256(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS256_HB*FSS256_D + 2*FSS256_HB;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*(a.n_head/FSS256_HB) + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*4*FSS256_D;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float * oh = po + (int64_t) h*FSS256_D;
            *(float4 *) (oh + 4*pv_dg) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        }
        if (tid < FSS256_HB) {
            part[FSS256_HB*FSS256_D + tid]             = s_m[tid];
            part[FSS256_HB*FSS256_D + FSS256_HB + tid] = s_l[tid];
        }
        return;
    }

    if (tid < FSS256_HB) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*4)*FSS256_D;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float inv = s_alpha[pv_hg*4 + h];
        float * oh = out + (int64_t) h*FSS256_D;
        *(float4 *) (oh + 4*pv_dg) = make_float4(o[h][0]*inv, o[h][1]*inv, o[h][2]*inv, o[h][3]*inv);
    }
}

// =================================================================================================
// D = 256, HB = 8 specialization (NemoChonk MQA top-2048 indexer layers under TP=2, gqa=8)
// =================================================================================================

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 2)
fattn_sparse_sm60_d256_hb8(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) float s_k[FSS_RC][FSS256_D];          // 16 KB
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];   // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) float s_p[FSS_RC][FSS256_PS8];        // 0.75 KB
    __shared__ float s_m[FSS256_HB8];
    __shared__ float s_l[FSS256_HB8];
    __shared__ float s_alpha[FSS256_HB8];
    __shared__ float s_mv[FSS_RC];

    const int tid   = threadIdx.x;
    const int q     = blockIdx.x;
    const int hg    = blockIdx.y;
    const int seq   = blockIdx.z / a.n_split;
    const int split = blockIdx.z - seq*a.n_split;
    const int h0    = hg*FSS256_HB8;
    const int kvh   = h0 / a.gqa;

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS256_HB8) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    // values: 4 heads x 2 columns per thread (8 regs total); halves s_k SMEM traffic vs float4
    // and keeps s_p[r] + pv_hg*4 16-byte aligned for float4 broadcast loads
    const int pv_hg = tid >> 7;   // 0..1 -> heads 4*pv_hg .. 4*pv_hg+3
    const int pv_dg = tid & 127;  // 0..127 -> columns 2*pv_dg .. 2*pv_dg+1
    float o[4][2];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        o[h][0] = 0.0f;
        o[h][1] = 0.0f;
    }

    // scores: warp w owns head w, lane l owns float4 columns l and l+32 (256 dims total);
    // 1 pass of 16 rows where register slot rs holds row (rs ^ qk_rx).
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    const int qk_rx = qk_l >> 1;  // 0..15
    float4 qr[2];
    {
        const char * Qh = Qb + (int64_t) qk_w*a.nbq2;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            qr[k] = __ldg((const float4 *) Qh + qk_l + 32*k);
        }
    }

    uint4 kpre[2];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            fss_dequant_q8_d256(s_k, s_raw, tid);
        } else {
            fss_store_rows_f16_d256(s_k, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[2];
        if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

        // 1 pass of 16 rows x 1 head = 16 accumulators per lane
        {
            float acc[16];
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                acc[s] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int r0 = 0; r0 < FSS_RC; r0 += 2) {
                    const float4 kq0 = *(const float4 *) (s_k[(r0 + 0) ^ qk_rx] + 4*(qk_l + 32*k));
                    const float4 kq1 = *(const float4 *) (s_k[(r0 + 1) ^ qk_rx] + 4*(qk_l + 32*k));
                    acc[r0 + 0] += qr[k].x*kq0.x + qr[k].y*kq0.y + qr[k].z*kq0.z + qr[k].w*kq0.w;
                    acc[r0 + 1] += qr[k].x*kq1.x + qr[k].y*kq1.y + qr[k].z*kq1.z + qr[k].w*kq1.w;
                }
            }
            // butterfly: lane bits 4..1 <-> slot bits 3..0 (row), lane bit 0 finishes the row sum
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if ((qk_l & 1) == 0) {
                s_p[qk_rx][qk_w] = acc[0]*a.scale + s_mv[qk_rx];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                uint4 vraw[2];
                fss_gather_q8_d256(Vb, a.nbv1, idx, count, c, tid, vraw);
                fss_stage_q8_d256(s_raw, vraw, tid);
                __syncthreads();
                fss_dequant_q8_d256(s_k, s_raw, tid);
            } else {
                fss_store_rows_f16_d256(s_k, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax: 8 heads x 16 lanes = 128 threads (4 full warps)
        if (tid < FSS256_HB8*FSS_RC) {
            const int h   = tid >> 4;
            const int l16 = tid & 15;
            const float v = s_p[l16][h];
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            float p = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p     = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            s_p[l16][h] = p;
            if (l16 == 0) {
                s_alpha[h] = alpha;
                s_l[h]     = s_l[h]*alpha + l;
                s_m[h]     = m_new;
            }
        }
        __syncthreads();

        // values
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float alpha = s_alpha[pv_hg*4 + h];
            o[h][0] *= alpha;
            o[h][1] *= alpha;
        }
#pragma unroll 4
        for (int r = 0; r < FSS_RC; ++r) {
            const float4 p4 = *(const float4 *) (s_p[r] + pv_hg*4);
            const float2 v2 = *(const float2 *) (s_k[r] + 2*pv_dg);
            const float p[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                o[h][0] += p[h]*v2.x;
                o[h][1] += p[h]*v2.y;
            }
        }
        if constexpr (q8) {
            if (c + 1 < c1) {
                fss_stage_q8_d256(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS256_HB8*FSS256_D + 2*FSS256_HB8;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*(a.n_head/FSS256_HB8) + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*4*FSS256_D;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float * oh = po + (int64_t) h*FSS256_D;
            *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0], o[h][1]);
        }
        if (tid < FSS256_HB8) {
            part[FSS256_HB8*FSS256_D + tid]              = s_m[tid];
            part[FSS256_HB8*FSS256_D + FSS256_HB8 + tid] = s_l[tid];
        }
        return;
    }

    if (tid < FSS256_HB8) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*4)*FSS256_D;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float inv = s_alpha[pv_hg*4 + h];
        float * oh = out + (int64_t) h*FSS256_D;
        *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0]*inv, o[h][1]*inv);
    }
}

// =================================================================================================
// D = 256, HB = 4 specialization (TP=6 gqa=3,3,3,3,2,2 and any gqa >= 1 not divisible by 8 or 16)
// Head groups are partitioned per KV head: n_hg_per_kv = ceil(gqa/4), n_hg = n_kv_head * n_hg_per_kv,
// so every head in a CTA always shares the exact same kvh and out-of-range lanes (hl >= n_h_valid)
// never read Q/sinks or write part/dst.
// =================================================================================================

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 2)
fattn_sparse_sm60_d256_hb4(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) float s_k[FSS_RC][FSS256_D];          // 16 KB
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];   // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) float s_p[FSS_RC][FSS256_PS4];        // 0.375 KB
    __shared__ float s_m[FSS256_HB4];
    __shared__ float s_l[FSS256_HB4];
    __shared__ float s_alpha[FSS256_HB4];
    __shared__ float s_mv[FSS_RC];

    const int tid         = threadIdx.x;
    const int q           = blockIdx.x;
    const int hg          = blockIdx.y;
    const int seq         = blockIdx.z / a.n_split;
    const int split       = blockIdx.z - seq*a.n_split;
    const int n_hg_per_kv = (a.gqa + FSS256_HB4 - 1)/FSS256_HB4;
    const int n_hg        = (a.n_head / a.gqa)*n_hg_per_kv;
    const int kvh         = hg / n_hg_per_kv;
    const int gqa_off     = (hg - kvh*n_hg_per_kv)*FSS256_HB4;
    const int h0          = kvh*a.gqa + gqa_off;
    const int n_h_valid   = min(FSS256_HB4, a.gqa - gqa_off);

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS256_HB4) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    // values: 2 heads x 2 columns per thread (4 regs total)
    const int pv_hg = tid >> 7;   // 0..1 -> heads 2*pv_hg .. 2*pv_hg+1
    const int pv_dg = tid & 127;  // 0..127 -> columns 2*pv_dg .. 2*pv_dg+1
    float o[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        o[h][0] = 0.0f;
        o[h][1] = 0.0f;
    }

    // scores: 2 warps per head (qk_h = qk_w >> 1, row-half qk_rh = qk_w & 1 -> rows 8*qk_rh .. +7),
    // lane l owns float4 columns l and l+32 (256 dims total); slot rs holds row 8*qk_rh + (rs ^ qk_rx).
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    const int qk_h  = qk_w >> 1;      // 0..3
    const int qk_rh = qk_w & 1;       // 0..1
    const int qk_rx = (qk_l >> 2) & 7;
    float4 qr[2];
    if (qk_h < n_h_valid) {
        const char * Qh = Qb + (int64_t) qk_h*a.nbq2;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            qr[k] = __ldg((const float4 *) Qh + qk_l + 32*k);
        }
    } else {
        qr[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        qr[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 kpre[2];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            fss_dequant_q8_d256(s_k, s_raw, tid);
        } else {
            fss_store_rows_f16_d256(s_k, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[2];
        if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

        // 8 rows x 1 head = 8 accumulators per lane
        {
            float acc[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 2) {
                    const float4 kq0 = *(const float4 *) (s_k[8*qk_rh + ((r0 + 0) ^ qk_rx)] + 4*(qk_l + 32*k));
                    const float4 kq1 = *(const float4 *) (s_k[8*qk_rh + ((r0 + 1) ^ qk_rx)] + 4*(qk_l + 32*k));
                    acc[r0 + 0] += qr[k].x*kq0.x + qr[k].y*kq0.y + qr[k].z*kq0.z + qr[k].w*kq0.w;
                    acc[r0 + 1] += qr[k].x*kq1.x + qr[k].y*kq1.y + qr[k].z*kq1.z + qr[k].w*kq1.w;
                }
            }
            // butterfly: lane bits 4..2 <-> slot bits 2..0 (row), lane bits 1..0 finish the row sum
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 16);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 8);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 4);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if (qk_h < n_h_valid && (qk_l & 3) == 0) {
                const int r = 8*qk_rh + qk_rx;
                s_p[r][qk_h] = acc[0]*a.scale + s_mv[r];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                uint4 vraw[2];
                fss_gather_q8_d256(Vb, a.nbv1, idx, count, c, tid, vraw);
                fss_stage_q8_d256(s_raw, vraw, tid);
                __syncthreads();
                fss_dequant_q8_d256(s_k, s_raw, tid);
            } else {
                fss_store_rows_f16_d256(s_k, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax: 4 heads x 16 lanes = 64 threads (2 full warps; all lanes execute shfl_xor)
        if (tid < FSS256_HB4*FSS_RC) {
            const int h   = tid >> 4;
            const int l16 = tid & 15;
            const float v = h < n_h_valid ? s_p[l16][h] : -INFINITY;
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = h < n_h_valid ? s_m[h] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float p = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p     = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            if (h < n_h_valid) {
                s_p[l16][h] = p;
                if (l16 == 0) {
                    s_alpha[h] = alpha;
                    s_l[h]     = s_l[h]*alpha + l;
                    s_m[h]     = m_new;
                }
            } else {
                s_p[l16][h] = 0.0f;
            }
        }
        __syncthreads();

        // values
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int hl = pv_hg*2 + h;
            if (hl < n_h_valid) {
                const float alpha = s_alpha[hl];
                o[h][0] *= alpha;
                o[h][1] *= alpha;
            }
        }
#pragma unroll 4
        for (int r = 0; r < FSS_RC; ++r) {
            const float2 p2 = *(const float2 *) (s_p[r] + pv_hg*2);
            const float2 v2 = *(const float2 *) (s_k[r] + 2*pv_dg);
            o[0][0] += p2.x*v2.x;
            o[0][1] += p2.x*v2.y;
            o[1][0] += p2.y*v2.x;
            o[1][1] += p2.y*v2.y;
        }
        if constexpr (q8) {
            if (c + 1 < c1) {
                fss_stage_q8_d256(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS256_HB4*FSS256_D + 2*FSS256_HB4;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*n_hg + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*2*FSS256_D;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (pv_hg*2 + h < n_h_valid) {
                float * oh = po + (int64_t) h*FSS256_D;
                *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0], o[h][1]);
            }
        }
        if (tid < n_h_valid) {
            part[FSS256_HB4*FSS256_D + tid]              = s_m[tid];
            part[FSS256_HB4*FSS256_D + FSS256_HB4 + tid] = s_l[tid];
        }
        return;
    }

    if (tid < n_h_valid) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*2)*FSS256_D;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int hl = pv_hg*2 + h;
        if (hl < n_h_valid) {
            const float inv = s_alpha[hl];
            float * oh = out + (int64_t) h*FSS256_D;
            *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0]*inv, o[h][1]*inv);
        }
    }
}

// =================================================================================================
// D = 256 half2 (__hfma2) specializations for Pascal sm_60 (2x FP16 throughput, 0 F2F on f16 KV)
// Controlled by GGML_CUDA_FA_SPARSE_SM60_HFMA2 (default 1; 0 falls back to the FP32 kernels above).
// Softmax m/l/expf and output accumulator o remain FP32; each lane sums exactly 4 half2 (8 elements)
// in half2 before reducing across the warp in FP32. For q8_0 with separate K/V, K stays exact int8
// in half2 and per-block scale d_k is applied in FP32 (zero overflow/underflow).
// =================================================================================================

static __device__ __forceinline__ void fss_store_rows_f16_d256_h2(
        half2 (* s_k)[FSS256_D/2], const uint4 (&v)[2], const int tid) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r  = (tid >> 5) + 8*i;
        const int qd = tid & 31;
        *(uint4 *) (s_k[r] + 4*qd) = v[i];
    }
}

static __device__ __forceinline__ uint32_t fss_i8x2_to_h2_bits(const uint32_t w) {
    // Map each signed int8 byte b to binary16 1024.0 + (b ^ 0x80) = 1152.0 + b (exact).
    return ((w & 0x00ffu) | ((w & 0xff00u) << 8)) ^ 0x64806480u;
}

template <bool apply_d>
static __device__ __forceinline__ void fss_dequant_q8_d256_h2(
        half2 (* s_k)[FSS256_D/2], float (* s_d)[9], const uint4 * s_raw, const int tid) {
    const int r    = tid >> 4;        // 0..15
    const int b    = (tid >> 1) & 7;  // 0..7
    const int hblk = tid & 1;         // 0..1 (16 values = 8 half2 each)
    const uint16_t * src = (const uint16_t *) s_raw + r*(FSS256_Q8_ROW/2) + b*((int) sizeof(block_q8_0)/2);
    const half d_h = __ushort_as_half(src[0]);
    if constexpr (!apply_d) {
        if (hblk == 0) {
            s_d[r][b] = __half2float(d_h);
        }
    }
#if defined(FAST_FP16_AVAILABLE)
    const half2 bias_h2 = __half2half2(__ushort_as_half(0x6480u));
    const half2 d_h2    = __half2half2(d_h);
#else
    const float d_f     = __half2float(d_h);
#endif
    half2 * dst = s_k[r] + (QK8_0/2)*b;
#pragma unroll
    for (int t = 0; t < QK8_0/8; ++t) {
        // Stagger by (b >> 1) so even/odd b lanes hit all 4 uint2 bank pairs without conflict.
        const int j = hblk*4 + ((t + (b >> 1)) & 3);
        const uint32_t u0 = fss_i8x2_to_h2_bits(src[1 + 2*j]);
        const uint32_t u1 = fss_i8x2_to_h2_bits(src[2 + 2*j]);
#if defined(FAST_FP16_AVAILABLE)
        half2 h0 = __hsub2(*(const half2 *) &u0, bias_h2);
        half2 h1 = __hsub2(*(const half2 *) &u1, bias_h2);
        if constexpr (apply_d) {
            h0 = __hmul2(h0, d_h2);
            h1 = __hmul2(h1, d_h2);
        }
        uint2 out;
        out.x = *(const uint32_t *) &h0;
        out.y = *(const uint32_t *) &h1;
        *(uint2 *) (dst + 2*j) = out;
#else
        const float2 f0 = __half22float2(*(const half2 *) &u0);
        const float2 f1 = __half22float2(*(const half2 *) &u1);
        const float s = apply_d ? d_f : 1.0f;
        const half2 h0 = __float22half2_rn(make_float2((f0.x - 1152.0f)*s, (f0.y - 1152.0f)*s));
        const half2 h1 = __float22half2_rn(make_float2((f1.x - 1152.0f)*s, (f1.y - 1152.0f)*s));
        uint2 out;
        out.x = *(const uint32_t *) &h0;
        out.y = *(const uint32_t *) &h1;
        *(uint2 *) (dst + 2*j) = out;
#endif
    }
}

// Keep max(|Q_h|) inside [0.0625, 1.0] (exact a.scale when q_absmax*scale is already in that band)
// so 4-half2 (8-element) lane dots cannot overflow FP16 or underflow into subnormals.
static __device__ __forceinline__ void fss_q_scale(
        const float q_absmax, const float scale, float & q_resc, float & score_scale) {
    const float qs = q_absmax * scale;
    if (q_absmax > 1e-18f && isfinite(q_absmax) && isfinite(qs)) {
        if (qs > 1.0f) {
            q_resc      = 1.0f / q_absmax;
            score_scale = scale * q_absmax;
            return;
        }
        if (qs > 0.0f && qs < 0.0625f) {
            q_resc      = 0.5f / q_absmax;
            score_scale = scale * (q_absmax * 2.0f);
            return;
        }
    }
    q_resc      = scale;
    score_scale = 1.0f;
}

static __device__ __forceinline__ float fss_f4x2_absmax(const float4 a, const float4 b) {
    const float ma = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    const float mb = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
    return fmaxf(ma, mb);
}

static __device__ __forceinline__ void fss_pack_q_h2(
        half2 (&qr)[4], const float4 a, const float4 b, const float s) {
    qr[0] = __float22half2_rn(make_float2(a.x*s, a.y*s));
    qr[1] = __float22half2_rn(make_float2(a.z*s, a.w*s));
    qr[2] = __float22half2_rn(make_float2(b.x*s, b.y*s));
    qr[3] = __float22half2_rn(make_float2(b.z*s, b.w*s));
}

static __device__ __forceinline__ float fss_h2_dot4_f32(const half2 (&q)[4], const uint4 k_u4) {
#if defined(FAST_FP16_AVAILABLE)
    half2 hacc = __hmul2(q[0], *(const half2 *) &k_u4.x);
    hacc = __hfma2(q[1], *(const half2 *) &k_u4.y, hacc);
    hacc = __hfma2(q[2], *(const half2 *) &k_u4.z, hacc);
    hacc = __hfma2(q[3], *(const half2 *) &k_u4.w, hacc);
    return __half2float(__hadd(__low2half(hacc), __high2half(hacc)));
#else
    const float2 fq0 = __half22float2(q[0]), fk0 = __half22float2(*(const half2 *) &k_u4.x);
    const float2 fq1 = __half22float2(q[1]), fk1 = __half22float2(*(const half2 *) &k_u4.y);
    const float2 fq2 = __half22float2(q[2]), fk2 = __half22float2(*(const half2 *) &k_u4.z);
    const float2 fq3 = __half22float2(q[3]), fk3 = __half22float2(*(const half2 *) &k_u4.w);
    return (fq0.x*fk0.x + fq0.y*fk0.y) + (fq1.x*fk1.x + fq1.y*fk1.y)
         + (fq2.x*fk2.x + fq2.y*fk2.y) + (fq3.x*fk3.x + fq3.y*fk3.y);
#endif
}

static __device__ __forceinline__ half2 fss_h2_fma(const half2 a, const half2 b, const half2 c) {
#if defined(FAST_FP16_AVAILABLE)
    return __hfma2(a, b, c);
#else
    const float2 fa = __half22float2(a), fb = __half22float2(b), fc = __half22float2(c);
    return __float22half2_rn(make_float2(fmaf(fa.x, fb.x, fc.x), fmaf(fa.y, fb.y, fc.y)));
#endif
}

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 2)
fattn_sparse_sm60_d256_h2(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    constexpr bool q8_split_k = q8 && !kv_same;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) half2 s_k_h2[FSS_RC][FSS256_D/2];                  // 8 KB
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];                // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) float s_p[FSS_RC][FSS256_PS];                      // 1.25 KB
    __shared__ __align__(16) half  s_p_h[FSS_RC][FSS256_PS];                    // 0.625 KB
    __shared__ float s_d[q8_split_k ? FSS_RC : 1][q8_split_k ? 9 : 1];          // 0.56 KB (q8 !kv_same)
    __shared__ float s_m[FSS256_HB];
    __shared__ float s_l[FSS256_HB];
    __shared__ float s_alpha[FSS256_HB];
    __shared__ float s_mv[FSS_RC];

    const int tid   = threadIdx.x;
    const int q     = blockIdx.x;
    const int hg    = blockIdx.y;
    const int seq   = blockIdx.z / a.n_split;
    const int split = blockIdx.z - seq*a.n_split;
    const int h0    = hg*FSS256_HB;
    const int kvh   = h0 / a.gqa;

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS256_HB) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const int pv_hg = tid >> 6;  // 0..3 -> heads 4*pv_hg .. 4*pv_hg+3
    const int pv_dg = tid & 63;  // 0..63 -> float cols 4*pv_dg .. +3 (half2 cols 2*pv_dg .. +1)
    float o[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[h][i] = 0.0f;
        }
    }

    // scores: warp w owns heads 2w .. 2w+1, lane l owns 8 contiguous dims [8l .. 8l+7] (1 Q8_0 block = l>>2)
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    [[maybe_unused]] const int qk_b  = qk_l >> 2;
    const int qk_hx = qk_l >> 4;
    const int qk_rx = (qk_l >> 1) & 7;
    half2 qr_h2[2][4];
    float score_scale_this;
    {
        float4 qf0[2], qf1[2];
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
            const char * Qh = Qb + (int64_t) (2*qk_w + (hs ^ qk_hx))*a.nbq2;
            qf0[hs] = __ldg((const float4 *) Qh + 2*qk_l + 0);
            qf1[hs] = __ldg((const float4 *) Qh + 2*qk_l + 1);
        }
        const float m0 = fss_f4x2_absmax(qf0[0], qf1[0]);
        const float m1 = fss_f4x2_absmax(qf0[1], qf1[1]);
        float amax_e = qk_hx == 0 ? m0 : m1;
        float amax_o = qk_hx == 0 ? m1 : m0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax_e = fmaxf(amax_e, __shfl_xor_sync(0xffffffff, amax_e, off));
            amax_o = fmaxf(amax_o, __shfl_xor_sync(0xffffffff, amax_o, off));
        }
        float qr_e, ss_e, qr_o, ss_o;
        fss_q_scale(amax_e, a.scale, qr_e, ss_e);
        fss_q_scale(amax_o, a.scale, qr_o, ss_o);
        fss_pack_q_h2(qr_h2[0], qf0[0], qf1[0], qk_hx == 0 ? qr_e : qr_o);
        fss_pack_q_h2(qr_h2[1], qf0[1], qf1[1], qk_hx == 0 ? qr_o : qr_e);
        score_scale_this = qk_hx == 0 ? ss_e : ss_o;
    }

    uint4 kpre[2];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            if constexpr (kv_same) {
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
            } else {
                fss_dequant_q8_d256_h2<false>(s_k_h2, s_d, s_raw, tid);
            }
        } else {
            fss_store_rows_f16_d256_h2(s_k_h2, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[2];
        if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

#pragma unroll 1
        for (int p = 0; p < FSS_RC/8; ++p) {
            float acc[16];
#pragma unroll
            for (int r0 = 0; r0 < 8; r0 += 2) {
                const int rr0 = 8*p + ((r0 + 0) ^ qk_rx);
                const int rr1 = 8*p + ((r0 + 1) ^ qk_rx);
                const uint4 kq0 = *(const uint4 *) (s_k_h2[rr0] + 4*qk_l);
                const uint4 kq1 = *(const uint4 *) (s_k_h2[rr1] + 4*qk_l);
                float dk0 = 1.0f, dk1 = 1.0f;
                if constexpr (q8_split_k) {
                    dk0 = s_d[rr0][qk_b];
                    dk1 = s_d[rr1][qk_b];
                }
#pragma unroll
                for (int hs = 0; hs < 2; ++hs) {
                    acc[8*hs + r0 + 0] = fss_h2_dot4_f32(qr_h2[hs], kq0)*dk0;
                    acc[8*hs + r0 + 1] = fss_h2_dot4_f32(qr_h2[hs], kq1)*dk1;
                }
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if ((qk_l & 1) == 0) {
                const int r = 8*p + qk_rx;
                s_p[r][2*qk_w + qk_hx] = acc[0]*score_scale_this + s_mv[r];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                uint4 vraw[2];
                fss_gather_q8_d256(Vb, a.nbv1, idx, count, c, tid, vraw);
                fss_stage_q8_d256(s_raw, vraw, tid);
                __syncthreads();
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
            } else {
                fss_store_rows_f16_d256_h2(s_k_h2, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax in FP32; store p as half for half2 PV
        {
            const int h   = tid >> 4;
            const int l16 = tid & 15;
            const float v = s_p[l16][h];
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            float p = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p     = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            s_p_h[l16][h] = __float2half_rn(p);
            if (l16 == 0) {
                s_alpha[h] = alpha;
                s_l[h]     = s_l[h]*alpha + l;
                s_m[h]     = m_new;
            }
        }
        __syncthreads();

        // values: accumulate 16-row chunk in half2, then fuse FP32 alpha rescale + add into o
        {
            half2 pv_h2[4][2];
            const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                pv_h2[h][0] = z;
                pv_h2[h][1] = z;
            }
#pragma unroll 4
            for (int r = 0; r < FSS_RC; ++r) {
                const uint2 p_u2 = *(const uint2 *) (s_p_h[r] + pv_hg*4);
                const uint2 v_u2 = *(const uint2 *) (s_k_h2[r] + 2*pv_dg);
                const half2 p01  = *(const half2 *) &p_u2.x;
                const half2 p23  = *(const half2 *) &p_u2.y;
                const half2 v0   = *(const half2 *) &v_u2.x;
                const half2 v1   = *(const half2 *) &v_u2.y;
                const half2 ph[4] = {
                    __half2half2(__low2half(p01)),  __half2half2(__high2half(p01)),
                    __half2half2(__low2half(p23)),  __half2half2(__high2half(p23)),
                };
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pv_h2[h][0] = fss_h2_fma(ph[h], v0, pv_h2[h][0]);
                    pv_h2[h][1] = fss_h2_fma(ph[h], v1, pv_h2[h][1]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float alpha = s_alpha[pv_hg*4 + h];
                const float2 f0 = __half22float2(pv_h2[h][0]);
                const float2 f1 = __half22float2(pv_h2[h][1]);
                o[h][0] = fmaf(o[h][0], alpha, f0.x);
                o[h][1] = fmaf(o[h][1], alpha, f0.y);
                o[h][2] = fmaf(o[h][2], alpha, f1.x);
                o[h][3] = fmaf(o[h][3], alpha, f1.y);
            }
        }
        if constexpr (q8) {
            if (c + 1 < c1) {
                fss_stage_q8_d256(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS256_HB*FSS256_D + 2*FSS256_HB;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*(a.n_head/FSS256_HB) + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*4*FSS256_D;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float * oh = po + (int64_t) h*FSS256_D;
            *(float4 *) (oh + 4*pv_dg) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        }
        if (tid < FSS256_HB) {
            part[FSS256_HB*FSS256_D + tid]             = s_m[tid];
            part[FSS256_HB*FSS256_D + FSS256_HB + tid] = s_l[tid];
        }
        return;
    }

    if (tid < FSS256_HB) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*4)*FSS256_D;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float inv = s_alpha[pv_hg*4 + h];
        float * oh = out + (int64_t) h*FSS256_D;
        *(float4 *) (oh + 4*pv_dg) = make_float4(o[h][0]*inv, o[h][1]*inv, o[h][2]*inv, o[h][3]*inv);
    }
}

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 2)
fattn_sparse_sm60_d256_hb8_h2(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    constexpr bool q8_split_k = q8 && !kv_same;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) half2 s_k_h2[FSS_RC][FSS256_D/2];                  // 8 KB
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];                // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) float s_p[FSS_RC][FSS256_PS8];                     // 0.75 KB
    __shared__ __align__(16) half  s_p_h[FSS_RC][FSS256_PS8];                   // 0.375 KB
    __shared__ float s_d[q8_split_k ? FSS_RC : 1][q8_split_k ? 9 : 1];          // 0.56 KB (q8 !kv_same)
    __shared__ float s_m[FSS256_HB8];
    __shared__ float s_l[FSS256_HB8];
    __shared__ float s_alpha[FSS256_HB8];
    __shared__ float s_mv[FSS_RC];

    const int tid   = threadIdx.x;
    const int q     = blockIdx.x;
    const int hg    = blockIdx.y;
    const int seq   = blockIdx.z / a.n_split;
    const int split = blockIdx.z - seq*a.n_split;
    const int h0    = hg*FSS256_HB8;
    const int kvh   = h0 / a.gqa;

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS256_HB8) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const int pv_hg = tid >> 7;   // 0..1 -> heads 4*pv_hg .. 4*pv_hg+3
    const int pv_dg = tid & 127;  // 0..127 -> half2 col pv_dg (float cols 2*pv_dg .. +1)
    float o[4][2];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        o[h][0] = 0.0f;
        o[h][1] = 0.0f;
    }

    // scores: warp w owns head w, lane l owns 8 contiguous dims [8l .. 8l+7] (1 Q8_0 block = l>>2)
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    [[maybe_unused]] const int qk_b  = qk_l >> 2;
    const int qk_rx = qk_l >> 1;  // 0..15
    half2 qr_h2[4];
    float score_scale;
    {
        const char * Qh = Qb + (int64_t) qk_w*a.nbq2;
        const float4 qf0 = __ldg((const float4 *) Qh + 2*qk_l + 0);
        const float4 qf1 = __ldg((const float4 *) Qh + 2*qk_l + 1);
        float amax = fss_f4x2_absmax(qf0, qf1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float q_resc;
        fss_q_scale(amax, a.scale, q_resc, score_scale);
        fss_pack_q_h2(qr_h2, qf0, qf1, q_resc);
    }

    uint4 kpre[2];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            if constexpr (kv_same) {
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
            } else {
                fss_dequant_q8_d256_h2<false>(s_k_h2, s_d, s_raw, tid);
            }
        } else {
            fss_store_rows_f16_d256_h2(s_k_h2, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[2];
        if constexpr (!kv_same && q8) {
            fss_gather_q8_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        } else if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

        // 1 pass of 16 rows x 1 head
        {
            float acc[16];
#pragma unroll
            for (int r0 = 0; r0 < FSS_RC; r0 += 2) {
                const int rr0 = (r0 + 0) ^ qk_rx;
                const int rr1 = (r0 + 1) ^ qk_rx;
                const uint4 kq0 = *(const uint4 *) (s_k_h2[rr0] + 4*qk_l);
                const uint4 kq1 = *(const uint4 *) (s_k_h2[rr1] + 4*qk_l);
                float dk0 = 1.0f, dk1 = 1.0f;
                if constexpr (q8_split_k) {
                    dk0 = s_d[rr0][qk_b];
                    dk1 = s_d[rr1][qk_b];
                }
                acc[r0 + 0] = fss_h2_dot4_f32(qr_h2, kq0)*dk0;
                acc[r0 + 1] = fss_h2_dot4_f32(qr_h2, kq1)*dk1;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if ((qk_l & 1) == 0) {
                s_p[qk_rx][qk_w] = acc[0]*score_scale + s_mv[qk_rx];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                fss_stage_q8_d256(s_raw, vpre, tid);
                __syncthreads();
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
                if (c + 1 < c1) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            } else {
                fss_store_rows_f16_d256_h2(s_k_h2, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax in FP32; store p as half for half2 PV
        if (tid < FSS256_HB8*FSS_RC) {
            const int h   = tid >> 4;
            const int l16 = tid & 15;
            const float v = s_p[l16][h];
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            float p = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p     = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            s_p_h[l16][h] = __float2half_rn(p);
            if (l16 == 0) {
                s_alpha[h] = alpha;
                s_l[h]     = s_l[h]*alpha + l;
                s_m[h]     = m_new;
            }
        }
        __syncthreads();

        // values: accumulate 16-row chunk in half2, then fuse FP32 alpha rescale + add into o
        {
            half2 pv_h2[4];
            const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                pv_h2[h] = z;
            }
#pragma unroll 4
            for (int r = 0; r < FSS_RC; ++r) {
                const uint2 p_u2 = *(const uint2 *) (s_p_h[r] + pv_hg*4);
                const half2 v    = s_k_h2[r][pv_dg];
                const half2 p01  = *(const half2 *) &p_u2.x;
                const half2 p23  = *(const half2 *) &p_u2.y;
                const half2 ph[4] = {
                    __half2half2(__low2half(p01)),  __half2half2(__high2half(p01)),
                    __half2half2(__low2half(p23)),  __half2half2(__high2half(p23)),
                };
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pv_h2[h] = fss_h2_fma(ph[h], v, pv_h2[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float alpha = s_alpha[pv_hg*4 + h];
                const float2 f = __half22float2(pv_h2[h]);
                o[h][0] = fmaf(o[h][0], alpha, f.x);
                o[h][1] = fmaf(o[h][1], alpha, f.y);
            }
        }
        if constexpr (q8) {
            if (c + 1 < c1) {
                fss_stage_q8_d256(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS256_HB8*FSS256_D + 2*FSS256_HB8;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*(a.n_head/FSS256_HB8) + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*4*FSS256_D;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float * oh = po + (int64_t) h*FSS256_D;
            *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0], o[h][1]);
        }
        if (tid < FSS256_HB8) {
            part[FSS256_HB8*FSS256_D + tid]              = s_m[tid];
            part[FSS256_HB8*FSS256_D + FSS256_HB8 + tid] = s_l[tid];
        }
        return;
    }

    if (tid < FSS256_HB8) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*4)*FSS256_D;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float inv = s_alpha[pv_hg*4 + h];
        float * oh = out + (int64_t) h*FSS256_D;
        *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0]*inv, o[h][1]*inv);
    }
}

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, type_KV == GGML_TYPE_Q8_0 ? 2 : 3)
fattn_sparse_sm60_d256_hb4_h2(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    constexpr bool q8_split_k = q8 && !kv_same;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) half2 s_k_h2[FSS_RC][FSS256_D/2];                  // 8 KB
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];                // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) float s_p[FSS_RC][FSS256_PS4];                     // 0.375 KB
    __shared__ __align__(16) half  s_p_h[FSS_RC][FSS256_HB4];                   // 0.125 KB
    __shared__ float s_d[q8_split_k ? FSS_RC : 1][q8_split_k ? 9 : 1];          // 0.56 KB (q8 !kv_same)
    __shared__ float s_m[FSS256_HB4];
    __shared__ float s_l[FSS256_HB4];
    __shared__ float s_alpha[FSS256_HB4];
    __shared__ float s_mv[FSS_RC];

    const int tid         = threadIdx.x;
    const int q           = blockIdx.x;
    const int hg          = blockIdx.y;
    const int seq         = blockIdx.z / a.n_split;
    const int split       = blockIdx.z - seq*a.n_split;
    const int n_hg_per_kv = (a.gqa + FSS256_HB4 - 1)/FSS256_HB4;
    const int n_hg        = (a.n_head / a.gqa)*n_hg_per_kv;
    const int kvh         = hg / n_hg_per_kv;
    const int gqa_off     = (hg - kvh*n_hg_per_kv)*FSS256_HB4;
    const int h0          = kvh*a.gqa + gqa_off;
    const int n_h_valid   = min(FSS256_HB4, a.gqa - gqa_off);

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS256_HB4) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const int pv_hg = tid >> 7;   // 0..1 -> heads 2*pv_hg .. 2*pv_hg+1
    const int pv_dg = tid & 127;  // 0..127 -> half2 col pv_dg (float cols 2*pv_dg .. +1)
    float o[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        o[h][0] = 0.0f;
        o[h][1] = 0.0f;
    }

    // scores: 2 warps per head (qk_h = qk_w >> 1, row-half qk_rh = qk_w & 1 -> rows 8*qk_rh .. +7),
    // lane l owns 8 contiguous dims [8l .. 8l+7] (1 Q8_0 block = l>>2).
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    [[maybe_unused]] const int qk_b  = qk_l >> 2;
    const int qk_h  = qk_w >> 1;      // 0..3
    const int qk_rh = qk_w & 1;       // 0..1
    const int qk_rx = (qk_l >> 2) & 7;
    half2 qr_h2[4];
    float score_scale;
    {
        float4 qf0, qf1;
        if (qk_h < n_h_valid) {
            const char * Qh = Qb + (int64_t) qk_h*a.nbq2;
            qf0 = __ldg((const float4 *) Qh + 2*qk_l + 0);
            qf1 = __ldg((const float4 *) Qh + 2*qk_l + 1);
        } else {
            qf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float amax = fss_f4x2_absmax(qf0, qf1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float q_resc;
        fss_q_scale(amax, a.scale, q_resc, score_scale);
        fss_pack_q_h2(qr_h2, qf0, qf1, q_resc);
    }

    uint4 kpre[2];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            if constexpr (kv_same) {
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
            } else {
                fss_dequant_q8_d256_h2<false>(s_k_h2, s_d, s_raw, tid);
            }
        } else {
            fss_store_rows_f16_d256_h2(s_k_h2, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[2];
        if constexpr (!kv_same && q8) {
            fss_gather_q8_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        } else if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

        // 8 rows x 1 head
        {
            float acc[8];
#pragma unroll
            for (int r0 = 0; r0 < 8; r0 += 2) {
                const int rr0 = 8*qk_rh + ((r0 + 0) ^ qk_rx);
                const int rr1 = 8*qk_rh + ((r0 + 1) ^ qk_rx);
                const uint4 kq0 = *(const uint4 *) (s_k_h2[rr0] + 4*qk_l);
                const uint4 kq1 = *(const uint4 *) (s_k_h2[rr1] + 4*qk_l);
                float dk0 = 1.0f, dk1 = 1.0f;
                if constexpr (q8_split_k) {
                    dk0 = s_d[rr0][qk_b];
                    dk1 = s_d[rr1][qk_b];
                }
                acc[r0 + 0] = fss_h2_dot4_f32(qr_h2, kq0)*dk0;
                acc[r0 + 1] = fss_h2_dot4_f32(qr_h2, kq1)*dk1;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 16);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 8);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 4);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if (qk_h < n_h_valid && (qk_l & 3) == 0) {
                const int r = 8*qk_rh + qk_rx;
                s_p[r][qk_h] = acc[0]*score_scale + s_mv[r];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                fss_stage_q8_d256(s_raw, vpre, tid);
                __syncthreads();
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
                if (c + 1 < c1) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            } else {
                fss_store_rows_f16_d256_h2(s_k_h2, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax in FP32; store p as half for half2 PV
        if (tid < FSS256_HB4*FSS_RC) {
            const int h   = tid >> 4;
            const int l16 = tid & 15;
            const float v = h < n_h_valid ? s_p[l16][h] : -INFINITY;
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = h < n_h_valid ? s_m[h] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float p = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p     = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            if (h < n_h_valid) {
                s_p_h[l16][h] = __float2half_rn(p);
                if (l16 == 0) {
                    s_alpha[h] = alpha;
                    s_l[h]     = s_l[h]*alpha + l;
                    s_m[h]     = m_new;
                }
            } else {
                s_p_h[l16][h] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // values: accumulate 16-row chunk in half2, then fuse FP32 alpha rescale + add into o
        {
            half2 pv_h2[2] = { make_half2(0.0f, 0.0f), make_half2(0.0f, 0.0f) };
#pragma unroll 4
            for (int r = 0; r < FSS_RC; ++r) {
                const half2 p01 = *(const half2 *) (s_p_h[r] + pv_hg*2);
                const half2 v   = s_k_h2[r][pv_dg];
                pv_h2[0] = fss_h2_fma(__half2half2(__low2half(p01)),  v, pv_h2[0]);
                pv_h2[1] = fss_h2_fma(__half2half2(__high2half(p01)), v, pv_h2[1]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int hl = pv_hg*2 + h;
                if (hl < n_h_valid) {
                    const float alpha = s_alpha[hl];
                    const float2 f = __half22float2(pv_h2[h]);
                    o[h][0] = fmaf(o[h][0], alpha, f.x);
                    o[h][1] = fmaf(o[h][1], alpha, f.y);
                }
            }
        }
        if constexpr (q8) {
            if (c + 1 < c1) {
                fss_stage_q8_d256(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS256_HB4*FSS256_D + 2*FSS256_HB4;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*n_hg + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*2*FSS256_D;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (pv_hg*2 + h < n_h_valid) {
                float * oh = po + (int64_t) h*FSS256_D;
                *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0], o[h][1]);
            }
        }
        if (tid < n_h_valid) {
            part[FSS256_HB4*FSS256_D + tid]              = s_m[tid];
            part[FSS256_HB4*FSS256_D + FSS256_HB4 + tid] = s_l[tid];
        }
        return;
    }

    if (tid < n_h_valid) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*2)*FSS256_D;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int hl = pv_hg*2 + h;
        if (hl < n_h_valid) {
            const float inv = s_alpha[hl];
            float * oh = out + (int64_t) h*FSS256_D;
            *(float2 *) (oh + 2*pv_dg) = make_float2(o[h][0]*inv, o[h][1]*inv);
        }
    }
}

// =================================================================================================
// D = 512, HB = 32 specialization (DS4.1-style MLA)
// =================================================================================================

// f16 rows: the 4 row pieces of a thread for chunk c: piece i is row (tid>>6) + 4i, 16-byte column (tid & 63)
static __device__ __forceinline__ void fss_gather_f16_d512(
        const char * base, const int64_t nb1, const int32_t * idx, const int count, const int c, const int tid, uint4 (&v)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int id = fss_row_id(idx, count, c*FSS_RC + (tid >> 6) + 4*i);
        v[i] = __ldg((const uint4 *) (base + (int64_t) id*nb1) + (tid & 63));
    }
}

static __device__ __forceinline__ void fss_store_rows_f16_d512(float (* s_k)[FSS512_D], const uint4 (&v)[4], const int tid) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r  = (tid >> 6) + 4*i;
        const int qd = tid & 63;
        float4 lo, hi;
        fss_cvt8(v[i], lo, hi);
        *(float4 *) (s_k[r] + 8*qd)     = lo;
        *(float4 *) (s_k[r] + 8*qd + 4) = hi;
    }
}

// q8_0 rows: the chunk's 16 rows are 544 contiguous bytes each = 34 uint4; piece p = tid + 256 i is
// row p / 34, uint4 p % 34 of the row
static __device__ __forceinline__ void fss_gather_q8_d512(
        const char * base, const int64_t nb1, const int32_t * idx, const int count, const int c, const int tid, uint4 (&v)[3]) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int p = tid + FSS_NT*i;
        if (p < FSS512_Q8_U4) {
            const int r  = p / (FSS512_Q8_ROW/16);
            const int u  = p - r*(FSS512_Q8_ROW/16);
            const int id = fss_row_id(idx, count, c*FSS_RC + r);
            v[i] = __ldg((const uint4 *) (base + (int64_t) id*nb1) + u);
        }
    }
}

static __device__ __forceinline__ void fss_stage_q8_d512(uint4 * s_raw, const uint4 (&v)[3], const int tid) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int p = tid + FSS_NT*i;
        if (p < FSS512_Q8_U4) {
            s_raw[p] = v[i];
        }
    }
}

static __device__ __forceinline__ void fss_dequant_q8_d512(float (* s_k)[FSS512_D], const uint4 * s_raw, const int tid) {
    const int r   = tid >> 4;
    const int b   = tid & 15;
    const uint16_t * src = (const uint16_t *) s_raw + r*(FSS512_Q8_ROW/2) + b*((int) sizeof(block_q8_0)/2);
    const float d   = __half2float(__ushort_as_half(src[0]));
    const float off = -8388736.0f*d; // (2^23 + 128) d
    float * dst = s_k[r] + QK8_0*b;
#pragma unroll
    for (int t = 0; t < QK8_0/4; ++t) {
        const int j = (t + b) & 7;
        const uint32_t w0 = src[1 + 2*j];
        const uint32_t w1 = src[2 + 2*j];
        float4 f;
        f.x = fmaf(__uint_as_float((w0 & 0xff) ^ 0x4B000080u), d, off);
        f.y = fmaf(__uint_as_float((w0 >> 8)   ^ 0x4B000080u), d, off);
        f.z = fmaf(__uint_as_float((w1 & 0xff) ^ 0x4B000080u), d, off);
        f.w = fmaf(__uint_as_float((w1 >> 8)   ^ 0x4B000080u), d, off);
        *(float4 *) (dst + 4*j) = f;
    }
}

template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 1)
fattn_sparse_sm60_d512(const fattn_sparse_sm60_args a) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");

    __shared__ __align__(16) float s_k[FSS_RC][FSS512_D];
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS512_Q8_U4 : 1];
    __shared__ __align__(16) float s_p[FSS_RC][FSS512_PS];
    __shared__ float s_m[FSS512_HB];
    __shared__ float s_l[FSS512_HB];
    __shared__ float s_alpha[FSS512_HB];
    __shared__ float s_mv[FSS_RC];

    const int tid = threadIdx.x;
    const int q   = blockIdx.x;
    const int hg  = blockIdx.y;
    const int seq   = blockIdx.z / a.n_split;
    const int split = blockIdx.z - seq*a.n_split;
    const int h0  = hg*FSS512_HB;
    const int kvh = h0 / a.gqa;

    const char *    Qb    = a.Q + seq*a.nbq3 + (int64_t) q*a.nbq1 + (int64_t) h0*a.nbq2;
    const char *    Kb    = a.K + seq*a.nbk3 + (int64_t) kvh*a.nbk2;
    const char *    Vb    = a.V + seq*a.nbv3 + (int64_t) kvh*a.nbv2;
    const half *    mrow  = a.mask + seq*a.sm3 + (int64_t) q*a.sm1;
    const int32_t * idx   = a.idx + ((int64_t) seq*a.n_q + q)*a.n_kv_max;
    const int       count = a.counts ? a.counts[(int64_t) seq*a.n_q + q] : a.n_kv_max;
    const int       n_ch  = (count + FSS_RC - 1)/FSS_RC;
    const int       c0    = split*a.cpb;
    const int       c1    = min(c0 + a.cpb, n_ch);

    if (tid < FSS512_HB) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    // values: 8 heads x (4 + 4) columns per thread
    const int pv_hg = tid >> 6;  // heads 8*pv_hg ..
    const int pv_dg = tid & 63;  // columns 4*pv_dg .. and 256 + 4*pv_dg ..
    float o[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[h][i] = 0.0f;
        }
    }

    // scores: warp w owns heads 4w .. 4w+3, lane l the float4 columns l, l + 32, l + 64, l + 96
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    const int qk_hx = qk_l >> 3;
    const int qk_rx = (qk_l >> 1) & 3;
    float4 qr[4][4];
#pragma unroll
    for (int hs = 0; hs < 4; ++hs) {
        const char * Qh = Qb + (int64_t) (4*qk_w + (hs ^ qk_hx))*a.nbq2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qr[hs][k] = __ldg((const float4 *) Qh + qk_l + 32*k);
        }
    }

    uint4 kpre[q8 ? 3 : 4];
    if (c0 < c1) {
        if constexpr (q8) {
            fss_gather_q8_d512(Kb, a.nbk1, idx, count, c0, tid, kpre);
            fss_stage_q8_d512(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d512(Kb, a.nbk1, idx, count, c0, tid, kpre);
        }
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        if constexpr (q8) {
            fss_dequant_q8_d512(s_k, s_raw, tid);
        } else {
            fss_store_rows_f16_d512(s_k, kpre, tid);
        }
        if (tid < FSS_RC) {
            const int rsel = c*FSS_RC + tid;
            const int id = rsel < count ? idx[rsel] : -1;
            s_mv[tid] = id >= 0 ? __half2float(mrow[id]) : -INFINITY;
        }
        __syncthreads();

        [[maybe_unused]] uint4 vpre[4];
        if constexpr (kv_same || q8) {
            if (c + 1 < c1) {
                if constexpr (q8) {
                    fss_gather_q8_d512(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d512(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        } else {
            fss_gather_f16_d512(Vb, a.nbv1, idx, count, c, tid, vpre);
        }

#pragma unroll 1
        for (int p = 0; p < FSS_RC/4; ++p) {
            float acc[16];
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                acc[s] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 kq[4];
#pragma unroll
                for (int rs = 0; rs < 4; ++rs) {
                    kq[rs] = *(const float4 *) (s_k[4*p + (rs ^ qk_rx)] + 4*(qk_l + 32*k));
                }
#pragma unroll
                for (int hs = 0; hs < 4; ++hs) {
#pragma unroll
                    for (int rs = 0; rs < 4; ++rs) {
                        acc[4*hs + rs] += qr[hs][k].x*kq[rs].x;
                        acc[4*hs + rs] += qr[hs][k].y*kq[rs].y;
                        acc[4*hs + rs] += qr[hs][k].z*kq[rs].z;
                        acc[4*hs + rs] += qr[hs][k].w*kq[rs].w;
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            if ((qk_l & 1) == 0) {
                const int r = 4*p + qk_rx;
                s_p[r][4*qk_w + qk_hx] = acc[0]*a.scale + s_mv[r];
            }
        }
        __syncthreads();

        if constexpr (!kv_same) {
            if constexpr (q8) {
                uint4 vraw[3];
                fss_gather_q8_d512(Vb, a.nbv1, idx, count, c, tid, vraw);
                fss_stage_q8_d512(s_raw, vraw, tid);
                __syncthreads();
                fss_dequant_q8_d512(s_k, s_raw, tid);
            } else {
                fss_store_rows_f16_d512(s_k, vpre, tid);
                if (c + 1 < c1) {
                    fss_gather_f16_d512(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // online softmax: 8 lanes per head, 2 rows each
        {
            const int h  = tid >> 3;
            const int l8 = tid & 7;
            const float v0 = s_p[2*l8][h];
            const float v1 = s_p[2*l8 + 1][h];
            float mx = fmaxf(v0, v1);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            float p0 = 0.0f, p1 = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                p0    = v0 > -INFINITY ? expf(v0 - m_new) : 0.0f;
                p1    = v1 > -INFINITY ? expf(v1 - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float l = p0 + p1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                l += __shfl_xor_sync(0xffffffff, l, off);
            }
            s_p[2*l8][h]     = p0;
            s_p[2*l8 + 1][h] = p1;
            if (l8 == 0) {
                s_alpha[h] = alpha;
                s_l[h]     = s_l[h]*alpha + l;
                s_m[h]     = m_new;
            }
        }
        __syncthreads();

        // values
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float alpha = s_alpha[pv_hg*8 + h];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[h][i] *= alpha;
            }
        }
#pragma unroll 4
        for (int r = 0; r < FSS_RC; ++r) {
            const float4 p0 = *(const float4 *) (s_p[r] + pv_hg*8);
            const float4 p1 = *(const float4 *) (s_p[r] + pv_hg*8 + 4);
            const float4 v0 = *(const float4 *) (s_k[r] + 4*pv_dg);
            const float4 v1 = *(const float4 *) (s_k[r] + FSS512_D/2 + 4*pv_dg);
            const float p[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                o[h][0] += p[h]*v0.x; o[h][1] += p[h]*v0.y; o[h][2] += p[h]*v0.z; o[h][3] += p[h]*v0.w;
                o[h][4] += p[h]*v1.x; o[h][5] += p[h]*v1.y; o[h][6] += p[h]*v1.z; o[h][7] += p[h]*v1.w;
            }
        }
        if constexpr (q8) {
            if (c + 1 < c1) {
                fss_stage_q8_d512(s_raw, kpre, tid);
            }
        }
        __syncthreads();
    }

    if (a.n_split > 1) {
        constexpr int ps = FSS512_HB*FSS512_D + 2*FSS512_HB;
        float * part = a.part + ((((int64_t) seq*a.n_q + q)*(a.n_head/FSS512_HB) + hg)*a.n_split + split)*ps;
        float * po   = part + (int64_t) pv_hg*8*FSS512_D;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float * oh = po + (int64_t) h*FSS512_D;
            *(float4 *) (oh + 4*pv_dg)              = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            *(float4 *) (oh + FSS512_D/2 + 4*pv_dg) = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        }
        if (tid < FSS512_HB) {
            part[FSS512_HB*FSS512_D + tid]             = s_m[tid];
            part[FSS512_HB*FSS512_D + FSS512_HB + tid] = s_l[tid];
        }
        return;
    }

    if (tid < FSS512_HB) {
        float l = s_l[tid];
        if (a.sinks) {
            const float m = s_m[tid];
            l += m > -INFINITY ? expf(a.sinks[h0 + tid] - m) : 0.0f;
        }
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h0 + pv_hg*8)*FSS512_D;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float inv = s_alpha[pv_hg*8 + h];
        float * oh = out + (int64_t) h*FSS512_D;
        *(float4 *) (oh + 4*pv_dg)              = make_float4(o[h][0]*inv, o[h][1]*inv, o[h][2]*inv, o[h][3]*inv);
        *(float4 *) (oh + FSS512_D/2 + 4*pv_dg) = make_float4(o[h][4]*inv, o[h][5]*inv, o[h][6]*inv, o[h][7]*inv);
    }
}

// =================================================================================================
// Split-K join & parallel mask compaction
// =================================================================================================

// block (head, query, seq), (D/4) threads x float4:
// out = sum_s exp(m_s - m) O_s / (sum_s exp(m_s - m) l_s + exp(sink - m))
template <int D, int HB>
static __global__ void fattn_sparse_sm60_join(const fattn_sparse_sm60_args a) {
    const int h   = blockIdx.x;
    const int q   = blockIdx.y;
    const int seq = blockIdx.z;
    int hg, hh, n_hg;
    if constexpr (HB == FSS256_HB4) {
        const int n_hg_per_kv = (a.gqa + HB - 1)/HB;
        const int kvh         = h / a.gqa;
        const int q_in_kv     = h - kvh*a.gqa;
        hg   = kvh*n_hg_per_kv + q_in_kv / HB;
        hh   = q_in_kv - (q_in_kv / HB)*HB;
        n_hg = (a.n_head / a.gqa)*n_hg_per_kv;
    } else {
        hg   = h / HB;
        hh   = h - hg*HB;
        n_hg = a.n_head / HB;
    }
    constexpr int ps = HB*D + 2*HB;
    const float * part = a.part + ((((int64_t) seq*a.n_q + q)*n_hg + hg)*a.n_split)*ps;
    float m = -INFINITY;
    for (int sp = 0; sp < a.n_split; ++sp) {
        m = fmaxf(m, part[(int64_t) sp*ps + HB*D + hh]);
    }
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  l = 0.0f;
    if (m > -INFINITY) {
        for (int sp = 0; sp < a.n_split; ++sp) {
            const float * p = part + (int64_t) sp*ps;
            const float ms = p[HB*D + hh];
            const float w  = ms > -INFINITY ? expf(ms - m) : 0.0f;
            const float4 v = *(const float4 *) (p + (int64_t) hh*D + 4*threadIdx.x);
            o.x += w*v.x; o.y += w*v.y; o.z += w*v.z; o.w += w*v.w;
            l   += w*p[HB*D + HB + hh];
        }
        if (a.sinks) {
            l += expf(a.sinks[h] - m);
        }
    }
    const float inv = l > 0.0f ? 1.0f/l : 0.0f;
    float * out = a.dst + (((int64_t) seq*a.n_q + q)*a.n_head + h)*D;
    *(float4 *) (out + 4*threadIdx.x) = make_float4(o.x*inv, o.y*inv, o.z*inv, o.w*inv);
}

#define FSS_CMP_VPT  8                     // values per thread
#define FSS_CMP_SPAN (FSS_NT*FSS_CMP_VPT)  // 2048 columns per block

template <bool write>
__global__ void __launch_bounds__(FSS_NT, 1)
fss_compact_mask(const half * __restrict__ mask, int32_t * __restrict__ indices, int32_t * __restrict__ counts,
        int32_t * __restrict__ range_counts, const int ne30, const int n_q, const int n_ranges, const int n_kv_max,
        const int64_t s31, const int64_t s33) {
    __shared__ int s_cnt[FSS_CMP_VPT][FSS_NT/32];
    __shared__ int s_base[2];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = blockIdx.x;
    const int q    = blockIdx.y;
    const int seq  = blockIdx.z;
    const int i0   = r*FSS_CMP_SPAN;

    const half * mrow = mask + seq*s33 + (int64_t) q*s31;
    int32_t * rc = range_counts + ((int64_t) seq*n_q + q)*n_ranges;

    uint32_t sel[FSS_CMP_VPT];
#pragma unroll
    for (int k = 0; k < FSS_CMP_VPT; ++k) {
        const int i = i0 + k*FSS_NT + tid;
        const bool v = i < ne30 && isfinite(__half2float(mrow[i]));
        sel[k] = __ballot_sync(0xffffffff, (int) v);
        if (lane == 0) {
            s_cnt[k][warp] = __popc(sel[k]);
        }
    }
    if constexpr (write) {
        if (warp == 0) {
            int before = 0, total = 0;
            for (int j = lane; j < n_ranges; j += 32) {
                const int c = rc[j];
                before += j < r ? c : 0;
                total  += c;
            }
            before = warp_reduce_sum(before);
            total  = warp_reduce_sum(total);
            if (lane == 0) {
                s_base[0] = before;
                s_base[1] = total;
            }
        }
    }
    __syncthreads();

    if constexpr (!write) {
        if (tid == 0) {
            int c = 0;
#pragma unroll
            for (int k = 0; k < FSS_CMP_VPT; ++k) {
#pragma unroll
                for (int w = 0; w < FSS_NT/32; ++w) {
                    c += s_cnt[k][w];
                }
            }
            rc[r] = c;
        }
        return;
    } else {
        int32_t * list = indices + ((int64_t) seq*n_q + q)*n_kv_max;
        const int base  = s_base[0];
        const int total = s_base[1];
        const uint32_t lane_mask = (1u << lane) - 1;
        int pos = base;
#pragma unroll
        for (int k = 0; k < FSS_CMP_VPT; ++k) {
            int wpre = 0;
#pragma unroll
            for (int w = 0; w < FSS_NT/32; ++w) {
                wpre += w < warp ? s_cnt[k][w] : 0;
            }
            if ((sel[k] >> lane) & 1) {
                const int dst = pos + wpre + __popc(sel[k] & lane_mask);
                if (dst < n_kv_max) {
                    list[dst] = i0 + k*FSS_NT + tid;
                }
            }
#pragma unroll
            for (int w = 0; w < FSS_NT/32; ++w) {
                pos += s_cnt[k][w];
            }
        }
        if (r == 0) {
            const int count = min(total, n_kv_max);
            for (int i = count + tid; i < n_kv_max; i += FSS_NT) {
                list[i] = -1;
            }
            if (tid == 0) {
                counts[(int64_t) seq*n_q + q] = count;
            }
        }
    }
}

template <int BQ>
__global__ void __launch_bounds__(FSS_NT)
fss_compact_mask_union(
        const half * __restrict__ mask,
        int32_t * __restrict__ indices,
        uint8_t * __restrict__ union_bits,
        int32_t * __restrict__ counts,
        const int ne30,
        const int n_q,
        const int n_groups,
        const int union_cap,
        const int64_t s31,
        const int64_t s33) {
    static_assert(BQ >= 1 && BQ <= 8, "BQ must fit in uint8_t");
    __shared__ int s_warp_cnt[FSS_NT / 32];
    __shared__ int s_warp_base[FSS_NT / 32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = blockIdx.x;
    const int seq  = blockIdx.y;
    const int q0   = g * BQ;
    const int nq_g = min(BQ, n_q - q0);

    const half * m_base = mask + seq * s33 + (int64_t) q0 * s31;
    const int64_t list_off = ((int64_t) seq * n_groups + g) * union_cap;
    int32_t * out_idx   = indices + list_off;
    uint8_t * out_bits  = union_bits ? (union_bits + list_off) : nullptr;

    const bool vec8_ok = (((uintptr_t) m_base & 15u) == 0) && ((s31 & 7) == 0);
    int total_acc = 0;
    uint32_t nz_acc = 0u;

    // 8 halfs (uint4) per thread per iteration = 2048 mask columns, 2 barriers per iteration.
    for (int j0 = 0; j0 < ne30; j0 += FSS_NT * 8) {
        const int j_vec = j0 + tid * 8;
        uint32_t active_mask = 0u;
        uint32_t qm_lo = 0u;
        uint32_t qm_hi = 0u;
        if (vec8_ok && j_vec + 8 <= ne30) {
#pragma unroll
            for (int b = 0; b < BQ; ++b) {
                if (b < nq_g && (out_bits != nullptr || active_mask != 0xFFu)) {
                    const uint4 u = __ldg((const uint4 *) (m_base + (int64_t) b * s31 + j_vec));
                    const uint32_t w0 = u.x, w1 = u.y, w2 = u.z, w3 = u.w;
                    const uint32_t m0 = (w0 >>  0) & 0x7FFFu;
                    const uint32_t m1 = (w0 >> 16) & 0x7FFFu;
                    const uint32_t m2 = (w1 >>  0) & 0x7FFFu;
                    const uint32_t m3 = (w1 >> 16) & 0x7FFFu;
                    const uint32_t m4 = (w2 >>  0) & 0x7FFFu;
                    const uint32_t m5 = (w2 >> 16) & 0x7FFFu;
                    const uint32_t m6 = (w3 >>  0) & 0x7FFFu;
                    const uint32_t m7 = (w3 >> 16) & 0x7FFFu;
                    if (m0 < 0x7C00u) { active_mask |= 1u << 0; qm_lo |= 1u << ( 0 + b); nz_acc |= m0; }
                    if (m1 < 0x7C00u) { active_mask |= 1u << 1; qm_lo |= 1u << ( 8 + b); nz_acc |= m1; }
                    if (m2 < 0x7C00u) { active_mask |= 1u << 2; qm_lo |= 1u << (16 + b); nz_acc |= m2; }
                    if (m3 < 0x7C00u) { active_mask |= 1u << 3; qm_lo |= 1u << (24 + b); nz_acc |= m3; }
                    if (m4 < 0x7C00u) { active_mask |= 1u << 4; qm_hi |= 1u << ( 0 + b); nz_acc |= m4; }
                    if (m5 < 0x7C00u) { active_mask |= 1u << 5; qm_hi |= 1u << ( 8 + b); nz_acc |= m5; }
                    if (m6 < 0x7C00u) { active_mask |= 1u << 6; qm_hi |= 1u << (16 + b); nz_acc |= m6; }
                    if (m7 < 0x7C00u) { active_mask |= 1u << 7; qm_hi |= 1u << (24 + b); nz_acc |= m7; }
                }
            }
        } else if (j_vec < ne30) {
            const int n_rem = min(8, ne30 - j_vec);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (e < n_rem) {
                    const int j = j_vec + e;
#pragma unroll
                    for (int b = 0; b < BQ; ++b) {
                        if (b < nq_g) {
                            const uint16_t bits = __half_as_ushort(__ldg(m_base + (int64_t) b * s31 + j));
                            const uint16_t mag  = bits & 0x7FFFu;
                            if (mag < 0x7C00u) {
                                active_mask |= 1u << e;
                                if (e < 4) {
                                    qm_lo |= 1u << (8 * e + b);
                                } else {
                                    qm_hi |= 1u << (8 * (e - 4) + b);
                                }
                                nz_acc |= mag;
                                if (!out_bits) {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        const int t_cnt = __popc(active_mask);
        int t_pref = t_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffff, t_pref, off);
            if (lane >= off) {
                t_pref += up;
            }
        }
        const int t_base_in_warp = t_pref - t_cnt;
        if (lane == 31) {
            s_warp_cnt[warp] = t_pref;
        }
        __syncthreads();

        if (warp == 0) {
            const int wc = lane < (FSS_NT / 32) ? s_warp_cnt[lane] : 0;
            int wpref = wc;
#pragma unroll
            for (int off = 1; off < (FSS_NT / 32); off <<= 1) {
                const int up = __shfl_up_sync(0xffffffff, wpref, off);
                if (lane >= off) {
                    wpref += up;
                }
            }
            if (lane < (FSS_NT / 32)) {
                s_warp_base[lane] = total_acc + wpref - wc;
            }
            total_acc += __shfl_sync(0xffffffff, wpref, (FSS_NT / 32) - 1);
        }
        __syncthreads();

        if (active_mask) {
            int pos = s_warp_base[warp] + t_base_in_warp;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if ((active_mask >> e) & 1u) {
                    if (pos < union_cap) {
                        out_idx[pos] = j_vec + e;
                        if (out_bits) {
                            const uint32_t qword = (e < 4) ? qm_lo : qm_hi;
                            out_bits[pos] = (uint8_t) ((qword >> (8 * (e & 3))) & 0xFFu);
                        }
                    }
                    ++pos;
                }
            }
        }
    }

    const int blk_any_nonzero = out_bits ? __syncthreads_or(nz_acc != 0u) : 0;
    if (tid == 0) {
        const int c_out = min(total_acc, union_cap);
        counts[(int64_t) seq * n_groups + g] = (out_bits != nullptr && blk_any_nonzero != 0) ? (-c_out - 1) : c_out;
    }
}

template <ggml_type type_KV, bool kv_same, int GQA, int HB = FSS256_HB>
__global__ void __launch_bounds__(FSS_NT, 2)
fattn_sparse_sm60_d256_mq_h2(const fattn_sparse_sm60_args a, const uint8_t * __restrict__ union_bits, const int n_groups, const int union_cap) {
    constexpr bool q8 = type_KV == GGML_TYPE_Q8_0;
    constexpr bool q8_split_k = q8 && !kv_same;
    constexpr bool is_hb16 = HB == FSS256_HB;
    constexpr int BQ = HB / GQA;
    constexpr int PS = is_hb16 ? FSS256_PS : FSS256_PS8;
    constexpr int PV_D = is_hb16 ? 4 : 2;
    constexpr int QK_HS = is_hb16 ? 2 : 1;
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");
    static_assert(GQA >= 2 && GQA <= 4, "GQA");
    static_assert(HB == FSS256_HB || HB == FSS256_HB8, "HB");

    __shared__ __align__(16) half2 s_k_h2[FSS_RC][FSS256_D/2];                  // 8 KB
    __shared__ __align__(16) half2 s_v_h2[!kv_same ? FSS_RC : 1][FSS256_D/2];   // 8 KB (!kv_same) or 0.25 KB (kv_same)
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];                // 4.25 KB (q8) or 16 B (f16)
    __shared__ __align__(16) uint4 s_raw_v[q8_split_k ? FSS256_Q8_U4 : 1];      // 4.25 KB (q8 !kv_same) or 16 B
    __shared__ __align__(16) half  s_p_h[FSS_RC][PS];                           // 0.625 KB (HB=16) or 0.375 KB (HB=8)
    __shared__ float s_d[q8_split_k ? FSS_RC : 1][q8_split_k ? 9 : 1];          // 0.56 KB (q8 !kv_same)
    __shared__ float s_m[HB];
    __shared__ float s_l[HB];
    __shared__ float s_alpha[HB];
    __shared__ float s_mv[FSS_RC][BQ];

    const int tid     = threadIdx.x;
    const int g       = blockIdx.x;
    const int seq     = blockIdx.z;
    const int q0      = g * BQ;
    const int nq_g    = min(BQ, a.n_q - q0);
    const int n_slots = nq_g * GQA;

    const char *    Kb    = a.K + seq*a.nbk3;
    const char *    Vb    = a.V + seq*a.nbv3;
    const half *    mbase = a.mask + seq*a.sm3 + (int64_t) q0*a.sm1;
    const int64_t list_off  = ((int64_t) seq*n_groups + g)*union_cap;
    const int32_t * idx     = a.idx + list_off;
    const uint8_t * ubits   = union_bits ? (union_bits + list_off) : nullptr;
    const int       raw_cnt = a.counts[(int64_t) seq*n_groups + g];
    const bool      fast_bits = (ubits != nullptr && raw_cnt >= 0);
    const int       count   = raw_cnt >= 0 ? raw_cnt : (-raw_cnt - 1);
    const int       n_ch    = (count + FSS_RC - 1)/FSS_RC;

    if (tid < HB) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const int pv_hg = is_hb16 ? (tid >> 6) : (tid >> 7);  // HB=16: 0..3, HB=8: 0..1 -> 4 slots per thread
    const int pv_dg = is_hb16 ? (tid & 63) : (tid & 127); // HB=16: 4 float cols, HB=8: 2 float cols
    float o[4][PV_D];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < PV_D; ++i) {
            o[h][i] = 0.0f;
        }
    }

    // scores: HB=16 -> warp w owns slots 2w..2w+1; HB=8 -> warp w owns slot w; lane l owns dims [8l..8l+7]
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    [[maybe_unused]] const int qk_b  = qk_l >> 2;
    [[maybe_unused]] const int qk_hx = qk_l >> 4;
    const int qk_rx = is_hb16 ? ((qk_l >> 1) & 7) : (qk_l >> 1);
    half2 qr_h2[QK_HS][4];
    float score_scale_this;
    if constexpr (is_hb16) {
        float4 qf0[2], qf1[2];
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
            const int slot = 2*qk_w + (hs ^ qk_hx);
            if (slot < n_slots) {
                const int qb = slot / GQA;
                const int hb = slot - qb*GQA;
                const char * Qh = a.Q + seq*a.nbq3 + (int64_t) (q0 + qb)*a.nbq1 + (int64_t) hb*a.nbq2;
                qf0[hs] = __ldg((const float4 *) Qh + 2*qk_l + 0);
                qf1[hs] = __ldg((const float4 *) Qh + 2*qk_l + 1);
            } else {
                qf0[hs] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                qf1[hs] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        const float m0 = fss_f4x2_absmax(qf0[0], qf1[0]);
        const float m1 = fss_f4x2_absmax(qf0[1], qf1[1]);
        float amax_e = qk_hx == 0 ? m0 : m1;
        float amax_o = qk_hx == 0 ? m1 : m0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax_e = fmaxf(amax_e, __shfl_xor_sync(0xffffffff, amax_e, off));
            amax_o = fmaxf(amax_o, __shfl_xor_sync(0xffffffff, amax_o, off));
        }
        float qr_e, ss_e, qr_o, ss_o;
        fss_q_scale(amax_e, a.scale, qr_e, ss_e);
        fss_q_scale(amax_o, a.scale, qr_o, ss_o);
        fss_pack_q_h2(qr_h2[0], qf0[0], qf1[0], qk_hx == 0 ? qr_e : qr_o);
        fss_pack_q_h2(qr_h2[1], qf0[1], qf1[1], qk_hx == 0 ? qr_o : qr_e);
        score_scale_this = qk_hx == 0 ? ss_e : ss_o;
    } else {
        float4 qf0, qf1;
        const int slot = qk_w;
        if (slot < n_slots) {
            const int qb = slot / GQA;
            const int hb = slot - qb*GQA;
            const char * Qh = a.Q + seq*a.nbq3 + (int64_t) (q0 + qb)*a.nbq1 + (int64_t) hb*a.nbq2;
            qf0 = __ldg((const float4 *) Qh + 2*qk_l + 0);
            qf1 = __ldg((const float4 *) Qh + 2*qk_l + 1);
        } else {
            qf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float amax = fss_f4x2_absmax(qf0, qf1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float q_resc;
        fss_q_scale(amax, a.scale, q_resc, score_scale_this);
        fss_pack_q_h2(qr_h2[0], qf0, qf1, q_resc);
    }

    uint4 kpre[2];
    [[maybe_unused]] uint4 vraw[2];
    if (0 < n_ch) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, 0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
            if constexpr (q8_split_k) {
                fss_gather_q8_d256(Vb, a.nbv1, idx, count, 0, tid, vraw);
                fss_stage_q8_d256(s_raw_v, vraw, tid);
            }
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, 0, tid, kpre);
        }
    }
    if constexpr (q8) {
        __syncthreads();
    }

    // Separate s_v_h2 + in-warp softmax cuts loop barriers from 4 (5 for q8 !kv_same) down to 2 for !kv_same
    // (3 for kv_same because PV still reads s_k_h2):
    //   Barrier 1: K[c]/s_mv[c]/s_m/s_l ready (and for q8 !kv_same: s_raw_v[c] ready & s_raw[c] consumed);
    //              PV[c-1] finished reading s_v_h2/s_p_h/s_alpha.
    //   Barrier 2: s_v_h2[c]/s_p_h[c]/s_alpha[c] ready (and for q8 !kv_same: s_raw[c+1] ready & s_raw_v[c] consumed);
    //              QK[c] finished reading s_k_h2[c]/s_mv[c]/s_d[c], so c+1 can overwrite K without Barrier 3.
    const half2 (* s_pv)[FSS256_D/2] = kv_same ? s_k_h2 : s_v_h2;
    for (int c = 0; c < n_ch; ++c) {
        if constexpr (q8) {
            if constexpr (kv_same) {
                fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
            } else {
                fss_dequant_q8_d256_h2<false>(s_k_h2, s_d, s_raw, tid);
            }
        } else {
            fss_store_rows_f16_d256_h2(s_k_h2, kpre, tid);
        }
        if (tid < FSS_RC * BQ) {
            const int r    = tid / BQ;
            const int qb   = tid - r * BQ;
            const int rsel = c*FSS_RC + r;
            if (fast_bits) {
                const uint8_t bm = rsel < count ? __ldg(ubits + rsel) : 0u;
                s_mv[r][qb] = (qb < nq_g && ((bm >> qb) & 1u)) ? 0.0f : -INFINITY;
            } else {
                const int id = rsel < count ? idx[rsel] : -1;
                s_mv[r][qb] = (id >= 0 && qb < nq_g) ? __half2float(__ldg(mbase + (int64_t) qb*a.sm1 + id)) : -INFINITY;
            }
        }
        [[maybe_unused]] uint4 vpre[2];
        if constexpr (!q8 && !kv_same) {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }
        __syncthreads(); // Barrier 1

        if constexpr (q8_split_k) {
            if (c + 1 < n_ch) {
                fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
            }
            fss_dequant_q8_d256_h2<true>(s_v_h2, nullptr, s_raw_v, tid);
        } else if constexpr (kv_same) {
            if (c + 1 < n_ch) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // QK^T + in-warp online softmax in FP32 (0 CTA barrier between QK and softmax; s_p eliminated).
        if constexpr (is_hb16) {
            float sc0 = -INFINITY;
            float sc1 = -INFINITY;
#pragma unroll 1
            for (int p = 0; p < FSS_RC/8; ++p) {
                float acc[16];
#pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 2) {
                    const int rr0 = 8*p + ((r0 + 0) ^ qk_rx);
                    const int rr1 = 8*p + ((r0 + 1) ^ qk_rx);
                    const uint4 kq0 = *(const uint4 *) (s_k_h2[rr0] + 4*qk_l);
                    const uint4 kq1 = *(const uint4 *) (s_k_h2[rr1] + 4*qk_l);
                    float dk0 = 1.0f, dk1 = 1.0f;
                    if constexpr (q8_split_k) {
                        dk0 = s_d[rr0][qk_b];
                        dk1 = s_d[rr1][qk_b];
                    }
#pragma unroll
                    for (int hs = 0; hs < 2; ++hs) {
                        acc[8*hs + r0 + 0] = fss_h2_dot4_f32(qr_h2[hs], kq0)*dk0;
                        acc[8*hs + r0 + 1] = fss_h2_dot4_f32(qr_h2[hs], kq1)*dk1;
                    }
                }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
                }
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
                }
                acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
                acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
                if ((qk_l & 1) == 0) {
                    const int r    = 8*p + qk_rx;
                    const int slot = 2*qk_w + qk_hx;
                    const float sv = slot < n_slots ? (acc[0]*score_scale_this + s_mv[r][slot / GQA]) : -INFINITY;
                    if (p == 0) {
                        sc0 = sv;
                    } else {
                        sc1 = sv;
                    }
                }
            }
            const float sc1_odd = __shfl_up_sync(0xffffffff, sc1, 1);
            const float v       = ((qk_l & 1) == 0) ? sc0 : sc1_odd;
            float mx = v;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const int slot    = 2*qk_w + qk_hx;
            const int row     = (qk_l & 1)*8 + qk_rx;
            const float m_old = slot < n_slots ? s_m[slot] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float pv = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                pv    = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float lv = pv;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                lv += __shfl_xor_sync(0xffffffff, lv, off);
            }
            if (slot < n_slots) {
                s_p_h[row][slot] = __float2half_rn(pv);
                if ((qk_l & 15) == 0) {
                    s_alpha[slot] = alpha;
                    s_l[slot]     = s_l[slot]*alpha + lv;
                    s_m[slot]     = m_new;
                }
            } else {
                s_p_h[row][slot] = __float2half_rn(0.0f);
            }
        } else {
            float acc[16];
#pragma unroll
            for (int r0 = 0; r0 < FSS_RC; r0 += 2) {
                const int rr0 = (r0 + 0) ^ qk_rx;
                const int rr1 = (r0 + 1) ^ qk_rx;
                const uint4 kq0 = *(const uint4 *) (s_k_h2[rr0] + 4*qk_l);
                const uint4 kq1 = *(const uint4 *) (s_k_h2[rr1] + 4*qk_l);
                float dk0 = 1.0f, dk1 = 1.0f;
                if constexpr (q8_split_k) {
                    dk0 = s_d[rr0][qk_b];
                    dk1 = s_d[rr1][qk_b];
                }
                acc[r0 + 0] = fss_h2_dot4_f32(qr_h2[0], kq0)*dk0;
                acc[r0 + 1] = fss_h2_dot4_f32(qr_h2[0], kq1)*dk1;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 8], 16);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            const int slot = qk_w;
            const float v  = ((qk_l & 1) == 0 && slot < n_slots)
                ? (acc[0]*score_scale_this + s_mv[qk_rx][slot / GQA])
                : -INFINITY;
            float mx = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = slot < n_slots ? s_m[slot] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float pv = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                pv    = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float lv = pv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lv += __shfl_xor_sync(0xffffffff, lv, off);
            }
            if ((qk_l & 1) == 0) {
                if (slot < n_slots) {
                    s_p_h[qk_rx][slot] = __float2half_rn(pv);
                    if (qk_l == 0) {
                        s_alpha[slot] = alpha;
                        s_l[slot]     = s_l[slot]*alpha + lv;
                        s_m[slot]     = m_new;
                    }
                } else {
                    s_p_h[qk_rx][slot] = __float2half_rn(0.0f);
                }
            }
        }

        if constexpr (!kv_same) {
            if constexpr (q8) {
                if (c + 1 < n_ch) {
                    fss_stage_q8_d256(s_raw, kpre, tid);
                }
            } else {
                fss_store_rows_f16_d256_h2(s_v_h2, vpre, tid);
            }
        }
        __syncthreads(); // Barrier 2

        if constexpr (q8_split_k) {
            if (c + 1 < n_ch) {
                fss_gather_q8_d256(Vb, a.nbv1, idx, count, c + 1, tid, vraw);
            }
        } else if constexpr (!kv_same) {
            if (c + 1 < n_ch) {
                fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
            }
        }

        // values: accumulate 16-row chunk in half2, then fuse FP32 alpha rescale + add into o
        if constexpr (is_hb16) {
            half2 pv_h2[4][2];
            const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                pv_h2[h][0] = z;
                pv_h2[h][1] = z;
            }
#pragma unroll 4
            for (int r = 0; r < FSS_RC; ++r) {
                const uint2 p_u2 = *(const uint2 *) (s_p_h[r] + pv_hg*4);
                const uint2 v_u2 = *(const uint2 *) (s_pv[r] + 2*pv_dg);
                const half2 p01  = *(const half2 *) &p_u2.x;
                const half2 p23  = *(const half2 *) &p_u2.y;
                const half2 v0   = *(const half2 *) &v_u2.x;
                const half2 v1   = *(const half2 *) &v_u2.y;
                const half2 ph[4] = {
                    __half2half2(__low2half(p01)),  __half2half2(__high2half(p01)),
                    __half2half2(__low2half(p23)),  __half2half2(__high2half(p23)),
                };
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pv_h2[h][0] = fss_h2_fma(ph[h], v0, pv_h2[h][0]);
                    pv_h2[h][1] = fss_h2_fma(ph[h], v1, pv_h2[h][1]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int slot = pv_hg*4 + h;
                if (slot < n_slots) {
                    const float alpha = s_alpha[slot];
                    const float2 f0 = __half22float2(pv_h2[h][0]);
                    const float2 f1 = __half22float2(pv_h2[h][1]);
                    o[h][0] = fmaf(o[h][0], alpha, f0.x);
                    o[h][1] = fmaf(o[h][1], alpha, f0.y);
                    o[h][2] = fmaf(o[h][2], alpha, f1.x);
                    o[h][3] = fmaf(o[h][3], alpha, f1.y);
                }
            }
        } else {
            half2 pv_h2[4];
            const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                pv_h2[h] = z;
            }
#pragma unroll 4
            for (int r = 0; r < FSS_RC; ++r) {
                const uint2 p_u2 = *(const uint2 *) (s_p_h[r] + pv_hg*4);
                const half2 v    = s_pv[r][pv_dg];
                const half2 p01  = *(const half2 *) &p_u2.x;
                const half2 p23  = *(const half2 *) &p_u2.y;
                const half2 ph[4] = {
                    __half2half2(__low2half(p01)),  __half2half2(__high2half(p01)),
                    __half2half2(__low2half(p23)),  __half2half2(__high2half(p23)),
                };
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pv_h2[h] = fss_h2_fma(ph[h], v, pv_h2[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int slot = pv_hg*4 + h;
                if (slot < n_slots) {
                    const float alpha = s_alpha[slot];
                    const float2 f = __half22float2(pv_h2[h]);
                    o[h][0] = fmaf(o[h][0], alpha, f.x);
                    o[h][1] = fmaf(o[h][1], alpha, f.y);
                }
            }
        }
        if constexpr (q8_split_k) {
            if (c + 1 < n_ch) {
                fss_stage_q8_d256(s_raw_v, vraw, tid);
            }
        } else if constexpr (kv_same) {
            if constexpr (q8) {
                if (c + 1 < n_ch) {
                    fss_stage_q8_d256(s_raw, kpre, tid);
                }
            }
            if (c + 1 < n_ch) {
                __syncthreads(); // Barrier 3 (kv_same only: PV read s_k_h2)
            }
        }
    }

    // Ensure final iteration's PV finished reading s_alpha before overwriting it with 1/l.
    __syncthreads();
    if (tid < n_slots) {
        const float l = s_l[tid];
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int slot = pv_hg*4 + h;
        if (slot < n_slots) {
            const float inv = s_alpha[slot];
            const int qb = slot / GQA;
            const int hb = slot - qb*GQA;
            if constexpr (is_hb16) {
                float * oh = a.dst + (((int64_t) seq*a.n_q + q0 + qb)*a.n_head + hb)*FSS256_D + 4*pv_dg;
                *(float4 *) oh = make_float4(o[h][0]*inv, o[h][1]*inv, o[h][2]*inv, o[h][3]*inv);
            } else {
                float * oh = a.dst + (((int64_t) seq*a.n_q + q0 + qb)*a.n_head + hb)*FSS256_D + 2*pv_dg;
                *(float2 *) oh = make_float2(o[h][0]*inv, o[h][1]*inv);
            }
        }
    }
}

// Specialized D=256 GQA=2 MQA kernel targeting 3 CTAs/SM on sm_60 (BQ=4, HB=8, NT=256, maxrregcount<=80):
// - Halves query-union inflation vs HB=16/BQ=8 (64 CTAs instead of 32 CTAs at n_q=256, saturating all 56 SMs).
// - Compact uint8_t s_mask.bm[FSS_RC] (16 B, unioned with float mv[FSS_RC][4] = 256 B) when fast_bits is true.
// - Two-pass QK (8 rows/pass, #pragma unroll 1 on outer p loop, compile-time acc[8]) keeps REG<=80 and STACK:0.
// - SMEM: F16 !kv_same = 17,136 B (3 * 17,152 = 51,456 <= 65,536 B);
//         F16  kv_same =  9,456 B (3 *  9,472 = 28,416 <= 65,536 B);
//         Q8   kv_same = 13,792 B (3 * 13,824 = 41,472 <= 65,536 B).
//   (Q8 !kv_same requires ~26.4 KB -> exceeds 64 KB/SM at 3 CTAs/SM and is excluded by static_assert / dispatch.)
template <ggml_type type_KV, bool kv_same>
__global__ void __launch_bounds__(FSS_NT, 3)
fattn_sparse_sm60_d256_mq_gqa2_fast_h2(
        const fattn_sparse_sm60_args a,
        const uint8_t * __restrict__ union_bits,
        const int n_groups,
        const int union_cap) {
    constexpr bool q8  = type_KV == GGML_TYPE_Q8_0;
    constexpr int  GQA = 2;
    constexpr int  HB  = FSS256_HB8; // 8
    constexpr int  BQ  = HB / GQA;   // 4
    static_assert(q8 || type_KV == GGML_TYPE_F16, "K/V type");
    static_assert(!(q8 && !kv_same), "Q8_0 split K/V exceeds 64 KB/SM at 3 CTAs/SM");

    __shared__ __align__(16) half2 s_k_h2[FSS_RC][FSS256_D/2];                  // 8,192 B
    __shared__ __align__(16) half2 s_v_h2[!kv_same ? FSS_RC : 1][FSS256_D/2];   // 8,192 B (!kv_same) or 512 B (kv_same)
    __shared__ __align__(16) uint4 s_raw[q8 ? FSS256_Q8_U4 : 1];                // 4,352 B (q8) or 16 B (f16)
    __shared__ __align__(16) half  s_p_h[FSS_RC][FSS256_PS8];                   // 384 B
    __shared__ float s_m[HB];                                                   // 32 B
    __shared__ float s_l[HB];                                                   // 32 B
    __shared__ float s_alpha[HB];                                               // 32 B
    __shared__ __align__(16) union {
        float   mv[FSS_RC][BQ];                                                 // 256 B (!fast_bits fallback)
        uint8_t bm[FSS_RC];                                                     // 16 B (fast_bits compact bitmask)
    } s_mask;

    const int tid     = threadIdx.x;
    const int g       = blockIdx.x;
    const int seq     = blockIdx.z;
    const int q0      = g * BQ;
    const int nq_g    = min(BQ, a.n_q - q0);
    const int n_slots = nq_g * GQA;

    const char *    Kb      = a.K + seq*a.nbk3;
    const char *    Vb      = a.V + seq*a.nbv3;
    const int64_t list_off  = ((int64_t) seq*n_groups + g)*union_cap;
    const int32_t * idx     = a.idx + list_off;
    const uint8_t * ubits   = union_bits ? (union_bits + list_off) : nullptr;
    const int       raw_cnt = a.counts[(int64_t) seq*n_groups + g];
    const bool      fast_bits = (ubits != nullptr && raw_cnt >= 0);
    const int       count   = raw_cnt >= 0 ? raw_cnt : (-raw_cnt - 1);
    const int       n_ch    = (count + FSS_RC - 1)/FSS_RC;

    if (tid < HB) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const int pv_hg = tid >> 7;   // 0..1 -> 4 slots per thread
    const int pv_dg = tid & 127;  // 0..127 -> 2 float cols per thread
    float o[4][2];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        o[h][0] = 0.0f;
        o[h][1] = 0.0f;
    }

    // scores: warp w owns slot w (0..7); lane l owns dims [8l..8l+7]
    const int qk_w  = tid >> 5;
    const int qk_l  = tid & 31;
    const int qk_rx = qk_l >> 1;      // 0..15
    const int rx3   = qk_rx & 7;      // 0..7
    half2 qr_h2[4];
    float score_scale;
    {
        float4 qf0, qf1;
        if (qk_w < n_slots) {
            const int qb = qk_w >> 1;
            const int hb = qk_w & 1;
            const char * Qh = a.Q + seq*a.nbq3 + (int64_t) (q0 + qb)*a.nbq1 + (int64_t) hb*a.nbq2;
            qf0 = __ldg((const float4 *) Qh + 2*qk_l + 0);
            qf1 = __ldg((const float4 *) Qh + 2*qk_l + 1);
        } else {
            qf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float amax = fss_f4x2_absmax(qf0, qf1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float q_resc;
        fss_q_scale(amax, a.scale, q_resc, score_scale);
        fss_pack_q_h2(qr_h2, qf0, qf1, q_resc);
    }

    uint4 kpre[2];
    if (0 < n_ch) {
        if constexpr (q8) {
            fss_gather_q8_d256(Kb, a.nbk1, idx, count, 0, tid, kpre);
            fss_stage_q8_d256(s_raw, kpre, tid);
        } else {
            fss_gather_f16_d256(Kb, a.nbk1, idx, count, 0, tid, kpre);
        }
    }
    if constexpr (q8) {
        __syncthreads();
    }

    const half2 (* s_pv)[FSS256_D/2] = kv_same ? s_k_h2 : s_v_h2;
    for (int c = 0; c < n_ch; ++c) {
        if constexpr (q8) {
            fss_dequant_q8_d256_h2<true>(s_k_h2, nullptr, s_raw, tid);
        } else {
            fss_store_rows_f16_d256_h2(s_k_h2, kpre, tid);
        }
        if (fast_bits) {
            if (tid < FSS_RC) {
                const int rsel = c*FSS_RC + tid;
                s_mask.bm[tid] = rsel < count ? __ldg(ubits + rsel) : 0u;
            }
        } else if (tid < FSS_RC * BQ) {
            const int r    = tid / BQ;
            const int qb   = tid - r * BQ;
            const int rsel = c*FSS_RC + r;
            const int id   = rsel < count ? idx[rsel] : -1;
            const half * mbase = a.mask + seq*a.sm3 + (int64_t) q0*a.sm1;
            s_mask.mv[r][qb] = (id >= 0 && qb < nq_g) ? __half2float(__ldg(mbase + (int64_t) qb*a.sm1 + id)) : -INFINITY;
        }
        [[maybe_unused]] uint4 vpre[2];
        if constexpr (!kv_same) {
            fss_gather_f16_d256(Vb, a.nbv1, idx, count, c, tid, vpre);
        }
        __syncthreads(); // Barrier 1

        if constexpr (kv_same) {
            if (c + 1 < n_ch) {
                if constexpr (q8) {
                    fss_gather_q8_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                } else {
                    fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
                }
            }
        }

        // Two-pass QK^T (8 rows/pass -> peak acc[8], STACK:0, REG<=80) + in-warp online softmax in FP32.
        {
            float sc0 = -INFINITY;
            float sc1 = -INFINITY;
            const int slot = qk_w;
            const int qb   = slot >> 1;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                float acc[8];
                const int r_base = 8 * p;
#pragma unroll
                for (int r0 = 0; r0 < 8; r0 += 2) {
                    const int rr0 = r_base + ((r0 + 0) ^ rx3);
                    const int rr1 = r_base + ((r0 + 1) ^ rx3);
                    const uint4 kq0 = *(const uint4 *) (s_k_h2[rr0] + 4*qk_l);
                    const uint4 kq1 = *(const uint4 *) (s_k_h2[rr1] + 4*qk_l);
                    acc[r0 + 0] = fss_h2_dot4_f32(qr_h2, kq0);
                    acc[r0 + 1] = fss_h2_dot4_f32(qr_h2, kq1);
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 4], 8);
                }
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    acc[s] += __shfl_xor_sync(0xffffffff, acc[s + 2], 4);
                }
                acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 2);
                acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
                acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 16);
                if ((qk_l & 1) == 0) {
                    const int r = r_base + rx3;
                    const float mv = fast_bits
                        ? (((s_mask.bm[r] >> qb) & 1u) ? 0.0f : -INFINITY)
                        : s_mask.mv[r][qb];
                    const float sv = slot < n_slots ? (acc[0]*score_scale + mv) : -INFINITY;
                    if (p == 0) {
                        sc0 = sv;
                    } else {
                        sc1 = sv;
                    }
                }
            }
            const float v = ((qk_l & 1) == 0) ? ((qk_l < 16) ? sc0 : sc1) : -INFINITY;
            float mx = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            const float m_old = slot < n_slots ? s_m[slot] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float pv = 0.0f, alpha = 1.0f;
            if (m_new > -INFINITY) {
                pv    = v > -INFINITY ? expf(v - m_new) : 0.0f;
                alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
            }
            float lv = pv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lv += __shfl_xor_sync(0xffffffff, lv, off);
            }
            if ((qk_l & 1) == 0) {
                if (slot < n_slots) {
                    s_p_h[qk_rx][slot] = __float2half_rn(pv);
                    if (qk_l == 0) {
                        s_alpha[slot] = alpha;
                        s_l[slot]     = s_l[slot]*alpha + lv;
                        s_m[slot]     = m_new;
                    }
                } else {
                    s_p_h[qk_rx][slot] = __float2half_rn(0.0f);
                }
            }
        }

        if constexpr (!kv_same) {
            fss_store_rows_f16_d256_h2(s_v_h2, vpre, tid);
        }
        __syncthreads(); // Barrier 2

        if constexpr (!kv_same) {
            if (c + 1 < n_ch) {
                fss_gather_f16_d256(Kb, a.nbk1, idx, count, c + 1, tid, kpre);
            }
        }

        // values: accumulate 16-row chunk in half2, then fuse FP32 alpha rescale + add into o
        {
            half2 pv_h2[4];
            const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                pv_h2[h] = z;
            }
#pragma unroll 4
            for (int r = 0; r < FSS_RC; ++r) {
                const uint2 p_u2 = *(const uint2 *) (s_p_h[r] + pv_hg*4);
                const half2 v    = s_pv[r][pv_dg];
                const half2 p01  = *(const half2 *) &p_u2.x;
                const half2 p23  = *(const half2 *) &p_u2.y;
                const half2 ph[4] = {
                    __half2half2(__low2half(p01)),  __half2half2(__high2half(p01)),
                    __half2half2(__low2half(p23)),  __half2half2(__high2half(p23)),
                };
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    pv_h2[h] = fss_h2_fma(ph[h], v, pv_h2[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int slot = pv_hg*4 + h;
                if (slot < n_slots) {
                    const float alpha = s_alpha[slot];
                    const float2 f = __half22float2(pv_h2[h]);
                    o[h][0] = fmaf(o[h][0], alpha, f.x);
                    o[h][1] = fmaf(o[h][1], alpha, f.y);
                }
            }
        }
        if constexpr (kv_same) {
            if constexpr (q8) {
                if (c + 1 < n_ch) {
                    fss_stage_q8_d256(s_raw, kpre, tid);
                }
            }
            if (c + 1 < n_ch) {
                __syncthreads(); // Barrier 3 (kv_same only: PV read s_k_h2)
            }
        }
    }

    // Ensure final iteration's PV finished reading s_alpha before overwriting it with 1/l.
    __syncthreads();
    if (tid < n_slots) {
        const float l = s_l[tid];
        s_alpha[tid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int slot = pv_hg*4 + h;
        if (slot < n_slots) {
            const float inv = s_alpha[slot];
            const int qb = slot >> 1;
            const int hb = slot & 1;
            float * oh = a.dst + (((int64_t) seq*a.n_q + q0 + qb)*a.n_head + hb)*FSS256_D + 2*pv_dg;
            *(float2 *) oh = make_float2(o[h][0]*inv, o[h][1]*inv);
        }
    }
}

// =================================================================================================
// D = 256 F16 Bitmask-Skipped Sequential-Tile MQA Prefill Kernel (GGML_CUDA_FA_SPARSE_SM60_MQ_SEQ32)
// Builds per-tile query bitmask (tile_mask), active-row union + nonzero-bias flag (tile_info), and
// per-(tile, q) 16-bit mask (kv_bits) with coalesced mask reads and zero host sync.
// Attention tiles BQ in {16, 32} queries (NT=256/2 CTAs/SM for BQ=16, NT=512/1 CTA/SM for BQ=32)
// across GQA in {2, 3} heads, loading each active 16-row K/V tile once coalesced into separate
// s_k_h2 and s_v_h2 SMEM arrays with 2 CTA barriers per active tile (!kv_same), in-warp softmax,
// strictly compile-time-indexed register accumulators (STACK:0), and split-KV across SMs.
// =================================================================================================

#define FSS_SEQ_TBLK 32 // KV tiles (512 rows) per mask-builder CTA

template <int BQ>
__global__ void __launch_bounds__(256)
fss_build_seq_mask(
        const half * __restrict__ mask,
        uint32_t * __restrict__ tile_mask,
        uint32_t * __restrict__ tile_info,
        uint16_t * __restrict__ kv_bits,
        const int n_kv,
        const int n_q,
        const int n_kv_tiles,
        const int n_q_groups,
        const int64_t s31,
        const int64_t s33) {
    static_assert(BQ == 16 || BQ == 32, "BQ must be 16 or 32");
    __shared__ uint16_t s_kv[FSS_SEQ_TBLK][BQ + 1];
    __shared__ uint32_t s_tm[4][FSS_SEQ_TBLK];
    __shared__ uint32_t s_info[4][FSS_SEQ_TBLK];

    const int tx      = threadIdx.x; // 0..63 (32 tile pairs x 2 halves of 8 rows)
    const int ty      = threadIdx.y; // 0..3
    const int t_loc   = tx >> 1;     // 0..31
    const int half_id = tx & 1;      // 0: rows 0..7, 1: rows 8..15
    const int g       = blockIdx.x;
    const int t0      = (int) blockIdx.y * FSS_SEQ_TBLK;
    const int t       = t0 + t_loc;
    const int j_vec   = t * FSS_RC + half_id * 8;
    const int seq     = blockIdx.z;
    const int q0      = g * BQ;
    const int nq_g    = min(BQ, n_q - q0);

    const half * m_base = mask + (int64_t) seq * s33 + (int64_t) q0 * s31;
    const bool vec8_ok  = (((uintptr_t) m_base & 15u) == 0) && ((s31 & 7) == 0);

    uint32_t tm_acc   = 0u;
    uint32_t info_acc = 0u;
    for (int qb = ty; qb < BQ; qb += 4) {
        uint32_t b8 = 0u;
        uint32_t nz = 0u;
        if (qb < nq_g && t < n_kv_tiles) {
            if (vec8_ok && j_vec + 8 <= n_kv) {
                const uint4 u = __ldg((const uint4 *) (m_base + (int64_t) qb * s31 + j_vec));
                const uint32_t w0 = u.x, w1 = u.y, w2 = u.z, w3 = u.w;
                const uint32_t m0 = (w0 >>  0) & 0x7FFFu;
                const uint32_t m1 = (w0 >> 16) & 0x7FFFu;
                const uint32_t m2 = (w1 >>  0) & 0x7FFFu;
                const uint32_t m3 = (w1 >> 16) & 0x7FFFu;
                const uint32_t m4 = (w2 >>  0) & 0x7FFFu;
                const uint32_t m5 = (w2 >> 16) & 0x7FFFu;
                const uint32_t m6 = (w3 >>  0) & 0x7FFFu;
                const uint32_t m7 = (w3 >> 16) & 0x7FFFu;
                if (m0 < 0x7C00u) { b8 |= 1u << 0; nz |= m0; }
                if (m1 < 0x7C00u) { b8 |= 1u << 1; nz |= m1; }
                if (m2 < 0x7C00u) { b8 |= 1u << 2; nz |= m2; }
                if (m3 < 0x7C00u) { b8 |= 1u << 3; nz |= m3; }
                if (m4 < 0x7C00u) { b8 |= 1u << 4; nz |= m4; }
                if (m5 < 0x7C00u) { b8 |= 1u << 5; nz |= m5; }
                if (m6 < 0x7C00u) { b8 |= 1u << 6; nz |= m6; }
                if (m7 < 0x7C00u) { b8 |= 1u << 7; nz |= m7; }
            } else if (j_vec < n_kv) {
                const int n_rem = min(8, n_kv - j_vec);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (e < n_rem) {
                        const uint16_t mag = __half_as_ushort(__ldg(m_base + (int64_t) qb * s31 + j_vec + e)) & 0x7FFFu;
                        if (mag < 0x7C00u) {
                            b8 |= 1u << e;
                            nz |= mag;
                        }
                    }
                }
            }
        }
        const uint32_t b8_shift = b8 << (half_id * 8);
        const uint32_t b8_other = __shfl_xor_sync(0xffffffff, b8_shift, 1);
        const uint32_t nz_other = __shfl_xor_sync(0xffffffff, nz, 1);
        const uint32_t m16      = b8_shift | b8_other;
        const uint32_t nz_any   = (nz | nz_other) != 0u ? 0x10000u : 0u;
        if (half_id == 0) {
            s_kv[t_loc][qb] = (uint16_t) m16;
            if (m16 != 0u) {
                tm_acc   |= 1u << qb;
                info_acc |= m16 | nz_any;
            }
        }
    }
    if (half_id == 0) {
        s_tm[ty][t_loc]   = tm_acc;
        s_info[ty][t_loc] = info_acc;
    }
    __syncthreads();

    const int64_t grp_base = ((int64_t) seq * n_q_groups + g) * n_kv_tiles;
    if (ty == 0 && tx < FSS_SEQ_TBLK) {
        const int t_out = t0 + tx;
        if (t_out < n_kv_tiles) {
            tile_mask[grp_base + t_out] = s_tm[0][tx]   | s_tm[1][tx]   | s_tm[2][tx]   | s_tm[3][tx];
            tile_info[grp_base + t_out] = s_info[0][tx] | s_info[1][tx] | s_info[2][tx] | s_info[3][tx];
        }
    }
    const int tid   = ty * 64 + tx;
    const int t_rem = min(FSS_SEQ_TBLK, n_kv_tiles - t0);
    for (int idx = tid; idx < t_rem * BQ; idx += 256) {
        const int tl = idx / BQ;
        const int qb = idx - tl * BQ;
        kv_bits[(grp_base + t0 + tl) * BQ + qb] = s_kv[tl][qb];
    }
}

template <int GQA, int PS>
static __device__ __forceinline__ void fss_seq_qk_query(
        const half2 (&s_k_h2)[FSS_RC][FSS256_D/2],
        half (&s_p_h)[FSS_RC][PS],
        float * s_m,
        float * s_l,
        float * s_alpha,
        const float * s_qscale,
        const half2 (&qr)[GQA][4],
        const half * mbase,
        const int64_t sm1,
        const int kv_base,
        const int qb,
        const uint16_t bits,
        const bool tile_nz,
        const int qk_l) {
    const int col0 = qb * GQA;
    if (bits == 0u) {
        if (qk_l < FSS_RC) {
#pragma unroll
            for (int h = 0; h < GQA; ++h) {
                s_p_h[qk_l][col0 + h] = __float2half_rn(0.0f);
            }
            if (qk_l == 0) {
#pragma unroll
                for (int h = 0; h < GQA; ++h) {
                    s_alpha[col0 + h] = 1.0f;
                }
            }
        }
        return;
    }

    const int qk_rx    = (qk_l >> 3) & 3;
    const int lane_src = (qk_l & 3) * 8;
    float s_row[GQA];
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        s_row[h] = -INFINITY;
    }

#pragma unroll 1
    for (int p = 0; p < FSS_RC / 4; ++p) {
        const uint16_t p_mask = (bits >> (4 * p)) & 0xFu;
        if (p_mask == 0u) {
            continue;
        }
        float acc[GQA][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int rr = 4 * p + (r ^ qk_rx);
            const uint4 kq = *(const uint4 *) (s_k_h2[rr] + 4 * qk_l);
#pragma unroll
            for (int h = 0; h < GQA; ++h) {
                acc[h][r] = fss_h2_dot4_f32(qr[h], kq);
            }
        }
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            acc[h][0] += __shfl_xor_sync(0xffffffff, acc[h][2], 16);
            acc[h][1] += __shfl_xor_sync(0xffffffff, acc[h][3], 16);
            acc[h][0] += __shfl_xor_sync(0xffffffff, acc[h][1], 8);
            acc[h][0] += __shfl_xor_sync(0xffffffff, acc[h][0], 4);
            acc[h][0] += __shfl_xor_sync(0xffffffff, acc[h][0], 2);
            acc[h][0] += __shfl_xor_sync(0xffffffff, acc[h][0], 1);
        }
        const bool recv = (qk_l >> 2) == p;
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            const float v_src = __shfl_sync(0xffffffff, acc[h][0], lane_src);
            if (recv) {
                s_row[h] = v_src;
            }
        }
    }

    float bias = -INFINITY;
    const bool valid = (qk_l < FSS_RC) && (((bits >> qk_l) & 1u) != 0u);
    if (valid) {
        if (tile_nz) {
            bias = __half2float(__ldg(mbase + (int64_t) qb * sm1 + (kv_base + qk_l)));
            if (!isfinite(bias)) {
                bias = -INFINITY;
            }
        } else {
            bias = 0.0f;
        }
    }

#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        const int col = col0 + h;
        const float v = valid ? (s_row[h] * s_qscale[col] + bias) : -INFINITY;
        float mx = v;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        }
        const float m_old = s_m[col];
        const float m_new = fmaxf(m_old, mx);
        float pv    = 0.0f;
        float alpha = 1.0f;
        if (m_new > -INFINITY) {
            pv    = v > -INFINITY ? expf(v - m_new) : 0.0f;
            alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
        }
        float lv = pv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            lv += __shfl_xor_sync(0xffffffff, lv, off);
        }
        if (qk_l < FSS_RC) {
            s_p_h[qk_l][col] = __float2half_rn(pv);
            if (qk_l == 0) {
                s_alpha[col] = alpha;
                s_l[col]     = s_l[col] * alpha + lv;
                s_m[col]     = m_new;
            }
        }
    }
}

template <int C_HALF, int PS>
static __device__ __forceinline__ void fss_seq_pv_half(
        float (&o)[C_HALF][4],
        const half2 (* s_v)[FSS256_D/2],
        const half (* s_p_h)[PS],
        const float * s_alpha,
        const int col_start,
        const int pv_dg,
        const uint16_t pair_bits,
        const int n_slots) {
    if (pair_bits == 0u) {
        return;
    }
    half2 pv_h2[C_HALF][2];
    const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
    for (int h = 0; h < C_HALF; ++h) {
        pv_h2[h][0] = z;
        pv_h2[h][1] = z;
    }
    uint32_t mask = pair_bits;
    while (mask != 0u) {
        const int r = __ffs(mask) - 1;
        mask &= mask - 1u;
        const uint2 v_u2 = *(const uint2 *) (s_v[r] + 2 * pv_dg);
        const half2 v0   = *(const half2 *) &v_u2.x;
        const half2 v1   = *(const half2 *) &v_u2.y;
#pragma unroll
        for (int h = 0; h < C_HALF; h += 2) {
            const half2 p01 = *(const half2 *) (s_p_h[r] + col_start + h);
            const half2 ph0 = __half2half2(__low2half(p01));
            const half2 ph1 = __half2half2(__high2half(p01));
            pv_h2[h + 0][0] = fss_h2_fma(ph0, v0, pv_h2[h + 0][0]);
            pv_h2[h + 0][1] = fss_h2_fma(ph0, v1, pv_h2[h + 0][1]);
            pv_h2[h + 1][0] = fss_h2_fma(ph1, v0, pv_h2[h + 1][0]);
            pv_h2[h + 1][1] = fss_h2_fma(ph1, v1, pv_h2[h + 1][1]);
        }
    }
#pragma unroll
    for (int h = 0; h < C_HALF; ++h) {
        const int slot = col_start + h;
        if (slot < n_slots) {
            const float alpha = s_alpha[slot];
            const float2 f0   = __half22float2(pv_h2[h][0]);
            const float2 f1   = __half22float2(pv_h2[h][1]);
            o[h][0] = fmaf(o[h][0], alpha, f0.x);
            o[h][1] = fmaf(o[h][1], alpha, f0.y);
            o[h][2] = fmaf(o[h][2], alpha, f1.x);
            o[h][3] = fmaf(o[h][3], alpha, f1.y);
        }
    }
}

template <int PS>
static __device__ __forceinline__ void fss_seq_qk_query_gqa3(
        const half2 (&s_k_h2)[FSS_RC][FSS256_D/2],
        half (&s_p_h)[FSS_RC][PS],
        float * s_m,
        float * s_l,
        float * s_alpha,
        const float * s_qscale,
        const float * s_qresc,
        const char * Qbase,
        const int64_t nbq1,
        const int64_t nbq2,
        const half * mbase,
        const int64_t sm1,
        const int kv_base,
        const int qb,
        const uint16_t bits,
        const bool tile_nz,
        const int qk_l) {
    const int col0 = qb * 3;
    if (bits == 0u) {
        if (qk_l < FSS_RC) {
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                s_p_h[qk_l][col0 + h] = __float2half_rn(0.0f);
            }
            if (qk_l == 0) {
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    s_alpha[col0 + h] = 1.0f;
                }
            }
        }
        return;
    }

    const int qk_rx    = (qk_l >> 3) & 3;
    const int lane_src = (qk_l & 3) * 8;
    float bias = -INFINITY;
    const bool valid = (qk_l < FSS_RC) && (((bits >> qk_l) & 1u) != 0u);
    if (valid) {
        if (tile_nz) {
            bias = __half2float(__ldg(mbase + (int64_t) qb * sm1 + (kv_base + qk_l)));
            if (!isfinite(bias)) {
                bias = -INFINITY;
            }
        } else {
            bias = 0.0f;
        }
    }

    // Stream one head at a time from L1/L2 (using precomputed s_qresc/s_qscale) so GQA=3 keeps
    // zero persistent Q registers across the KV loop and stays STACK:0 within 128 regs/thr.
    const char * Qq = Qbase + (int64_t) qb * nbq1;
#pragma unroll 1
    for (int h = 0; h < 3; ++h) {
        const int col = col0 + h;
        const char * Qh = Qq + (int64_t) h * nbq2;
        const float4 qf0 = __ldg((const float4 *) Qh + 2 * qk_l + 0);
        const float4 qf1 = __ldg((const float4 *) Qh + 2 * qk_l + 1);
        half2 qr_h[4];
        fss_pack_q_h2(qr_h, qf0, qf1, s_qresc[col]);

        float s_row = -INFINITY;
#pragma unroll 1
        for (int p = 0; p < FSS_RC / 4; ++p) {
            const uint16_t p_mask = (bits >> (4 * p)) & 0xFu;
            if (p_mask == 0u) {
                continue;
            }
            float acc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rr = 4 * p + (r ^ qk_rx);
                const uint4 kq = *(const uint4 *) (s_k_h2[rr] + 4 * qk_l);
                acc[r] = fss_h2_dot4_f32(qr_h, kq);
            }
            acc[0] += __shfl_xor_sync(0xffffffff, acc[2], 16);
            acc[1] += __shfl_xor_sync(0xffffffff, acc[3], 16);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[1], 8);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 4);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 2);
            acc[0] += __shfl_xor_sync(0xffffffff, acc[0], 1);
            const float v_src = __shfl_sync(0xffffffff, acc[0], lane_src);
            if ((qk_l >> 2) == p) {
                s_row = v_src;
            }
        }

        const float v = valid ? (s_row * s_qscale[col] + bias) : -INFINITY;
        float mx = v;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        }
        const float m_old = s_m[col];
        const float m_new = fmaxf(m_old, mx);
        float pv    = 0.0f;
        float alpha = 1.0f;
        if (m_new > -INFINITY) {
            pv    = v > -INFINITY ? expf(v - m_new) : 0.0f;
            alpha = m_old > -INFINITY ? expf(m_old - m_new) : 0.0f;
        }
        float lv = pv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            lv += __shfl_xor_sync(0xffffffff, lv, off);
        }
        if (qk_l < FSS_RC) {
            s_p_h[qk_l][col] = __float2half_rn(pv);
            if (qk_l == 0) {
                s_alpha[col] = alpha;
                s_l[col]     = s_l[col] * alpha + lv;
                s_m[col]     = m_new;
            }
        }
    }
}

template <int BQ, int GQA, bool kv_same>
__global__ void __launch_bounds__(BQ * 16, BQ == 16 ? 2 : 1)
fattn_sparse_sm60_d256_mq_seq(
        const fattn_sparse_sm60_args a,
        const uint32_t * __restrict__ tile_mask,
        const uint32_t * __restrict__ tile_info,
        const uint16_t * __restrict__ kv_bits,
        const int n_kv,
        const int n_kv_tiles,
        const int n_q_groups,
        const int n_kv_head) {
    static_assert(BQ == 16 || BQ == 32, "BQ must be 16 or 32");
    static_assert(GQA == 2 || GQA == 3, "GQA must be 2 or 3");
    constexpr int NT     = BQ * 16;          // 256 (BQ=16) or 512 (BQ=32)
    constexpr int N_LOAD = (NT == 256) ? 2 : 1;
    constexpr int N_COLS = BQ * GQA;         // 32/48 (BQ=16) or 64/96 (BQ=32)
    constexpr int C_HALF = 2 * GQA;          // 4 (GQA=2) or 6 (GQA=3)
    constexpr int PS     = N_COLS + 8;       // 16-byte aligned row stride in halfs

    __shared__ __align__(16) half2 s_k_h2[FSS_RC][FSS256_D/2];                  // 8 KB
    __shared__ __align__(16) half2 s_v_h2[!kv_same ? FSS_RC : 1][FSS256_D/2];   // 8 KB (!kv_same) or 0.25 KB
    __shared__ __align__(16) half  s_p_h[FSS_RC][PS];                           // 1.28 - 3.33 KB
    __shared__ float s_m[N_COLS];
    __shared__ float s_l[N_COLS];
    __shared__ float s_alpha[N_COLS];
    __shared__ float s_qscale[N_COLS];
    __shared__ float s_qresc[GQA == 3 ? N_COLS : 1];
    __shared__ uint16_t s_kv_bits[2][BQ];

    const int tid     = threadIdx.x;
    const int g       = blockIdx.x;
    const int kvh     = blockIdx.y;
    const int seq     = blockIdx.z / a.n_split;
    const int split   = blockIdx.z - seq * a.n_split;
    const int q0      = g * BQ;
    const int nq_g    = min(BQ, a.n_q - q0);
    const int n_slots = nq_g * GQA;

    const char * Kb    = a.K + (int64_t) seq * a.nbk3 + (int64_t) kvh * a.nbk2;
    const char * Vb    = a.V + (int64_t) seq * a.nbv3 + (int64_t) kvh * a.nbv2;
    const half * mbase = a.mask + (int64_t) seq * a.sm3 + (int64_t) q0 * a.sm1;

    const int64_t grp_base = ((int64_t) seq * n_q_groups + g) * n_kv_tiles;
    const int t0 = split * a.cpb;
    const int t1 = min(t0 + a.cpb, n_kv_tiles);

    if (tid < N_COLS) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const int pv_hg = tid >> 6;  // 0 .. BQ/4 - 1 (4 queries = 2*C_HALF cols per group)
    const int pv_dg = tid & 63;  // 0..63 (4 float dims = 2 half2 dims)
    float o0[C_HALF][4];
    float o1[C_HALF][4];
#pragma unroll
    for (int h = 0; h < C_HALF; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o0[h][i] = 0.0f;
            o1[h][i] = 0.0f;
        }
    }

    const int qk_w = tid >> 5;
    const int qk_l = tid & 31;
    [[maybe_unused]] half2 qr0[GQA == 2 ? GQA : 1][4];
    [[maybe_unused]] half2 qr1[GQA == 2 ? GQA : 1][4];
    {
        const int qb0 = 2 * qk_w;
        const int qb1 = 2 * qk_w + 1;
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            float4 qf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 qf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qb0 < nq_g) {
                const char * Qh = a.Q + (int64_t) seq * a.nbq3 + (int64_t) (q0 + qb0) * a.nbq1 + (int64_t) (kvh * GQA + h) * a.nbq2;
                qf0 = __ldg((const float4 *) Qh + 2 * qk_l + 0);
                qf1 = __ldg((const float4 *) Qh + 2 * qk_l + 1);
            }
            float amax = fss_f4x2_absmax(qf0, qf1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            }
            float q_resc, sc_scale;
            fss_q_scale(amax, a.scale, q_resc, sc_scale);
            if constexpr (GQA == 2) {
                fss_pack_q_h2(qr0[h], qf0, qf1, q_resc);
            }
            if (qk_l == 0) {
                s_qscale[qb0 * GQA + h] = sc_scale;
                if constexpr (GQA == 3) {
                    s_qresc[qb0 * GQA + h] = q_resc;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            float4 qf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 qf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qb1 < nq_g) {
                const char * Qh = a.Q + (int64_t) seq * a.nbq3 + (int64_t) (q0 + qb1) * a.nbq1 + (int64_t) (kvh * GQA + h) * a.nbq2;
                qf0 = __ldg((const float4 *) Qh + 2 * qk_l + 0);
                qf1 = __ldg((const float4 *) Qh + 2 * qk_l + 1);
            }
            float amax = fss_f4x2_absmax(qf0, qf1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            }
            float q_resc, sc_scale;
            fss_q_scale(amax, a.scale, q_resc, sc_scale);
            if constexpr (GQA == 2) {
                fss_pack_q_h2(qr1[h], qf0, qf1, q_resc);
            }
            if (qk_l == 0) {
                s_qscale[qb1 * GQA + h] = sc_scale;
                if constexpr (GQA == 3) {
                    s_qresc[qb1 * GQA + h] = q_resc;
                }
            }
        }
    }

    const half2 (* s_pv)[FSS256_D/2] = kv_same ? s_k_h2 : s_v_h2;
    const int ld_r0 = tid >> 5;
    const int ld_qd = tid & 31;
    int buf = 0;

    for (int t = t0; t < t1; ++t) {
        const uint32_t tm = __ldg(tile_mask + grp_base + t);
        if (tm == 0u) {
            continue;
        }
        const uint32_t tr_nz   = __ldg(tile_info + grp_base + t);
        const uint32_t tr      = tr_nz & 0xFFFFu;
        const bool     tile_nz = (tr_nz & 0x10000u) != 0u;
        const int      kv_base = t * FSS_RC;

#pragma unroll
        for (int i = 0; i < N_LOAD; ++i) {
            const int r = ld_r0 + 8 * i;
            if (((tr >> r) & 1u) != 0u && kv_base + r < n_kv) {
                *(uint4 *) (s_k_h2[r] + 4 * ld_qd) = __ldg((const uint4 *) (Kb + (int64_t) (kv_base + r) * a.nbk1) + ld_qd);
            }
        }
        [[maybe_unused]] uint4 vpre[N_LOAD];
        if constexpr (!kv_same) {
#pragma unroll
            for (int i = 0; i < N_LOAD; ++i) {
                const int r = ld_r0 + 8 * i;
                if (((tr >> r) & 1u) != 0u && kv_base + r < n_kv) {
                    vpre[i] = __ldg((const uint4 *) (Vb + (int64_t) (kv_base + r) * a.nbv1) + ld_qd);
                }
            }
        }
        if (tid < BQ) {
            s_kv_bits[buf][tid] = (tid < nq_g && ((tm >> tid) & 1u) != 0u)
                ? __ldg(kv_bits + (grp_base + t) * BQ + tid)
                : 0u;
        }
        __syncthreads(); // Barrier 1: s_k_h2/s_kv_bits[buf]/s_m/s_l/s_qscale ready; prev PV finished.

        const int qb0 = 2 * qk_w;
        const int qb1 = 2 * qk_w + 1;
        if constexpr (GQA == 2) {
            fss_seq_qk_query<GQA, PS>(s_k_h2, s_p_h, s_m, s_l, s_alpha, s_qscale, qr0, mbase, a.sm1, kv_base, qb0, s_kv_bits[buf][qb0], tile_nz, qk_l);
            fss_seq_qk_query<GQA, PS>(s_k_h2, s_p_h, s_m, s_l, s_alpha, s_qscale, qr1, mbase, a.sm1, kv_base, qb1, s_kv_bits[buf][qb1], tile_nz, qk_l);
        } else {
            const char * Qbase = a.Q + (int64_t) seq * a.nbq3 + (int64_t) q0 * a.nbq1 + (int64_t) (kvh * 3) * a.nbq2;
            fss_seq_qk_query_gqa3<PS>(s_k_h2, s_p_h, s_m, s_l, s_alpha, s_qscale, s_qresc, Qbase, a.nbq1, a.nbq2, mbase, a.sm1, kv_base, qb0, s_kv_bits[buf][qb0], tile_nz, qk_l);
            fss_seq_qk_query_gqa3<PS>(s_k_h2, s_p_h, s_m, s_l, s_alpha, s_qscale, s_qresc, Qbase, a.nbq1, a.nbq2, mbase, a.sm1, kv_base, qb1, s_kv_bits[buf][qb1], tile_nz, qk_l);
        }

        if constexpr (!kv_same) {
#pragma unroll
            for (int i = 0; i < N_LOAD; ++i) {
                const int r = ld_r0 + 8 * i;
                if (((tr >> r) & 1u) != 0u && kv_base + r < n_kv) {
                    *(uint4 *) (s_v_h2[r] + 4 * ld_qd) = vpre[i];
                }
            }
        }
        __syncthreads(); // Barrier 2: s_v_h2/s_p_h/s_alpha ready; QK done reading s_k_h2.

        const int col_start0 = pv_hg * 4 * GQA;
        const int col_start1 = col_start0 + C_HALF;
        const uint16_t pair_bits0 = s_kv_bits[buf][4 * pv_hg + 0] | s_kv_bits[buf][4 * pv_hg + 1];
        const uint16_t pair_bits1 = s_kv_bits[buf][4 * pv_hg + 2] | s_kv_bits[buf][4 * pv_hg + 3];
        fss_seq_pv_half<C_HALF, PS>(o0, s_pv, s_p_h, s_alpha, col_start0, pv_dg, pair_bits0, n_slots);
        fss_seq_pv_half<C_HALF, PS>(o1, s_pv, s_p_h, s_alpha, col_start1, pv_dg, pair_bits1, n_slots);

        if constexpr (kv_same) {
            __syncthreads();
        }
        buf ^= 1;
    }

    const int col_start0 = pv_hg * 4 * GQA;
    const int col_start1 = col_start0 + C_HALF;
    if (a.n_split == 1) {
        __syncthreads(); // Ensure final PV finished reading s_alpha before overwriting with 1/l.
        if (tid < n_slots) {
            const float l = s_l[tid];
            s_alpha[tid] = l > 0.0f ? 1.0f / l : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < C_HALF; ++h) {
            const int slot = col_start0 + h;
            if (slot < n_slots) {
                const float inv = s_alpha[slot];
                const int qb = slot / GQA;
                const int hb = slot - qb * GQA;
                float * oh = a.dst + (((int64_t) seq * a.n_q + q0 + qb) * a.n_head + kvh * GQA + hb) * FSS256_D + 4 * pv_dg;
                *(float4 *) oh = make_float4(o0[h][0] * inv, o0[h][1] * inv, o0[h][2] * inv, o0[h][3] * inv);
            }
        }
#pragma unroll
        for (int h = 0; h < C_HALF; ++h) {
            const int slot = col_start1 + h;
            if (slot < n_slots) {
                const float inv = s_alpha[slot];
                const int qb = slot / GQA;
                const int hb = slot - qb * GQA;
                float * oh = a.dst + (((int64_t) seq * a.n_q + q0 + qb) * a.n_head + kvh * GQA + hb) * FSS256_D + 4 * pv_dg;
                *(float4 *) oh = make_float4(o1[h][0] * inv, o1[h][1] * inv, o1[h][2] * inv, o1[h][3] * inv);
            }
        }
    } else {
        constexpr int ps = N_COLS * FSS256_D + 2 * N_COLS;
        float * pout = a.part + (((((int64_t) seq * n_kv_head + kvh) * n_q_groups + g) * a.n_split) + split) * ps;
#pragma unroll
        for (int h = 0; h < C_HALF; ++h) {
            const int slot = col_start0 + h;
            if (slot < n_slots) {
                *(float4 *) (pout + (int64_t) slot * FSS256_D + 4 * pv_dg) =
                    make_float4(o0[h][0], o0[h][1], o0[h][2], o0[h][3]);
            }
        }
#pragma unroll
        for (int h = 0; h < C_HALF; ++h) {
            const int slot = col_start1 + h;
            if (slot < n_slots) {
                *(float4 *) (pout + (int64_t) slot * FSS256_D + 4 * pv_dg) =
                    make_float4(o1[h][0], o1[h][1], o1[h][2], o1[h][3]);
            }
        }
        if (tid < n_slots) {
            pout[N_COLS * FSS256_D + tid]          = s_m[tid];
            pout[N_COLS * FSS256_D + N_COLS + tid] = s_l[tid];
        }
    }
}

template <int BQ, int GQA>
static __global__ void fattn_sparse_sm60_seq_join(const fattn_sparse_sm60_args a) {
    const int h   = blockIdx.x;
    const int q   = blockIdx.y;
    const int seq = blockIdx.z;
    const int kvh = h / GQA;
    const int hb  = h - kvh * GQA;
    const int g   = q / BQ;
    const int qb  = q - g * BQ;
    const int slot       = qb * GQA + hb;
    const int n_q_groups = (a.n_q + BQ - 1) / BQ;
    const int n_kv_head  = a.n_head / GQA;
    constexpr int N_COLS = BQ * GQA;
    constexpr int ps     = N_COLS * FSS256_D + 2 * N_COLS;

    const float * part = a.part + ((((int64_t) seq * n_kv_head + kvh) * n_q_groups + g) * a.n_split) * ps;
    float m = -INFINITY;
    for (int sp = 0; sp < a.n_split; ++sp) {
        m = fmaxf(m, part[(int64_t) sp * ps + N_COLS * FSS256_D + slot]);
    }
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  l = 0.0f;
    if (m > -INFINITY) {
        for (int sp = 0; sp < a.n_split; ++sp) {
            const float * p = part + (int64_t) sp * ps;
            const float ms  = p[N_COLS * FSS256_D + slot];
            const float w   = ms > -INFINITY ? expf(ms - m) : 0.0f;
            const float4 v  = *(const float4 *) (p + (int64_t) slot * FSS256_D + 4 * threadIdx.x);
            o.x += w * v.x;
            o.y += w * v.y;
            o.z += w * v.z;
            o.w += w * v.w;
            l   += w * p[N_COLS * FSS256_D + N_COLS + slot];
        }
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float * out = a.dst + (((int64_t) seq * a.n_q + q) * a.n_head + h) * FSS256_D;
    *(float4 *) (out + 4 * threadIdx.x) = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
}

static void fss_compact_mask_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * mask, int32_t * indices,
        int32_t * counts, const int n_q, const int n_kv_max, cudaStream_t stream) {
    const int ne30     = (int) mask->ne[0];
    const int n_seq    = (int) mask->ne[3];
    const int n_ranges = (ne30 + FSS_CMP_SPAN - 1)/FSS_CMP_SPAN;
    const int nsm      = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    if (n_ranges == 1 || (int64_t) n_q*n_seq >= 2*nsm) {
        ggml_cuda_flash_attn_ext_compact_mask(mask, indices, counts, n_q, 1, n_kv_max, stream);
        return;
    }
    ggml_cuda_pool_alloc<int32_t> range_counts(ctx.pool(), (size_t) n_seq*n_q*n_ranges);
    const int64_t s31 = mask->nb[1]/sizeof(half);
    const int64_t s33 = mask->nb[3]/sizeof(half);
    const dim3 grid((unsigned) n_ranges, (unsigned) n_q, (unsigned) n_seq);
    fss_compact_mask<false><<<grid, FSS_NT, 0, stream>>>((const half *) mask->data, indices, counts, range_counts.ptr, ne30, n_q, n_ranges, n_kv_max, s31, s33);
    fss_compact_mask<true> <<<grid, FSS_NT, 0, stream>>>((const half *) mask->data, indices, counts, range_counts.ptr, ne30, n_q, n_ranges, n_kv_max, s31, s33);
}

static int fss_env_int(const char * name, const int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

bool ggml_cuda_fattn_sparse_sm60_kv_native(const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (K->type != V->type || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_fattn_sparse_sm60_shall_use(const int cc, const ggml_tensor * dst) {
    static const int enabled = fss_env_int("GGML_CUDA_FA_SPARSE_SM60", 1);
    static const int min_q   = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MIN_Q", 1);
    if (!enabled || min_q <= 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_VOLTA) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const bool direct_topk = ggml_get_op_params_i32(dst, 5) == 1 && dst->src[5] != nullptr;
    if ((!direct_topk && dst->src[5] != nullptr) || mask == nullptr || mask->type != GGML_TYPE_F16) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t D = Q->ne[0];
    if ((D != FSS512_D && D != FSS256_D) || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    if (Q->ne[2] <= 0 || K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    const int64_t gqa = Q->ne[2] / K->ne[2];
    if (D == FSS512_D && gqa % FSS512_HB != 0) {
        return false;
    }
    if (Q->ne[1] < min_q || Q->ne[1] > INT32_MAX || K->ne[1] < 2*(int64_t) n_kv_max || K->ne[1] > INT32_MAX) {
        return false;
    }
    if (direct_topk) {
        const ggml_tensor * tk = dst->src[5];
        if (tk->type != GGML_TYPE_I32 || !ggml_is_contiguous(tk) ||
                tk->ne[0] != n_kv_max || tk->ne[1] != Q->ne[1] || tk->ne[2] != 1 || tk->ne[3] != Q->ne[3]) {
            return false;
        }
    }
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != Q->ne[3] ||
            K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || Q->nb[3] % 16 != 0) {
        return false;
    }
    if (ggml_cuda_fattn_sparse_sm60_kv_native(dst)) {
        return true;
    }
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[0] != ggml_type_size(t->type)) {
            return false;
        }
        if (t->type == GGML_TYPE_F16 && (t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0)) {
            return false;
        }
        if (t->type != GGML_TYPE_F16 && !ggml_is_contiguously_allocated(t) && ggml_get_to_fp16_nc_cuda(t->type) == nullptr) {
            return false;
        }
        if (t->type != GGML_TYPE_F16 && ggml_is_contiguously_allocated(t) && ggml_get_to_fp16_cuda(t->type) == nullptr) {
            return false;
        }
    }
    return true;
}

static void fss_kv_f16(const ggml_tensor * T, const uintptr_t scratch, cudaStream_t stream,
        const char *& data, int64_t & nb1, int64_t & nb2, int64_t & nb3) {
    data = (const char *) T->data;
    nb1  = T->nb[1];
    nb2  = T->nb[2];
    nb3  = T->nb[3];
    if (T->type == GGML_TYPE_F16) {
        return;
    }
    GGML_ASSERT(scratch != 0);
    half * f16 = (half *) scratch;
    const size_t bs = ggml_blck_size(T->type);
    const size_t ts = ggml_type_size(T->type);
    if (ggml_is_contiguously_allocated(T)) {
        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(T->type);
        to_fp16(data, f16, ggml_nelements(T), stream);
        nb1 = nb1*bs*sizeof(half)/ts;
        nb2 = nb2*bs*sizeof(half)/ts;
        nb3 = nb3*bs*sizeof(half)/ts;
    } else {
        to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(T->type);
        to_fp16(data, f16, T->ne[0], T->ne[1], T->ne[2], T->ne[3], nb1/ts, nb2/ts, nb3/ts, stream);
        nb1 = T->ne[0]*sizeof(half);
        nb2 = T->ne[1]*nb1;
        nb3 = T->ne[2]*nb2;
    }
    data = (const char *) f16;
}

template <int D, int HB>
static void fss_launch_d(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const fattn_sparse_sm60_args & a_in,
        const bool q8, const int n_seq, cudaStream_t stream) {
    fattn_sparse_sm60_args a = a_in;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    static const int min_blocks = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MIN_BLOCKS", 2*ggml_cuda_info().devices[ggml_cuda_get_device()].nsm);
    static const int hfma2_env  = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_HFMA2", 1);
    const bool use_hfma2 = hfma2_env != 0 && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610;

    const int     n_hg     = (HB == FSS256_HB4) ? (a.n_head / a.gqa)*((a.gqa + HB - 1)/HB) : (a.n_head/HB);
    const int     n_ch_max = (a.n_kv_max + FSS_RC - 1)/FSS_RC;
    const int64_t n_blocks = (int64_t) a.n_q*n_hg*n_seq;
    a.n_split = (int) std::min<int64_t>(n_ch_max, std::max<int64_t>(1, (min_blocks + n_blocks - 1)/n_blocks));
    a.cpb     = (n_ch_max + a.n_split - 1)/a.n_split;
    a.n_split = (n_ch_max + a.cpb - 1)/a.cpb;
    a.part    = nullptr;

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (a.n_split > 1) {
        a.part = part.alloc((size_t) n_blocks*a.n_split*(HB*D + 2*HB));
    }

    const dim3 grid((unsigned) a.n_q, (unsigned) n_hg, (unsigned) (n_seq*a.n_split));
#define FSS_LAUNCH_KV(KERNEL) \
    do { \
        if (q8) { \
            if (a.kv_same) { \
                KERNEL<GGML_TYPE_Q8_0, true> <<<grid, FSS_NT, 0, stream>>>(a); \
            } else { \
                KERNEL<GGML_TYPE_Q8_0, false><<<grid, FSS_NT, 0, stream>>>(a); \
            } \
        } else { \
            if (a.kv_same) { \
                KERNEL<GGML_TYPE_F16, true>  <<<grid, FSS_NT, 0, stream>>>(a); \
            } else { \
                KERNEL<GGML_TYPE_F16, false> <<<grid, FSS_NT, 0, stream>>>(a); \
            } \
        } \
    } while (0)

    if constexpr (D == FSS256_D) {
        if constexpr (HB == FSS256_HB) {
            if (use_hfma2) {
                FSS_LAUNCH_KV(fattn_sparse_sm60_d256_h2);
            } else {
                FSS_LAUNCH_KV(fattn_sparse_sm60_d256);
            }
        } else if constexpr (HB == FSS256_HB8) {
            if (use_hfma2) {
                FSS_LAUNCH_KV(fattn_sparse_sm60_d256_hb8_h2);
            } else {
                FSS_LAUNCH_KV(fattn_sparse_sm60_d256_hb8);
            }
        } else {
            static_assert(HB == FSS256_HB4, "HB");
            if (use_hfma2) {
                FSS_LAUNCH_KV(fattn_sparse_sm60_d256_hb4_h2);
            } else {
                FSS_LAUNCH_KV(fattn_sparse_sm60_d256_hb4);
            }
        }
    } else {
        FSS_LAUNCH_KV(fattn_sparse_sm60_d512);
    }
#undef FSS_LAUNCH_KV
    if (a.n_split > 1) {
        fattn_sparse_sm60_join<D, HB><<<dim3((unsigned) a.n_head, (unsigned) a.n_q, (unsigned) n_seq), D/4, 0, stream>>>(a);
    }
    GGML_UNUSED(dst);
}

void ggml_cuda_fattn_sparse_sm60(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_ASSERT((uintptr_t) Q->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0);

    cudaStream_t stream = ctx.stream();

    const bool native = ggml_cuda_fattn_sparse_sm60_kv_native(dst);
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, !native, !native);
    const bool V_is_K_view = V == K || (V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs)));

    fattn_sparse_sm60_args a = {};
    if (native) {
        GGML_ASSERT((uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0);
        a.K    = (const char *) K->data;
        a.nbk1 = K->nb[1];
        a.nbk2 = K->nb[2];
        a.nbk3 = K->nb[3];
        a.V    = (const char *) V->data;
        a.nbv1 = V->nb[1];
        a.nbv2 = V->nb[2];
        a.nbv3 = V->nb[3];
    } else {
        fss_kv_f16(K, f16_extra.K, stream, a.K, a.nbk1, a.nbk2, a.nbk3);
        if (V_is_K_view && V->type == K->type && V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && V->nb[3] == K->nb[3]) {
            a.V    = a.K;
            a.nbv1 = a.nbk1;
            a.nbv2 = a.nbk2;
            a.nbv3 = a.nbk3;
        } else {
            fss_kv_f16(V, f16_extra.V, stream, a.V, a.nbv1, a.nbv2, a.nbv3);
        }
    }
    a.kv_same = a.V == a.K && a.nbv1 == a.nbk1 && a.nbv2 == a.nbk2 && a.nbv3 == a.nbk3;
    GGML_ASSERT(a.nbk1 % 16 == 0 && a.nbk2 % 16 == 0 && a.nbk3 % 16 == 0);
    GGML_ASSERT(a.nbv1 % 16 == 0 && a.nbv2 % 16 == 0 && a.nbv3 % 16 == 0);

    a.n_q      = (int) Q->ne[1];
    a.n_head   = (int) Q->ne[2];
    a.n_kv_max = ggml_get_op_params_i32(dst, 4);
    a.gqa      = (int) (Q->ne[2] / K->ne[2]);
    memcpy(&a.scale, (const float *) dst->op_params + 0, sizeof(float));

    const bool q8 = native && K->type == GGML_TYPE_Q8_0;
    const int cc  = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    static const int hfma2_env     = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_HFMA2", 1);
    static const int mq_env        = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MQ", 1);
    static const int mq_seq_env    = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MQ_SEQ32", 0);
    static const int mq_seq_bq_env = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MQ_SEQ_BQ", 0);
    const bool use_hfma2  = hfma2_env != 0 && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610;
    const bool direct_topk = ggml_get_op_params_i32(dst, 5) == 1 && dst->src[5] != nullptr;
    const bool use_mq_seq = !direct_topk && (mq_seq_env != 0) && use_hfma2 && !q8 && (Q->ne[0] == FSS256_D) &&
                            (a.gqa == 2 || a.gqa == 3) && (a.n_q >= 64) && (mask->ne[0] >= 2048) &&
                            (sinks == nullptr) && (a.scale > 0.0f && std::isfinite(a.scale));
    const bool use_mq     = !direct_topk && (Q->ne[0] == FSS256_D) && (a.n_q >= 256) && (a.n_head == a.gqa) &&
                            (a.gqa >= 2 && a.gqa <= 4) && (sinks == nullptr) && use_hfma2 && (mq_env != 0);

    a.Q     = (const char *) Q->data;
    a.nbq1  = Q->nb[1];
    a.nbq2  = Q->nb[2];
    a.nbq3  = Q->nb[3];
    a.mask  = (const half *) mask->data;
    a.sm1   = mask->nb[1]/sizeof(half);
    a.sm3   = mask->nb[3]/sizeof(half);
    a.sinks = sinks ? (const float *) sinks->data : nullptr;
    a.dst   = (float *) dst->data;

    if (use_mq_seq) {
        const int n_seq      = (int) Q->ne[3];
        const int n_kv       = (int) mask->ne[0];
        const int n_kv_tiles = (n_kv + FSS_RC - 1) / FSS_RC;
        const int n_kv_head  = a.n_head / a.gqa;
        const int bq         = (mq_seq_bq_env == 16 || mq_seq_bq_env == 32)
                               ? mq_seq_bq_env
                               : (a.n_q >= 256 ? 32 : 16);
        const int n_q_groups = (a.n_q + bq - 1) / bq;
        const int nsm        = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        const int target_blk = (bq == 32) ? nsm : 2 * nsm;
        const int64_t n_blocks = (int64_t) n_q_groups * n_kv_head * n_seq;
        const int max_split    = std::max(1, std::min(16, n_kv_tiles / 8));
        a.n_split = (int) std::min<int64_t>(max_split, std::max<int64_t>(1, (target_blk + n_blocks - 1) / n_blocks));
        a.cpb     = (n_kv_tiles + a.n_split - 1) / a.n_split;
        a.n_split = (n_kv_tiles + a.cpb - 1) / a.cpb;
        a.part    = nullptr;

        const size_t n_tile_entries = (size_t) n_seq * n_q_groups * n_kv_tiles;
        ggml_cuda_pool_alloc<uint32_t> tile_mask(ctx.pool(), n_tile_entries);
        ggml_cuda_pool_alloc<uint32_t> tile_info(ctx.pool(), n_tile_entries);
        ggml_cuda_pool_alloc<uint16_t> kv_bits(ctx.pool(), n_tile_entries * bq);
        ggml_cuda_pool_alloc<float> part(ctx.pool());
        if (a.n_split > 1) {
            const int n_cols = bq * a.gqa;
            a.part = part.alloc((size_t) n_blocks * a.n_split * (n_cols * FSS256_D + 2 * n_cols));
        }

        const dim3 g_bld((unsigned) n_q_groups, (unsigned) ((n_kv_tiles + FSS_SEQ_TBLK - 1) / FSS_SEQ_TBLK), (unsigned) n_seq);
        const dim3 b_bld(64, 4, 1);
        const dim3 g_attn((unsigned) n_q_groups, (unsigned) n_kv_head, (unsigned) (n_seq * a.n_split));
#define FSS_LAUNCH_MQ_SEQ(BQ_VAL, GQA_VAL) \
        do { \
            fss_build_seq_mask<BQ_VAL><<<g_bld, b_bld, 0, stream>>>( \
                a.mask, tile_mask.ptr, tile_info.ptr, kv_bits.ptr, n_kv, a.n_q, n_kv_tiles, n_q_groups, a.sm1, a.sm3); \
            if (a.kv_same) { \
                fattn_sparse_sm60_d256_mq_seq<BQ_VAL, GQA_VAL, true> <<<g_attn, BQ_VAL * 16, 0, stream>>>( \
                    a, tile_mask.ptr, tile_info.ptr, kv_bits.ptr, n_kv, n_kv_tiles, n_q_groups, n_kv_head); \
            } else { \
                fattn_sparse_sm60_d256_mq_seq<BQ_VAL, GQA_VAL, false><<<g_attn, BQ_VAL * 16, 0, stream>>>( \
                    a, tile_mask.ptr, tile_info.ptr, kv_bits.ptr, n_kv, n_kv_tiles, n_q_groups, n_kv_head); \
            } \
            if (a.n_split > 1) { \
                fattn_sparse_sm60_seq_join<BQ_VAL, GQA_VAL><<<dim3((unsigned) a.n_head, (unsigned) a.n_q, (unsigned) n_seq), FSS256_D / 4, 0, stream>>>(a); \
            } \
        } while (0)
        if (bq == 32) {
            if (a.gqa == 2) {
                FSS_LAUNCH_MQ_SEQ(32, 2);
            } else {
                FSS_LAUNCH_MQ_SEQ(32, 3);
            }
        } else {
            if (a.gqa == 2) {
                FSS_LAUNCH_MQ_SEQ(16, 2);
            } else {
                FSS_LAUNCH_MQ_SEQ(16, 3);
            }
        }
#undef FSS_LAUNCH_MQ_SEQ
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (use_mq) {
        static const bool mq_use_hb8 = []() {
            const char * v = getenv("GGML_CUDA_FA_SPARSE_SM60_MQ_BQ");
            return v != nullptr && atoi(v) == 2;
        }();
        static const int gqa2_hb       = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MQ_GQA2_HB", 16);
        static const int gqa2_fast_env = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_GQA2_FAST", 0);
        static const int mq_bits_env   = fss_env_int("GGML_CUDA_FA_SPARSE_SM60_MQ_BITS", 1);
        const bool use_gqa2_fast = (gqa2_fast_env != 0) && (a.gqa == 2) && (a.n_q >= 256) && (!q8 || a.kv_same);
        const bool use_hb8 = use_gqa2_fast || mq_use_hb8 || (a.gqa == 2 && mask->ne[0] >= 4096 && gqa2_hb == 8);
        const int n_seq = (int) Q->ne[3];
        const int hb    = use_hb8 ? FSS256_HB8 : FSS256_HB;
        const int bq    = hb / a.gqa;
        const int n_groups  = (a.n_q + bq - 1) / bq;
        const int union_cap = (int) std::min<int64_t>(mask->ne[0], (int64_t) bq * a.n_kv_max);
        const int64_t n_lists = (int64_t) n_groups * n_seq;
        ggml_cuda_pool_alloc<int32_t> union_lists(ctx.pool(), n_lists * union_cap + n_lists);
        ggml_cuda_pool_alloc<uint8_t> union_bits(ctx.pool());
        uint8_t * union_bits_ptr = mq_bits_env != 0 ? union_bits.alloc((size_t) (n_lists * union_cap)) : nullptr;
        a.idx    = union_lists.ptr;
        a.counts = union_lists.ptr + n_lists * union_cap;

        int n_kv_scan = (int) mask->ne[0];
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status == cudaStreamCaptureStatusNone) {
            const int hint = ggml_cuda_get_kv_valid_hint();
            if (hint > 0 && hint < n_kv_scan) {
                n_kv_scan = hint;
            }
        } else {
            (void) cudaGetLastError();
        }
        const dim3 g_cmp((unsigned) n_groups, (unsigned) n_seq, 1);
        const dim3 g_attn((unsigned) n_groups, 1, (unsigned) n_seq);
        int32_t * union_counts = union_lists.ptr + n_lists * union_cap;
#define FSS_LAUNCH_MQ_HB(GQA_VAL, HB_VAL) \
        do { \
            fss_compact_mask_union<HB_VAL / GQA_VAL><<<g_cmp, FSS_NT, 0, stream>>>( \
                a.mask, union_lists.ptr, union_bits_ptr, union_counts, n_kv_scan, a.n_q, n_groups, union_cap, a.sm1, a.sm3); \
            if (q8) { \
                if (a.kv_same) { \
                    fattn_sparse_sm60_d256_mq_h2<GGML_TYPE_Q8_0, true,  GQA_VAL, HB_VAL><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap); \
                } else { \
                    fattn_sparse_sm60_d256_mq_h2<GGML_TYPE_Q8_0, false, GQA_VAL, HB_VAL><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap); \
                } \
            } else { \
                if (a.kv_same) { \
                    fattn_sparse_sm60_d256_mq_h2<GGML_TYPE_F16,  true,  GQA_VAL, HB_VAL><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap); \
                } else { \
                    fattn_sparse_sm60_d256_mq_h2<GGML_TYPE_F16,  false, GQA_VAL, HB_VAL><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap); \
                } \
            } \
        } while (0)
        if (use_gqa2_fast) {
            fss_compact_mask_union<4><<<g_cmp, FSS_NT, 0, stream>>>(
                a.mask, union_lists.ptr, union_bits_ptr, union_counts, n_kv_scan, a.n_q, n_groups, union_cap, a.sm1, a.sm3);
            if (q8) {
                fattn_sparse_sm60_d256_mq_gqa2_fast_h2<GGML_TYPE_Q8_0, true><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap);
            } else if (a.kv_same) {
                fattn_sparse_sm60_d256_mq_gqa2_fast_h2<GGML_TYPE_F16,  true><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap);
            } else {
                fattn_sparse_sm60_d256_mq_gqa2_fast_h2<GGML_TYPE_F16,  false><<<g_attn, FSS_NT, 0, stream>>>(a, union_bits_ptr, n_groups, union_cap);
            }
        } else if (use_hb8) {
            if (a.gqa == 2) {
                FSS_LAUNCH_MQ_HB(2, FSS256_HB8);
            } else if (a.gqa == 3) {
                FSS_LAUNCH_MQ_HB(3, FSS256_HB8);
            } else {
                FSS_LAUNCH_MQ_HB(4, FSS256_HB8);
            }
        } else {
            if (a.gqa == 2) {
                FSS_LAUNCH_MQ_HB(2, FSS256_HB);
            } else if (a.gqa == 3) {
                FSS_LAUNCH_MQ_HB(3, FSS256_HB);
            } else {
                FSS_LAUNCH_MQ_HB(4, FSS256_HB);
            }
        }
#undef FSS_LAUNCH_MQ_HB
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    ggml_cuda_pool_alloc<int32_t> lists(ctx.pool());
    if (direct_topk) {
        a.idx    = (const int32_t *) dst->src[5]->data;
        a.counts = nullptr;
    } else {
        const int64_t n_lists = (int64_t) a.n_q*mask->ne[3];
        lists.alloc(n_lists*a.n_kv_max + n_lists);
        a.idx    = lists.ptr;
        a.counts = lists.ptr + n_lists*a.n_kv_max;
        fss_compact_mask_launch(ctx, mask, lists.ptr, lists.ptr + n_lists*a.n_kv_max, a.n_q, a.n_kv_max, stream);
    }

    if (Q->ne[0] == FSS256_D) {
        if (a.gqa % FSS256_HB == 0) {
            fss_launch_d<FSS256_D, FSS256_HB>(ctx, dst, a, q8, (int) Q->ne[3], stream);
        } else if (a.gqa % FSS256_HB8 == 0) {
            fss_launch_d<FSS256_D, FSS256_HB8>(ctx, dst, a, q8, (int) Q->ne[3], stream);
        } else {
            fss_launch_d<FSS256_D, FSS256_HB4>(ctx, dst, a, q8, (int) Q->ne[3], stream);
        }
    } else if (Q->ne[0] == FSS512_D) {
        fss_launch_d<FSS512_D, FSS512_HB>(ctx, dst, a, q8, (int) Q->ne[3], stream);
    } else {
        GGML_ABORT("unsupported head dimension in ggml_cuda_fattn_sparse_sm60");
    }
    CUDA_CHECK(cudaGetLastError());
}
