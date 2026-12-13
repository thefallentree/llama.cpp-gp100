// Fused K-quant (Q4_K / Q5_K / Q6_K) MoE decode engine for sm_60 (GP100).
//
// GP100 has full-rate FP16 HFMA2 (61.5 lane-op/clk/SM, two MACs/inst) and 601 GB/s measured HBM2 bandwidth,
// but no DP4A and quarter-rate I2F/F2F conversions. Under 2x P100 tensor-parallelism (-sm tensor -ts 1,1),
// Qwen4-35B-A3B MoE shapes per GPU are:
//   - gate_exps / up_exps: [K = 2048 (nsuper = 8), M = 256, 256 experts]
//   - down_exps:           [K = 256  (nsuper = 1), M = 2048, 256 experts]
//
// Dispatch & kernel architecture (all 17 kernels <= 64 regs, STACK = 0, 0 extra VRAM via ctx.a16_cache_mem):
//   1. n = 1 gate + up + SwiGLU (fn_moe_kq_up_kernel):
//      dim3(32, 4) = 8 half-warps split K across super-blocks (sblk = hw + 8*it -> 1 pass for K = 2048),
//      writing per-half-warp partials into smem_[g|u][RB][8] (1 final __syncthreads(), RB = 4 -> 512 CTAs =
//      2048 warps across 56 SMs). Cuts n = 1 gate+up+SwiGLU from 41.3/46.1 us to 29.2/36.2 us (-29%/-22%).
//      (For n >= 2 with nsuper > 1, fusion.cu routes homogeneous Q4_K/Q5_K MUL_MAT_ID + GLU to zero-spill
//      mul_mat_vec_q_moe<*, 2, true>, eliminating duplicate Q8_1 quantize + 2nd MMVQ + SwiGLU launches.)
//   2. n = 1..8 nsuper == 1 down_exps (fn_moe_kq_down_ns1_kernel):
//      dim3(32, 2) = 4 independent 16-lane half-warps, SHARED = 0, 0 __syncthreads(), aligned 32-bit +
//      __funnelshift_r Q6_K loads (6 LDG.32 vs 18 LDG.U16/row), 2-row HBM2 load pipelining, and exact FP32
//      (amax, 0.25*sum) activation records: RB = 4 (16 rows/CTA -> 1024 CTAs) at n = 1 (-24%/-25% vs rb5)
//      and RB = 8 (32 rows/CTA -> 1536 CTAs = 3072 warps at n = 3, <= 56 regs vs rb5's REG 100) at n = 2..8.

#include "fn-moe-kq.cuh"
#include "mmid-f16-sm60.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "common.cuh"

#define FN_MOE_KQ_QK      32
#define FN_MOE_KQ_QG       8
#define FN_MOE_KQ_QBLOCK  64

#define FN_MOE_KQ_UP_NW       4   // 4 warps = 128 threads = 8 half-warps splitting K (2048 cols / pass)
#define FN_MOE_KQ_UP_MINB     8   // n = 1: 128 * 8 = 1024 threads/SM -> hard 64-register cap, 0 spills
#define FN_MOE_KQ_UP_DD_MINB  4   // W4-K4 dedup (n = 2..8): 128 * 4 = 512 threads/SM -> 128-reg budget, 2-row lockstep, 0 spills

#define FN_MOE_KQ_DN_NW       2   // 2 independent warps = 64 threads = 4 half-warps, 0 barriers, SHARED = 0
#define FN_MOE_KQ_DN_MINB    16   // n = 1 / ns1: 64 * 16 = 1024 threads/SM -> hard 64-register cap, 0 spills
#define FN_MOE_KQ_DN_DD_MINB  8   // W4-K4 dedup (n = 2..8): 64 * 8 = 512 threads/SM -> 128-reg budget, 2-row hoisted, 0 spills

bool ggml_cuda_fn_moe_kq_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_MOE_KQ") == nullptr || atoi(getenv("GGML_CUDA_FN_MOE_KQ")) != 0;
    return enabled;
}

bool ggml_cuda_fn_moe_kq_dedup_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_MOE_KQ_DEDUP") != nullptr && atoi(getenv("GGML_CUDA_FN_MOE_KQ_DEDUP")) != 0;
    return enabled;
}

bool ggml_cuda_fn_moe_kq_batch_up_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_MOE_KQ_BATCH_UP") != nullptr && atoi(getenv("GGML_CUDA_FN_MOE_KQ_BATCH_UP")) != 0;
    return enabled;
}

static inline bool fn_moe_kq_is_ktype(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static constexpr __host__ __device__ int fn_moe_kq_blk_bytes(const ggml_type t) {
    return t == GGML_TYPE_Q4_K ? (int) sizeof(block_q4_K) :
           t == GGML_TYPE_Q5_K ? (int) sizeof(block_q5_K) : (int) sizeof(block_q6_K);
}

static constexpr __host__ __device__ bool fn_moe_kq_is_k45(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K;
}

// ---- Activation quantization: half2 values + exact FP32 (amax, 0.25 * sum) per 32-element block ----

template <bool vec4>
static __device__ __forceinline__ void fn_moe_kq_quantize_body(
        const float * __restrict__ x, half2 * __restrict__ aq, float2 * __restrict__ ads,
        const int64_t s11, const int64_t s12, const int ne11, const int nblocks) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int G = FN_MOE_KQ_QG;
    constexpr int E = FN_MOE_KQ_QK / G; // 4 elements per lane

    const int tid = blockIdx.x * FN_MOE_KQ_QBLOCK + threadIdx.x;
    const int ib  = tid / G;
    const int l   = tid % G;
    const int r   = blockIdx.y;
    if (ib >= nblocks) {
        return;
    }

    const unsigned int gmask = ((1u << G) - 1u) << ((threadIdx.x & (WARP_SIZE - 1)) & ~(G - 1));
    const int i11 = r % ne11;
    const int i12 = r / ne11;
    const float * xp = x + (size_t) i12 * s12 + (size_t) i11 * s11 + ib * FN_MOE_KQ_QK + l * E;

    float v[E];
    float amax = 0.0f;
    if constexpr (vec4) {
        const float4 t = *((const float4 *) xp);
        v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w;
        amax = fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w)));
    } else {
#pragma unroll
        for (int i = 0; i < E; ++i) {
            v[i] = xp[i];
            amax = fmaxf(amax, fabsf(v[i]));
        }
    }
#pragma unroll
    for (int s = G / 2; s > 0; s >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, s, G));
    }

    const float id = amax > 0.0f ? 1.0f / amax : 0.0f;

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        v[i] *= id;
        sum  += v[i];
    }
#pragma unroll
    for (int s = G / 2; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(gmask, sum, s, G);
    }

    if (l == 0) {
        ads[(size_t) r * nblocks + ib] = make_float2(amax, sum * 0.25f);
    }

    const int off   = l >= (G / 2) ? 1 : 0;
    const int kbase = (E * l - off * 16) / 4;
    half2 * qs = aq + ((size_t) r * nblocks + ib) * (FN_MOE_KQ_QK / 2);
    qs[4 * kbase + 0 + off] = make_half2(__float2half(v[0]), __float2half(v[2]));
    qs[4 * kbase + 2 + off] = make_half2(__float2half(v[1]), __float2half(v[3]));
#else
    GGML_UNUSED_VARS(x, aq, ads, s11, s12, ne11, nblocks);
#endif
}

template <bool vec4>
static __global__ void __launch_bounds__(FN_MOE_KQ_QBLOCK, 1024 / FN_MOE_KQ_QBLOCK)
fn_moe_kq_quantize_mmid(
        const float * __restrict__ x, half2 * __restrict__ aq, float2 * __restrict__ ads,
        const int64_t s11, const int64_t s12, const int ne11, const int nblocks) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    fn_moe_kq_quantize_body<vec4>(x, aq, ads, s11, s12, ne11, nblocks);
#else
    GGML_UNUSED_VARS(x, aq, ads, s11, s12, ne11, nblocks);
    NO_DEVICE_CODE;
#endif
}

// Standalone 1-warp fallback deduplication group builder (used only when topk_moe_f32_gemv_cuda did not already emit
// ctx.w4_moe_groups(), e.g. standalone test-backend-ops or GGML_CUDA_ROUTER_TOPK_FUSED=0). Keeps fn_moe_kq_quantize_mmid
// at its clean 7-arg REG 24..26 fast path.
static __global__ void __launch_bounds__(32, 4)
fn_moe_kq_build_groups_kernel(
        const int32_t * __restrict__ ids, const int n_used, const int nt, const int si1, const int ne02,
        fn_moe_kq_group * __restrict__ groups_out, int32_t * __restrict__ n_groups_out) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int lane   = threadIdx.x;
    const int npairs = n_used * nt;
    const int p0     = lane;
    const int p1     = lane + 32;
    const int e0     = p0 < npairs ? __ldg(ids + (p0 / n_used) * si1 + (p0 % n_used)) : -2;
    const int e1     = p1 < npairs ? __ldg(ids + (p1 / n_used) * si1 + (p1 % n_used)) : -2;
    uint32_t  rem0   = npairs >= 32 ? 0xffffffffu : ((1u << npairs) - 1u);
    uint32_t  rem1   = npairs >  32 ? (npairs == 64 ? 0xffffffffu : ((1u << (npairs - 32)) - 1u)) : 0u;
    int       ng     = 0;
    while (rem0 | rem1) {
        const int first    = rem0 ? (__ffs((int) rem0) - 1) : (32 + __ffs((int) rem1) - 1);
        const int target_e = first < 32 ? __shfl_sync(0xffffffffu, e0, first)
                                        : __shfl_sync(0xffffffffu, e1, first - 32);
        uint32_t m0, m1;
        if (target_e < 0 || target_e >= ne02) {
            m0 = first < 32 ? (1u << first) : 0u;
            m1 = first >= 32 ? (1u << (first - 32)) : 0u;
        } else {
            m0 = __ballot_sync(0xffffffffu, e0 == target_e) & rem0;
            m1 = __ballot_sync(0xffffffffu, e1 == target_e) & rem1;
        }
        uint32_t take0    = 0u;
        uint32_t take1    = 0u;
        uint32_t pairs_lo = 0u;
        uint32_t pairs_hi = 0u;
        int      cnt      = 0;
        uint32_t t0       = m0;
        uint32_t t1       = m1;
        while (t0 && cnt < 8) {
            const int      b   = __ffs((int) t0) - 1;
            const uint32_t lsb = 1u << b;
            take0 |= lsb;
            if (cnt < 4) { pairs_lo |= ((uint32_t) b) << (8 * cnt); }
            else         { pairs_hi |= ((uint32_t) b) << (8 * (cnt - 4)); }
            t0 ^= lsb;
            ++cnt;
        }
        while (t1 && cnt < 8) {
            const int      b   = __ffs((int) t1) - 1;
            const uint32_t lsb = 1u << b;
            take1 |= lsb;
            const uint32_t pid = (uint32_t) (32 + b);
            if (cnt < 4) { pairs_lo |= pid << (8 * cnt); }
            else         { pairs_hi |= pid << (8 * (cnt - 4)); }
            t1 ^= lsb;
            ++cnt;
        }
        rem0 &= ~take0;
        rem1 &= ~take1;
        if (lane == 0) {
            fn_moe_kq_group grp;
            grp.e          = target_e;
            grp.n_m        = (uint32_t) cnt;
            grp.pairs_lo   = pairs_lo;
            grp.pairs_hi   = pairs_hi;
            groups_out[ng] = grp;
        }
        ++ng;
    }
    if (lane == 0) {
        *n_groups_out = ng;
    }
#else
    GGML_UNUSED_VARS(ids, n_used, nt, si1, ne02, groups_out, n_groups_out);
    NO_DEVICE_CODE;
#endif
}

// ---- Device helpers: __ldg activation reads and HFMA2 K-quant super-block decode ----

#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ half2 fn_kq_h2(const uint32_t v) {
    return *(const half2 *) &v;
}

static __device__ __forceinline__ float fn_moe_kq_hw_sum(float v, const unsigned int hw_mask) {
    v += __shfl_xor_sync(hw_mask, v, 8, 16);
    v += __shfl_xor_sync(hw_mask, v, 4, 16);
    v += __shfl_xor_sync(hw_mask, v, 2, 16);
    v += __shfl_xor_sync(hw_mask, v, 1, 16);
    return v;
}

static __device__ __forceinline__ void fn_kq_scale_min_k4(
        const uint32_t s0, const uint32_t s1, const uint32_t s2, const int j, float & sc, float & mn) {
    uint32_t s8, m8;
    if (j < 4) {
        s8 = (s0 >> (8 * j)) & 63u;
        m8 = (s1 >> (8 * j)) & 63u;
    } else {
        const int b = 8 * (j - 4);
        const uint32_t lo = (s2 >> b) & 0xFFu;
        s8 = (lo & 0x0Fu) | (((s0 >> (b + 6)) & 3u) << 4);
        m8 = (lo >>   4)  | (((s1 >> (b + 6)) & 3u) << 4);
    }
    sc = (float) s8;
    mn = (float) m8;
}

template <ggml_type T>
struct fn_kq_raw;

template <>
struct fn_kq_raw<GGML_TYPE_Q4_K> {
    int4  hdr;
    uint2 wq;
};

template <>
struct fn_kq_raw<GGML_TYPE_Q5_K> {
    int4  hdr;
    uint2 wq;
    uint2 wh;
};

template <>
struct fn_kq_raw<GGML_TYPE_Q6_K> {
    uint32_t ql0;
    uint32_t ql1;
    uint32_t qhw;
    uint32_t sc0;
    uint32_t sc1;
    uint16_t d16;
};

template <ggml_type T>
static __device__ __forceinline__ fn_kq_raw<T> fn_kq_load_raw(const char * __restrict__ xblk, const int rem) {
    fn_kq_raw<T> r;
    if constexpr (T == GGML_TYPE_Q4_K) {
        const int c4 = rem >> 2;
        const int q8 = rem & 3;
        r.hdr = *(const int4 *) xblk;
        r.wq  = *(const uint2 *) (xblk + 16 + c4 * 32 + q8 * 8);
    } else if constexpr (T == GGML_TYPE_Q5_K) {
        const int c4 = rem >> 2;
        const int q8 = rem & 3;
        r.hdr = *(const int4 *) xblk;
        r.wh  = *(const uint2 *) (xblk + 16 + q8 * 8);
        r.wq  = *(const uint2 *) (xblk + 48 + c4 * 32 + q8 * 8);
    } else {
        const int n = rem >> 3;
        const int h = (rem >> 2) & 1;
        const int p = rem & 3;
        const int l = 16 * h + 4 * p;
        const uint32_t mis = (uint32_t) ((uintptr_t) xblk) & 2u;
        const uint32_t * pb = (const uint32_t *) (xblk - mis);
        const int i_ql0 = (64 * n + l) >> 2;
        const int i_ql1 = (64 * n + 32 + l) >> 2;
        const int i_qhw = (128 + 32 * n + l) >> 2;
        const int i_sc  = (192 + 8 * n) >> 2;
        if (mis == 0) {
            r.ql0 = pb[i_ql0];
            r.ql1 = pb[i_ql1];
            r.qhw = pb[i_qhw];
            r.sc0 = pb[i_sc];
            r.sc1 = pb[i_sc + 1];
        } else {
            const uint32_t ws0 = pb[i_sc];
            const uint32_t ws1 = pb[i_sc + 1];
            const uint32_t ws2 = pb[i_sc + 2];
            r.ql0 = __funnelshift_r(pb[i_ql0], pb[i_ql0 + 1], 16);
            r.ql1 = __funnelshift_r(pb[i_ql1], pb[i_ql1 + 1], 16);
            r.qhw = __funnelshift_r(pb[i_qhw], pb[i_qhw + 1], 16);
            r.sc0 = __funnelshift_r(ws0, ws1, 16);
            r.sc1 = __funnelshift_r(ws1, ws2, 16);
        }
        r.d16 = *(const uint16_t *) (xblk + 208);
    }
    return r;
}

struct fn_kq_act_k45 {
    half2  aA[4];
    half2  aB[4];
    float2 dsA;
    float2 dsB;
};

struct fn_kq_act_q6k {
    half2 a0A0, a0A1, a0B0, a0B1;
    half2 a1A0, a1A1, a1B0, a1B1;
    float yd0A, yd0B, yd1A, yd1B;
};

static __device__ __forceinline__ fn_kq_act_k45 fn_kq_load_act_k45(
        const half2 * __restrict__ aq_sb, const float2 * __restrict__ ads_sb, const int rem) {
    fn_kq_act_k45 a;
    const int c4 = rem >> 2;
    const int q8 = rem & 3;
    const int jA = 2 * c4;
    const int jB = 2 * c4 + 1;
    const int bs = ((q8 & 1) << 3) | (q8 >> 1);
    const uint32_t * pA = (const uint32_t *) (aq_sb + jA * 16 + bs);
    const uint32_t * pB = (const uint32_t *) (aq_sb + jB * 16 + bs);
    a.aA[0] = fn_kq_h2(__ldg(pA + 0));
    a.aA[1] = fn_kq_h2(__ldg(pA + 2));
    a.aA[2] = fn_kq_h2(__ldg(pA + 4));
    a.aA[3] = fn_kq_h2(__ldg(pA + 6));
    a.aB[0] = fn_kq_h2(__ldg(pB + 0));
    a.aB[1] = fn_kq_h2(__ldg(pB + 2));
    a.aB[2] = fn_kq_h2(__ldg(pB + 4));
    a.aB[3] = fn_kq_h2(__ldg(pB + 6));
    a.dsA   = __ldg(ads_sb + jA);
    a.dsB   = __ldg(ads_sb + jB);
    return a;
}

static __device__ __forceinline__ fn_kq_act_q6k fn_kq_load_act_q6k(
        const half2 * __restrict__ aq_sb, const float2 * __restrict__ ads_sb, const int rem) {
    fn_kq_act_q6k a;
    const int n  = rem >> 3;
    const int h  = (rem >> 2) & 1;
    const int p  = rem & 3;
    const int s0 = 4 * p + h;
    const int s1 = 4 * p + 2 + h;
    const uint32_t * p0A = (const uint32_t *) (aq_sb + (4 * n + 0) * 16);
    const uint32_t * p1A = (const uint32_t *) (aq_sb + (4 * n + 1) * 16);
    const uint32_t * p0B = (const uint32_t *) (aq_sb + (4 * n + 2) * 16);
    const uint32_t * p1B = (const uint32_t *) (aq_sb + (4 * n + 3) * 16);
    a.a0A0 = fn_kq_h2(__ldg(p0A + s0)); a.a0A1 = fn_kq_h2(__ldg(p0A + s1));
    a.a0B0 = fn_kq_h2(__ldg(p0B + s0)); a.a0B1 = fn_kq_h2(__ldg(p0B + s1));
    a.a1A0 = fn_kq_h2(__ldg(p1A + s0)); a.a1A1 = fn_kq_h2(__ldg(p1A + s1));
    a.a1B0 = fn_kq_h2(__ldg(p1B + s0)); a.a1B1 = fn_kq_h2(__ldg(p1B + s1));
    a.yd0A = __ldg(&ads_sb[4 * n + 0].x);
    a.yd1A = __ldg(&ads_sb[4 * n + 1].x);
    a.yd0B = __ldg(&ads_sb[4 * n + 2].x);
    a.yd1B = __ldg(&ads_sb[4 * n + 3].x);
    return a;
}

static __device__ __forceinline__ void fn_kq_q6_decode_pair(
        const uint32_t qlw, const uint32_t qhw, const int g1, const half2 magic,
        half2 & wA0, half2 & wA1, half2 & wB0, half2 & wB1) {
    const uint32_t qhA0 = g1 == 0 ? (qhw << 4) : (qhw << 2);
    const uint32_t qhA1 = g1 == 0 ? (qhw >> 4) : (qhw >> 6);
    const uint32_t qhB0 = g1 == 0 ? qhw        : (qhw >> 2);
    const uint32_t qhB1 = g1 == 0 ? (qhw >> 8) : (qhw >> 10);

    uint32_t tmpA0, tmpA1, tmpB0, tmpB1, uA0, uA1, uB0, uB1;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpA0) : "r"(qlw),       "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpA1) : "r"(qlw >> 8),  "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpB0) : "r"(qlw >> 4),  "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpB1) : "r"(qlw >> 12), "n"(0x000f000f), "n"(0x64006400));

    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uA0) : "r"(qhA0), "n"(0x00300030), "r"(tmpA0));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uA1) : "r"(qhA1), "n"(0x00300030), "r"(tmpA1));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uB0) : "r"(qhB0), "n"(0x00300030), "r"(tmpB0));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uB1) : "r"(qhB1), "n"(0x00300030), "r"(tmpB1));

    wA0 = __hsub2(fn_kq_h2(uA0), magic);
    wA1 = __hsub2(fn_kq_h2(uA1), magic);
    wB0 = __hsub2(fn_kq_h2(uB0), magic);
    wB1 = __hsub2(fn_kq_h2(uB1), magic);
}

static __device__ __forceinline__ float fn_kq_dot_k45(
        const half2 (&wlo)[4], const half2 (&whi)[4],
        const float DA, const float MA, const float DB, const float MB,
        const fn_kq_act_k45 & a) {
    half2 sA = __hmul2(wlo[0], a.aA[0]);
    half2 sB = __hmul2(whi[0], a.aB[0]);
    sA = __hfma2(wlo[1], a.aA[1], sA);
    sB = __hfma2(whi[1], a.aB[1], sB);
    sA = __hfma2(wlo[2], a.aA[2], sA);
    sB = __hfma2(whi[2], a.aB[2], sB);
    sA = __hfma2(wlo[3], a.aA[3], sA);
    sB = __hfma2(whi[3], a.aB[3], sB);
    const float afA = __half2float(__hadd(__low2half(sA), __high2half(sA)));
    const float afB = __half2float(__hadd(__low2half(sB), __high2half(sB)));
    return a.dsA.x * (DA * afA - MA * a.dsA.y) + a.dsB.x * (DB * afB - MB * a.dsB.y);
}

static __device__ __forceinline__ float fn_kq_dot_q6k(
        const half2 w0A0, const half2 w0A1, const half2 w0B0, const half2 w0B1,
        const half2 w1A0, const half2 w1A1, const half2 w1B0, const half2 w1B1,
        const float d0A, const float d0B, const float d1A, const float d1B,
        const fn_kq_act_q6k & a) {
    const half2 s0A = __hfma2(w0A1, a.a0A1, __hmul2(w0A0, a.a0A0));
    const half2 s0B = __hfma2(w0B1, a.a0B1, __hmul2(w0B0, a.a0B0));
    const half2 s1A = __hfma2(w1A1, a.a1A1, __hmul2(w1A0, a.a1A0));
    const half2 s1B = __hfma2(w1B1, a.a1B1, __hmul2(w1B0, a.a1B0));
    const float af0A = __half2float(__hadd(__low2half(s0A), __high2half(s0A)));
    const float af0B = __half2float(__hadd(__low2half(s0B), __high2half(s0B)));
    const float af1A = __half2float(__hadd(__low2half(s1A), __high2half(s1A)));
    const float af1B = __half2float(__hadd(__low2half(s1B), __high2half(s1B)));
    return (a.yd0A * d0A * af0A + a.yd0B * d0B * af0B) + (a.yd1A * d1A * af1A + a.yd1B * d1B * af1B);
}

template <ggml_type T>
static __device__ __forceinline__ void fn_kq_decode_k45(
        const fn_kq_raw<T> & raw, const int rem,
        half2 (&wlo)[4], half2 (&whi)[4], float & DA, float & MA, float & DB, float & MB) {
    const half2 magic_lo = __float2half2_rn(1024.0f);
    const half2 magic_hi = __float2half2_rn(  64.0f);
    const int c4 = rem >> 2;
    const int jA = 2 * c4;
    const int jB = 2 * c4 + 1;

    const float2 dm = __half22float2(fn_kq_h2((uint32_t) raw.hdr.x));
    float scA, mnA, scB, mnB;
    fn_kq_scale_min_k4((uint32_t) raw.hdr.y, (uint32_t) raw.hdr.z, (uint32_t) raw.hdr.w, jA, scA, mnA);
    fn_kq_scale_min_k4((uint32_t) raw.hdr.y, (uint32_t) raw.hdr.z, (uint32_t) raw.hdr.w, jB, scB, mnB);
    DA = dm.x * scA; MA = dm.y * mnA;
    DB = dm.x * scB; MB = dm.y * mnB;

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t w32  = k == 0 ? raw.wq.x : raw.wq.y;
        const uint32_t w32s = w32 >> 8;
        uint32_t t0, t1, t2, t3;
        if constexpr (T == GGML_TYPE_Q5_K) {
            const uint32_t hs = (k == 0 ? raw.wh.x : raw.wh.y) >> (2 * c4);
            uint32_t mA02, mB02, mA13, mB13;
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(mA02) : "r"(hs << 4), "n"(0x00100010), "n"(0x64006400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(mB02) : "r"(hs << 7), "n"(0x01000100), "n"(0x54005400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(mA13) : "r"(hs >> 4), "n"(0x00100010), "n"(0x64006400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(mB13) : "r"(hs >> 1), "n"(0x01000100), "n"(0x54005400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0)   : "r"(w32),     "n"(0x000f000f), "r"(mA02));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1)   : "r"(w32),     "n"(0x00f000f0), "r"(mB02));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t2)   : "r"(w32s),    "n"(0x000f000f), "r"(mA13));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t3)   : "r"(w32s),    "n"(0x00f000f0), "r"(mB13));
        } else {
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(w32),  "n"(0x000f000f), "n"(0x64006400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(w32),  "n"(0x00f000f0), "n"(0x54005400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t2) : "r"(w32s), "n"(0x000f000f), "n"(0x64006400));
            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t3) : "r"(w32s), "n"(0x00f000f0), "n"(0x54005400));
        }
        wlo[2 * k + 0] = __hsub2(fn_kq_h2(t0), magic_lo);
        whi[2 * k + 0] = __hsub2(fn_kq_h2(t1), magic_hi);
        wlo[2 * k + 1] = __hsub2(fn_kq_h2(t2), magic_lo);
        whi[2 * k + 1] = __hsub2(fn_kq_h2(t3), magic_hi);
    }
}

static __device__ __forceinline__ void fn_kq_decode_q6k(
        const fn_kq_raw<GGML_TYPE_Q6_K> & raw, const int rem,
        half2 & w0A0, half2 & w0A1, half2 & w0B0, half2 & w0B1,
        half2 & w1A0, half2 & w1A1, half2 & w1B0, half2 & w1B1,
        float & d0A, float & d0B, float & d1A, float & d1B) {
    const half2 magic = __float2half2_rn(1056.0f);
    const int h   = (rem >> 2) & 1;
    const float d = __half2float(__ushort_as_half(raw.d16));
    const int sh0 = 8 * h;
    const int sh1 = 8 * (2 + h);
    d0A = d * (float) (int8_t) ((raw.sc0 >> sh0) & 0xFFu);
    d0B = d * (float) (int8_t) ((raw.sc1 >> sh0) & 0xFFu);
    d1A = d * (float) (int8_t) ((raw.sc0 >> sh1) & 0xFFu);
    d1B = d * (float) (int8_t) ((raw.sc1 >> sh1) & 0xFFu);
    fn_kq_q6_decode_pair(raw.ql0, raw.qhw, 0, magic, w0A0, w0A1, w0B0, w0B1);
    fn_kq_q6_decode_pair(raw.ql1, raw.qhw, 1, magic, w1A0, w1A1, w1B0, w1B1);
}

template <ggml_type T>
static __device__ __forceinline__ float fn_kq_eval_k45(
        const fn_kq_raw<T> & raw, const int rem, const fn_kq_act_k45 & act) {
    half2 wlo[4], whi[4];
    float DA, MA, DB, MB;
    fn_kq_decode_k45<T>(raw, rem, wlo, whi, DA, MA, DB, MB);
    return fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act);
}

static __device__ __forceinline__ float fn_kq_eval_q6k(
        const fn_kq_raw<GGML_TYPE_Q6_K> & raw, const int rem, const fn_kq_act_q6k & act) {
    half2 w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1;
    float d0A, d0B, d1A, d1B;
    fn_kq_decode_q6k(raw, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
    return fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act);
}

template <ggml_type T, int RB>
static __device__ __forceinline__ void fn_kq_up_one_matrix_n1(
        const char * __restrict__ w_base, const int stride_row, const int rmax,
        const int nsuper, const int rem, const int hw, const unsigned int hw_mask,
        const half2 * __restrict__ aq_col, const float2 * __restrict__ ads_col,
        float (&smem_m)[RB][8]) {
    constexpr int BLK = fn_moe_kq_blk_bytes(T);

    if (hw >= nsuper) {
        if (rem == 0) {
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                smem_m[r][hw] = 0.0f;
            }
        }
        return;
    }

#pragma unroll 1
    for (int it = 0, sblk = hw; sblk < nsuper; ++it, sblk += 8) {
        const char   * w_sb   = w_base  + (size_t) sblk * BLK;
        const half2  * aq_sb  = aq_col  + sblk * 128;
        const float2 * ads_sb = ads_col + sblk * 8;
        if constexpr (fn_moe_kq_is_k45(T)) {
            const fn_kq_act_k45 act = fn_kq_load_act_k45(aq_sb, ads_sb, rem);
#pragma unroll 1
            for (int r = 0; r < RB; ++r) {
                const int ri = r <= rmax ? r : rmax;
                const fn_kq_raw<T> raw = fn_kq_load_raw<T>(w_sb + (size_t) ri * stride_row, rem);
                const float v = fn_moe_kq_hw_sum(fn_kq_eval_k45<T>(raw, rem, act), hw_mask);
                if (rem == 0) {
                    if (it == 0) { smem_m[r][hw] = v; } else { smem_m[r][hw] += v; }
                }
            }
        } else {
            const fn_kq_act_q6k act = fn_kq_load_act_q6k(aq_sb, ads_sb, rem);
#pragma unroll 1
            for (int r = 0; r < RB; ++r) {
                const int ri = r <= rmax ? r : rmax;
                const fn_kq_raw<T> raw = fn_kq_load_raw<T>(w_sb + (size_t) ri * stride_row, rem);
                const float v = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw, rem, act), hw_mask);
                if (rem == 0) {
                    if (it == 0) { smem_m[r][hw] = v; } else { smem_m[r][hw] += v; }
                }
            }
        }
    }
}

static __device__ __forceinline__ int fn_kq_pair_at(const uint32_t pairs_lo, const uint32_t pairs_hi, const int m) {
    const uint32_t w = m < 4 ? pairs_lo : pairs_hi;
    return (int) ((w >> (8 * (m & 3))) & 0xffu);
}

static __device__ __forceinline__ int fn_kq_pair_col(const int p, const int n_used, const int ne11) {
    const int t_out = p / n_used;
    const int s_out = p - t_out * n_used;
    return t_out * ne11 + (ne11 == 1 ? 0 : s_out);
}

// W4-K4: 2-row pipelined matrix helper for fn_moe_kq_up_dedup_kernel (m = 1 hoisted, m = 2 hoisted, m >= 3 L1-cached).
template <ggml_type T, int RB>
static __device__ __forceinline__ void fn_kq_up_dedup_mat_m1(
        const char * __restrict__ w_sb, const int stride_row, const int rmax,
        const int it, const int rem, const int hw, const unsigned int hw_mask,
        const fn_kq_act_k45 & act_k45, const fn_kq_act_q6k & act_q6k,
        float (&smem_m)[RB][8][8]) {
#pragma unroll
    for (int r0 = 0; r0 < RB; r0 += 2) {
        const int ri0 = r0 <= rmax ? r0 : rmax;
        const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
        const fn_kq_raw<T> raw0 = fn_kq_load_raw<T>(w_sb + (size_t) ri0 * stride_row, rem);
        const fn_kq_raw<T> raw1 = fn_kq_load_raw<T>(w_sb + (size_t) ri1 * stride_row, rem);
        float v0, v1;
        if constexpr (fn_moe_kq_is_k45(T)) {
            v0 = fn_moe_kq_hw_sum(fn_kq_eval_k45<T>(raw0, rem, act_k45), hw_mask);
            v1 = fn_moe_kq_hw_sum(fn_kq_eval_k45<T>(raw1, rem, act_k45), hw_mask);
        } else {
            v0 = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw0, rem, act_q6k), hw_mask);
            v1 = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw1, rem, act_q6k), hw_mask);
        }
        if (rem == 0) {
            if (it == 0) { smem_m[r0][0][hw] = v0; smem_m[r0 + 1][0][hw] = v1; }
            else         { smem_m[r0][0][hw] += v0; smem_m[r0 + 1][0][hw] += v1; }
        }
    }
}

template <ggml_type T, int RB>
static __device__ __forceinline__ void fn_kq_up_dedup_mat_m2(
        const char * __restrict__ w_sb, const int stride_row, const int rmax,
        const int it, const int rem, const int hw, const unsigned int hw_mask,
        const fn_kq_act_k45 & a0_k45, const fn_kq_act_k45 & a1_k45,
        const fn_kq_act_q6k & a0_q6k, const fn_kq_act_q6k & a1_q6k,
        float (&smem_m)[RB][8][8]) {
#pragma unroll
    for (int r0 = 0; r0 < RB; r0 += 2) {
        const int ri0 = r0 <= rmax ? r0 : rmax;
        const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
        const fn_kq_raw<T> raw0 = fn_kq_load_raw<T>(w_sb + (size_t) ri0 * stride_row, rem);
        const fn_kq_raw<T> raw1 = fn_kq_load_raw<T>(w_sb + (size_t) ri1 * stride_row, rem);
        float v00, v01, v10, v11;
        if constexpr (fn_moe_kq_is_k45(T)) {
            half2 wlo[4], whi[4];
            float DA, MA, DB, MB;
            fn_kq_decode_k45<T>(raw0, rem, wlo, whi, DA, MA, DB, MB);
            v00 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, a0_k45), hw_mask);
            v01 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, a1_k45), hw_mask);
            fn_kq_decode_k45<T>(raw1, rem, wlo, whi, DA, MA, DB, MB);
            v10 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, a0_k45), hw_mask);
            v11 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, a1_k45), hw_mask);
        } else {
            half2 w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1;
            float d0A, d0B, d1A, d1B;
            fn_kq_decode_q6k(raw0, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
            v00 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, a0_q6k), hw_mask);
            v01 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, a1_q6k), hw_mask);
            fn_kq_decode_q6k(raw1, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
            v10 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, a0_q6k), hw_mask);
            v11 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, a1_q6k), hw_mask);
        }
        if (rem == 0) {
            if (it == 0) {
                smem_m[r0][0][hw] = v00; smem_m[r0][1][hw] = v01;
                smem_m[r0 + 1][0][hw] = v10; smem_m[r0 + 1][1][hw] = v11;
            } else {
                smem_m[r0][0][hw] += v00; smem_m[r0][1][hw] += v01;
                smem_m[r0 + 1][0][hw] += v10; smem_m[r0 + 1][1][hw] += v11;
            }
        }
    }
}

template <ggml_type T, int RB>
static __device__ __forceinline__ void fn_kq_up_dedup_mat_mn(
        const char * __restrict__ w_sb, const int stride_row, const int rmax,
        const int it, const int sblk, const int rem, const int hw, const unsigned int hw_mask,
        const half2 * __restrict__ aq, const float2 * __restrict__ ads,
        const int ne11, const int n_used, const int stride_col_aq, const int stride_col_ads,
        const int n_m, const uint32_t pairs_lo, const uint32_t pairs_hi,
        float (&smem_m)[RB][8][8]) {
#pragma unroll 1
    for (int r0 = 0; r0 < RB; r0 += 2) {
        const int ri0 = r0 <= rmax ? r0 : rmax;
        const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
        const fn_kq_raw<T> raw0 = fn_kq_load_raw<T>(w_sb + (size_t) ri0 * stride_row, rem);
        const fn_kq_raw<T> raw1 = fn_kq_load_raw<T>(w_sb + (size_t) ri1 * stride_row, rem);
        if constexpr (fn_moe_kq_is_k45(T)) {
            half2 wlo[4], whi[4];
            float DA, MA, DB, MB;
            fn_kq_decode_k45<T>(raw0, rem, wlo, whi, DA, MA, DB, MB);
#pragma unroll 1
            for (int m = 0; m < n_m; ++m) {
                const int col = fn_kq_pair_col(fn_kq_pair_at(pairs_lo, pairs_hi, m), n_used, ne11);
                const fn_kq_act_k45 act = fn_kq_load_act_k45(
                    aq + (size_t) col * stride_col_aq + sblk * 128,
                    ads + (size_t) col * stride_col_ads + sblk * 8, rem);
                const float v = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act), hw_mask);
                if (rem == 0) {
                    if (it == 0) { smem_m[r0][m][hw] = v; } else { smem_m[r0][m][hw] += v; }
                }
            }
            fn_kq_decode_k45<T>(raw1, rem, wlo, whi, DA, MA, DB, MB);
#pragma unroll 1
            for (int m = 0; m < n_m; ++m) {
                const int col = fn_kq_pair_col(fn_kq_pair_at(pairs_lo, pairs_hi, m), n_used, ne11);
                const fn_kq_act_k45 act = fn_kq_load_act_k45(
                    aq + (size_t) col * stride_col_aq + sblk * 128,
                    ads + (size_t) col * stride_col_ads + sblk * 8, rem);
                const float v = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act), hw_mask);
                if (rem == 0) {
                    if (it == 0) { smem_m[r0 + 1][m][hw] = v; } else { smem_m[r0 + 1][m][hw] += v; }
                }
            }
        } else {
            half2 w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1;
            float d0A, d0B, d1A, d1B;
            fn_kq_decode_q6k(raw0, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
#pragma unroll 1
            for (int m = 0; m < n_m; ++m) {
                const int col = fn_kq_pair_col(fn_kq_pair_at(pairs_lo, pairs_hi, m), n_used, ne11);
                const fn_kq_act_q6k act = fn_kq_load_act_q6k(
                    aq + (size_t) col * stride_col_aq + sblk * 128,
                    ads + (size_t) col * stride_col_ads + sblk * 8, rem);
                const float v = fn_moe_kq_hw_sum(
                    fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act), hw_mask);
                if (rem == 0) {
                    if (it == 0) { smem_m[r0][m][hw] = v; } else { smem_m[r0][m][hw] += v; }
                }
            }
            fn_kq_decode_q6k(raw1, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
#pragma unroll 1
            for (int m = 0; m < n_m; ++m) {
                const int col = fn_kq_pair_col(fn_kq_pair_at(pairs_lo, pairs_hi, m), n_used, ne11);
                const fn_kq_act_q6k act = fn_kq_load_act_q6k(
                    aq + (size_t) col * stride_col_aq + sblk * 128,
                    ads + (size_t) col * stride_col_ads + sblk * 8, rem);
                const float v = fn_moe_kq_hw_sum(
                    fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act), hw_mask);
                if (rem == 0) {
                    if (it == 0) { smem_m[r0 + 1][m][hw] = v; } else { smem_m[r0 + 1][m][hw] += v; }
                }
            }
        }
    }
}

#endif // defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// ---- Kernel 1: 8-half-warp K-split fused gate + up + SwiGLU for n = 1..8 (1 final barrier, <= 64 regs, STACK = 0) ----
// Block: dim3(32, 4) = 8 half-warps; hw = 0..7 covers K = 2048 (nsuper = 8) in 1 pass across RB = 4 (TG == TU) or 2 rows.
// W5-K1 (GGML_CUDA_FN_MOE_KQ_BATCH_UP=1): generalized to nt = 1..8 via grid.y = n_used * nt (MINB = 8, 1024 thr/SM).

template <ggml_type TG, ggml_type TU, int RB>
static __global__ void __launch_bounds__(WARP_SIZE * FN_MOE_KQ_UP_NW, FN_MOE_KQ_UP_MINB)
fn_moe_kq_up_kernel(
        const char * __restrict__ wg, const char * __restrict__ wu,
        const half2 * __restrict__ aq, const float2 * __restrict__ ads,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nsuper, const int nrows, const int ne02,
        const int64_t nbg1, const int64_t nbg2, const int64_t nbu1, const int64_t nbu2,
        const int ne11, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_chan_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int row0 = blockIdx.x * RB;
    if (row0 >= nrows) {
        return;
    }

    const int p     = blockIdx.y;
    const int t_out = p / n_used;
    const int s_out = p - t_out * n_used;
    const int e     = __ldg(ids + (size_t) t_out * si1 + s_out);
    float * out     = dst + (size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst;
    if (e < 0) {
        if (wy == 0 && lane < RB && row0 + lane < nrows) {
            out[row0 + lane] = 0.0f;
        }
        return;
    }
    if (e >= ne02) {
        return;
    }

    __shared__ float smem_g[RB][8];
    __shared__ float smem_u[RB][8];

    const int hw_in_w = lane >> 4;
    const int hw      = wy * 2 + hw_in_w; // 0..7
    const int rem     = lane & 15;
    const unsigned int hw_mask = 0xffffu << (hw_in_w * 16);
    const int rmax    = nrows - 1 - row0;
    const int col     = t_out * ne11 + (ne11 == 1 ? 0 : s_out);
    const half2  * aq_col  = aq  + (size_t) col * stride_col_aq;
    const float2 * ads_col = ads + (size_t) col * stride_col_ads;

    if constexpr (TG == GGML_TYPE_Q4_K && TU == GGML_TYPE_Q5_K) {
        fn_kq_up_one_matrix_n1<TU, RB>(
            wu + (size_t) e * nbu2 + (size_t) row0 * nbu1, (int) nbu1, rmax, nsuper,
            rem, hw, hw_mask, aq_col, ads_col, smem_u);
        fn_kq_up_one_matrix_n1<TG, RB>(
            wg + (size_t) e * nbg2 + (size_t) row0 * nbg1, (int) nbg1, rmax, nsuper,
            rem, hw, hw_mask, aq_col, ads_col, smem_g);
    } else {
        fn_kq_up_one_matrix_n1<TG, RB>(
            wg + (size_t) e * nbg2 + (size_t) row0 * nbg1, (int) nbg1, rmax, nsuper,
            rem, hw, hw_mask, aq_col, ads_col, smem_g);
        fn_kq_up_one_matrix_n1<TU, RB>(
            wu + (size_t) e * nbu2 + (size_t) row0 * nbu1, (int) nbu1, rmax, nsuper,
            rem, hw, hw_mask, aq_col, ads_col, smem_u);
    }

    __syncthreads();

    const int tid = wy * WARP_SIZE + lane;
    const int r   = tid >> 3; // 0..15
    const int sub = tid & 7;  // 0..7
    if (r < RB) {
        const unsigned int sub_mask = 0xffu << (lane & ~7);
        float vg = smem_g[r][sub];
        float vu = smem_u[r][sub];
        vg += __shfl_xor_sync(sub_mask, vg, 4, 8);
        vu += __shfl_xor_sync(sub_mask, vu, 4, 8);
        vg += __shfl_xor_sync(sub_mask, vg, 2, 8);
        vu += __shfl_xor_sync(sub_mask, vu, 2, 8);
        vg += __shfl_xor_sync(sub_mask, vg, 1, 8);
        vu += __shfl_xor_sync(sub_mask, vu, 1, 8);
        if (sub == 0 && row0 + r < nrows) {
            out[row0 + r] = ggml_cuda_op_silu_single(vg) * vu;
        }
    }
#else
    GGML_UNUSED_VARS(wg, wu, aq, ads, ids, dst, nsuper, nrows, ne02, nbg1, nbg2, nbu1, nbu2,
                     ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// W4-K4: Multi-token (n = 2..8) deduplicated lockstep 2-row-pipelined gate + up + SwiGLU (RB = 4, MINB = 4 -> 128 regs, STACK = 0).
template <ggml_type TG, ggml_type TU, int RB>
static __global__ void __launch_bounds__(WARP_SIZE * FN_MOE_KQ_UP_NW, FN_MOE_KQ_UP_DD_MINB)
fn_moe_kq_up_dedup_kernel(
        const char * __restrict__ wg, const char * __restrict__ wu,
        const half2 * __restrict__ aq, const float2 * __restrict__ ads,
        const fn_moe_kq_group * __restrict__ groups, const int32_t * __restrict__ n_groups_ptr,
        float * __restrict__ dst,
        const int nsuper, const int nrows, const int ne02,
        const int64_t nbg1, const int64_t nbg2, const int64_t nbu1, const int64_t nbu2,
        const int ne11, const int n_used, const int stride_col_aq, const int stride_col_ads,
        const int stride_chan_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static_assert((RB % 2) == 0 && RB <= 4, "RB must be even and <= 4");
    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int row0 = blockIdx.x * RB;
    if (row0 >= nrows) {
        return;
    }

    __shared__ float smem_g[RB][8][8];
    __shared__ float smem_u[RB][8][8];

    const int hw_in_w = lane >> 4;
    const int hw      = wy * 2 + hw_in_w;
    const int rem     = lane & 15;
    const unsigned int hw_mask = 0xffffu << (hw_in_w * 16);
    const int rmax    = nrows - 1 - row0;
    const int ng      = __ldg(n_groups_ptr);

    constexpr int BLKG = fn_moe_kq_blk_bytes(TG);
    constexpr int BLKU = fn_moe_kq_blk_bytes(TU);

    for (int g_idx = (int) blockIdx.y; g_idx < ng; g_idx += (int) gridDim.y) {
        const uint4    gv       = __ldg((const uint4 *) (groups + g_idx));
        const int      e        = (int) gv.x;
        const int      n_m      = (int) gv.y;
        const uint32_t pairs_lo = gv.z;
        const uint32_t pairs_hi = gv.w;
        if (n_m == 0) {
            continue;
        }
        if (e < 0) {
            if (wy == 0 && lane < RB && row0 + lane < nrows) {
                for (int m = 0; m < n_m; ++m) {
                    const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                    const int t_out = p / n_used;
                    const int s_out = p - t_out * n_used;
                    dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + row0 + lane] = 0.0f;
                }
            }
            continue;
        }
        if (e >= ne02) {
            continue;
        }

        const char * wg_base = wg + (size_t) e * nbg2 + (size_t) row0 * nbg1;
        const char * wu_base = wu + (size_t) e * nbu2 + (size_t) row0 * nbu1;

        if (hw >= nsuper) {
            if (rem == 0) {
                for (int r = 0; r < RB; ++r) {
                    for (int m = 0; m < n_m; ++m) {
                        smem_g[r][m][hw] = 0.0f;
                        smem_u[r][m][hw] = 0.0f;
                    }
                }
            }
        } else if (n_m == 1) {
            const int col0 = fn_kq_pair_col((int) (pairs_lo & 0xffu), n_used, ne11);
            const half2 *  aq0  = aq  + (size_t) col0 * stride_col_aq;
            const float2 * ads0 = ads + (size_t) col0 * stride_col_ads;
            constexpr bool same_act = (fn_moe_kq_is_k45(TG) == fn_moe_kq_is_k45(TU));
#pragma unroll 1
            for (int it = 0, sblk = hw; sblk < nsuper; ++it, sblk += 8) {
                if constexpr (same_act) {
                    fn_kq_act_k45 a_k45 = {};
                    fn_kq_act_q6k a_q6k = {};
                    if constexpr (fn_moe_kq_is_k45(TG)) {
                        a_k45 = fn_kq_load_act_k45(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                    } else {
                        a_q6k = fn_kq_load_act_q6k(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                    }
                    fn_kq_up_dedup_mat_m1<TG, RB>(wg_base + (size_t) sblk * BLKG, (int) nbg1, rmax, it, rem, hw, hw_mask, a_k45, a_q6k, smem_g);
                    fn_kq_up_dedup_mat_m1<TU, RB>(wu_base + (size_t) sblk * BLKU, (int) nbu1, rmax, it, rem, hw, hw_mask, a_k45, a_q6k, smem_u);
                } else {
                    {
                        fn_kq_act_k45 a_k45 = {};
                        fn_kq_act_q6k a_q6k = {};
                        if constexpr (fn_moe_kq_is_k45(TG)) {
                            a_k45 = fn_kq_load_act_k45(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                        } else {
                            a_q6k = fn_kq_load_act_q6k(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                        }
                        fn_kq_up_dedup_mat_m1<TG, RB>(wg_base + (size_t) sblk * BLKG, (int) nbg1, rmax, it, rem, hw, hw_mask, a_k45, a_q6k, smem_g);
                    }
                    {
                        fn_kq_act_k45 a_k45 = {};
                        fn_kq_act_q6k a_q6k = {};
                        if constexpr (fn_moe_kq_is_k45(TU)) {
                            a_k45 = fn_kq_load_act_k45(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                        } else {
                            a_q6k = fn_kq_load_act_q6k(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                        }
                        fn_kq_up_dedup_mat_m1<TU, RB>(wu_base + (size_t) sblk * BLKU, (int) nbu1, rmax, it, rem, hw, hw_mask, a_k45, a_q6k, smem_u);
                    }
                }
            }
        } else if (n_m == 2 && (fn_moe_kq_is_k45(TG) == fn_moe_kq_is_k45(TU))) {
            if constexpr (fn_moe_kq_is_k45(TG) == fn_moe_kq_is_k45(TU)) {
                const int col0 = fn_kq_pair_col((int) (pairs_lo & 0xffu), n_used, ne11);
                const int col1 = fn_kq_pair_col((int) ((pairs_lo >> 8) & 0xffu), n_used, ne11);
                const half2 *  aq0  = aq  + (size_t) col0 * stride_col_aq;
                const float2 * ads0 = ads + (size_t) col0 * stride_col_ads;
                const half2 *  aq1  = aq  + (size_t) col1 * stride_col_aq;
                const float2 * ads1 = ads + (size_t) col1 * stride_col_ads;
#pragma unroll 1
                for (int it = 0, sblk = hw; sblk < nsuper; ++it, sblk += 8) {
                    fn_kq_act_k45 a0_k45 = {}, a1_k45 = {};
                    fn_kq_act_q6k a0_q6k = {}, a1_q6k = {};
                    if constexpr (fn_moe_kq_is_k45(TG)) {
                        a0_k45 = fn_kq_load_act_k45(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                        a1_k45 = fn_kq_load_act_k45(aq1 + sblk * 128, ads1 + sblk * 8, rem);
                    } else {
                        a0_q6k = fn_kq_load_act_q6k(aq0 + sblk * 128, ads0 + sblk * 8, rem);
                        a1_q6k = fn_kq_load_act_q6k(aq1 + sblk * 128, ads1 + sblk * 8, rem);
                    }
                    fn_kq_up_dedup_mat_m2<TG, RB>(wg_base + (size_t) sblk * BLKG, (int) nbg1, rmax, it, rem, hw, hw_mask,
                                                  a0_k45, a1_k45, a0_q6k, a1_q6k, smem_g);
                    fn_kq_up_dedup_mat_m2<TU, RB>(wu_base + (size_t) sblk * BLKU, (int) nbu1, rmax, it, rem, hw, hw_mask,
                                                  a0_k45, a1_k45, a0_q6k, a1_q6k, smem_u);
                }
            }
        } else {
#pragma unroll 1
            for (int it = 0, sblk = hw; sblk < nsuper; ++it, sblk += 8) {
                fn_kq_up_dedup_mat_mn<TG, RB>(wg_base + (size_t) sblk * BLKG, (int) nbg1, rmax, it, sblk, rem, hw, hw_mask,
                                              aq, ads, ne11, n_used, stride_col_aq, stride_col_ads, n_m, pairs_lo, pairs_hi, smem_g);
                fn_kq_up_dedup_mat_mn<TU, RB>(wu_base + (size_t) sblk * BLKU, (int) nbu1, rmax, it, sblk, rem, hw, hw_mask,
                                              aq, ads, ne11, n_used, stride_col_aq, stride_col_ads, n_m, pairs_lo, pairs_hi, smem_u);
            }
        }

        __syncthreads();

        const int tid = wy * WARP_SIZE + lane;
        const int grp = tid >> 3; // 0..15
        const int sub = tid & 7;  // 0..7
        const unsigned int sub_mask = 0xffu << (lane & ~7);
        const int total_rm = RB * n_m;
        for (int rm = grp; rm < total_rm; rm += 16) {
            const int r = rm / n_m;
            const int m = rm - r * n_m;
            float vg = smem_g[r][m][sub];
            float vu = smem_u[r][m][sub];
            vg += __shfl_xor_sync(sub_mask, vg, 4, 8);
            vu += __shfl_xor_sync(sub_mask, vu, 4, 8);
            vg += __shfl_xor_sync(sub_mask, vg, 2, 8);
            vu += __shfl_xor_sync(sub_mask, vu, 2, 8);
            vg += __shfl_xor_sync(sub_mask, vg, 1, 8);
            vu += __shfl_xor_sync(sub_mask, vu, 1, 8);
            if (sub == 0 && row0 + r < nrows) {
                const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                const int t_out = p / n_used;
                const int s_out = p - t_out * n_used;
                dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + row0 + r] =
                    ggml_cuda_op_silu_single(vg) * vu;
            }
        }
        if (g_idx + (int) gridDim.y < ng) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(wg, wu, aq, ads, groups, n_groups_ptr, dst, nsuper, nrows, ne02, nbg1, nbg2, nbu1, nbu2,
                     ne11, n_used, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// ---- Kernel 2: Zero-barrier, SHARED = 0 nsuper == 1 MUL_MAT_ID (Qwen4 down_exps, K = 256, n = 1..8) ----
// Block: dim3(32, 2) = 4 independent 16-lane half-warps; RB = 4 at n = 1 (16 rows/CTA), RB = 8 at n >= 2 (32 rows/CTA).

template <ggml_type TD, int RB>
static __global__ void __launch_bounds__(WARP_SIZE * FN_MOE_KQ_DN_NW, FN_MOE_KQ_DN_MINB)
fn_moe_kq_down_ns1_kernel(
        const char * __restrict__ wd,
        const half2 * __restrict__ aq, const float2 * __restrict__ ads,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int ne02,
        const int64_t nbd1, const int64_t nbd2,
        const int ne11, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_chan_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static_assert((RB % 2) == 0 && RB <= 16, "RB must be even and <= 16");

    const int lane      = threadIdx.x;
    const int wy        = threadIdx.y;
    const int hw        = lane >> 4;
    const int rem       = lane & 15;
    const int warp_row0 = (blockIdx.x * FN_MOE_KQ_DN_NW + wy) * (2 * RB);
    if (warp_row0 >= nrows) {
        return;
    }

    const int p     = blockIdx.y;
    const int t_out = p / n_used;
    const int s_out = p - t_out * n_used;
    const int e     = __ldg(ids + (t_out * si1 + s_out));
    float * out     = dst + (size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst;
    if (e < 0) {
        if (lane < 2 * RB && warp_row0 + lane < nrows) {
            out[warp_row0 + lane] = 0.0f;
        }
        return;
    }
    if (e >= ne02) {
        return;
    }

    const int row0 = warp_row0 + hw * RB;
    if (row0 >= nrows) {
        return;
    }

    const unsigned int hw_mask = 0xffffu << (hw * 16);
    const int col    = t_out * ne11 + (ne11 == 1 ? 0 : s_out);
    const int rmax   = nrows - 1 - row0;
    const char * ptr = wd + (size_t) e * nbd2 + (size_t) row0 * nbd1;

    if constexpr (RB <= 4) {
        float sum_r[RB];
        if constexpr (fn_moe_kq_is_k45(TD)) {
            const fn_kq_act_k45 act = fn_kq_load_act_k45(
                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
#pragma unroll
            for (int r0 = 0; r0 < RB; r0 += 2) {
                const int ri0 = r0 <= rmax ? r0 : rmax;
                const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                sum_r[r0]     = fn_kq_eval_k45<TD>(raw0, rem, act);
                sum_r[r0 + 1] = fn_kq_eval_k45<TD>(raw1, rem, act);
            }
        } else {
            const fn_kq_act_q6k act = fn_kq_load_act_q6k(
                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
#pragma unroll
            for (int r0 = 0; r0 < RB; r0 += 2) {
                const int ri0 = r0 <= rmax ? r0 : rmax;
                const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                sum_r[r0]     = fn_kq_eval_q6k(raw0, rem, act);
                sum_r[r0 + 1] = fn_kq_eval_q6k(raw1, rem, act);
            }
        }

#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const float vd = fn_moe_kq_hw_sum(sum_r[r], hw_mask);
            if (rem == r && row0 + r < nrows) {
                out[row0 + r] = vd;
            }
        }
    } else {
        float my_out = 0.0f;
        if constexpr (fn_moe_kq_is_k45(TD)) {
            const fn_kq_act_k45 act = fn_kq_load_act_k45(
                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
#pragma unroll 1
            for (int r0 = 0; r0 < RB; r0 += 2) {
                const int ri0 = r0 <= rmax ? r0 : rmax;
                const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                const float vd0 = fn_moe_kq_hw_sum(fn_kq_eval_k45<TD>(raw0, rem, act), hw_mask);
                const float vd1 = fn_moe_kq_hw_sum(fn_kq_eval_k45<TD>(raw1, rem, act), hw_mask);
                if (rem == r0)     { my_out = vd0; }
                if (rem == r0 + 1) { my_out = vd1; }
            }
        } else {
            const fn_kq_act_q6k act = fn_kq_load_act_q6k(
                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
#pragma unroll 1
            for (int r0 = 0; r0 < RB; r0 += 2) {
                const int ri0 = r0 <= rmax ? r0 : rmax;
                const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                const float vd0 = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw0, rem, act), hw_mask);
                const float vd1 = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw1, rem, act), hw_mask);
                if (rem == r0)     { my_out = vd0; }
                if (rem == r0 + 1) { my_out = vd1; }
            }
        }

        if (rem < RB && row0 + rem < nrows) {
            out[row0 + rem] = my_out;
        }
    }
#else
    GGML_UNUSED_VARS(wd, aq, ads, ids, dst, nrows, ne02, nbd1, nbd2,
                     ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// W4-K4: Multi-token (n = 2..8) zero-barrier, SHARED = 0 nsuper == 1 MUL_MAT_ID with 2-row pipelining,
// RB = 8, MINB = 8 (128 regs/thr), hoisted m = 1/2/3 coalesced stores, and persistent active-group dispatch.
template <ggml_type TD, int RB>
static __global__ void __launch_bounds__(WARP_SIZE * FN_MOE_KQ_DN_NW, FN_MOE_KQ_DN_DD_MINB)
fn_moe_kq_down_dedup_kernel(
        const char * __restrict__ wd,
        const half2 * __restrict__ aq, const float2 * __restrict__ ads,
        const fn_moe_kq_group * __restrict__ groups, const int32_t * __restrict__ n_groups_ptr,
        float * __restrict__ dst,
        const int nrows, const int ne02,
        const int64_t nbd1, const int64_t nbd2,
        const int ne11, const int n_used,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_chan_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static_assert((RB % 2) == 0 && RB <= 8, "RB must be even and <= 8");

    const int lane      = threadIdx.x;
    const int wy        = threadIdx.y;
    const int hw        = lane >> 4;
    const int rem       = lane & 15;
    const int warp_row0 = (blockIdx.x * FN_MOE_KQ_DN_NW + wy) * (2 * RB);
    if (warp_row0 >= nrows) {
        return;
    }

    const int row0 = warp_row0 + hw * RB;
    const unsigned int hw_mask = 0xffffu << (hw * 16);
    const int rmax = nrows - 1 - row0;
    const int ng   = __ldg(n_groups_ptr);

    for (int g_idx = (int) blockIdx.y; g_idx < ng; g_idx += (int) gridDim.y) {
        const uint4    gv       = __ldg((const uint4 *) (groups + g_idx));
        const int      e        = (int) gv.x;
        const int      n_m      = (int) gv.y;
        const uint32_t pairs_lo = gv.z;
        const uint32_t pairs_hi = gv.w;
        if (n_m == 0) {
            continue;
        }
        if (e < 0) {
            if (lane < 2 * RB && warp_row0 + lane < nrows) {
                for (int m = 0; m < n_m; ++m) {
                    const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                    const int t_out = p / n_used;
                    const int s_out = p - t_out * n_used;
                    dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + warp_row0 + lane] = 0.0f;
                }
            }
            continue;
        }
        if (e >= ne02 || row0 >= nrows) {
            continue;
        }

        const char * ptr = wd + (size_t) e * nbd2 + (size_t) row0 * nbd1;

        if (n_m == 1) {
            const int p0    = (int) (pairs_lo & 0xffu);
            const int t0    = p0 / n_used;
            const int s0    = p0 - t0 * n_used;
            const int col0  = t0 * ne11 + (ne11 == 1 ? 0 : s0);
            float *   out0  = dst + (size_t) t0 * stride_col_dst + (size_t) s0 * stride_chan_dst;
            float     my0   = 0.0f;
            if constexpr (fn_moe_kq_is_k45(TD)) {
                const fn_kq_act_k45 act0 = fn_kq_load_act_k45(
                    aq + (size_t) col0 * stride_col_aq, ads + (size_t) col0 * stride_col_ads, rem);
#pragma unroll 1
                for (int r0 = 0; r0 < RB; r0 += 2) {
                    const int ri0 = r0 <= rmax ? r0 : rmax;
                    const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                    const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                    const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                    const float vd0 = fn_moe_kq_hw_sum(fn_kq_eval_k45<TD>(raw0, rem, act0), hw_mask);
                    const float vd1 = fn_moe_kq_hw_sum(fn_kq_eval_k45<TD>(raw1, rem, act0), hw_mask);
                    if (rem == r0)     { my0 = vd0; }
                    if (rem == r0 + 1) { my0 = vd1; }
                }
            } else {
                const fn_kq_act_q6k act0 = fn_kq_load_act_q6k(
                    aq + (size_t) col0 * stride_col_aq, ads + (size_t) col0 * stride_col_ads, rem);
#pragma unroll 1
                for (int r0 = 0; r0 < RB; r0 += 2) {
                    const int ri0 = r0 <= rmax ? r0 : rmax;
                    const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                    const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                    const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                    const float vd0 = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw0, rem, act0), hw_mask);
                    const float vd1 = fn_moe_kq_hw_sum(fn_kq_eval_q6k(raw1, rem, act0), hw_mask);
                    if (rem == r0)     { my0 = vd0; }
                    if (rem == r0 + 1) { my0 = vd1; }
                }
            }
            if (rem < RB && row0 + rem < nrows) {
                out0[row0 + rem] = my0;
            }
        } else if (n_m == 2) {
            const int p0   = (int) (pairs_lo & 0xffu);
            const int p1   = (int) ((pairs_lo >> 8) & 0xffu);
            const int t0   = p0 / n_used, s0 = p0 - t0 * n_used;
            const int t1   = p1 / n_used, s1 = p1 - t1 * n_used;
            const int col0 = t0 * ne11 + (ne11 == 1 ? 0 : s0);
            const int col1 = t1 * ne11 + (ne11 == 1 ? 0 : s1);
            float *   out0 = dst + (size_t) t0 * stride_col_dst + (size_t) s0 * stride_chan_dst;
            float *   out1 = dst + (size_t) t1 * stride_col_dst + (size_t) s1 * stride_chan_dst;
            float     my0  = 0.0f, my1 = 0.0f;
            if constexpr (fn_moe_kq_is_k45(TD)) {
                const fn_kq_act_k45 act0 = fn_kq_load_act_k45(
                    aq + (size_t) col0 * stride_col_aq, ads + (size_t) col0 * stride_col_ads, rem);
                const fn_kq_act_k45 act1 = fn_kq_load_act_k45(
                    aq + (size_t) col1 * stride_col_aq, ads + (size_t) col1 * stride_col_ads, rem);
#pragma unroll 1
                for (int r0 = 0; r0 < RB; r0 += 2) {
                    const int ri0 = r0 <= rmax ? r0 : rmax;
                    const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                    const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                    const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                    half2 wlo[4], whi[4];
                    float DA, MA, DB, MB;
                    fn_kq_decode_k45<TD>(raw0, rem, wlo, whi, DA, MA, DB, MB);
                    const float v00 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act0), hw_mask);
                    const float v01 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act1), hw_mask);
                    fn_kq_decode_k45<TD>(raw1, rem, wlo, whi, DA, MA, DB, MB);
                    const float v10 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act0), hw_mask);
                    const float v11 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act1), hw_mask);
                    if (rem == r0)     { my0 = v00; my1 = v01; }
                    if (rem == r0 + 1) { my0 = v10; my1 = v11; }
                }
            } else {
                const fn_kq_act_q6k act0 = fn_kq_load_act_q6k(
                    aq + (size_t) col0 * stride_col_aq, ads + (size_t) col0 * stride_col_ads, rem);
                const fn_kq_act_q6k act1 = fn_kq_load_act_q6k(
                    aq + (size_t) col1 * stride_col_aq, ads + (size_t) col1 * stride_col_ads, rem);
#pragma unroll 1
                for (int r0 = 0; r0 < RB; r0 += 2) {
                    const int ri0 = r0 <= rmax ? r0 : rmax;
                    const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                    const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                    const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                    half2 w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1;
                    float d0A, d0B, d1A, d1B;
                    fn_kq_decode_q6k(raw0, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
                    const float v00 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act0), hw_mask);
                    const float v01 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act1), hw_mask);
                    fn_kq_decode_q6k(raw1, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
                    const float v10 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act0), hw_mask);
                    const float v11 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act1), hw_mask);
                    if (rem == r0)     { my0 = v00; my1 = v01; }
                    if (rem == r0 + 1) { my0 = v10; my1 = v11; }
                }
            }
            if (rem < RB && row0 + rem < nrows) {
                out0[row0 + rem] = my0;
                out1[row0 + rem] = my1;
            }
        } else if (n_m == 3) {
            const int p0   = (int) (pairs_lo & 0xffu);
            const int p1   = (int) ((pairs_lo >> 8) & 0xffu);
            const int p2   = (int) ((pairs_lo >> 16) & 0xffu);
            const int t0   = p0 / n_used, s0 = p0 - t0 * n_used;
            const int t1   = p1 / n_used, s1 = p1 - t1 * n_used;
            const int t2   = p2 / n_used, s2 = p2 - t2 * n_used;
            const int col0 = t0 * ne11 + (ne11 == 1 ? 0 : s0);
            const int col1 = t1 * ne11 + (ne11 == 1 ? 0 : s1);
            const int col2 = t2 * ne11 + (ne11 == 1 ? 0 : s2);
            float *   out0 = dst + (size_t) t0 * stride_col_dst + (size_t) s0 * stride_chan_dst;
            float *   out1 = dst + (size_t) t1 * stride_col_dst + (size_t) s1 * stride_chan_dst;
            float *   out2 = dst + (size_t) t2 * stride_col_dst + (size_t) s2 * stride_chan_dst;
            float     my0  = 0.0f, my1 = 0.0f, my2 = 0.0f;
            if constexpr (fn_moe_kq_is_k45(TD)) {
                const fn_kq_act_k45 act0 = fn_kq_load_act_k45(
                    aq + (size_t) col0 * stride_col_aq, ads + (size_t) col0 * stride_col_ads, rem);
                const fn_kq_act_k45 act1 = fn_kq_load_act_k45(
                    aq + (size_t) col1 * stride_col_aq, ads + (size_t) col1 * stride_col_ads, rem);
                const fn_kq_act_k45 act2 = fn_kq_load_act_k45(
                    aq + (size_t) col2 * stride_col_aq, ads + (size_t) col2 * stride_col_ads, rem);
#pragma unroll 1
                for (int r0 = 0; r0 < RB; r0 += 2) {
                    const int ri0 = r0 <= rmax ? r0 : rmax;
                    const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                    const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                    const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                    half2 wlo[4], whi[4];
                    float DA, MA, DB, MB;
                    fn_kq_decode_k45<TD>(raw0, rem, wlo, whi, DA, MA, DB, MB);
                    const float v00 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act0), hw_mask);
                    const float v01 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act1), hw_mask);
                    const float v02 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act2), hw_mask);
                    fn_kq_decode_k45<TD>(raw1, rem, wlo, whi, DA, MA, DB, MB);
                    const float v10 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act0), hw_mask);
                    const float v11 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act1), hw_mask);
                    const float v12 = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act2), hw_mask);
                    if (rem == r0)     { my0 = v00; my1 = v01; my2 = v02; }
                    if (rem == r0 + 1) { my0 = v10; my1 = v11; my2 = v12; }
                }
            } else {
                const fn_kq_act_q6k act0 = fn_kq_load_act_q6k(
                    aq + (size_t) col0 * stride_col_aq, ads + (size_t) col0 * stride_col_ads, rem);
                const fn_kq_act_q6k act1 = fn_kq_load_act_q6k(
                    aq + (size_t) col1 * stride_col_aq, ads + (size_t) col1 * stride_col_ads, rem);
                const fn_kq_act_q6k act2 = fn_kq_load_act_q6k(
                    aq + (size_t) col2 * stride_col_aq, ads + (size_t) col2 * stride_col_ads, rem);
#pragma unroll 1
                for (int r0 = 0; r0 < RB; r0 += 2) {
                    const int ri0 = r0 <= rmax ? r0 : rmax;
                    const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                    const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                    const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                    half2 w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1;
                    float d0A, d0B, d1A, d1B;
                    fn_kq_decode_q6k(raw0, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
                    const float v00 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act0), hw_mask);
                    const float v01 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act1), hw_mask);
                    const float v02 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act2), hw_mask);
                    fn_kq_decode_q6k(raw1, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
                    const float v10 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act0), hw_mask);
                    const float v11 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act1), hw_mask);
                    const float v12 = fn_moe_kq_hw_sum(fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act2), hw_mask);
                    if (rem == r0)     { my0 = v00; my1 = v01; my2 = v02; }
                    if (rem == r0 + 1) { my0 = v10; my1 = v11; my2 = v12; }
                }
            }
            if (rem < RB && row0 + rem < nrows) {
                out0[row0 + rem] = my0;
                out1[row0 + rem] = my1;
                out2[row0 + rem] = my2;
            }
        } else {
#pragma unroll 1
            for (int r0 = 0; r0 < RB; r0 += 2) {
                const int ri0 = r0 <= rmax ? r0 : rmax;
                const int ri1 = (r0 + 1) <= rmax ? (r0 + 1) : rmax;
                const fn_kq_raw<TD> raw0 = fn_kq_load_raw<TD>(ptr + (size_t) ri0 * nbd1, rem);
                const fn_kq_raw<TD> raw1 = fn_kq_load_raw<TD>(ptr + (size_t) ri1 * nbd1, rem);
                if constexpr (fn_moe_kq_is_k45(TD)) {
                    half2 wlo[4], whi[4];
                    float DA, MA, DB, MB;
                    fn_kq_decode_k45<TD>(raw0, rem, wlo, whi, DA, MA, DB, MB);
                    if (row0 + r0 < nrows) {
#pragma unroll 1
                        for (int m = 0; m < n_m; ++m) {
                            const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                            const int t_out = p / n_used;
                            const int s_out = p - t_out * n_used;
                            const int col   = t_out * ne11 + (ne11 == 1 ? 0 : s_out);
                            const fn_kq_act_k45 act = fn_kq_load_act_k45(
                                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
                            const float vd = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act), hw_mask);
                            if (rem == 0) {
                                dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + row0 + r0] = vd;
                            }
                        }
                    }
                    fn_kq_decode_k45<TD>(raw1, rem, wlo, whi, DA, MA, DB, MB);
                    if (row0 + r0 + 1 < nrows) {
#pragma unroll 1
                        for (int m = 0; m < n_m; ++m) {
                            const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                            const int t_out = p / n_used;
                            const int s_out = p - t_out * n_used;
                            const int col   = t_out * ne11 + (ne11 == 1 ? 0 : s_out);
                            const fn_kq_act_k45 act = fn_kq_load_act_k45(
                                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
                            const float vd = fn_moe_kq_hw_sum(fn_kq_dot_k45(wlo, whi, DA, MA, DB, MB, act), hw_mask);
                            if (rem == 0) {
                                dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + row0 + r0 + 1] = vd;
                            }
                        }
                    }
                } else {
                    half2 w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1;
                    float d0A, d0B, d1A, d1B;
                    fn_kq_decode_q6k(raw0, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
                    if (row0 + r0 < nrows) {
#pragma unroll 1
                        for (int m = 0; m < n_m; ++m) {
                            const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                            const int t_out = p / n_used;
                            const int s_out = p - t_out * n_used;
                            const int col   = t_out * ne11 + (ne11 == 1 ? 0 : s_out);
                            const fn_kq_act_q6k act = fn_kq_load_act_q6k(
                                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
                            const float vd = fn_moe_kq_hw_sum(
                                fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act), hw_mask);
                            if (rem == 0) {
                                dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + row0 + r0] = vd;
                            }
                        }
                    }
                    fn_kq_decode_q6k(raw1, rem, w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B);
                    if (row0 + r0 + 1 < nrows) {
#pragma unroll 1
                        for (int m = 0; m < n_m; ++m) {
                            const int p     = fn_kq_pair_at(pairs_lo, pairs_hi, m);
                            const int t_out = p / n_used;
                            const int s_out = p - t_out * n_used;
                            const int col   = t_out * ne11 + (ne11 == 1 ? 0 : s_out);
                            const fn_kq_act_q6k act = fn_kq_load_act_q6k(
                                aq + (size_t) col * stride_col_aq, ads + (size_t) col * stride_col_ads, rem);
                            const float vd = fn_moe_kq_hw_sum(
                                fn_kq_dot_q6k(w0A0, w0A1, w0B0, w0B1, w1A0, w1A1, w1B0, w1B1, d0A, d0B, d1A, d1B, act), hw_mask);
                            if (rem == 0) {
                                dst[(size_t) t_out * stride_col_dst + (size_t) s_out * stride_chan_dst + row0 + r0 + 1] = vd;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wd, aq, ads, groups, n_groups_ptr, dst, nrows, ne02, nbd1, nbd2,
                     ne11, n_used, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// ---- Host validation, scratch management, and template dispatch ----

static bool fn_moe_kq_weight_ok(const ggml_tensor * w, const bool check_data) {
    if (!w || !fn_moe_kq_is_ktype(w->type)) {
        return false;
    }
    if (w->ne[0] < 256 || (w->ne[0] % 256) != 0 || w->ne[1] < 1 || w->ne[2] < 1 || w->ne[3] != 1) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type)) {
        return false;
    }
    if (w->type == GGML_TYPE_Q6_K) {
        if ((w->nb[1] % 2) != 0 || (w->nb[2] % 2) != 0) {
            return false;
        }
        if (check_data && w->data != nullptr && (((uintptr_t) w->data) % 4) != 0) {
            return false;
        }
    } else {
        if ((w->nb[1] % 16) != 0 || (w->nb[2] % 16) != 0) {
            return false;
        }
        if (check_data && w->data != nullptr && (((uintptr_t) w->data) % 16) != 0) {
            return false;
        }
    }
    if (check_data && w->buffer != nullptr && w->view_src != nullptr &&
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w->buffer, w)) {
        return false;
    }
    return true;
}

static bool fn_moe_kq_mmid_tensors_ok(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const int device, const bool check_batch) {
    if (!ggml_cuda_fn_moe_kq_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (!src0 || !src1 || !ids || !dst || ggml_cuda_mmid_cold(dst)) {
        return false;
    }
    if (!fn_moe_kq_weight_ok(src0, check_batch)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src1->ne[3] != 1 || dst->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (ids->ne[0] < 1 || (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0])) {
        return false;
    }
    if (src1->ne[2] != ids->ne[1] || dst->ne[0] != src0->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1]) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 || (src1->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (check_batch) {
        const int64_t nt = ids->ne[1];
        if (nt < 1 || nt > MMVQ_MAX_BATCH_SIZE || ids->ne[0] * nt > 65535) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_fn_moe_kq_up_matches(
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu,
        const int device, const bool check_batch) {
    if (!gate || !up || !glu) {
        return false;
    }
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }
    if (ggml_get_src_scale(gate, 0) != nullptr || ggml_get_src_scale(gate, 1) != nullptr ||
            ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(up, 1) != nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (gate->src[1] != up->src[1] || gate->src[2] != up->src[2]) {
        return false;
    }
    if (!ggml_are_same_shape(gate->src[0], up->src[0]) || !ggml_are_same_shape(gate, glu)) {
        return false;
    }
    if (ggml_prec_get_src(gate, 1) != ggml_prec_get_src(up, 1)) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || glu->nb[0] != sizeof(float) ||
            (glu->nb[1] % sizeof(float)) != 0 || (glu->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (check_batch && gate->src[2] != nullptr) {
        const int64_t nt     = gate->src[2]->ne[1];
        const int64_t n_used = gate->src[2]->ne[0];
        if (nt != 1 &&
                !(ggml_cuda_fn_moe_kq_dedup_enabled() && nt >= 2 && nt <= 8 && n_used >= 1 && n_used <= 8) &&
                !(ggml_cuda_fn_moe_kq_batch_up_enabled() && nt >= 2 && nt <= 8)) {
            return false;
        }
    }
    return fn_moe_kq_mmid_tensors_ok(gate->src[0], gate->src[1], gate->src[2], gate, device, check_batch) &&
           fn_moe_kq_mmid_tensors_ok(up->src[0],   up->src[1],   up->src[2],   up,   device, check_batch);
}

bool ggml_cuda_fn_moe_kq_mmid_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst) {
    if (!src0 || src0->ne[0] != 256) {
        return false;
    }
    if (dst && dst->op == GGML_OP_MUL_MAT_ID) {
        if (ggml_get_src_scale(dst, 0) != nullptr || ggml_get_src_scale(dst, 1) != nullptr) {
            return false;
        }
        if (ggml_get_op_params_i32(dst, 1) != GGML_HINT_NONE) {
            return false;
        }
    }
    return fn_moe_kq_mmid_tensors_ok(src0, src1, ids, dst, ggml_cuda_get_device(), /*check_batch =*/ true);
}

static void fn_moe_kq_quantize_src1(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        const ggml_tensor * ids, const int ne02,
        ggml_cuda_pool_alloc<half2> & aq_scoped, ggml_cuda_pool_alloc<float2> & ads_scoped,
        half2 *& aq, float2 *& ads, fn_moe_kq_group *& groups, int32_t *& n_groups,
        int & stride_col_aq, int & stride_col_ads) {
    cudaStream_t stream = ctx.stream();
    const int64_t ne00   = src1->ne[0];
    const int64_t ne11   = src1->ne[1];
    const int64_t ne12   = src1->ne[2];
    const int64_t nrows1 = ne11 * ne12;
    const int     nblocks = (int) (ne00 / FN_MOE_KQ_QK);

    const int  n_used     = ids != nullptr ? (int) ids->ne[0] : 0;
    const int  nt         = ids != nullptr ? (int) ids->ne[1] : 0;
    const int  si1        = ids != nullptr ? (int) (ids->nb[1] / sizeof(int32_t)) : 0;
    const bool use_groups = ids != nullptr && ggml_cuda_fn_moe_kq_dedup_enabled() &&
                            ctx.w3_sync_mem != nullptr &&
                            nt >= 2 && nt <= 8 && n_used >= 1 && n_used <= 8;

    const size_t aq_bytes  = (size_t) nrows1 * nblocks * (FN_MOE_KQ_QK / 2) * sizeof(half2);
    const size_t ads_bytes = (size_t) nrows1 * nblocks * sizeof(float2);
    const size_t total     = aq_bytes + ads_bytes;

    groups   = nullptr;
    n_groups = nullptr;
    const bool cacheable = ctx.a16_cache_stream == nullptr || ctx.a16_cache_stream == stream;
    if (!cacheable) {
        aq  = aq_scoped.alloc(aq_bytes / sizeof(half2));
        ads = ads_scoped.alloc(ads_bytes / sizeof(float2));
    } else {
        ctx.a16_cache_clear();
        if (total > ctx.a16_cache_cap) {
            ctx.retire_mem(ctx.a16_cache_mem, ctx.a16_cache_cap);
            ggml_cuda_set_device(ctx.device);
            const size_t alloc_size = std::max(total, (size_t) (2 * 1024 * 1024));
            CUDA_CHECK(cudaMalloc((void **) &ctx.a16_cache_mem, alloc_size));
            ctx.a16_cache_cap = alloc_size;
        }
        ctx.a16_cache_stream = stream;
        aq  = (half2 *)  ctx.a16_cache_mem;
        ads = (float2 *) (ctx.a16_cache_mem + aq_bytes);
    }

    if (use_groups) {
        groups   = (fn_moe_kq_group *) ctx.w4_moe_groups();
        n_groups = ctx.w4_moe_n_groups();
        const bool cached = ctx.w4_moe_grp_ids_data == ids->data &&
                            ctx.w4_moe_grp_n_used == n_used &&
                            ctx.w4_moe_grp_nt == nt &&
                            ctx.w4_moe_grp_ne02 == ne02 &&
                            ctx.w4_moe_grp_si1 == si1;
        if (!cached) {
            fn_moe_kq_build_groups_kernel<<<1, 32, 0, stream>>>(
                (const int32_t *) ids->data, n_used, nt, si1, ne02, groups, n_groups);
            ctx.w4_moe_grp_ids_data = ids->data;
            ctx.w4_moe_grp_n_used   = n_used;
            ctx.w4_moe_grp_nt       = nt;
            ctx.w4_moe_grp_ne02     = ne02;
            ctx.w4_moe_grp_si1      = si1;
        }
    }

    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int nthreads = nblocks * FN_MOE_KQ_QG;
    const bool vec4 = (s11 % 4) == 0 && (s12 % 4) == 0 && (((uintptr_t) src1->data) % 16) == 0;
    const dim3 grid((nthreads + FN_MOE_KQ_QBLOCK - 1) / FN_MOE_KQ_QBLOCK, (int) nrows1, 1);
    if (vec4) {
        fn_moe_kq_quantize_mmid<true><<<grid, FN_MOE_KQ_QBLOCK, 0, stream>>>(
            (const float *) src1->data, aq, ads, s11, s12, (int) ne11, nblocks);
    } else {
        fn_moe_kq_quantize_mmid<false><<<grid, FN_MOE_KQ_QBLOCK, 0, stream>>>(
            (const float *) src1->data, aq, ads, s11, s12, (int) ne11, nblocks);
    }

    stride_col_aq  = nblocks * (FN_MOE_KQ_QK / 2);
    stride_col_ads = nblocks;
}

static int fn_moe_kq_dedup_grid_y(const int n_used, const int nt) {
    const int npairs = n_used * nt;
    const int cap    = nt <= 3 ? 18 : (nt <= 5 ? 28 : 40);
    return npairs < cap ? npairs : cap;
}

template <ggml_type TG, ggml_type TU>
static void fn_moe_kq_launch_up_pair(
        const ggml_tensor * wg_t, const ggml_tensor * wu_t,
        const half2 * aq, const float2 * ads,
        const fn_moe_kq_group * groups, const int32_t * n_groups,
        const ggml_tensor * ids, ggml_tensor * glu,
        const int ne11, const int stride_col_aq, const int stride_col_ads, cudaStream_t stream) {
    const int     nsuper          = (int) (wg_t->ne[0] / 256);
    const int     nrows           = (int) wg_t->ne[1];
    const int     ne02            = (int) wg_t->ne[2];
    const int     n_used          = (int) ids->ne[0];
    const int     nt              = (int) ids->ne[1];
    const int     si1             = (int) (ids->nb[1] / sizeof(int32_t));
    const int     stride_chan_dst = (int) (glu->nb[1] / sizeof(float));
    const int64_t stride_col_dst  = (int64_t) (glu->nb[2] / sizeof(float));
    const dim3    block(WARP_SIZE, FN_MOE_KQ_UP_NW, 1);

    if (nt == 1 || groups == nullptr || n_groups == nullptr) {
        constexpr int RB = (TG == TU) ? 4 : 2;
        const dim3 grid((nrows + RB - 1) / RB, n_used * nt, 1);
        fn_moe_kq_up_kernel<TG, TU, RB><<<grid, block, 0, stream>>>(
            (const char *) wg_t->data, (const char *) wu_t->data, aq, ads,
            (const int32_t *) ids->data, (float *) glu->data,
            nsuper, nrows, ne02, wg_t->nb[1], wg_t->nb[2], wu_t->nb[1], wu_t->nb[2],
            ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    } else {
        GGML_ASSERT(groups != nullptr && n_groups != nullptr);
        constexpr int RB = (fn_moe_kq_is_k45(TG) == fn_moe_kq_is_k45(TU)) ? 4 : 2;
        const dim3 grid((nrows + RB - 1) / RB, fn_moe_kq_dedup_grid_y(n_used, nt), 1);
        fn_moe_kq_up_dedup_kernel<TG, TU, RB><<<grid, block, 0, stream>>>(
            (const char *) wg_t->data, (const char *) wu_t->data, aq, ads,
            groups, n_groups, (float *) glu->data,
            nsuper, nrows, ne02, wg_t->nb[1], wg_t->nb[2], wu_t->nb[1], wu_t->nb[2],
            ne11, n_used, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    }
}

void ggml_cuda_fn_moe_kq_up(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    const ggml_tensor * wg_t = gate->src[0];
    const ggml_tensor * wu_t = up->src[0];
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];

    ggml_cuda_pool_alloc<half2>  aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<float2> ads_scoped(ctx.pool());
    half2 *           aq       = nullptr;
    float2 *          ads      = nullptr;
    fn_moe_kq_group * groups   = nullptr;
    int32_t *         n_groups = nullptr;
    int stride_col_aq = 0, stride_col_ads = 0;
    fn_moe_kq_quantize_src1(ctx, src1, ids, (int) wg_t->ne[2], aq_scoped, ads_scoped,
                            aq, ads, groups, n_groups, stride_col_aq, stride_col_ads);

    cudaStream_t stream = ctx.stream();
    const int ne11 = (int) src1->ne[1];

#define FN_KQ_UP_DISPATCH_U(TG) \
    switch (wu_t->type) { \
        case GGML_TYPE_Q4_K: fn_moe_kq_launch_up_pair<TG, GGML_TYPE_Q4_K>(wg_t, wu_t, aq, ads, groups, n_groups, ids, glu, ne11, stride_col_aq, stride_col_ads, stream); break; \
        case GGML_TYPE_Q5_K: fn_moe_kq_launch_up_pair<TG, GGML_TYPE_Q5_K>(wg_t, wu_t, aq, ads, groups, n_groups, ids, glu, ne11, stride_col_aq, stride_col_ads, stream); break; \
        case GGML_TYPE_Q6_K: fn_moe_kq_launch_up_pair<TG, GGML_TYPE_Q6_K>(wg_t, wu_t, aq, ads, groups, n_groups, ids, glu, ne11, stride_col_aq, stride_col_ads, stream); break; \
        default: GGML_ABORT("unsupported up type in ggml_cuda_fn_moe_kq_up"); \
    }

    switch (wg_t->type) {
        case GGML_TYPE_Q4_K: FN_KQ_UP_DISPATCH_U(GGML_TYPE_Q4_K); break;
        case GGML_TYPE_Q5_K: FN_KQ_UP_DISPATCH_U(GGML_TYPE_Q5_K); break;
        case GGML_TYPE_Q6_K: FN_KQ_UP_DISPATCH_U(GGML_TYPE_Q6_K); break;
        default: GGML_ABORT("unsupported gate type in ggml_cuda_fn_moe_kq_up");
    }
#undef FN_KQ_UP_DISPATCH_U

    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type TD>
static void fn_moe_kq_launch_down(
        const ggml_tensor * src0, const half2 * aq, const float2 * ads,
        const fn_moe_kq_group * groups, const int32_t * n_groups,
        const ggml_tensor * ids, ggml_tensor * dst,
        const int ne11, const int stride_col_aq, const int stride_col_ads, cudaStream_t stream) {
    GGML_ASSERT(src0->ne[0] == 256);
    const int     nrows           = (int) src0->ne[1];
    const int     ne02            = (int) src0->ne[2];
    const int     n_used          = (int) ids->ne[0];
    const int     nt              = (int) ids->ne[1];
    const int     npairs          = n_used * nt;
    const int     si1             = (int) (ids->nb[1] / sizeof(int32_t));
    const int     stride_chan_dst = (int) (dst->nb[1] / sizeof(float));
    const int64_t stride_col_dst  = (int64_t) (dst->nb[2] / sizeof(float));
    const dim3    block(WARP_SIZE, FN_MOE_KQ_DN_NW, 1);

    if (nt == 1) {
        constexpr int RB = 4; // 16 rows/CTA -> 1024 CTAs (2048 warps) for M = 2048 at n = 1
        const dim3 grid((nrows + 4 * RB - 1) / (4 * RB), npairs, 1);
        fn_moe_kq_down_ns1_kernel<TD, RB><<<grid, block, 0, stream>>>(
            (const char *) src0->data, aq, ads, (const int32_t *) ids->data, (float *) dst->data,
            nrows, ne02, src0->nb[1], src0->nb[2],
            ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    } else if (groups != nullptr && n_groups != nullptr) {
        constexpr int RB = 8; // W4-K4: 32 rows/CTA, 2-row pipelined, hoisted m=1/2/3 coalesced stores
        const dim3 grid((nrows + 4 * RB - 1) / (4 * RB), fn_moe_kq_dedup_grid_y(n_used, nt), 1);
        fn_moe_kq_down_dedup_kernel<TD, RB><<<grid, block, 0, stream>>>(
            (const char *) src0->data, aq, ads, groups, n_groups, (float *) dst->data,
            nrows, ne02, src0->nb[1], src0->nb[2],
            ne11, n_used, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    } else {
        constexpr int RB = 8; // 32 rows/CTA fallback when GGML_CUDA_FN_MOE_KQ_DEDUP=0 or n_used > 8
        const dim3 grid((nrows + 4 * RB - 1) / (4 * RB), npairs, 1);
        fn_moe_kq_down_ns1_kernel<TD, RB><<<grid, block, 0, stream>>>(
            (const char *) src0->data, aq, ads, (const int32_t *) ids->data, (float *) dst->data,
            nrows, ne02, src0->nb[1], src0->nb[2],
            ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_chan_dst, stride_col_dst);
    }
}

void ggml_cuda_fn_moe_kq_mmid(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    ggml_cuda_pool_alloc<half2>  aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<float2> ads_scoped(ctx.pool());
    half2 *           aq       = nullptr;
    float2 *          ads      = nullptr;
    fn_moe_kq_group * groups   = nullptr;
    int32_t *         n_groups = nullptr;
    int stride_col_aq = 0, stride_col_ads = 0;
    fn_moe_kq_quantize_src1(ctx, src1, ids, (int) src0->ne[2], aq_scoped, ads_scoped,
                            aq, ads, groups, n_groups, stride_col_aq, stride_col_ads);

    cudaStream_t stream = ctx.stream();
    const int ne11 = (int) src1->ne[1];

    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            fn_moe_kq_launch_down<GGML_TYPE_Q4_K>(src0, aq, ads, groups, n_groups, ids, dst, ne11, stride_col_aq, stride_col_ads, stream);
            break;
        case GGML_TYPE_Q5_K:
            fn_moe_kq_launch_down<GGML_TYPE_Q5_K>(src0, aq, ads, groups, n_groups, ids, dst, ne11, stride_col_aq, stride_col_ads, stream);
            break;
        case GGML_TYPE_Q6_K:
            fn_moe_kq_launch_down<GGML_TYPE_Q6_K>(src0, aq, ads, groups, n_groups, ids, dst, ne11, stride_col_aq, stride_col_ads, stream);
            break;
        default:
            GGML_ABORT("unsupported weight type in ggml_cuda_fn_moe_kq_mmid");
    }

    CUDA_CHECK(cudaGetLastError());
}
