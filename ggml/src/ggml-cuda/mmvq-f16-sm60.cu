// Q8_0 mat-vec specialised for sm_60 (GP100), built on HFMA2.
//
// GP100 has no DP4A, so the generic mmvq path emulates the 4x int8 dot product with a chain of
// PTX vmad.  Measured instruction throughput on this card:
//     VMAD  = 32   lane-op/clk/SM (half rate)
//     HFMA2 = 61.5 lane-op/clk/SM (full rate, two MACs per instruction)
//     LOP3  = full rate;  I2F / F2F = 1/4 rate
// Per issue slot that makes HFMA2 worth ~4x VMAD in MACs.
//
// Activations are quantized once per call to half2 pairs plus per-block (scale, sum) metadata in
// pool storage (`ctx.pool()`).  Adding persistent `a16_cache_*` fields to `ggml_backend_cuda_context`
// lets sibling projections (e.g. gate + up, Q/K/V) skip the quantize launch.

#include "mmvq-f16-sm60.cuh"
#include "common-reduce.cuh"
#include "topk-moe.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

#define A16_QK     32 // elements per block
#define A16_NWARPS  4
#define A16_QG      8 // lanes cooperating on one block in the quantize kernel
#define A16_QBLOCK 128 // ... and its block size

// Quantize the f32 activations.  A16_QG lanes cooperate on one block of A16_QK elements.
//
// G = 8 is optimal on GP100: elements 4k..4k+3 and 4k+16..4k+19 each fall inside a single lane,
// so the output permutation below stays lane-local and needs no shuffle.  Splitting across G lanes
// breaks the 32-step max/sum dependency chain while keeping register count low (STACK=0).
template <bool vec4, int G, int E>
static __device__ __forceinline__ void quantize_a16_block(
        const float * __restrict__ xp, half2 * __restrict__ aq_row, half2 * __restrict__ ads_row,
        const int ib, const int l, const unsigned int gmask) {
#if defined(FP16_AVAILABLE)
    float v[E];
    float amax = 0.0f;
    if constexpr (vec4) {
#pragma unroll
        for (int i = 0; i < E/4; ++i) {
            const float4 t = ((const float4 *) xp)[i];
            v[4*i + 0] = t.x; v[4*i + 1] = t.y; v[4*i + 2] = t.z; v[4*i + 3] = t.w;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
    } else {
#pragma unroll
        for (int i = 0; i < E; ++i) {
            v[i] = xp[i];
            amax = fmaxf(amax, fabsf(v[i]));
        }
    }
    if constexpr (G == 8 && E == 4) {
        ggml_cuda_a16_quantize_reg4(v[0], v[1], v[2], v[3], aq_row, ads_row, ib, l, gmask);
        return;
    }
#pragma unroll
    for (int s = G/2; s > 0; s >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, s, G));
    }

    const float id = amax > 0.0f ? 1.0f/amax : 0.0f;

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        v[i] *= id;
        sum  += v[i];
    }
#pragma unroll
    for (int s = G/2; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(gmask, sum, s, G);
    }

    if (l == 0) {
        ads_row[ib] = make_half2(__float2half(amax), __float2half(sum));
    }

    // Lanes holding elements 0..15 write outputs 4k+0 / 4k+2; those holding 16..31 write 4k+1 / 4k+3.
    const int off   = l >= G/2 ? 1 : 0;
    const int kbase = (E*l - off*16)/4;

    half2 * qs = aq_row + ib*(A16_QK/2);
#pragma unroll
    for (int e = 0; e < E/4; ++e) {
        const int k = kbase + e;
        qs[4*k + 0 + off] = make_half2(__float2half(v[4*e + 0]), __float2half(v[4*e + 2]));
        qs[4*k + 2 + off] = make_half2(__float2half(v[4*e + 1]), __float2half(v[4*e + 3]));
    }
#else
    GGML_UNUSED_VARS(xp, aq_row, ads_row, ib, l, gmask);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <bool vec4>
static __global__ void quantize_a16(
        const float * __restrict__ x, half2 * __restrict__ aq, half2 * __restrict__ ads,
        const int64_t s01, const int nblocks) {

    constexpr int G = A16_QG;       // lanes per block
    constexpr int E = A16_QK/G;     // elements per lane

    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    const int ib  = tid/G;          // block index within the row
    const int l   = tid % G;        // lane within the block
    const int row = blockIdx.y;
    if (ib >= nblocks) {
        return;
    }

    // ib is shared by all G lanes, so the tail drops out G lanes at a time.  G divides 32 and the
    // block size is a multiple of 32, so a segment never straddles a warp and shuffle partners are
    // always live.
    const unsigned int gmask = ((1u << G) - 1) << ((threadIdx.x & (WARP_SIZE - 1)) & ~(G - 1));
    const float * xp = x + (size_t) row*s01 + ib*A16_QK + l*E;
    quantize_a16_block<vec4, G, E>(
        xp, aq + (size_t) row*nblocks*(A16_QK/2), ads + (size_t) row*nblocks, ib, l, gmask);
}

template <bool vec4>
[[maybe_unused]] static __global__ void quantize_a16_mmid(
        const float * __restrict__ x, half2 * __restrict__ aq, half2 * __restrict__ ads,
        const int64_t s11, const int64_t s12, const int ne11, const int nblocks) {

    constexpr int G = A16_QG;
    constexpr int E = A16_QK/G;

    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    const int ib  = tid/G;
    const int l   = tid % G;
    const int r   = blockIdx.y;
    if (ib >= nblocks) {
        return;
    }

    const unsigned int gmask = ((1u << G) - 1) << ((threadIdx.x & (WARP_SIZE - 1)) & ~(G - 1));
    const int i11 = r % ne11;
    const int i12 = r / ne11;
    const float * xp = x + (size_t) i12*s12 + (size_t) i11*s11 + ib*A16_QK + l*E;
    quantize_a16_block<vec4, G, E>(
        xp, aq + (size_t) r*nblocks*(A16_QK/2), ads + (size_t) r*nblocks, ib, l, gmask);
}

// Warp count: the K loop runs 2*nblocks iterations shared across the block, so a wide grid
// wants fewer warps (less cross-warp reduction) and a narrow one wants more (to fill the SM).
// The thresholds below are measured on a P100; they only affect scheduling, never arithmetic.
static int a16_pick_nwarps(const int nblocks, const int nblocks_grid) {
    int nw = nblocks_grid < 64 ? A16_NWARPS : 2;
    while (nw > 1 && 2*nblocks < WARP_SIZE*nw) {
        nw /= 2;
    }
    return nw;
}

static __device__ __forceinline__ half a16_u16_to_half(const uint16_t bits) {
    half h;
    memcpy(&h, &bits, sizeof(h));
    return h;
}

static bool a16_nw1_enabled() {
    static const bool enabled = getenv("GGML_CUDA_MMVQ_A16_NW1") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_A16_NW1")) != 0;
    return enabled;
}

// default 0 (nw=1 for nrows<=3072); 0=nw1, 1=old auto (<=512:4, <=1024:2), 2=nw2, 4=nw4
static int a16_q5_nw_mode() {
    static const int mode = []() {
        const char * env = getenv("GGML_CUDA_MMVQ_A16_Q5_NW");
        return env == nullptr ? 0 : atoi(env);
    }();
    return mode;
}

static bool a16_q4_rb4_large_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_Q4_RB4_LARGE") != nullptr &&
        atoi(getenv("GGML_CUDA_A16_Q4_RB4_LARGE")) != 0;
    return enabled;
}

static bool a16_q4_relu_sqr_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_Q4_RELU_SQR") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_Q4_RELU_SQR")) != 0;
    return enabled;
}

static bool a16_q5_relu_sqr_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_Q5_RELU_SQR") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_Q5_RELU_SQR")) != 0;
    return enabled;
}

static bool a16_q5_inline_x_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_Q5_INLINE_X") != nullptr &&
        atoi(getenv("GGML_CUDA_A16_Q5_INLINE_X")) != 0;
    return enabled;
}

static bool a16_q5_subwarp_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_Q5_SUBWARP") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_Q5_SUBWARP")) != 0;
    return enabled;
}

static bool a16_q8_sm60_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_Q8_SM60") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_Q8_SM60")) != 0;
    return enabled;
}

static bool f16_multi_sm60_enabled() {
    static const bool enabled = getenv("GGML_CUDA_MULTI_MM_F16_SM60") != nullptr &&
        atoi(getenv("GGML_CUDA_MULTI_MM_F16_SM60")) != 0;
    return enabled;
}

static bool a16_q5_concat_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_Q5_CONCAT") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_Q5_CONCAT")) != 0;
    return enabled;
}

static bool a16_cache_env_enabled() {
    static const bool enabled = getenv("GGML_CUDA_MMVQ_A16_CACHE") == nullptr ||
        atoi(getenv("GGML_CUDA_MMVQ_A16_CACHE")) != 0;
    return enabled;
}

bool ggml_cuda_a16_producer_fuse_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_PRODUCER_FUSE") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_PRODUCER_FUSE")) != 0;
    return enabled;
}

static const ggml_tensor * a16_data_key_sentinel() {
    static const uint8_t sentinel_byte = 0;
    return reinterpret_cast<const ggml_tensor *>(&sentinel_byte);
}

static thread_local const ggml_backend_cuda_context * g_a16_just_produced_ctx = nullptr;

// Optional fused epilogue matching mmid-mxfp4-sm60.cu / build_relu_clamp bit-for-bit:
//   - limit > 0: y = tanhf(inv_limit * v) * limit; out = max(y, 0)^2  (v <= 0 or NaN -> 0)
//   - limit <= 0: out = max(v, 0)^2  (NaN -> 0)
template <bool FUSE_RELU_SQR>
static __device__ __forceinline__ float a16_epilogue(
        const float v, const float inv_limit, const float limit) {
    if constexpr (FUSE_RELU_SQR) {
        if (limit > 0.0f) {
            if (!(v > 0.0f)) {
                return 0.0f;
            }
            const float r = tanhf(inv_limit * v) * limit;
            return r * r;
        }
        const float r = (v > 0.0f) ? v : 0.0f;
        return r * r;
    } else {
        GGML_UNUSED_VARS(inv_limit, limit);
        return v;
    }
}

static int a16_pick_small_nrows_nw(const int nblocks, const int nrows, const int mode) {
    const int desired_nw = (mode == 2 || mode == 4) ? mode : ((nrows <= 512) ? A16_NWARPS : ((nrows <= 1024) ? 2 : 1));
    const int max_nw     = std::max(1, (2 * nblocks) / WARP_SIZE);
    const int nw         = std::min(desired_nw, max_nw);
    if (nw >= 4) {
        return 4;
    }
    return nw >= 2 ? 2 : 1;
}

// ---- Q8_0 on the HFMA2 pipeline -------------------------------------------------------------
//
// block_q8_0 is {half d; int8 qs[32]} = 34 bytes, so `qs` is 4-byte aligned on odd blocks only.
// Each thread owns one half-block (kh) of one block (kb) for nrows_block rows, with the same
// element order the quantizer writes: half kh covers elements 8kh..8kh+7 (chunk A) and
// 16+8kh..16+8kh+7 (chunk B).  Both 8-byte chunks are read through a 4-byte-aligned window that
// starts 0 or 2 bytes early; the parity is the same for A and B and is decided by kb alone, so the
// realignment is one PRMT per word.  The window's third word is only fetched when it is needed
// (even kb); the last block of a row is odd because rows are required to hold an even number of
// blocks, so no read passes the end of the tensor.
//
// Bytes become halves with one XOR (flip the sign bit: b ^ 0x80 = b + 128 mod 256) and one PRMT
// per half2 that places two bytes under a 0x64 exponent byte: the half 0x64XX is exactly 1024 + XX,
// so subtracting 1152 leaves the signed weight exactly.  There is no min term, so the epilogue is
// yd * d * dot.
//
// Register budget on sm_60 (65536 regs/SM):
//   ncols_dst = 1..4: min_blocks*nwarps = 16 warps/SM (512 thr/SM) -> <= 128 regs/thread.
//   ncols_dst = 5..8: min_blocks*nwarps =  8 warps/SM (256 thr/SM) -> <= 255 regs/thread (STACK=0).
template <int ncols_dst, int nwarps, int nrows_block = 8, int min_blocks_tpl = 0>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        min_blocks_tpl != 0 ? min_blocks_tpl : (ncols_dst >= 5 ? 2 : 4)*(A16_NWARPS/nwarps))
mul_mat_vec_q8_0_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
#if defined(FP16_AVAILABLE)
    const int row0     = blockIdx.x*nrows_block;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;

    const half2 magic = __float2half2_rn(1152.0f);

    float sumf[ncols_dst][nrows_block] = {{0.0f}};

    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    for (int t = tid; t < 2*nblocks; t += nthreads) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const half2 * ap = aq + (size_t) j*stride_col_aq + kb*(A16_QK/2) + kh*8;
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int4 av = __ldg((const int4 *) (ap + 4*c2));
                a[j][4*c2 + 0] = *((const half2 *) &av.x);
                a[j][4*c2 + 1] = *((const half2 *) &av.y);
                a[j][4*c2 + 2] = *((const half2 *) &av.z);
                a[j][4*c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __half2float(a16_u16_to_half(__ldg((const uint16_t *) (ads + (size_t) j*stride_col_ads + kb))));
        }

        // byte offsets inside the row: block kb starts at 34*kb; chunk A at +2+8kh, chunk B at +18+8kh
        const int boff  = kb*(int) sizeof(block_q8_0);
        const int shift = (kb & 1) ? 0 : 2;             // (34kb + 2) mod 4
        const int sel   = shift ? 0x5432 : 0x3210;      // PRMT selector realigning two words
        const int offA  = boff + 2 + 8*kh - shift;      // 4-byte aligned
        const int offB  = offA + 16;

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const char * xr = xbase + (size_t) i*stride_row_bytes;
            const uint16_t d_bits = __ldg((const uint16_t *) (xr + boff));
            const float    d      = __half2float(a16_u16_to_half(d_bits));
            const int * pA = (const int *) (xr + offA);
            const int * pB = (const int *) (xr + offB);
            const int uA0 = __ldg(pA + 0), uA1 = __ldg(pA + 1);
            const int uB0 = __ldg(pB + 0), uB1 = __ldg(pB + 1);
            const int uA2 = shift ? __ldg(pA + 2) : 0;
            const int uB2 = shift ? __ldg(pB + 2) : 0;
            const int A0 = __byte_perm(uA0, uA1, sel) ^ 0x80808080;
            const int A1 = __byte_perm(uA1, uA2, sel) ^ 0x80808080;
            const int B0 = __byte_perm(uB0, uB1, sel) ^ 0x80808080;
            const int B1 = __byte_perm(uB1, uB2, sel) ^ 0x80808080;

            // slot order of the quantizer: (e, e+2) then (16+e, 18+e), then (e+1, e+3), (17+e, 19+e)
            int t0 = __byte_perm(A0, 0x64646464, 0x5240);
            int t1 = __byte_perm(B0, 0x64646464, 0x5240);
            int t2 = __byte_perm(A0, 0x64646464, 0x5341);
            int t3 = __byte_perm(B0, 0x64646464, 0x5341);
            int t4 = __byte_perm(A1, 0x64646464, 0x5240);
            int t5 = __byte_perm(B1, 0x64646464, 0x5240);
            int t6 = __byte_perm(A1, 0x64646464, 0x5341);
            int t7 = __byte_perm(B1, 0x64646464, 0x5341);
            half2 w[8];
            w[0] = __hsub2(*((const half2 *) &t0), magic);
            w[1] = __hsub2(*((const half2 *) &t1), magic);
            w[2] = __hsub2(*((const half2 *) &t2), magic);
            w[3] = __hsub2(*((const half2 *) &t3), magic);
            w[4] = __hsub2(*((const half2 *) &t4), magic);
            w[5] = __hsub2(*((const half2 *) &t5), magic);
            w[6] = __hsub2(*((const half2 *) &t6), magic);
            w[7] = __hsub2(*((const half2 *) &t7), magic);

#pragma unroll
            for (int j = 0; j + 1 < ncols_dst; j += 2) {
                half2 s0 = __hmul2(w[0], a[j + 0][0]);
                half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    s0 = __hfma2(w[c], a[j + 0][c], s0);
                    s1 = __hfma2(w[c], a[j + 1][c], s1);
                }
                const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                sumf[j + 0][i] += yd[j + 0]*(d*f2.x);
                sumf[j + 1][i] += yd[j + 1]*(d*f2.y);
            }
            if constexpr ((ncols_dst & 1) != 0) {
                constexpr int jt = ncols_dst - 1;
                half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    sacc = __hfma2(w[c], a[jt][c], sacc);
                }
                const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                sumf[jt][i] += yd[jt]*(d*af);
            }
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == (unsigned int) i) {
                    dst[(size_t) j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                if (threadIdx.x == (unsigned int) i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][i];
                    }
                    dst[(size_t) j*stride_col_dst + row0 + i] = acc;
                }
            }
        }
    }

#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Mode selector for the warp-per-row Q8_0 HFMA2 mat-vec (ncols_dst 2..8):
//   0 = legacy nrows_block=4/8 path
//   1 = 1 row/warp, nwarps=4 (default ON; <=64 regs for ncols_dst<=5, zero __syncthreads())
//   2 = 2 rows/warp, nwarps=4 for ncols_dst 2..5 when nrows % 8 == 0 (halves aq/ads reads)
static int a16_wpr_mode() {
    static const int mode = []() {
        const char * env = getenv("GGML_CUDA_MMVQ_A16_WPR");
        return env == nullptr ? 0 : atoi(env);
    }();
    return mode;
}

static __device__ __forceinline__ half a16_dot_half8(
        const half2 w[8], const int4 av0, const int4 av1) {
#if defined(FP16_AVAILABLE)
    half2 sacc = __hmul2(w[0], *((const half2 *) &av0.x));
    sacc = __hfma2(w[1], *((const half2 *) &av0.y), sacc);
    sacc = __hfma2(w[2], *((const half2 *) &av0.z), sacc);
    sacc = __hfma2(w[3], *((const half2 *) &av0.w), sacc);
    sacc = __hfma2(w[4], *((const half2 *) &av1.x), sacc);
    sacc = __hfma2(w[5], *((const half2 *) &av1.y), sacc);
    sacc = __hfma2(w[6], *((const half2 *) &av1.z), sacc);
    sacc = __hfma2(w[7], *((const half2 *) &av1.w), sacc);
    return __hadd(__low2half(sacc), __high2half(sacc));
#else
    GGML_UNUSED_VARS(w, av0, av1);
    NO_DEVICE_CODE;
    return half();
#endif
}

static __device__ __forceinline__ float a16_dequant_q8_halfblock(
        const char * __restrict__ xr, const int kb, const int kh,
        const half2 magic, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    const int boff  = kb*(int) sizeof(block_q8_0);
    const int shift = (kb & 1) ? 0 : 2;             // (34kb + 2) mod 4
    const int sel   = shift ? 0x5432 : 0x3210;      // PRMT selector realigning two words
    const int offA  = boff + 2 + 8*kh - shift;      // 4-byte aligned
    const int offB  = offA + 16;

    const uint16_t d_bits = __ldg((const uint16_t *) (xr + boff));
    const int * pA = (const int *) (xr + offA);
    const int * pB = (const int *) (xr + offB);
    const int uA0 = __ldg(pA + 0), uA1 = __ldg(pA + 1);
    const int uB0 = __ldg(pB + 0), uB1 = __ldg(pB + 1);
    const int uA2 = shift ? __ldg(pA + 2) : 0;
    const int uB2 = shift ? __ldg(pB + 2) : 0;
    const int A0 = __byte_perm(uA0, uA1, sel) ^ 0x80808080;
    const int A1 = __byte_perm(uA1, uA2, sel) ^ 0x80808080;
    const int B0 = __byte_perm(uB0, uB1, sel) ^ 0x80808080;
    const int B1 = __byte_perm(uB1, uB2, sel) ^ 0x80808080;

    // slot order of the quantizer: (e, e+2) then (16+e, 18+e), then (e+1, e+3), (17+e, 19+e)
    const int t0 = __byte_perm(A0, 0x64646464, 0x5240);
    const int t1 = __byte_perm(B0, 0x64646464, 0x5240);
    const int t2 = __byte_perm(A0, 0x64646464, 0x5341);
    const int t3 = __byte_perm(B0, 0x64646464, 0x5341);
    const int t4 = __byte_perm(A1, 0x64646464, 0x5240);
    const int t5 = __byte_perm(B1, 0x64646464, 0x5240);
    const int t6 = __byte_perm(A1, 0x64646464, 0x5341);
    const int t7 = __byte_perm(B1, 0x64646464, 0x5341);
    w[0] = __hsub2(*((const half2 *) &t0), magic);
    w[1] = __hsub2(*((const half2 *) &t1), magic);
    w[2] = __hsub2(*((const half2 *) &t2), magic);
    w[3] = __hsub2(*((const half2 *) &t3), magic);
    w[4] = __hsub2(*((const half2 *) &t4), magic);
    w[5] = __hsub2(*((const half2 *) &t5), magic);
    w[6] = __hsub2(*((const half2 *) &t6), magic);
    w[7] = __hsub2(*((const half2 *) &t7), magic);

    return __half2float(a16_u16_to_half(d_bits));
#else
    GGML_UNUSED_VARS(xr, kb, kh, magic, w);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

// ---- Q4_0 on the HFMA2 pipeline -------------------------------------------------------------
//
// block_q4_0 is {half d; uint8 qs[16]} = 18 bytes, so `qs` is 4-byte aligned on odd blocks only
// (identical parity pattern to Q8_0's 34-byte block).  In llama.cpp Q4_0, low nibbles of qs[0..15]
// hold elements 0..15 and high nibbles hold elements 16..31, signed as (nibble - 8) * d.  That
// aligns directly with quantize_a16_block's slot order using only 2 words per half-block.
// Each nibble is placed under a 0x64 exponent byte (0x640X == 1024 + X exactly in fp16), and
// subtracting 1032 yields nibble - 8 with zero I2F conversions.
static __device__ __forceinline__ float a16_dequant_q4_halfblock(
        const char * __restrict__ xr, const int kb, const int kh,
        const half2 magic, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK4_0 && sizeof(block_q4_0) == 18, "unexpected block_q4_0 layout");
    const int boff  = kb*(int) sizeof(block_q4_0);
    const int shift = (kb & 1) ? 0 : 2;             // (18kb + 2) mod 4
    const int sel   = shift ? 0x5432 : 0x3210;
    const int offQ  = boff + 2 + 8*kh - shift;      // 4-byte aligned

    const uint16_t d_bits = __ldg((const uint16_t *) (xr + boff));
    const int * pQ = (const int *) (xr + offQ);
    const int u0 = __ldg(pQ + 0);
    const int u1 = __ldg(pQ + 1);
    const int u2 = shift ? __ldg(pQ + 2) : 0;

    const unsigned int q0  = (unsigned int) __byte_perm(u0, u1, sel);
    const unsigned int q1  = (unsigned int) __byte_perm(u1, u2, sel);
    const unsigned int lo0 =  q0       & 0x0F0F0F0Fu;
    const unsigned int hi0 = (q0 >> 4) & 0x0F0F0F0Fu;
    const unsigned int lo1 =  q1       & 0x0F0F0F0Fu;
    const unsigned int hi1 = (q1 >> 4) & 0x0F0F0F0Fu;

    const int t0 = __byte_perm(lo0, 0x64646464, 0x5240);
    const int t1 = __byte_perm(hi0, 0x64646464, 0x5240);
    const int t2 = __byte_perm(lo0, 0x64646464, 0x5341);
    const int t3 = __byte_perm(hi0, 0x64646464, 0x5341);
    const int t4 = __byte_perm(lo1, 0x64646464, 0x5240);
    const int t5 = __byte_perm(hi1, 0x64646464, 0x5240);
    const int t6 = __byte_perm(lo1, 0x64646464, 0x5341);
    const int t7 = __byte_perm(hi1, 0x64646464, 0x5341);
    w[0] = __hsub2(*((const half2 *) &t0), magic);
    w[1] = __hsub2(*((const half2 *) &t1), magic);
    w[2] = __hsub2(*((const half2 *) &t2), magic);
    w[3] = __hsub2(*((const half2 *) &t3), magic);
    w[4] = __hsub2(*((const half2 *) &t4), magic);
    w[5] = __hsub2(*((const half2 *) &t5), magic);
    w[6] = __hsub2(*((const half2 *) &t6), magic);
    w[7] = __hsub2(*((const half2 *) &t7), magic);

    return __half2float(a16_u16_to_half(d_bits));
#else
    GGML_UNUSED_VARS(xr, kb, kh, magic, w);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

// ---- Q5_0 on the HFMA2 pipeline -------------------------------------------------------------
//
// block_q5_0 is {half d; uint8 qh[4]; uint8 qs[16]} = 22 bytes (22 mod 4 == 2), so both `qh`
// (at +2) and `qs` (at +6) share the exact same mod-4 alignment parity as Q8_0 (34 B) and Q4_0 (18 B):
//   even kb -> shift=2, sel=0x5432;   odd kb -> shift=0, sel=0x3210.
// Each 4-bit slice m of `qh` is expanded into bit 4 of 4 bytes via the carry-free multiply
// ((m * 0x02040810u) & 0x10101010u), ORed onto the 4-bit nibbles (giving values 0..31), placed
// under a 0x64 FP16 exponent byte (1024 + val), and shifted by subtracting magic = 1040.0f -> [-16..+15].
static __device__ __forceinline__ float a16_dequant_q5_halfblock(
        const char * __restrict__ xr, const int kb, const int kh,
        const half2 magic, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    const int boff  = kb*(int) sizeof(block_q5_0);
    const int shift = (kb & 1) ? 0 : 2;             // (22kb + 2) mod 4 == (22kb + 6) mod 4
    const int sel   = shift ? 0x5432 : 0x3210;
    const int offQH = boff + 2 - shift;             // 4-byte aligned
    const int offQ  = boff + 6 + 8*kh - shift;      // 4-byte aligned

    const int * pQH = (const int *) (xr + offQH);
    const int uQH0  = __ldg(pQH + 0);
    const int uQH1  = shift ? __ldg(pQH + 1) : 0;
    const uint16_t d_bits = shift ? (uint16_t) uQH0 : __ldg((const uint16_t *) (xr + boff));
    const unsigned int qh = (unsigned int) __byte_perm(uQH0, uQH1, sel);

    const int * pQ = (const int *) (xr + offQ);
    const int u0 = __ldg(pQ + 0);
    const int u1 = __ldg(pQ + 1);
    const int u2 = shift ? __ldg(pQ + 2) : 0;

    const unsigned int q0    = (unsigned int) __byte_perm(u0, u1, sel);
    const unsigned int q1    = (unsigned int) __byte_perm(u1, u2, sel);
    const unsigned int qh_lo = qh >> (8*kh);
    const unsigned int qh_hi = qh >> (8*kh + 16);
    const unsigned int h0    = (( qh_lo       & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int h1    = (((qh_lo >> 4) & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int h2    = (( qh_hi       & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int h3    = (((qh_hi >> 4) & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int lo0   = ( q0       & 0x0F0F0F0Fu) | h0;
    const unsigned int hi0   = ((q0 >> 4) & 0x0F0F0F0Fu) | h2;
    const unsigned int lo1   = ( q1       & 0x0F0F0F0Fu) | h1;
    const unsigned int hi1   = ((q1 >> 4) & 0x0F0F0F0Fu) | h3;

    const int t0 = __byte_perm(lo0, 0x64646464, 0x5240);
    const int t1 = __byte_perm(hi0, 0x64646464, 0x5240);
    const int t2 = __byte_perm(lo0, 0x64646464, 0x5341);
    const int t3 = __byte_perm(hi0, 0x64646464, 0x5341);
    const int t4 = __byte_perm(lo1, 0x64646464, 0x5240);
    const int t5 = __byte_perm(hi1, 0x64646464, 0x5240);
    const int t6 = __byte_perm(lo1, 0x64646464, 0x5341);
    const int t7 = __byte_perm(hi1, 0x64646464, 0x5341);
    w[0] = __hsub2(*((const half2 *) &t0), magic);
    w[1] = __hsub2(*((const half2 *) &t1), magic);
    w[2] = __hsub2(*((const half2 *) &t2), magic);
    w[3] = __hsub2(*((const half2 *) &t3), magic);
    w[4] = __hsub2(*((const half2 *) &t4), magic);
    w[5] = __hsub2(*((const half2 *) &t5), magic);
    w[6] = __hsub2(*((const half2 *) &t6), magic);
    w[7] = __hsub2(*((const half2 *) &t7), magic);

    return __half2float(a16_u16_to_half(d_bits));
#else
    GGML_UNUSED_VARS(xr, kb, kh, magic, w);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

template <bool is_q4, int ncols_dst, int nwarps, int rpw>
static __device__ __forceinline__ void a16_wpr_body(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
#if defined(FP16_AVAILABLE)
    const int lane = threadIdx.x;
    const int row0 = (blockIdx.x*nwarps + threadIdx.y)*rpw;
    if constexpr (rpw == 1) {
        if (row0 >= nrows) {
            return;
        }
    } else {
        GGML_UNUSED(nrows);
    }

    const half2 magic = __float2half2_rn(is_q4 ? 1032.0f : 1152.0f);
    float sumf[ncols_dst][rpw] = {{0.0f}};
    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    for (int t = lane; t < 2*nblocks; t += WARP_SIZE) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 w[rpw][8];
        float d[rpw];
#pragma unroll
        for (int r = 0; r < rpw; ++r) {
            const char * xr = xbase + (size_t) r*stride_row_bytes;
            if constexpr (is_q4) {
                d[r] = a16_dequant_q4_halfblock(xr, kb, kh, magic, w[r]);
            } else {
                d[r] = a16_dequant_q8_halfblock(xr, kb, kh, magic, w[r]);
            }
        }

        // Stream activations 1 column at a time via __ldg (weights also loaded via __ldg).
        const half2 * ap_base  = aq  + kb*(A16_QK/2) + kh*8;
        const half2 * ads_base = ads + kb;

#pragma unroll
        for (int j = 0; j + 1 < ncols_dst; j += 2) {
            half s0[rpw];
            half s1[rpw];

            const half2 * ap0 = ap_base + (size_t) (j + 0)*stride_col_aq;
            const int4 av00 = __ldg((const int4 *) (ap0 + 0));
            const int4 av01 = __ldg((const int4 *) (ap0 + 4));
            const uint16_t yd0_u = __ldg((const uint16_t *) (ads_base + (size_t) (j + 0)*stride_col_ads));
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                s0[r] = a16_dot_half8(w[r], av00, av01);
            }

            const half2 * ap1 = ap_base + (size_t) (j + 1)*stride_col_aq;
            const int4 av10 = __ldg((const int4 *) (ap1 + 0));
            const int4 av11 = __ldg((const int4 *) (ap1 + 4));
            const uint16_t yd1_u = __ldg((const uint16_t *) (ads_base + (size_t) (j + 1)*stride_col_ads));
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                s1[r] = a16_dot_half8(w[r], av10, av11);
            }

            const float2 y2 = __half22float2(make_half2(a16_u16_to_half(yd0_u), a16_u16_to_half(yd1_u)));
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                const float2 f2 = __half22float2(make_half2(s0[r], s1[r]));
                sumf[j + 0][r] += y2.x*(d[r]*f2.x);
                sumf[j + 1][r] += y2.y*(d[r]*f2.y);
            }
        }
        if constexpr ((ncols_dst & 1) != 0) {
            constexpr int jt = ncols_dst - 1;
            const half2 * ap = ap_base + (size_t) jt*stride_col_aq;
            const int4 av0 = __ldg((const int4 *) (ap + 0));
            const int4 av1 = __ldg((const int4 *) (ap + 4));
            const float yd = __half2float(a16_u16_to_half(__ldg((const uint16_t *) (ads_base + (size_t) jt*stride_col_ads))));
#pragma unroll
            for (int r = 0; r < rpw; ++r) {
                const half s = a16_dot_half8(w[r], av0, av1);
                sumf[jt][r] += yd*(d[r]*__half2float(s));
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int r = 0; r < rpw; ++r) {
            const float v = warp_reduce_sum<WARP_SIZE, true>(sumf[j][r]);
            if (lane == 0) {
                dst[(size_t) j*stride_col_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// 1-warp-per-row (or 2 rows/warp when rpw=2) Q8_0 HFMA2 mat-vec for sm_60:
//   - rpw=1, ncols_dst<=5: min_blocks=8 (1024 thr/SM, 50% occ, <=64 regs/thr, STACK=0)
//   - rpw=1, ncols_dst>=6 or rpw=2: min_blocks=6 (768 thr/SM, <=80 regs/thr, STACK=0)
//   - Zero __syncthreads() in epilogue; safe for any nrows when rpw=1.
template <int ncols_dst, int nwarps, int rpw = 1>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        (rpw == 1 && ncols_dst <= 5) ? 8 : 6)
mul_mat_vec_q8_0_a16_wpr(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
    a16_wpr_body<false, ncols_dst, nwarps, rpw>(
        vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
}

// Fast multi-row Q4_0 HFMA2 mat-vec for sm_60 (mirrors mul_mat_vec_q8_0_a16 using __ldg + register activation reuse + paired HADD2).
template <int ncols_dst, int nwarps, int nrows_block = 8, int min_blocks_tpl = 0, bool FUSE_RELU_SQR = false>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        min_blocks_tpl != 0 ? min_blocks_tpl : (ncols_dst >= 5 ? 2 : 4)*(A16_NWARPS/nwarps))
mul_mat_vec_q4_0_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst,
        const float inv_limit = 0.0f, const float limit = 0.0f) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK4_0 && sizeof(block_q4_0) == 18, "unexpected block_q4_0 layout");
    const int row0     = blockIdx.x*nrows_block;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;

    const half2 magic = __float2half2_rn(1032.0f);

    float sumf[ncols_dst][nrows_block] = {{0.0f}};

    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    for (int t = tid; t < 2*nblocks; t += nthreads) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const half2 * ap = aq + (size_t) j*stride_col_aq + kb*(A16_QK/2) + kh*8;
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int4 av = __ldg((const int4 *) (ap + 4*c2));
                a[j][4*c2 + 0] = *((const half2 *) &av.x);
                a[j][4*c2 + 1] = *((const half2 *) &av.y);
                a[j][4*c2 + 2] = *((const half2 *) &av.z);
                a[j][4*c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __half2float(a16_u16_to_half(__ldg((const uint16_t *) (ads + (size_t) j*stride_col_ads + kb))));
        }

        const int boff  = kb*(int) sizeof(block_q4_0);
        const int shift = (kb & 1) ? 0 : 2;
        const int sel   = shift ? 0x5432 : 0x3210;
        const int offQ  = boff + 2 + 8*kh - shift;

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const char * xr = xbase + (size_t) i*stride_row_bytes;
            const uint16_t d_bits = __ldg((const uint16_t *) (xr + boff));
            const float    d      = __half2float(a16_u16_to_half(d_bits));
            const int * pQ = (const int *) (xr + offQ);
            const int u0 = __ldg(pQ + 0);
            const int u1 = __ldg(pQ + 1);
            const int u2 = shift ? __ldg(pQ + 2) : 0;

            const unsigned int q0  = (unsigned int) __byte_perm(u0, u1, sel);
            const unsigned int q1  = (unsigned int) __byte_perm(u1, u2, sel);
            const unsigned int lo0 =  q0       & 0x0F0F0F0Fu;
            const unsigned int hi0 = (q0 >> 4) & 0x0F0F0F0Fu;
            const unsigned int lo1 =  q1       & 0x0F0F0F0Fu;
            const unsigned int hi1 = (q1 >> 4) & 0x0F0F0F0Fu;

            const int t0 = __byte_perm(lo0, 0x64646464, 0x5240);
            const int t1 = __byte_perm(hi0, 0x64646464, 0x5240);
            const int t2 = __byte_perm(lo0, 0x64646464, 0x5341);
            const int t3 = __byte_perm(hi0, 0x64646464, 0x5341);
            const int t4 = __byte_perm(lo1, 0x64646464, 0x5240);
            const int t5 = __byte_perm(hi1, 0x64646464, 0x5240);
            const int t6 = __byte_perm(lo1, 0x64646464, 0x5341);
            const int t7 = __byte_perm(hi1, 0x64646464, 0x5341);
            half2 w[8];
            w[0] = __hsub2(*((const half2 *) &t0), magic);
            w[1] = __hsub2(*((const half2 *) &t1), magic);
            w[2] = __hsub2(*((const half2 *) &t2), magic);
            w[3] = __hsub2(*((const half2 *) &t3), magic);
            w[4] = __hsub2(*((const half2 *) &t4), magic);
            w[5] = __hsub2(*((const half2 *) &t5), magic);
            w[6] = __hsub2(*((const half2 *) &t6), magic);
            w[7] = __hsub2(*((const half2 *) &t7), magic);

#pragma unroll
            for (int j = 0; j + 1 < ncols_dst; j += 2) {
                half2 s0 = __hmul2(w[0], a[j + 0][0]);
                half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    s0 = __hfma2(w[c], a[j + 0][c], s0);
                    s1 = __hfma2(w[c], a[j + 1][c], s1);
                }
                const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                sumf[j + 0][i] += yd[j + 0]*(d*f2.x);
                sumf[j + 1][i] += yd[j + 1]*(d*f2.y);
            }
            if constexpr ((ncols_dst & 1) != 0) {
                constexpr int jt = ncols_dst - 1;
                half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    sacc = __hfma2(w[c], a[jt][c], sacc);
                }
                const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                sumf[jt][i] += yd[jt]*(d*af);
            }
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (FUSE_RELU_SQR) {
                float out_j = 0.0f;
#pragma unroll
                for (int i = 0; i < nrows_block; ++i) {
                    const float v = warp_reduce_sum(sumf[j][i]);
                    if (threadIdx.x == (unsigned int) i) {
                        out_j = v;
                    }
                }
                if (threadIdx.x < (unsigned int) nrows_block) {
                    dst[(size_t) j*stride_col_dst + row0 + threadIdx.x] =
                        a16_epilogue<true>(out_j, inv_limit, limit);
                }
            } else {
#pragma unroll
                for (int i = 0; i < nrows_block; ++i) {
                    const float v = warp_reduce_sum(sumf[j][i]);
                    if (threadIdx.x == (unsigned int) i) {
                        dst[(size_t) j*stride_col_dst + row0 + i] = v;
                    }
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
        if constexpr (FUSE_RELU_SQR) {
            if (threadIdx.x < (unsigned int) nrows_block) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][threadIdx.x];
                    }
                    dst[(size_t) j*stride_col_dst + row0 + threadIdx.x] =
                        a16_epilogue<true>(acc, inv_limit, limit);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < nrows_block; ++i) {
                    if (threadIdx.x == (unsigned int) i) {
                        float acc = 0.0f;
#pragma unroll
                        for (int w = 0; w < nwarps; ++w) {
                            acc += tmp[w][j][i];
                        }
                        dst[(size_t) j*stride_col_dst + row0 + i] = acc;
                    }
                }
            }
        }
    }
    if constexpr (!FUSE_RELU_SQR) {
        GGML_UNUSED_VARS(inv_limit, limit);
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, inv_limit, limit);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ void a16_concat_copy_col(
        const float * __restrict__ concat_src,
        float * __restrict__ dst,
        const int concat_ne0,
        const int concat_s1,
        const int stride_col_dst,
        const int col,
        const int tid,
        const int nthreads) {
    float *       dst_col = dst + (size_t) col * stride_col_dst;
    const float * src_col = concat_src + (size_t) col * concat_s1;
    if ((concat_ne0 & 3) == 0 && (concat_s1 & 3) == 0 && (stride_col_dst & 3) == 0 &&
            (((uintptr_t) concat_src) & 15u) == 0 && (((uintptr_t) dst) & 15u) == 0) {
        const int n4 = concat_ne0 >> 2;
        const float4 * s4 = (const float4 *) src_col;
        float4 *       d4 = (float4 *) dst_col;
        for (int idx = tid; idx < n4; idx += nthreads) {
            d4[idx] = __ldg(s4 + idx);
        }
    } else {
        for (int idx = tid; idx < concat_ne0; idx += nthreads) {
            dst_col[idx] = __ldg(src_col + idx);
        }
    }
}

// Fast multi-row Q5_0 HFMA2 mat-vec for sm_60 (mirrors mul_mat_vec_q8_0_a16 using __ldg + register activation reuse + paired HADD2).
template <int ncols_dst, int nwarps, int nrows_block = 8, int min_blocks_tpl = 0, bool FUSE_RELU_SQR = false, bool FUSE_CONCAT = false>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        min_blocks_tpl != 0 ? min_blocks_tpl : (ncols_dst >= 5 ? 2 : 4)*(A16_NWARPS/nwarps))
mul_mat_vec_q5_0_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst,
        const float inv_limit = 0.0f, const float limit = 0.0f,
        const float * __restrict__ concat_src = nullptr,
        const int concat_ne0 = 0, const int concat_s1 = 0, const int mm_blocks = 0) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    static_assert(!(FUSE_RELU_SQR && FUSE_CONCAT), "cannot fuse both relu_sqr and concat");
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;
    if constexpr (FUSE_CONCAT) {
        if ((int) blockIdx.x >= mm_blocks) {
            a16_concat_copy_col(concat_src, dst, concat_ne0, concat_s1, stride_col_dst,
                    (int) blockIdx.x - mm_blocks, tid, nthreads);
            return;
        }
    } else {
        GGML_UNUSED_VARS(concat_src, concat_ne0, concat_s1, mm_blocks);
    }
    const int row0       = blockIdx.x*nrows_block;
    float * const mm_dst = FUSE_CONCAT ? (dst + concat_ne0) : dst;

    const half2 magic = __float2half2_rn(1040.0f);

    float sumf[ncols_dst][nrows_block] = {{0.0f}};

    static_assert(A16_QK == 32 && (WARP_SIZE * nwarps) % 2 == 0, "expected A16_QK=32 and even nthreads");
    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;
    const size_t  aq_col_step  = (size_t) stride_col_aq;
    const size_t  ads_col_step = (size_t) stride_col_ads;
    const size_t  row_step     = (size_t) stride_row_bytes;
    if constexpr (ncols_dst == 1) {
        GGML_UNUSED_VARS(aq_col_step, ads_col_step);
    }
    if constexpr (nrows_block == 1) {
        GGML_UNUSED(row_step);
    }
    const half2 * aq_t  = aq  + (size_t) tid * (A16_QK / 4);
    const half2 * ads_t = ads + (tid >> 1);

    for (int t = tid; t < 2*nblocks; t += nthreads, aq_t += (size_t) nthreads * (A16_QK / 4), ads_t += (nthreads >> 1)) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];
        const half2 * ap   = aq_t;
        const half2 * adsp = ads_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int4 av = __ldg((const int4 *) (ap + 4*c2));
                a[j][4*c2 + 0] = *((const half2 *) &av.x);
                a[j][4*c2 + 1] = *((const half2 *) &av.y);
                a[j][4*c2 + 2] = *((const half2 *) &av.z);
                a[j][4*c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __half2float(a16_u16_to_half(__ldg((const uint16_t *) adsp)));
            if constexpr (ncols_dst > 1) {
                if (j + 1 < ncols_dst) {
                    ap   += aq_col_step;
                    adsp += ads_col_step;
                }
            }
        }

        const char * xr = xbase;
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            half2 w[8];
            const float d = a16_dequant_q5_halfblock(xr, kb, kh, magic, w);

#pragma unroll
            for (int j = 0; j + 1 < ncols_dst; j += 2) {
                half2 s0 = __hmul2(w[0], a[j + 0][0]);
                half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    s0 = __hfma2(w[c], a[j + 0][c], s0);
                    s1 = __hfma2(w[c], a[j + 1][c], s1);
                }
                const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                sumf[j + 0][i] += yd[j + 0]*(d*f2.x);
                sumf[j + 1][i] += yd[j + 1]*(d*f2.y);
            }
            if constexpr ((ncols_dst & 1) != 0) {
                constexpr int jt = ncols_dst - 1;
                half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    sacc = __hfma2(w[c], a[jt][c], sacc);
                }
                const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                sumf[jt][i] += yd[jt]*(d*af);
            }
            if constexpr (nrows_block > 1) {
                if (i + 1 < nrows_block) {
                    xr += row_step;
                }
            }
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (FUSE_RELU_SQR) {
                float out_j = 0.0f;
#pragma unroll
                for (int i = 0; i < nrows_block; ++i) {
                    const float v = warp_reduce_sum(sumf[j][i]);
                    if (threadIdx.x == (unsigned int) i) {
                        out_j = v;
                    }
                }
                if (threadIdx.x < (unsigned int) nrows_block) {
                    mm_dst[(size_t) j*stride_col_dst + row0 + threadIdx.x] =
                        a16_epilogue<true>(out_j, inv_limit, limit);
                }
            } else {
#pragma unroll
                for (int i = 0; i < nrows_block; ++i) {
                    const float v = warp_reduce_sum(sumf[j][i]);
                    if (threadIdx.x == (unsigned int) i) {
                        mm_dst[(size_t) j*stride_col_dst + row0 + i] = v;
                    }
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
        if constexpr (FUSE_RELU_SQR) {
            if (threadIdx.x < (unsigned int) nrows_block) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][threadIdx.x];
                    }
                    mm_dst[(size_t) j*stride_col_dst + row0 + threadIdx.x] =
                        a16_epilogue<true>(acc, inv_limit, limit);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < nrows_block; ++i) {
                    if (threadIdx.x == (unsigned int) i) {
                        float acc = 0.0f;
#pragma unroll
                        for (int w = 0; w < nwarps; ++w) {
                            acc += tmp[w][j][i];
                        }
                        mm_dst[(size_t) j*stride_col_dst + row0 + i] = acc;
                    }
                }
            }
        }
    }
    if constexpr (!FUSE_RELU_SQR) {
        GGML_UNUSED_VARS(inv_limit, limit);
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, inv_limit, limit, concat_src, concat_ne0, concat_s1, mm_blocks);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Sub-warp (1 warp / 32 threads per CTA) Q5_0 HFMA2 mat-vec for sm_60 narrow K:
//   - K == 256 (16 half-blocks): LANES_PER_ROW=16, ROWS_PER_GROUP=4 (2 groups x 4 rows = 8 rows/CTA, 100% active)
//   - K == 640 (40 half-blocks): LANES_PER_ROW=8,  ROWS_PER_GROUP=2 (4 groups x 2 rows = 8 rows/CTA, 100% active)
//   - K == 704 (44 half-blocks): LANES_PER_ROW=8,  ROWS_PER_GROUP=2 (4 groups x 2 rows = 8 rows/CTA, 91.7% active)
//   - K == 768 (48 half-blocks): LANES_PER_ROW=8,  ROWS_PER_GROUP=2 (4 groups x 2 rows = 8 rows/CTA, 100% active)
// Uses identical aq/ads layout, dequant, HFMA2 dot product, and epilogue as mul_mat_vec_q5_0_a16.
template <int ncols_dst, int LANES_PER_ROW, int ROWS_PER_GROUP, bool FUSE_RELU_SQR = false, bool FUSE_CONCAT = false>
static __global__ void __launch_bounds__(WARP_SIZE, (ncols_dst >= 5 ? 8 : 16))
mul_mat_vec_q5_0_a16_subwarp(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst,
        const float inv_limit = 0.0f, const float limit = 0.0f,
        const float * __restrict__ concat_src = nullptr,
        const int concat_ne0 = 0, const int concat_s1 = 0, const int mm_blocks = 0) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    static_assert(!(FUSE_RELU_SQR && FUSE_CONCAT), "cannot fuse both relu_sqr and concat");
    static_assert(WARP_SIZE == 32 && (WARP_SIZE % LANES_PER_ROW) == 0 && (LANES_PER_ROW % 2) == 0,
            "LANES_PER_ROW must be an even divisor of WARP_SIZE");
    static_assert(ROWS_PER_GROUP >= 1 && ROWS_PER_GROUP <= LANES_PER_ROW,
            "ROWS_PER_GROUP must fit within LANES_PER_ROW");

    const int lane = threadIdx.x;
    if constexpr (FUSE_CONCAT) {
        if ((int) blockIdx.x >= mm_blocks) {
            a16_concat_copy_col(concat_src, dst, concat_ne0, concat_s1, stride_col_dst,
                    (int) blockIdx.x - mm_blocks, lane, WARP_SIZE);
            return;
        }
    } else {
        GGML_UNUSED_VARS(concat_src, concat_ne0, concat_s1, mm_blocks);
    }

    constexpr int GROUPS_PER_WARP = WARP_SIZE / LANES_PER_ROW;
    constexpr int ROWS_PER_CTA    = GROUPS_PER_WARP * ROWS_PER_GROUP;

    float * const      mm_dst = FUSE_CONCAT ? (dst + concat_ne0) : dst;
    const int          grp    = lane / LANES_PER_ROW;
    const int          l     = lane & (LANES_PER_ROW - 1);
    const int          row_g = blockIdx.x * ROWS_PER_CTA + grp * ROWS_PER_GROUP;
    const unsigned int gmask = ((1u << LANES_PER_ROW) - 1u) << (grp * LANES_PER_ROW);
    const int          n_hb  = 2 * nblocks;

    const half2  magic        = __float2half2_rn(1040.0f);
    const size_t aq_col_step  = (size_t) stride_col_aq;
    const size_t ads_col_step = (size_t) stride_col_ads;
    const size_t row_step     = (size_t) stride_row_bytes;
    if constexpr (ncols_dst == 1) {
        GGML_UNUSED_VARS(aq_col_step, ads_col_step);
    }
    if constexpr (ROWS_PER_GROUP == 1) {
        GGML_UNUSED(row_step);
    }

    float sumf[ncols_dst][ROWS_PER_GROUP] = {{0.0f}};

    if (row_g < nrows) {
        const char * const xbase = (const char *) vx + (size_t) row_g * stride_row_bytes;
        const bool grp_full      = (row_g + ROWS_PER_GROUP <= nrows);
        const half2 * aq_t       = aq  + (size_t) l * (A16_QK / 4);
        const half2 * ads_t      = ads + (l >> 1);

        for (int t = l; t < n_hb; t += LANES_PER_ROW,
                aq_t += (size_t) LANES_PER_ROW * (A16_QK / 4),
                ads_t += (LANES_PER_ROW >> 1)) {
            const int kb = t >> 1;
            const int kh = t & 1;

            half2 a[ncols_dst][8];
            float yd[ncols_dst];
            const half2 * ap   = aq_t;
            const half2 * adsp = ads_t;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int c2 = 0; c2 < 2; ++c2) {
                    const int4 av = __ldg((const int4 *) (ap + 4 * c2));
                    a[j][4 * c2 + 0] = *((const half2 *) &av.x);
                    a[j][4 * c2 + 1] = *((const half2 *) &av.y);
                    a[j][4 * c2 + 2] = *((const half2 *) &av.z);
                    a[j][4 * c2 + 3] = *((const half2 *) &av.w);
                }
                yd[j] = __half2float(a16_u16_to_half(__ldg((const uint16_t *) adsp)));
                if constexpr (ncols_dst > 1) {
                    if (j + 1 < ncols_dst) {
                        ap   += aq_col_step;
                        adsp += ads_col_step;
                    }
                }
            }

            const char * xr = xbase;
            if (grp_full) {
#pragma unroll
                for (int i = 0; i < ROWS_PER_GROUP; ++i) {
                    half2 w[8];
                    const float d = a16_dequant_q5_halfblock(xr, kb, kh, magic, w);

#pragma unroll
                    for (int j = 0; j + 1 < ncols_dst; j += 2) {
                        half2 s0 = __hmul2(w[0], a[j + 0][0]);
                        half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                        for (int c = 1; c < 8; ++c) {
                            s0 = __hfma2(w[c], a[j + 0][c], s0);
                            s1 = __hfma2(w[c], a[j + 1][c], s1);
                        }
                        const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                        const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                        const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                        sumf[j + 0][i] += yd[j + 0] * (d * f2.x);
                        sumf[j + 1][i] += yd[j + 1] * (d * f2.y);
                    }
                    if constexpr ((ncols_dst & 1) != 0) {
                        constexpr int jt = ncols_dst - 1;
                        half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                        for (int c = 1; c < 8; ++c) {
                            sacc = __hfma2(w[c], a[jt][c], sacc);
                        }
                        const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                        sumf[jt][i] += yd[jt] * (d * af);
                    }
                    if constexpr (ROWS_PER_GROUP > 1) {
                        if (i + 1 < ROWS_PER_GROUP) {
                            xr += row_step;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < ROWS_PER_GROUP; ++i) {
                    if (row_g + i < nrows) {
                        half2 w[8];
                        const float d = a16_dequant_q5_halfblock(xr, kb, kh, magic, w);

#pragma unroll
                        for (int j = 0; j + 1 < ncols_dst; j += 2) {
                            half2 s0 = __hmul2(w[0], a[j + 0][0]);
                            half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                            for (int c = 1; c < 8; ++c) {
                                s0 = __hfma2(w[c], a[j + 0][c], s0);
                                s1 = __hfma2(w[c], a[j + 1][c], s1);
                            }
                            const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                            const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                            const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                            sumf[j + 0][i] += yd[j + 0] * (d * f2.x);
                            sumf[j + 1][i] += yd[j + 1] * (d * f2.y);
                        }
                        if constexpr ((ncols_dst & 1) != 0) {
                            constexpr int jt = ncols_dst - 1;
                            half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                            for (int c = 1; c < 8; ++c) {
                                sacc = __hfma2(w[c], a[jt][c], sacc);
                            }
                            const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                            sumf[jt][i] += yd[jt] * (d * af);
                        }
                    }
                    if constexpr (ROWS_PER_GROUP > 1) {
                        if (i + 1 < ROWS_PER_GROUP) {
                            xr += row_step;
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        if constexpr (FUSE_RELU_SQR) {
            float out_j = 0.0f;
#pragma unroll
            for (int i = 0; i < ROWS_PER_GROUP; ++i) {
                float v = sumf[j][i];
#pragma unroll
                for (int s = LANES_PER_ROW / 2; s > 0; s >>= 1) {
                    v += __shfl_xor_sync(gmask, v, s, LANES_PER_ROW);
                }
                if (l == i) {
                    out_j = v;
                }
            }
            if (l < ROWS_PER_GROUP && row_g + l < nrows) {
                mm_dst[(size_t) j * stride_col_dst + row_g + l] =
                    a16_epilogue<true>(out_j, inv_limit, limit);
            }
        } else {
#pragma unroll
            for (int i = 0; i < ROWS_PER_GROUP; ++i) {
                float v = sumf[j][i];
#pragma unroll
                for (int s = LANES_PER_ROW / 2; s > 0; s >>= 1) {
                    v += __shfl_xor_sync(gmask, v, s, LANES_PER_ROW);
                }
                if (l == i && row_g + i < nrows) {
                    mm_dst[(size_t) j * stride_col_dst + row_g + i] = v;
                }
            }
        }
    }
    if constexpr (!FUSE_RELU_SQR) {
        GGML_UNUSED_VARS(inv_limit, limit);
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, inv_limit, limit, concat_src, concat_ne0, concat_s1, mm_blocks);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int ncols_dst, bool FUSE_RELU_SQR = false, bool FUSE_CONCAT = false>
static void launch_a16_q5_subwarp(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream,
        const float inv_limit = 0.0f, const float limit = 0.0f,
        const float * concat_src = nullptr, const int concat_ne0 = 0, const int concat_s1 = 0) {
    const dim3 block(WARP_SIZE, 1, 1);
    if (nblocks == 8) {
        constexpr int rows_per_cta = (WARP_SIZE / 16) * 4;
        const int mm_blocks = (nrows + rows_per_cta - 1) / rows_per_cta;
        const dim3 grid((unsigned int) (FUSE_CONCAT ? (mm_blocks + ncols_dst) : mm_blocks), 1, 1);
        mul_mat_vec_q5_0_a16_subwarp<ncols_dst, 16, 4, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, block, 0, stream>>>(
            vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
            inv_limit, limit, concat_src, concat_ne0, concat_s1, mm_blocks);
    } else {
        constexpr int rows_per_cta = (WARP_SIZE / 8) * 2;
        const int mm_blocks = (nrows + rows_per_cta - 1) / rows_per_cta;
        const dim3 grid((unsigned int) (FUSE_CONCAT ? (mm_blocks + ncols_dst) : mm_blocks), 1, 1);
        mul_mat_vec_q5_0_a16_subwarp<ncols_dst, 8, 2, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, block, 0, stream>>>(
            vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
            inv_limit, limit, concat_src, concat_ne0, concat_s1, mm_blocks);
    }
}

// Single-warp (nwarps=1, nrows_block=4) Q5_0 HFMA2 mat-vec with zero-launch inline x quantization
// directly from F32 src1 into 272 B SMEM (s_aq[4][16] + s_ads[4]).
// Reuses quantize_a16_block<vec4, A16_QG, A16_QK/A16_QG> verbatim and assigns each lane the exact
// same (kb, kh) sequence as mul_mat_vec_q5_0_a16<ncols_dst, 1, 4>, so results are bit-identical.
template <int ncols_dst, bool vec4, bool FUSE_RELU_SQR = false>
static __global__ void __launch_bounds__(WARP_SIZE, 16)
mul_mat_vec_q5_0_a16_inline(
        const void * __restrict__ vx, const float * __restrict__ x,
        float * __restrict__ dst, const int nblocks, const int stride_row_bytes,
        const int64_t stride_col_x, const int stride_col_dst,
        const float inv_limit = 0.0f, const float limit = 0.0f) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    static_assert(A16_QK == 32 && A16_QG == 8 && WARP_SIZE == 32, "expected A16_QK=32, A16_QG=8, WARP_SIZE=32");
    static_assert(ncols_dst >= 1 && ncols_dst <= 4, "inline x path expects 1 <= ncols_dst <= 4");

    constexpr int G           = A16_QG;
    constexpr int E           = A16_QK / G;
    constexpr int nrows_block = 4;

    const int          lane     = threadIdx.x;
    const int          g        = lane >> 3;           // 0..3: 4 blocks quantized per step
    const int          l        = lane & (G - 1);      // 0..7: lane within block group
    const int          my_g     = (lane >> 1) & 3;     // which slot in [0..3] feeds this lane's kb
    const unsigned int gmask    = ((1u << G) - 1) << (lane & ~(G - 1));
    const int          row0     = blockIdx.x * nrows_block;
    const half2        magic    = __float2half2_rn(1040.0f);
    const char * const xbase    = (const char *) vx + (size_t) row0 * stride_row_bytes;
    const size_t       row_step = (size_t) stride_row_bytes;

    __shared__ __align__(16) half2 s_aq[4][16];
    __shared__ half2               s_ads[4];

    float sumf[ncols_dst][nrows_block] = {{0.0f}};

    for (int kb_base = 0; kb_base < nblocks; kb_base += 16) {
        const int t  = kb_base * 2 + lane;
        const int kb = t >> 1;
        const int kh = t & 1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];

#pragma unroll 1
        for (int qb = 0; qb < 16; qb += 4) {
            if (kb_base + qb >= nblocks) {
                break;
            }
            const int  kb_q    = kb_base + qb + g;
            const bool q_ok    = kb_q < nblocks;
            const bool load_ok = (kb < nblocks) && ((lane >> 1) >= qb) && ((lane >> 1) < qb + 4);

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (q_ok) {
                    const float * xp = x + (size_t) j * stride_col_x + kb_q * A16_QK + l * E;
                    quantize_a16_block<vec4, G, E>(xp, s_aq[g], &s_ads[g], 0, l, gmask);
                }
                __syncwarp();
                if (load_ok) {
                    const half2 * ap = s_aq[my_g] + kh * 8;
#pragma unroll
                    for (int c2 = 0; c2 < 2; ++c2) {
                        const int4 av = *((const int4 *) (ap + 4 * c2));
                        a[j][4 * c2 + 0] = *((const half2 *) &av.x);
                        a[j][4 * c2 + 1] = *((const half2 *) &av.y);
                        a[j][4 * c2 + 2] = *((const half2 *) &av.z);
                        a[j][4 * c2 + 3] = *((const half2 *) &av.w);
                    }
                    yd[j] = __half2float(a16_u16_to_half(*((const uint16_t *) &s_ads[my_g])));
                }
                __syncwarp();
            }
        }

        if (t < 2 * nblocks) {
            const char * xr = xbase;
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                half2 w[8];
                const float d = a16_dequant_q5_halfblock(xr, kb, kh, magic, w);

#pragma unroll
                for (int j = 0; j + 1 < ncols_dst; j += 2) {
                    half2 s0 = __hmul2(w[0], a[j + 0][0]);
                    half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                    for (int c = 1; c < 8; ++c) {
                        s0 = __hfma2(w[c], a[j + 0][c], s0);
                        s1 = __hfma2(w[c], a[j + 1][c], s1);
                    }
                    const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                    const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                    const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                    sumf[j + 0][i] += yd[j + 0] * (d * f2.x);
                    sumf[j + 1][i] += yd[j + 1] * (d * f2.y);
                }
                if constexpr ((ncols_dst & 1) != 0) {
                    constexpr int jt = ncols_dst - 1;
                    half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                    for (int c = 1; c < 8; ++c) {
                        sacc = __hfma2(w[c], a[jt][c], sacc);
                    }
                    const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                    sumf[jt][i] += yd[jt] * (d * af);
                }
                if (i + 1 < nrows_block) {
                    xr += row_step;
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        if constexpr (FUSE_RELU_SQR) {
            float out_j = 0.0f;
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (lane == i) {
                    out_j = v;
                }
            }
            if (lane < nrows_block) {
                dst[(size_t) j * stride_col_dst + row0 + lane] =
                    a16_epilogue<true>(out_j, inv_limit, limit);
            }
        } else {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (lane == i) {
                    dst[(size_t) j * stride_col_dst + row0 + i] = v;
                }
            }
        }
    }
    if constexpr (!FUSE_RELU_SQR) {
        GGML_UNUSED_VARS(inv_limit, limit);
    }
#else
    GGML_UNUSED_VARS(vx, x, dst, nblocks, stride_row_bytes, stride_col_x, stride_col_dst, inv_limit, limit);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int ncols_dst, int nrows_block>
static void launch_a16_q8_rb(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream) {
    const int  ngrid = nrows / nrows_block;
    const dim3 grid(ngrid, 1, 1);
    switch (a16_pick_nwarps(nblocks, ngrid)) {
        case 1:
            mul_mat_vec_q8_0_a16<ncols_dst, 1, nrows_block><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        case 2:
            mul_mat_vec_q8_0_a16<ncols_dst, 2, nrows_block><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        default:
            mul_mat_vec_q8_0_a16<ncols_dst, A16_NWARPS, nrows_block><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
    }
}

template <int ncols_dst>
static void launch_a16_q8(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream) {
    if constexpr (ncols_dst >= 2) {
        const int wpr_mode = a16_wpr_mode();
        if (wpr_mode != 0) {
            if constexpr (ncols_dst <= 5) {
                if (wpr_mode == 2 && nrows % (A16_NWARPS*2) == 0) {
                    const dim3 grid(nrows / (A16_NWARPS*2), 1, 1);
                    mul_mat_vec_q8_0_a16_wpr<ncols_dst, A16_NWARPS, 2><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                        vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
                    return;
                }
            }
            const dim3 grid((nrows + A16_NWARPS - 1) / A16_NWARPS, 1, 1);
            mul_mat_vec_q8_0_a16_wpr<ncols_dst, A16_NWARPS, 1><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        }
    }
    const bool nw1_enabled = a16_nw1_enabled();
    if constexpr (ncols_dst == 1) {
        if (nw1_enabled && nblocks <= 16 && nrows % 8 == 0) {
            const dim3 grid(nrows / 8, 1, 1);
            mul_mat_vec_q8_0_a16<1, 1, 8><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        }
        if (nw1_enabled && nrows <= 16384 && nrows % 4 == 0) {
            const dim3 grid(nrows / 4, 1, 1);
            mul_mat_vec_q8_0_a16<1, 1, 4><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        }
        if (nw1_enabled && nrows > 16384 && nrows % 8 == 0) {
            launch_a16_q8_rb<1, 8>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream);
            return;
        }
    } else if constexpr (ncols_dst <= 4) {
        if (nw1_enabled && nrows <= 3072 && nrows % 4 == 0) {
            const dim3 grid(nrows / 4, 1, 1);
            mul_mat_vec_q8_0_a16<ncols_dst, 1, 4><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        }
        if (nw1_enabled && nrows > 3072 && nrows % 4 == 0) {
            launch_a16_q8_rb<ncols_dst, 4>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream);
            return;
        }
    }
    if constexpr (ncols_dst == 4) {
        // Avoid STACK=24 register spill in mul_mat_vec_q8_0_a16<4, *, 8> on sm_60.
        GGML_ASSERT(nrows % 4 == 0);
        launch_a16_q8_rb<4, 4>(vx, aq, ads, dst, nblocks, nrows,
                stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream);
    } else {
        if constexpr (ncols_dst < 4) {
            static const bool rb4_enabled = getenv("GGML_CUDA_MMVQ_A16_RB4") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_A16_RB4")) != 0;
            if ((nrows % 8 != 0 && nrows % 4 == 0) || (rb4_enabled && nrows <= 2048)) {
                launch_a16_q8_rb<ncols_dst, 4>(vx, aq, ads, dst, nblocks, nrows,
                        stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream);
                return;
            }
        }
        if constexpr (ncols_dst >= 5) {
            if (nrows <= 2048 && nrows % 4 == 0) {
                launch_a16_q8_rb<ncols_dst, 4>(vx, aq, ads, dst, nblocks, nrows,
                        stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream);
                return;
            }
        }
        GGML_ASSERT(nrows % 8 == 0);
        launch_a16_q8_rb<ncols_dst, 8>(vx, aq, ads, dst, nblocks, nrows,
                stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream);
    }
}

template <int ncols_dst, int nrows_block, bool FUSE_RELU_SQR = false>
static void launch_a16_q4_rb(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream, const int nw_override = 0,
        const float inv_limit = 0.0f, const float limit = 0.0f) {
    const int  ngrid = nrows / nrows_block;
    const dim3 grid(ngrid, 1, 1);
    const int  nw    = nw_override > 0 ? nw_override : a16_pick_nwarps(nblocks, ngrid);
    switch (nw) {
        case 1:
            mul_mat_vec_q4_0_a16<ncols_dst, 1, nrows_block, 0, FUSE_RELU_SQR><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit);
            return;
        case 2:
            mul_mat_vec_q4_0_a16<ncols_dst, 2, nrows_block, 0, FUSE_RELU_SQR><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit);
            return;
        default:
            mul_mat_vec_q4_0_a16<ncols_dst, A16_NWARPS, nrows_block, 0, FUSE_RELU_SQR><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit);
            return;
    }
}

template <int ncols_dst, bool FUSE_RELU_SQR = false>
static void launch_a16_q4(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream,
        const float inv_limit = 0.0f, const float limit = 0.0f) {
    const bool nw1_enabled = a16_nw1_enabled();
    const bool rb4_large   = a16_q4_rb4_large_enabled();
    if constexpr (ncols_dst == 1) {
        if (nw1_enabled && (nrows <= 16384 || rb4_large) && nrows % 4 == 0) {
            const dim3 grid(nrows / 4, 1, 1);
            mul_mat_vec_q4_0_a16<1, 1, 4, 0, FUSE_RELU_SQR><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit);
            return;
        }
        if (nw1_enabled && nrows > 16384 && nrows % 8 == 0) {
            launch_a16_q4_rb<1, 8, FUSE_RELU_SQR>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                    inv_limit, limit);
            return;
        }
    } else if constexpr (ncols_dst <= 4) {
        const int q5_nw_mode = a16_q5_nw_mode();
        if (q5_nw_mode != 0 && nrows <= 1024 && nrows % 4 == 0) {
            const int nw = a16_pick_small_nrows_nw(nblocks, nrows, q5_nw_mode);
            launch_a16_q4_rb<ncols_dst, 4, FUSE_RELU_SQR>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, nw,
                    inv_limit, limit);
            return;
        }
        if (nw1_enabled && (nrows <= 3072 || (rb4_large && nrows <= 65536)) && nrows % 4 == 0) {
            const dim3 grid(nrows / 4, 1, 1);
            mul_mat_vec_q4_0_a16<ncols_dst, 1, 4, 0, FUSE_RELU_SQR><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit);
            return;
        }
        if (nw1_enabled && nrows > 3072 && nrows % 4 == 0) {
            launch_a16_q4_rb<ncols_dst, 4, FUSE_RELU_SQR>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                    inv_limit, limit);
            return;
        }
    }
    if constexpr (ncols_dst >= 4) {
        GGML_ASSERT(nrows % 4 == 0);
        launch_a16_q4_rb<ncols_dst, 4, FUSE_RELU_SQR>(vx, aq, ads, dst, nblocks, nrows,
                stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                inv_limit, limit);
    } else {
        static const bool rb4_enabled = getenv("GGML_CUDA_MMVQ_A16_RB4") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_A16_RB4")) != 0;
        if ((nrows % 8 != 0 && nrows % 4 == 0) || (rb4_enabled && nrows <= 2048)) {
            GGML_ASSERT(nrows % 4 == 0);
            launch_a16_q4_rb<ncols_dst, 4, FUSE_RELU_SQR>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                    inv_limit, limit);
            return;
        }
        GGML_ASSERT(nrows % 8 == 0);
        launch_a16_q4_rb<ncols_dst, 8, FUSE_RELU_SQR>(vx, aq, ads, dst, nblocks, nrows,
                stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                inv_limit, limit);
    }
}

template <int ncols_dst, int nrows_block, bool FUSE_RELU_SQR = false, bool FUSE_CONCAT = false>
static void launch_a16_q5_rb(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream, const int nw_override = 0,
        const float inv_limit = 0.0f, const float limit = 0.0f,
        const float * concat_src = nullptr, const int concat_ne0 = 0, const int concat_s1 = 0) {
    const int  ngrid = nrows / nrows_block;
    const dim3 grid((unsigned int) (FUSE_CONCAT ? (ngrid + ncols_dst) : ngrid), 1, 1);
    const int  nw    = nw_override > 0 ? nw_override : a16_pick_nwarps(nblocks, ngrid);
    switch (nw) {
        case 1:
            mul_mat_vec_q5_0_a16<ncols_dst, 1, nrows_block, 0, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit, concat_src, concat_ne0, concat_s1, ngrid);
            return;
        case 2:
            mul_mat_vec_q5_0_a16<ncols_dst, 2, nrows_block, 0, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit, concat_src, concat_ne0, concat_s1, ngrid);
            return;
        default:
            mul_mat_vec_q5_0_a16<ncols_dst, A16_NWARPS, nrows_block, 0, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit, concat_src, concat_ne0, concat_s1, ngrid);
            return;
    }
}

template <int ncols_dst, bool FUSE_RELU_SQR = false, bool FUSE_CONCAT = false>
static void launch_a16_q5(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream,
        const float inv_limit = 0.0f, const float limit = 0.0f,
        const float * concat_src = nullptr, const int concat_ne0 = 0, const int concat_s1 = 0) {
    const bool nw1_enabled = a16_nw1_enabled();
    if constexpr (ncols_dst == 1) {
        if (nw1_enabled && nrows <= 16384 && nrows % 4 == 0) {
            const int mm_blocks = nrows / 4;
            const dim3 grid((unsigned int) (FUSE_CONCAT ? (mm_blocks + ncols_dst) : mm_blocks), 1, 1);
            mul_mat_vec_q5_0_a16<1, 1, 4, 0, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit, concat_src, concat_ne0, concat_s1, mm_blocks);
            return;
        }
        if (nw1_enabled && nrows > 16384 && nrows % 8 == 0) {
            launch_a16_q5_rb<1, 8, FUSE_RELU_SQR, FUSE_CONCAT>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                    inv_limit, limit, concat_src, concat_ne0, concat_s1);
            return;
        }
    } else if constexpr (ncols_dst <= 4) {
        const int q5_nw_mode = a16_q5_nw_mode();
        if (q5_nw_mode != 0 && nrows <= 1024 && nrows % 4 == 0) {
            const int nw = a16_pick_small_nrows_nw(nblocks, nrows, q5_nw_mode);
            launch_a16_q5_rb<ncols_dst, 4, FUSE_RELU_SQR, FUSE_CONCAT>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, nw,
                    inv_limit, limit, concat_src, concat_ne0, concat_s1);
            return;
        }
        if (nw1_enabled && nrows <= 3072 && nrows % 4 == 0) {
            const int mm_blocks = nrows / 4;
            const dim3 grid((unsigned int) (FUSE_CONCAT ? (mm_blocks + ncols_dst) : mm_blocks), 1, 1);
            mul_mat_vec_q5_0_a16<ncols_dst, 1, 4, 0, FUSE_RELU_SQR, FUSE_CONCAT><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                inv_limit, limit, concat_src, concat_ne0, concat_s1, mm_blocks);
            return;
        }
        if (nw1_enabled && nrows > 3072 && nrows % 4 == 0) {
            launch_a16_q5_rb<ncols_dst, 4, FUSE_RELU_SQR, FUSE_CONCAT>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                    inv_limit, limit, concat_src, concat_ne0, concat_s1);
            return;
        }
    }
    if constexpr (ncols_dst >= 4) {
        GGML_ASSERT(nrows % 4 == 0);
        launch_a16_q5_rb<ncols_dst, 4, FUSE_RELU_SQR, FUSE_CONCAT>(vx, aq, ads, dst, nblocks, nrows,
                stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                inv_limit, limit, concat_src, concat_ne0, concat_s1);
    } else {
        static const bool rb4_enabled = getenv("GGML_CUDA_MMVQ_A16_RB4") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_A16_RB4")) != 0;
        if ((nrows % 8 != 0 && nrows % 4 == 0) || (rb4_enabled && nrows <= 2048)) {
            GGML_ASSERT(nrows % 4 == 0);
            launch_a16_q5_rb<ncols_dst, 4, FUSE_RELU_SQR, FUSE_CONCAT>(vx, aq, ads, dst, nblocks, nrows,
                    stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                    inv_limit, limit, concat_src, concat_ne0, concat_s1);
            return;
        }
        GGML_ASSERT(nrows % 8 == 0);
        launch_a16_q5_rb<ncols_dst, 8, FUSE_RELU_SQR, FUSE_CONCAT>(vx, aq, ads, dst, nblocks, nrows,
                stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream, 0,
                inv_limit, limit, concat_src, concat_ne0, concat_s1);
    }
}

template <bool FUSE_RELU_SQR>
static void launch_a16_q5_inline(
        const void * vx, const float * x, float * dst, const int nblocks,
        const int nrows, const int ncols, const int stride_row_bytes,
        const int64_t stride_col_x, const int stride_col_dst, const bool vec4,
        const float inv_limit, const float limit, cudaStream_t stream) {
    const dim3 grid((unsigned) (nrows / 4), 1, 1);
    const dim3 block(WARP_SIZE, 1, 1);
    switch (ncols) {
#define A16_Q5_INLINE_CASE(N)                                                                        \
        case N:                                                                                      \
            if (vec4) {                                                                              \
                mul_mat_vec_q5_0_a16_inline<N, true, FUSE_RELU_SQR><<<grid, block, 0, stream>>>(     \
                    vx, x, dst, nblocks, stride_row_bytes, stride_col_x, stride_col_dst,             \
                    inv_limit, limit);                                                               \
            } else {                                                                                 \
                mul_mat_vec_q5_0_a16_inline<N, false, FUSE_RELU_SQR><<<grid, block, 0, stream>>>(    \
                    vx, x, dst, nblocks, stride_row_bytes, stride_col_x, stride_col_dst,             \
                    inv_limit, limit);                                                               \
            }                                                                                        \
            break;
        A16_Q5_INLINE_CASE(1) A16_Q5_INLINE_CASE(2) A16_Q5_INLINE_CASE(3) A16_Q5_INLINE_CASE(4)
#undef A16_Q5_INLINE_CASE
        default:
            GGML_ABORT("unsupported width for the sm_60 inline Q5_0 mat-vec");
    }
}

static bool a16_q5_inline_nw1_rb4(const int nblocks, const int nrows, const int ncols_dst) {
    if (nrows % 4 != 0 || ncols_dst < 1 || ncols_dst > 4 || !a16_nw1_enabled()) {
        return false;
    }
    if (ncols_dst == 1) {
        return nrows <= 16384 || (nrows % 8 != 0 && a16_pick_nwarps(nblocks, nrows / 4) == 1);
    }
    if (a16_q5_nw_mode() != 0 && nrows <= 1024) {
        return false;
    }
    if (nrows <= 3072) {
        return true;
    }
    return a16_pick_nwarps(nblocks, nrows / 4) == 1;
}

// Widest batch served by this path.  Kernels are instantiated for 1..8 columns; wider batches run
// as passes of <= 8 columns (or <= 4 when ne01 % 8 != 0 && ne01 % 4 == 0) over the same quantized activations.
static constexpr int64_t A16_MAX_COLS = 32;

// Split ne11 columns into passes of at most 8 (or 4 when rows are only divisible by 4).
static inline int a16_next_pass(const int64_t remaining, const bool allow_8) {
    if (!allow_8) {
        if (remaining <= 4) {
            return (int) remaining;
        }
        return remaining == 5 ? 3 : 4;
    }
    if (remaining <= 8) {
        return (int) remaining;
    }
    return remaining == 9 ? 5 : 8;
}

bool ggml_cuda_mul_mat_vec_q8_0_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_MMVQ_A16") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_A16")) != 0;
    if (!enabled) {
        return false;
    }
    // No DP4A but full-rate HFMA2 means GP100 (sm_60) only.
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    // The Q8_0 variant reads its 34-byte blocks through a 4-byte-aligned window, which requires an
    // even number of blocks per row (ne[0] % 64 == 0, nb[1] % 4 == 0) and % 4 rows.
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % 64 != 0 || src0->ne[1] % 4 != 0) {
        return false;
    }
    if (src0->ne[0] / A16_QK > INT_MAX || src0->ne[1] > INT_MAX || src0->nb[1] > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src0->nb[0] != sizeof(block_q8_0) || src0->nb[1] % 4 != 0) {
        return false;
    }
    if (src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > A16_MAX_COLS) {
        return false;
    }
    return true;
}

// Reuse quantized activations across sibling projections sharing src1 (e.g. gate + up, Q/K/V,
// or Q8_0 + Q4_0 sharing the same input) via persistent ctx.a16_cache_* storage.  Never calls
// cudaMalloc/cudaFree during stream capture; falls back to scoped pool storage when capturing with
// a missing/undersized buffer or on a forked stream.
static void a16_prepare_activations(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_tensor * dst,
        ggml_cuda_pool_alloc<half2> & aq_scoped, ggml_cuda_pool_alloc<half2> & ads_scoped,
        const half2 * & aq_out, const half2 * & ads_out, bool & use_cache, bool & dst_overlaps_src1) {
    cudaStream_t stream = ctx.stream();

    const int64_t ne00    = src1->ne[0];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);

    const bool a16_cache_enabled = a16_cache_env_enabled();

    const size_t  aq_size    = (size_t) ne11 * nblocks * (A16_QK / 2) * sizeof(half2);
    const size_t  ads_size   = (size_t) ne11 * nblocks * sizeof(half2);
    const size_t  total_size = aq_size + ads_size;
    const size_t  src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const int64_t s11        = src1->nb[1] / ggml_type_size(src1->type);

    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst->data);
    const uintptr_t d1 = d0 + ggml_nbytes(dst);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1 = s0 + src1_bytes;
    dst_overlaps_src1 = (d0 < s1 && s0 < d1);

    half2 * aq  = nullptr;
    half2 * ads = nullptr;

    const bool cacheable = a16_cache_enabled &&
                           ctx.curr_stream_no == 0 &&
                           (ctx.a16_cache_stream == nullptr || ctx.a16_cache_stream == stream);
    const bool key_match = ctx.a16_cache_src1 == src1 ||
                           (ctx.a16_cache_src1 == a16_data_key_sentinel() &&
                            src1->type == GGML_TYPE_F32 &&
                            src1->nb[0] == sizeof(float) &&
                            src1->ne[2] == 1 && src1->ne[3] == 1);
    const bool hit = cacheable &&
                     ctx.a16_cache_mem        != nullptr &&
                     key_match &&
                     ctx.a16_cache_data       == src1->data &&
                     ctx.a16_cache_src1_bytes == src1_bytes &&
                     ctx.a16_cache_stream     == stream &&
                     ctx.a16_cache_aq_size    == aq_size &&
                     ctx.a16_cache_ads_size   == ads_size &&
                     ctx.a16_cache_s[0]       == nblocks &&
                     ctx.a16_cache_s[1]       == ne11 &&
                     ctx.a16_cache_s[2]       == 1 &&
                     ctx.a16_cache_s[3]       == s11 &&
                     ctx.a16_cache_s[4]       == 0;

    use_cache = false;
    if (hit) {
        aq  = (half2 *) ctx.a16_cache_mem;
        ads = (half2 *) (ctx.a16_cache_mem + aq_size);
        use_cache = true;
    } else if (cacheable) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
        if (ctx.a16_cache_mem != nullptr && total_size <= ctx.a16_cache_cap) {
            aq  = (half2 *) ctx.a16_cache_mem;
            ads = (half2 *) (ctx.a16_cache_mem + aq_size);
            use_cache = true;
        } else if (cap_status == cudaStreamCaptureStatusNone) {
            ctx.a16_cache_clear();
            if (ctx.a16_cache_mem != nullptr) {
#ifdef USE_CUDA_GRAPH
                if (ctx.any_cuda_graph_has_instance()) {
                    ctx.retire_cache_mem(ctx.a16_cache_mem, ctx.a16_cache_cap);
                } else
#endif
                {
                    ctx.a16_cache_free();
                }
            }
            ggml_cuda_set_device(ctx.device);
            // 512 KiB floor covers up to T=8, K=12288 with zero realloc during graph capture.
            const size_t alloc_size = std::max<size_t>(total_size, 512 * 1024);
            CUDA_CHECK(cudaMalloc((void **) &ctx.a16_cache_mem, alloc_size));
            ctx.a16_cache_cap = alloc_size;
            aq  = (half2 *) ctx.a16_cache_mem;
            ads = (half2 *) (ctx.a16_cache_mem + aq_size);
            use_cache = true;
        } else {
            aq  = aq_scoped.alloc(aq_size / sizeof(half2));
            ads = ads_scoped.alloc(ads_size / sizeof(half2));
        }
    } else {
        aq  = aq_scoped.alloc(aq_size / sizeof(half2));
        ads = ads_scoped.alloc(ads_size / sizeof(half2));
    }

    if (!hit) {
        const int  nthreads = nblocks * A16_QG;
        const dim3 qgrid((nthreads + A16_QBLOCK - 1) / A16_QBLOCK, (int) ne11, 1);
        const bool vec4 = s11 % 4 == 0 && ((uintptr_t) src1->data) % 16 == 0;
        if (vec4) {
            quantize_a16<true> <<<qgrid, A16_QBLOCK, 0, stream>>>((const float *) src1->data, aq, ads, s11, nblocks);
        } else {
            quantize_a16<false><<<qgrid, A16_QBLOCK, 0, stream>>>((const float *) src1->data, aq, ads, s11, nblocks);
        }
        if (use_cache) {
            if (!dst_overlaps_src1) {
                ctx.a16_cache_src1       = src1;
                ctx.a16_cache_data       = src1->data;
                ctx.a16_cache_src1_bytes = src1_bytes;
                ctx.a16_cache_stream     = stream;
                ctx.a16_cache_aq_size    = aq_size;
                ctx.a16_cache_ads_size   = ads_size;
                ctx.a16_cache_s[0]       = nblocks;
                ctx.a16_cache_s[1]       = ne11;
                ctx.a16_cache_s[2]       = 1;
                ctx.a16_cache_s[3]       = s11;
                ctx.a16_cache_s[4]       = 0;
            } else {
                ctx.a16_cache_clear();
            }
        }
    }

    aq_out  = aq;
    ads_out = ads;
}

// ============================================================================
// Fast sm_60 Q8_0 decode GEMV (direct F32 activations, aligned 4-byte int weight loads,
// PRMT + IEEE-754 magic-float 8388608.0f int8->F32, avoiding I2F 1/4-rate and quantize_a16).
// Requires K % 64 == 0 (even n_kb so even-block +1 word stays inside the row) and 4B alignment.
// ============================================================================

static __device__ __forceinline__ float q8_0_sm60_dot4(
        const char * __restrict__ xr, const int kb, const int l, const float4 xv) {
#if defined(FP16_AVAILABLE)
    const int boff  = kb * (int) sizeof(block_q8_0);
    const int shift = (kb & 1) ? 0 : 2;             // (34*kb + 2) mod 4
    const int sel   = shift ? 0x5432 : 0x3210;
    const int offQ  = boff + 2 + l * 4 - shift;     // 4-byte aligned
    const int * pQ  = (const int *) (xr + offQ);
    const int u0    = __ldg(pQ + 0);
    const int u1    = shift ? __ldg(pQ + 1) : 0;
    const unsigned int q4 = (unsigned int) __byte_perm(u0, u1, sel) ^ 0x80808080u;
    const float f0 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7440u)) - 8388736.0f;
    const float f1 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7441u)) - 8388736.0f;
    const float f2 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7442u)) - 8388736.0f;
    const float f3 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7443u)) - 8388736.0f;
    const uint16_t d_bits = __ldg((const uint16_t *) (xr + boff));
    const float d = __half2float(a16_u16_to_half(d_bits));
    const float dot = fmaf(f3, xv.w, fmaf(f2, xv.z, fmaf(f1, xv.y, f0 * xv.x)));
    return d * dot;
#else
    GGML_UNUSED_VARS(xr, kb, l, xv);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

template <bool VEC4>
static __device__ __forceinline__ float4 q8_0_sm60_load_x4(const float * __restrict__ xp) {
    if constexpr (VEC4) {
        return __ldg((const float4 *) xp);
    } else {
        return make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
    }
}

// 1 CTA per (row, tok): fills all 56 SMs on small M (e.g. M=4, 12, dual 4+12=16, T=4 -> 64 CTAs)
// in a single kernel launch with zero memset/scratch/atomics.
template <bool DUAL, int NWARPS, bool VEC4>
static __global__ void __launch_bounds__(WARP_SIZE * NWARPS, 4)
q8_0_sm60_decode_rowtok_kernel(
        const void * __restrict__ w_a,
        const void * __restrict__ w_b,
        const float * __restrict__ x,
        float * __restrict__ dst_a,
        float * __restrict__ dst_b,
        const int n_kb,
        const int m_a,
        const int64_t stride_row_a_bytes,
        const int64_t stride_row_b_bytes,
        const int64_t stride_col_x,
        const int64_t stride_dst_a,
        const int64_t stride_dst_b) {
    const int row  = (int) blockIdx.x;
    const int tok  = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int sub  = lane >> 3;  // 0..3 block within warp iteration
    const int l    = lane & 7;   // 0..7 float4/int4-byte slice within block

    const bool is_a = !DUAL || (row < m_a);
    const char * xr = is_a
        ? ((const char *) w_a + (size_t) row * (size_t) stride_row_a_bytes)
        : ((const char *) w_b + (size_t) (row - m_a) * (size_t) stride_row_b_bytes);
    const float * x_col = x + (size_t) tok * (size_t) stride_col_x;
    if constexpr (!DUAL) {
        GGML_UNUSED_VARS(w_b, m_a, stride_row_b_bytes);
    }

    float acc = 0.0f;
    for (int kb = wid * 4 + sub; kb < n_kb; kb += NWARPS * 4) {
        const float4 xv = q8_0_sm60_load_x4<VEC4>(x_col + (size_t) kb * QK8_0 + l * 4);
        acc += q8_0_sm60_dot4(xr, kb, l, xv);
    }

    acc = warp_reduce_sum<32>(acc);
    __shared__ float s_red[NWARPS];
    if (lane == 0) {
        s_red[wid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            sum += s_red[w];
        }
        if constexpr (DUAL) {
            if (is_a) {
                dst_a[(size_t) tok * (size_t) stride_dst_a + row] = sum;
            } else {
                dst_b[(size_t) tok * (size_t) stride_dst_b + (row - m_a)] = sum;
            }
        } else {
            GGML_UNUSED_VARS(dst_b, stride_dst_b);
            dst_a[(size_t) tok * (size_t) stride_dst_a + row] = sum;
        }
    }
}

// Multi-row cooperative-SMEM Q8_0 decode GEMV for medium M (e.g. M=128, 512, K=3072, T=1..8).
// Reads each Q8_0 weight row once across all T columns and stages x as float4 in SMEM (0 bank conflicts).
template <int ncols_dst, int NWARPS, int ROWS_PER_CTA, bool VEC4>
static __global__ void __launch_bounds__(WARP_SIZE * NWARPS, 2)
q8_0_sm60_decode_multirow_kernel(
        const void * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ dst,
        const int n_kb,
        const int64_t stride_row_bytes,
        const int64_t stride_col_x,
        const int64_t stride_col_dst) {
    static_assert(NWARPS % ROWS_PER_CTA == 0, "NWARPS must be divisible by ROWS_PER_CTA");
    constexpr int WARPS_PER_ROW = NWARPS / ROWS_PER_CTA;
    constexpr int K_STEP_BLK    = WARPS_PER_ROW * 4;
    constexpr int N_F4_STEP     = K_STEP_BLK * 8;
    constexpr int NTHR          = WARP_SIZE * NWARPS;
    static_assert(NTHR % N_F4_STEP == 0, "NTHR must be divisible by N_F4_STEP");

    const int row0      = (int) blockIdx.x * ROWS_PER_CTA;
    const int tid       = (int) threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int row_local = wid / WARPS_PER_ROW;
    const int w_in_row  = wid % WARPS_PER_ROW;
    const int sub       = lane >> 3;
    const int l         = lane & 7;
    const int row       = row0 + row_local;

    const char * xr = (const char *) w + (size_t) row * (size_t) stride_row_bytes;

    __shared__ float4 s_x4[ncols_dst][N_F4_STEP];
    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    const int q_j = tid / N_F4_STEP;
    const int p4  = tid & (N_F4_STEP - 1);

    constexpr int J_STRIDE = NTHR / N_F4_STEP;
    for (int kb0 = 0; kb0 < n_kb; kb0 += K_STEP_BLK) {
        const int n_blk_rem = n_kb - kb0;
        const int n_f4_rem  = (n_blk_rem < K_STEP_BLK ? n_blk_rem : K_STEP_BLK) * 8;
#pragma unroll
        for (int j0 = 0; j0 < ncols_dst; j0 += J_STRIDE) {
            const int j = j0 + q_j;
            if (j < ncols_dst && p4 < n_f4_rem) {
                s_x4[j][p4] = q8_0_sm60_load_x4<VEC4>(
                        x + (size_t) j * (size_t) stride_col_x + (size_t) kb0 * QK8_0 + p4 * 4);
            }
        }
        __syncthreads();

        const int kb = kb0 + w_in_row * 4 + sub;
        if (kb < n_kb) {
            const int boff  = kb * (int) sizeof(block_q8_0);
            const int shift = (kb & 1) ? 0 : 2;
            const int sel   = shift ? 0x5432 : 0x3210;
            const int offQ  = boff + 2 + l * 4 - shift;
            const int * pQ  = (const int *) (xr + offQ);
            const int u0    = __ldg(pQ + 0);
            const int u1    = shift ? __ldg(pQ + 1) : 0;
            const unsigned int q4 = (unsigned int) __byte_perm(u0, u1, sel) ^ 0x80808080u;
            const float f0 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7440u)) - 8388736.0f;
            const float f1 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7441u)) - 8388736.0f;
            const float f2 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7442u)) - 8388736.0f;
            const float f3 = __uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7443u)) - 8388736.0f;
            const uint16_t d_bits = __ldg((const uint16_t *) (xr + boff));
            const float d = __half2float(a16_u16_to_half(d_bits));
            const int s_idx = w_in_row * 32 + lane;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 xv = s_x4[j][s_idx];
                const float dot = fmaf(f3, xv.w, fmaf(f2, xv.z, fmaf(f1, xv.y, f0 * xv.x)));
                sumf[j] = fmaf(d, dot, sumf[j]);
            }
        }
        __syncthreads();
    }

    __shared__ float s_red[ROWS_PER_CTA][WARPS_PER_ROW][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float v = warp_reduce_sum<32>(sumf[j]);
        if (lane == 0) {
            s_red[row_local][w_in_row][j] = v;
        }
    }
    __syncthreads();

    if (w_in_row == 0 && lane < ncols_dst) {
        float acc = 0.0f;
#pragma unroll
        for (int wi = 0; wi < WARPS_PER_ROW; ++wi) {
            acc += s_red[row_local][wi][lane];
        }
        dst[(size_t) lane * (size_t) stride_col_dst + row] = acc;
    }
}

template <int ncols_dst, int NWARPS, int ROWS_PER_CTA>
static void launch_q8_0_sm60_multirow(
        const void * w, const float * x, float * dst,
        const int n_kb, const int nrows,
        const int64_t stride_row_bytes, const int64_t stride_col_x, const int64_t stride_col_dst,
        const bool vec4, cudaStream_t stream) {
    const dim3 grid((unsigned int) (nrows / ROWS_PER_CTA), 1, 1);
    const dim3 block(WARP_SIZE * NWARPS, 1, 1);
    if (vec4) {
        q8_0_sm60_decode_multirow_kernel<ncols_dst, NWARPS, ROWS_PER_CTA, true><<<grid, block, 0, stream>>>(
                w, x, dst, n_kb, stride_row_bytes, stride_col_x, stride_col_dst);
    } else {
        q8_0_sm60_decode_multirow_kernel<ncols_dst, NWARPS, ROWS_PER_CTA, false><<<grid, block, 0, stream>>>(
                w, x, dst, n_kb, stride_row_bytes, stride_col_x, stride_col_dst);
    }
}

static void launch_q8_0_sm60_single_decode(
        const void * w, const float * x, float * dst,
        const int n_kb, const int nrows, const int ncols,
        const int64_t stride_row_bytes, const int64_t stride_col_x, const int64_t stride_col_dst,
        const bool vec4, cudaStream_t stream) {
    if (nrows >= 224 && (nrows % 4) == 0) {
        switch (ncols) {
#define Q8_SM60_MR4_CASE(N) case N: launch_q8_0_sm60_multirow<N, 8, 4>(w, x, dst, n_kb, nrows, stride_row_bytes, stride_col_x, stride_col_dst, vec4, stream); return;
            Q8_SM60_MR4_CASE(1) Q8_SM60_MR4_CASE(2) Q8_SM60_MR4_CASE(3) Q8_SM60_MR4_CASE(4)
            Q8_SM60_MR4_CASE(5) Q8_SM60_MR4_CASE(6) Q8_SM60_MR4_CASE(7) Q8_SM60_MR4_CASE(8)
#undef Q8_SM60_MR4_CASE
            default: break;
        }
    }
    if (nrows >= 64 && (nrows % 2) == 0) {
        switch (ncols) {
#define Q8_SM60_MR2_CASE(N) case N: launch_q8_0_sm60_multirow<N, 8, 2>(w, x, dst, n_kb, nrows, stride_row_bytes, stride_col_x, stride_col_dst, vec4, stream); return;
            Q8_SM60_MR2_CASE(1) Q8_SM60_MR2_CASE(2) Q8_SM60_MR2_CASE(3) Q8_SM60_MR2_CASE(4)
            Q8_SM60_MR2_CASE(5) Q8_SM60_MR2_CASE(6) Q8_SM60_MR2_CASE(7) Q8_SM60_MR2_CASE(8)
#undef Q8_SM60_MR2_CASE
            default: break;
        }
    }
    const dim3 grid((unsigned int) nrows, (unsigned int) ncols, 1);
    const bool use_nw8 = (nrows * ncols <= 112) && (n_kb >= 64);
    if (use_nw8) {
        if (vec4) {
            q8_0_sm60_decode_rowtok_kernel<false, 8, true><<<grid, 8 * WARP_SIZE, 0, stream>>>(
                    w, nullptr, x, dst, nullptr, n_kb, nrows, stride_row_bytes, 0, stride_col_x, stride_col_dst, 0);
        } else {
            q8_0_sm60_decode_rowtok_kernel<false, 8, false><<<grid, 8 * WARP_SIZE, 0, stream>>>(
                    w, nullptr, x, dst, nullptr, n_kb, nrows, stride_row_bytes, 0, stride_col_x, stride_col_dst, 0);
        }
    } else {
        if (vec4) {
            q8_0_sm60_decode_rowtok_kernel<false, 4, true><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                    w, nullptr, x, dst, nullptr, n_kb, nrows, stride_row_bytes, 0, stride_col_x, stride_col_dst, 0);
        } else {
            q8_0_sm60_decode_rowtok_kernel<false, 4, false><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                    w, nullptr, x, dst, nullptr, n_kb, nrows, stride_row_bytes, 0, stride_col_x, stride_col_dst, 0);
        }
    }
}

bool ggml_cuda_dual_mm_q8_0_decode_sm60_supported(
        const ggml_tensor * mm_a, const ggml_tensor * mm_b, const int cc) {
    static const bool dual_enabled = getenv("GGML_CUDA_FN_DUAL_MM_Q8_0") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_DUAL_MM_Q8_0")) != 0;
    if (!dual_enabled || !a16_q8_sm60_enabled() || mm_a == nullptr || mm_b == nullptr) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (mm_a->op != GGML_OP_MUL_MAT || mm_b->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (ggml_get_src_scale(mm_a, 0) != nullptr || ggml_get_src_scale(mm_a, 1) != nullptr ||
            ggml_get_src_scale(mm_b, 0) != nullptr || ggml_get_src_scale(mm_b, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * w_a = mm_a->src[0];
    const ggml_tensor * w_b = mm_b->src[0];
    const ggml_tensor * x   = mm_a->src[1];
    if (w_a == nullptr || w_b == nullptr || x == nullptr || mm_b->src[1] != x) {
        return false;
    }
    if (w_a->type != GGML_TYPE_Q8_0 || w_b->type != GGML_TYPE_Q8_0 ||
            x->type != GGML_TYPE_F32 || mm_a->type != GGML_TYPE_F32 || mm_b->type != GGML_TYPE_F32) {
        return false;
    }
    if ((w_a->buffer != nullptr && ggml_backend_buffer_get_usage(w_a->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
            (w_b->buffer != nullptr && ggml_backend_buffer_get_usage(w_b->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        return false;
    }
    for (const ggml_tensor * t : { w_a, w_b, x, mm_a, mm_b }) {
        if (t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    if (w_a->data == nullptr || w_b->data == nullptr || x->data == nullptr ||
            ((uintptr_t) w_a->data) % 4 != 0 || ((uintptr_t) w_b->data) % 4 != 0) {
        return false;
    }
    if (w_a->nb[0] != sizeof(block_q8_0) || w_b->nb[0] != sizeof(block_q8_0) ||
            (w_a->nb[1] % sizeof(block_q8_0)) != 0 || (w_b->nb[1] % sizeof(block_q8_0)) != 0 ||
            (w_a->nb[1] % 4) != 0 || (w_b->nb[1] % 4) != 0 ||
            x->nb[0] != sizeof(float) || (x->nb[1] % sizeof(float)) != 0 ||
            mm_a->nb[0] != sizeof(float) || (mm_a->nb[1] % sizeof(float)) != 0 ||
            mm_b->nb[0] != sizeof(float) || (mm_b->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(w_a) || !ggml_is_contiguous(w_b) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(mm_a) || !ggml_is_contiguous(mm_b)) {
        return false;
    }
    const int64_t k   = w_a->ne[0];
    const int64_t m_a = w_a->ne[1];
    const int64_t m_b = w_b->ne[1];
    const int64_t t   = x->ne[1];
    if (k < 64 || (k % 64) != 0 || (k / QK8_0) > INT_MAX || w_b->ne[0] != k || x->ne[0] != k) {
        return false;
    }
    if (m_a < 1 || m_b < 1 || (m_a + m_b) > 32 || t < 1 || t > 8) {
        return false;
    }
    if (mm_a->ne[0] != m_a || mm_b->ne[0] != m_b || mm_a->ne[1] != t || mm_b->ne[1] != t) {
        return false;
    }
    return true;
}

void ggml_cuda_op_dual_mm_q8_0_decode_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * mm_b,
        ggml_tensor * dst_a, ggml_tensor * dst_b) {
    const ggml_tensor * w_a = mm_a->src[0];
    const ggml_tensor * w_b = mm_b->src[0];
    const ggml_tensor * x   = mm_a->src[1];
    const int     n_kb      = (int) (w_a->ne[0] / QK8_0);
    const int     m_a       = (int) w_a->ne[1];
    const int     m_tot     = m_a + (int) w_b->ne[1];
    const int     n_tok     = (int) x->ne[1];
    const int64_t stride_ra = (int64_t) w_a->nb[1];
    const int64_t stride_rb = (int64_t) w_b->nb[1];
    const int64_t stride_x  = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t stride_da = (int64_t) (dst_a->nb[1] / sizeof(float));
    const int64_t stride_db = (int64_t) (dst_b->nb[1] / sizeof(float));
    const bool    vec4      = ((stride_x & 3) == 0) && ((((uintptr_t) x->data) & 15u) == 0);
    const dim3    grid((unsigned int) m_tot, (unsigned int) n_tok, 1);
    const bool    use_nw8   = (m_tot * n_tok <= 112) && (n_kb >= 64);
    cudaStream_t  stream    = ctx.stream();

    if (use_nw8) {
        if (vec4) {
            q8_0_sm60_decode_rowtok_kernel<true, 8, true><<<grid, 8 * WARP_SIZE, 0, stream>>>(
                    w_a->data, w_b->data, (const float *) x->data,
                    (float *) dst_a->data, (float *) dst_b->data,
                    n_kb, m_a, stride_ra, stride_rb, stride_x, stride_da, stride_db);
        } else {
            q8_0_sm60_decode_rowtok_kernel<true, 8, false><<<grid, 8 * WARP_SIZE, 0, stream>>>(
                    w_a->data, w_b->data, (const float *) x->data,
                    (float *) dst_a->data, (float *) dst_b->data,
                    n_kb, m_a, stride_ra, stride_rb, stride_x, stride_da, stride_db);
        }
    } else {
        if (vec4) {
            q8_0_sm60_decode_rowtok_kernel<true, 4, true><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                    w_a->data, w_b->data, (const float *) x->data,
                    (float *) dst_a->data, (float *) dst_b->data,
                    n_kb, m_a, stride_ra, stride_rb, stride_x, stride_da, stride_db);
        } else {
            q8_0_sm60_decode_rowtok_kernel<true, 4, false><<<grid, 4 * WARP_SIZE, 0, stream>>>(
                    w_a->data, w_b->data, (const float *) x->data,
                    (float *) dst_a->data, (float *) dst_b->data,
                    n_kb, m_a, stride_ra, stride_rb, stride_x, stride_da, stride_db);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q8_0_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(((uintptr_t) src0->data) % 4 == 0);

    cudaStream_t stream = ctx.stream();

    const int64_t ne00    = src0->ne[0];
    const int64_t ne01    = src0->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);

    if (a16_q8_sm60_enabled() && ne11 >= 1 && ne11 <= 8 && ne01 <= 128 &&
            ne00 >= 64 && (ne00 % 64) == 0 && (src0->nb[1] % 4) == 0 &&
            src1->data != nullptr && dst->data != nullptr) {
        const size_t    src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst->data);
        const uintptr_t d1 = d0 + ggml_nbytes(dst);
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
        const uintptr_t s1 = s0 + src1_bytes;
        const bool      dst_overlaps_src1 = (d0 < s1 && s0 < d1);
        if (!dst_overlaps_src1) {
            const int64_t stride_col_x   = (int64_t) (src1->nb[1] / sizeof(float));
            const int64_t stride_col_dst = (int64_t) (dst->nb[1] / sizeof(float));
            const bool    vec4 = ((stride_col_x & 3) == 0) && ((((uintptr_t) src1->data) & 15u) == 0);
            launch_q8_0_sm60_single_decode(
                    src0->data, (const float *) src1->data, (float *) dst->data,
                    nblocks, (int) ne01, (int) ne11,
                    (int64_t) src0->nb[1], stride_col_x, stride_col_dst, vec4, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;
    bool use_cache = false;
    bool dst_overlaps_src1 = false;
    a16_prepare_activations(ctx, src1, dst, aq_scoped, ads_scoped, aq, ads, use_cache, dst_overlaps_src1);

    const int  stride_col_aq    = nblocks * (A16_QK / 2);
    const int  stride_col_ads   = nblocks;
    const int  stride_row_bytes = (int) src0->nb[1];
    const int  stride_col_dst   = (int) (dst->nb[1] / ggml_type_size(dst->type));
    const bool allow_8          = (ne01 % 8 == 0) || (a16_wpr_mode() == 1);

    for (int64_t c0 = 0; c0 < ne11; ) {
        const int n = a16_next_pass(ne11 - c0, allow_8);
        const half2 * aq_c  = aq  + c0 * stride_col_aq;
        const half2 * ads_c = ads + c0 * stride_col_ads;
        float *       dst_c = (float *) dst->data + c0 * stride_col_dst;
        switch (n) {
#define A16_Q8_CASE(N)                                                                       \
            case N:                                                                          \
                launch_a16_q8<N>(src0->data, aq_c, ads_c, dst_c, nblocks, (int) ne01,        \
                        stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,     \
                        stream);                                                             \
                break;
            A16_Q8_CASE(1) A16_Q8_CASE(2) A16_Q8_CASE(3) A16_Q8_CASE(4)
            A16_Q8_CASE(5) A16_Q8_CASE(6) A16_Q8_CASE(7) A16_Q8_CASE(8)
#undef A16_Q8_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 Q8_0 mat-vec");
        }
        c0 += n;
    }
    if (use_cache && dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
}


bool ggml_cuda_mul_mat_vec_q4_0_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_MMVQ_Q4_0_A16") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_Q4_0_A16")) != 0;
    if (!enabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    // block_q4_0 is 18 bytes; reading through a 4-byte-aligned window requires an even number of
    // blocks per row (ne[0] % 64 == 0, nb[1] % 4 == 0), % 4 rows, and 4-byte-aligned src0->data.
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % 64 != 0 || src0->ne[1] % 4 != 0) {
        return false;
    }
    if (src0->ne[0] / A16_QK > INT_MAX || src0->ne[1] > INT_MAX || src0->nb[1] > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src0->nb[0] != sizeof(block_q4_0) || src0->nb[1] % 4 != 0) {
        return false;
    }
    if (src0->data == nullptr || ((uintptr_t) src0->data) % 4 != 0) {
        return false;
    }
    if (src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > A16_MAX_COLS) {
        return false;
    }
    return true;
}

template <bool FUSE_RELU_SQR>
static void a16_q4_dispatch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const float inv_limit, const float limit) {
    GGML_ASSERT(((uintptr_t) src0->data) % 4 == 0);

    cudaStream_t stream = ctx.stream();

    const int64_t ne00    = src0->ne[0];
    const int64_t ne01    = src0->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);

    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;
    bool use_cache = false;
    bool dst_overlaps_src1 = false;
    a16_prepare_activations(ctx, src1, dst, aq_scoped, ads_scoped, aq, ads, use_cache, dst_overlaps_src1);

    const int stride_col_aq    = nblocks * (A16_QK / 2);
    const int stride_col_ads   = nblocks;
    const int stride_row_bytes = (int) src0->nb[1];
    const int stride_col_dst   = (int) (dst->nb[1] / ggml_type_size(dst->type));

    for (int64_t c0 = 0; c0 < ne11; ) {
        const int n = a16_next_pass(ne11 - c0, /*allow_8 =*/ true);
        const half2 * aq_c  = aq  + c0 * stride_col_aq;
        const half2 * ads_c = ads + c0 * stride_col_ads;
        float *       dst_c = (float *) dst->data + c0 * stride_col_dst;
        switch (n) {
#define A16_Q4_CASE(N)                                                                       \
            case N:                                                                          \
                launch_a16_q4<N, FUSE_RELU_SQR>(src0->data, aq_c, ads_c, dst_c, nblocks,     \
                        (int) ne01, stride_row_bytes, stride_col_aq, stride_col_ads,         \
                        stride_col_dst, stream, inv_limit, limit);                           \
                break;
            A16_Q4_CASE(1) A16_Q4_CASE(2) A16_Q4_CASE(3) A16_Q4_CASE(4)
            A16_Q4_CASE(5) A16_Q4_CASE(6) A16_Q4_CASE(7) A16_Q4_CASE(8)
#undef A16_Q4_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 Q4_0 mat-vec");
        }
        c0 += n;
    }
    if (use_cache && dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q4_0_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    a16_q4_dispatch<false>(ctx, src0, src1, dst, 0.0f, 0.0f);
}

bool ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!a16_q4_relu_sqr_enabled() || src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    return ggml_cuda_mul_mat_vec_q4_0_a16_supported(src0, src1, dst, cc);
}

void ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float inv_limit, const float limit) {
    a16_q4_dispatch<true>(ctx, src0, src1, dst, inv_limit, limit);
}


bool ggml_cuda_mul_mat_vec_q5_0_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_MMVQ_Q5_0_A16") == nullptr || atoi(getenv("GGML_CUDA_MMVQ_Q5_0_A16")) != 0;
    if (!enabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q5_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    // block_q5_0 is 22 bytes; reading qh and qs through a 4-byte-aligned window requires an even number
    // of blocks per row (ne[0] % 64 == 0, nb[1] % 4 == 0), % 4 rows, and 4-byte-aligned src0->data.
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % 64 != 0 || src0->ne[1] % 4 != 0) {
        return false;
    }
    if (src0->ne[0] / A16_QK > INT_MAX || src0->ne[1] > INT_MAX || src0->nb[1] > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src0->nb[0] != sizeof(block_q5_0) || src0->nb[1] % 4 != 0) {
        return false;
    }
    if (src0->data == nullptr || ((uintptr_t) src0->data) % 4 != 0) {
        return false;
    }
    if (src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > A16_MAX_COLS) {
        return false;
    }
    return true;
}

bool ggml_cuda_a16_cache_try_reserve(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1, const void * data,
        const int64_t ne00, const int64_t ne11, const int64_t s11,
        half2 * & aq_out, half2 * & ads_out) {
    aq_out  = nullptr;
    ads_out = nullptr;
    if (!ggml_cuda_a16_producer_fuse_enabled() || !a16_cache_env_enabled() || ctx.curr_stream_no != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (data == nullptr || ne00 <= 0 || (ne00 % A16_QK) != 0 || (ne00 / A16_QK) > INT_MAX ||
            ne11 < 1 || ne11 > A16_MAX_COLS || s11 < ne00) {
        return false;
    }
    if (src1 != nullptr) {
        if (src1->type != GGML_TYPE_F32 || src1->data != data ||
                src1->ne[0] != ne00 || src1->ne[1] != ne11 ||
                src1->ne[2] != 1 || src1->ne[3] != 1 ||
                src1->nb[0] != sizeof(float) ||
                (src1->nb[1] % sizeof(float)) != 0 ||
                (int64_t) (src1->nb[1] / sizeof(float)) != s11) {
            return false;
        }
    }

    const int    nblocks    = (int) (ne00 / A16_QK);
    const size_t aq_size    = (size_t) ne11 * nblocks * (A16_QK / 2) * sizeof(half2);
    const size_t ads_size   = (size_t) ne11 * nblocks * sizeof(half2);
    const size_t total_size = aq_size + ads_size;
    const size_t src1_bytes = (size_t) (ne11 - 1) * (size_t) s11 * sizeof(float) + (size_t) ne00 * sizeof(float);

    cudaStream_t stream = ctx.stream();
    if (ctx.a16_cache_mem == nullptr || total_size > ctx.a16_cache_cap) {
        return false;
    }
    if (ctx.a16_cache_stream != nullptr && ctx.a16_cache_stream != stream) {
        return false;
    }

    ctx.a16_cache_src1       = (src1 != nullptr) ? src1 : a16_data_key_sentinel();
    ctx.a16_cache_data       = data;
    ctx.a16_cache_src1_bytes = src1_bytes;
    ctx.a16_cache_stream     = stream;
    ctx.a16_cache_aq_size    = aq_size;
    ctx.a16_cache_ads_size   = ads_size;
    ctx.a16_cache_s[0]       = nblocks;
    ctx.a16_cache_s[1]       = ne11;
    ctx.a16_cache_s[2]       = 1;
    ctx.a16_cache_s[3]       = s11;
    ctx.a16_cache_s[4]       = 0;

    aq_out  = (half2 *) ctx.a16_cache_mem;
    ads_out = (half2 *) (ctx.a16_cache_mem + aq_size);
    g_a16_just_produced_ctx = &ctx;
    return true;
}

bool ggml_cuda_a16_cache_take_produced(ggml_backend_cuda_context & ctx) {
    if (g_a16_just_produced_ctx == &ctx) {
        g_a16_just_produced_ctx = nullptr;
        return true;
    }
    return false;
}

static bool a16_cache_is_hit(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        const half2 * & aq_out, const half2 * & ads_out) {
    const bool a16_cache_enabled = a16_cache_env_enabled();
    cudaStream_t stream = ctx.stream();

    const int64_t ne00       = src1->ne[0];
    const int64_t ne11       = src1->ne[1];
    const int     nblocks    = (int) (ne00 / A16_QK);
    const size_t  aq_size    = (size_t) ne11 * nblocks * (A16_QK / 2) * sizeof(half2);
    const size_t  ads_size   = (size_t) ne11 * nblocks * sizeof(half2);
    const size_t  src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const int64_t s11        = src1->nb[1] / ggml_type_size(src1->type);

    const bool cacheable = a16_cache_enabled &&
                           ctx.curr_stream_no == 0 &&
                           (ctx.a16_cache_stream == nullptr || ctx.a16_cache_stream == stream);
    const bool key_match = ctx.a16_cache_src1 == src1 ||
                           (ctx.a16_cache_src1 == a16_data_key_sentinel() &&
                            src1->type == GGML_TYPE_F32 &&
                            src1->nb[0] == sizeof(float) &&
                            src1->ne[2] == 1 && src1->ne[3] == 1);
    const bool hit = cacheable &&
                     ctx.a16_cache_mem        != nullptr &&
                     key_match &&
                     ctx.a16_cache_data       == src1->data &&
                     ctx.a16_cache_src1_bytes == src1_bytes &&
                     ctx.a16_cache_stream     == stream &&
                     ctx.a16_cache_aq_size    == aq_size &&
                     ctx.a16_cache_ads_size   == ads_size &&
                     ctx.a16_cache_s[0]       == nblocks &&
                     ctx.a16_cache_s[1]       == ne11 &&
                     ctx.a16_cache_s[2]       == 1 &&
                     ctx.a16_cache_s[3]       == s11 &&
                     ctx.a16_cache_s[4]       == 0;
    if (hit) {
        aq_out  = (const half2 *) ctx.a16_cache_mem;
        ads_out = (const half2 *) (ctx.a16_cache_mem + aq_size);
    }
    return hit;
}

template <bool FUSE_RELU_SQR>
static void a16_q5_dispatch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const float inv_limit, const float limit) {
    GGML_ASSERT(((uintptr_t) src0->data) % 4 == 0);

    cudaStream_t stream = ctx.stream();

    const int64_t ne00    = src0->ne[0];
    const int64_t ne01    = src0->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);

    const int stride_row_bytes = (int) src0->nb[1];
    const int stride_col_dst   = (int) (dst->nb[1] / ggml_type_size(dst->type));

    const size_t    src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst->data);
    const uintptr_t d1 = d0 + ggml_nbytes(dst);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1 = s0 + src1_bytes;
    bool dst_overlaps_src1 = (d0 < s1 && s0 < d1);

    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;

    const bool try_inline = a16_q5_inline_x_enabled() &&
                            !dst_overlaps_src1 &&
                            ne11 <= 4 &&
                            (ne00 % 32 == 0) &&
                            ne00 <= 768 &&
                            src1->ne[2] == 1 && src1->ne[3] == 1 &&
                            src0->ne[2] == 1 && src0->ne[3] == 1 &&
                            src1->type == GGML_TYPE_F32 &&
                            dst->type == GGML_TYPE_F32 &&
                            a16_q5_inline_nw1_rb4(nblocks, (int) ne01, (int) ne11);
    if (try_inline && !a16_cache_is_hit(ctx, src1, aq, ads)) {
        const int64_t s11  = src1->nb[1] / sizeof(float);
        const bool    vec4 = (s11 % 4 == 0) && (((uintptr_t) src1->data) % 16 == 0);
        launch_a16_q5_inline<FUSE_RELU_SQR>(
                src0->data, (const float *) src1->data, (float *) dst->data,
                nblocks, (int) ne01, (int) ne11, stride_row_bytes,
                s11, stride_col_dst, vec4, inv_limit, limit, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    bool use_cache = false;
    a16_prepare_activations(ctx, src1, dst, aq_scoped, ads_scoped, aq, ads, use_cache, dst_overlaps_src1);

    const int stride_col_aq  = nblocks * (A16_QK / 2);
    const int stride_col_ads = nblocks;
    const bool use_subwarp   = a16_q5_subwarp_enabled() &&
                               (ne11 >= 1 && ne11 <= 8) &&
                               (ne00 == 256 || ne00 == 640 || ne00 == 704 || ne00 == 768);

    for (int64_t c0 = 0; c0 < ne11; ) {
        const int n = a16_next_pass(ne11 - c0, /*allow_8 =*/ true);
        const half2 * aq_c  = aq  + c0 * stride_col_aq;
        const half2 * ads_c = ads + c0 * stride_col_ads;
        float *       dst_c = (float *) dst->data + c0 * stride_col_dst;
        switch (n) {
#define A16_Q5_CASE(N)                                                                       \
            case N:                                                                          \
                if (use_subwarp) {                                                           \
                    launch_a16_q5_subwarp<N, FUSE_RELU_SQR>(src0->data, aq_c, ads_c, dst_c,  \
                            nblocks, (int) ne01, stride_row_bytes, stride_col_aq,            \
                            stride_col_ads, stride_col_dst, stream, inv_limit, limit);       \
                } else {                                                                     \
                    launch_a16_q5<N, FUSE_RELU_SQR>(src0->data, aq_c, ads_c, dst_c, nblocks, \
                            (int) ne01, stride_row_bytes, stride_col_aq, stride_col_ads,     \
                            stride_col_dst, stream, inv_limit, limit);                       \
                }                                                                            \
                break;
            A16_Q5_CASE(1) A16_Q5_CASE(2) A16_Q5_CASE(3) A16_Q5_CASE(4)
            A16_Q5_CASE(5) A16_Q5_CASE(6) A16_Q5_CASE(7) A16_Q5_CASE(8)
#undef A16_Q5_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 Q5_0 mat-vec");
        }
        c0 += n;
    }
    if (use_cache && dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q5_0_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    a16_q5_dispatch<false>(ctx, src0, src1, dst, 0.0f, 0.0f);
}

bool ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!a16_q5_relu_sqr_enabled() || src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    return ggml_cuda_mul_mat_vec_q5_0_a16_supported(src0, src1, dst, cc);
}

bool ggml_cuda_mul_mat_vec_q5_0_a16_concat_supported(
        const ggml_tensor * mm, const ggml_tensor * prefix, const ggml_tensor * comb, const int cc) {
    if (!a16_q5_concat_enabled() || mm == nullptr || prefix == nullptr || comb == nullptr) {
        return false;
    }
    if (mm->op != GGML_OP_MUL_MAT || comb->op != GGML_OP_CONCAT ||
            ggml_get_op_params_i32(comb, 0) != 0 || comb->src[0] != prefix || comb->src[1] != mm) {
        return false;
    }
    if (prefix == mm || comb == prefix || comb == mm) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (src0 == nullptr || src1 == nullptr || src1->ne[1] < 1 || src1->ne[1] > 8) {
        return false;
    }
    if (!ggml_cuda_mul_mat_vec_q5_0_a16_supported(src0, src1, mm, cc)) {
        return false;
    }
    if (prefix->type != GGML_TYPE_F32 || comb->type != GGML_TYPE_F32 ||
            prefix->ne[2] != 1 || prefix->ne[3] != 1 || comb->ne[2] != 1 || comb->ne[3] != 1) {
        return false;
    }
    if (prefix->ne[0] <= 0 || prefix->ne[0] > INT_MAX ||
            prefix->ne[1] != mm->ne[1] || comb->ne[1] != mm->ne[1] ||
            comb->ne[0] != prefix->ne[0] + mm->ne[0]) {
        return false;
    }
    if (prefix->nb[0] != sizeof(float) || (prefix->nb[1] % sizeof(float)) != 0 ||
            comb->nb[0] != sizeof(float) || (comb->nb[1] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(comb)) {
        return false;
    }
    if ((prefix->nb[1] / sizeof(float)) > (size_t) INT_MAX ||
            (comb->nb[1] / sizeof(float)) > (size_t) INT_MAX ||
            (mm->ne[0] / 4) + mm->ne[1] > INT_MAX) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_vec_q5_0_a16_concat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * prefix, ggml_tensor * comb) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    GGML_ASSERT(((uintptr_t) src0->data) % 4 == 0);

    cudaStream_t  stream  = ctx.stream();
    const int64_t ne00    = src0->ne[0];
    const int64_t ne01    = src0->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);

    const int stride_row_bytes = (int) src0->nb[1];
    const int stride_col_dst   = (int) (comb->nb[1] / sizeof(float));
    const int concat_ne0       = (int) prefix->ne[0];
    const int concat_s1        = (int) (prefix->nb[1] / sizeof(float));
    const float * concat_src   = (const float *) prefix->data;

    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;
    bool use_cache = false;
    bool dst_overlaps_src1 = false;
    a16_prepare_activations(ctx, src1, comb, aq_scoped, ads_scoped, aq, ads, use_cache, dst_overlaps_src1);

    const int  stride_col_aq  = nblocks * (A16_QK / 2);
    const int  stride_col_ads = nblocks;
    const bool use_subwarp    = a16_q5_subwarp_enabled() &&
                                (ne11 >= 1 && ne11 <= 8) &&
                                (ne00 == 256 || ne00 == 640 || ne00 == 704 || ne00 == 768);

    switch ((int) ne11) {
#define A16_Q5_CONCAT_CASE(N)                                                                \
        case N:                                                                              \
            if (use_subwarp) {                                                               \
                launch_a16_q5_subwarp<N, false, true>(src0->data, aq, ads,                   \
                        (float *) comb->data, nblocks, (int) ne01, stride_row_bytes,         \
                        stride_col_aq, stride_col_ads, stride_col_dst, stream,               \
                        0.0f, 0.0f, concat_src, concat_ne0, concat_s1);                      \
            } else {                                                                         \
                launch_a16_q5<N, false, true>(src0->data, aq, ads,                           \
                        (float *) comb->data, nblocks, (int) ne01, stride_row_bytes,         \
                        stride_col_aq, stride_col_ads, stride_col_dst, stream,               \
                        0.0f, 0.0f, concat_src, concat_ne0, concat_s1);                      \
            }                                                                                \
            break;
        A16_Q5_CONCAT_CASE(1) A16_Q5_CONCAT_CASE(2) A16_Q5_CONCAT_CASE(3) A16_Q5_CONCAT_CASE(4)
        A16_Q5_CONCAT_CASE(5) A16_Q5_CONCAT_CASE(6) A16_Q5_CONCAT_CASE(7) A16_Q5_CONCAT_CASE(8)
#undef A16_Q5_CONCAT_CASE
        default:
            GGML_ABORT("unsupported width for the sm_60 Q5_0 concat mat-vec");
    }
    if (use_cache && dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float inv_limit, const float limit) {
    a16_q5_dispatch<true>(ctx, src0, src1, dst, inv_limit, limit);
}

// ============================================================================
// Q8_0 tiny-M (1 <= M <= 16) matmul specialised for sm_60 (GP100).
// Fixes poor prefill utilisation (0.16-0.54 TFLOPs on M=4/12, K=3072, N=1024)
// and increases SM occupancy on decode (N=4, M=4/12).
// ============================================================================

template <int M_ROWS>
static __global__ void __launch_bounds__(128)
mul_mat_q8_small_m_prefill_sm60(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        const int n_blk,
        const int64_t w_row_blk,
        const int64_t x_col_stride,
        const int64_t y_col_stride) {
    const int tok  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float * x_col = x + (int64_t) tok * x_col_stride;
    float acc[M_ROWS];
#pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        acc[m] = 0.0f;
    }

    for (int ib = wid; ib < n_blk; ib += 4) {
        const float xv = x_col[ib * 32 + lane];
#pragma unroll
        for (int m = 0; m < M_ROWS; ++m) {
            const block_q8_0 * b = w + (int64_t) m * w_row_blk + ib;
            const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
            const float q = (float) b->qs[lane];
            acc[m] = fmaf(xv * q, d, acc[m]);
        }
    }

    __shared__ float s_red[M_ROWS][4];
#pragma unroll
    for (int m = 0; m < M_ROWS; ++m) {
        const float s = warp_reduce_sum<32>(acc[m]);
        if (lane == 0) {
            s_red[m][wid] = s;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < M_ROWS) {
        y[(int64_t) tok * y_col_stride + lane] =
            s_red[lane][0] + s_red[lane][1] + s_red[lane][2] + s_red[lane][3];
    }
}

static __global__ void __launch_bounds__(128)
mul_mat_q8_small_m_prefill_chunk4_sm60(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        const int M,
        const int n_blk,
        const int64_t w_row_blk,
        const int64_t x_col_stride,
        const int64_t y_col_stride) {
    const int tok  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float * x_col = x + (int64_t) tok * x_col_stride;
    __shared__ float s_red[4][4];

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int m_rem = min(4, M - m0);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int ib = wid; ib < n_blk; ib += 4) {
            const float xv = x_col[ib * 32 + lane];
#pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                if (dm < m_rem) {
                    const block_q8_0 * b = w + (int64_t) (m0 + dm) * w_row_blk + ib;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
                    acc[dm] = fmaf(xv * (float) b->qs[lane], d, acc[dm]);
                }
            }
        }
#pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
            const float s = warp_reduce_sum<32>(acc[dm]);
            if (lane == 0) {
                s_red[dm][wid] = s;
            }
        }
        __syncthreads();
        if (wid == 0 && lane < m_rem) {
            y[(int64_t) tok * y_col_stride + m0 + lane] =
                s_red[lane][0] + s_red[lane][1] + s_red[lane][2] + s_red[lane][3];
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(256)
mul_mat_q8_small_m_decode_sm60(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        const int n_blk,
        const int64_t w_row_blk,
        const int64_t x_col_stride,
        const int64_t y_col_stride) {
    const int tok  = blockIdx.x;
    const int m    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const block_q8_0 * w_row = w + (int64_t) m * w_row_blk;
    const float *      x_col = x + (int64_t) tok * x_col_stride;

    float acc = 0.0f;
    for (int ib = wid; ib < n_blk; ib += 8) {
        const float xv = x_col[ib * 32 + lane];
        const block_q8_0 * b = w_row + ib;
        const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
        acc = fmaf(xv * (float) b->qs[lane], d, acc);
    }

    acc = warp_reduce_sum<32>(acc);
    __shared__ float s_red[8];
    if (lane == 0) {
        s_red[wid] = acc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        y[(int64_t) tok * y_col_stride + m] =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] +
            s_red[4] + s_red[5] + s_red[6] + s_red[7];
    }
}

static __global__ void __launch_bounds__(128)
mul_mat_q8_m4_prefill_tn8_sm60(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        const int N,
        const int n_blk,
        const int64_t w_row_blk,
        const int64_t x_col_stride,
        const int64_t y_col_stride) {
    const int tok0 = blockIdx.x * 8;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float acc[4][8];
#pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc[dm][t] = 0.0f;
        }
    }

    if (tok0 + 7 < N) {
        for (int ib = wid; ib < n_blk; ib += 4) {
            float wf[4];
#pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const block_q8_0 * b = w + (int64_t) dm * w_row_blk + ib;
                const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
                wf[dm] = (float) b->qs[lane] * d;
            }
            const int64_t k_idx = (int64_t) ib * 32 + lane;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float xv = x[(int64_t) (tok0 + t) * x_col_stride + k_idx];
#pragma unroll
                for (int dm = 0; dm < 4; ++dm) {
                    acc[dm][t] = fmaf(wf[dm], xv, acc[dm][t]);
                }
            }
        }
    } else {
        for (int ib = wid; ib < n_blk; ib += 4) {
            float wf[4];
#pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const block_q8_0 * b = w + (int64_t) dm * w_row_blk + ib;
                const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
                wf[dm] = (float) b->qs[lane] * d;
            }
            const int64_t k_idx = (int64_t) ib * 32 + lane;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int tok = tok0 + t;
                if (tok < N) {
                    const float xv = x[(int64_t) tok * x_col_stride + k_idx];
#pragma unroll
                    for (int dm = 0; dm < 4; ++dm) {
                        acc[dm][t] = fmaf(wf[dm], xv, acc[dm][t]);
                    }
                }
            }
        }
    }

    __shared__ float s_red[4][4][8];
#pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float s = warp_reduce_sum<32>(acc[dm][t]);
            if (lane == 0) {
                s_red[wid][dm][t] = s;
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        const int dm  = lane >> 3;
        const int t   = lane & 7;
        const int tok = tok0 + t;
        if (tok < N) {
            y[(int64_t) tok * y_col_stride + dm] =
                s_red[0][dm][t] + s_red[1][dm][t] + s_red[2][dm][t] + s_red[3][dm][t];
        }
    }
}

static __global__ void __launch_bounds__(96)
mul_mat_q8_m12_prefill_tn8_sm60(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        const int N,
        const int n_blk,
        const int64_t w_row_blk,
        const int64_t x_col_stride,
        const int64_t y_col_stride) {
    const int tok0 = blockIdx.x * 8;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0   = wid * 4;

    float acc[4][8];
#pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc[dm][t] = 0.0f;
        }
    }

    __shared__ float s_x[8][128];

    for (int kb0 = 0; kb0 < n_blk; kb0 += 4) {
        for (int idx = threadIdx.x; idx < 8 * 128; idx += 96) {
            const int t   = idx >> 7;
            const int kk  = idx & 127;
            const int tok = tok0 + t;
            const int kb  = kb0 + (kk >> 5);
            s_x[t][kk] = (tok < N && kb < n_blk)
                ? x[(int64_t) tok * x_col_stride + (int64_t) kb0 * 32 + kk]
                : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int kb = kb0 + b;
            if (kb < n_blk) {
                float wf[4];
#pragma unroll
                for (int dm = 0; dm < 4; ++dm) {
                    const block_q8_0 * blk = w + (int64_t) (m0 + dm) * w_row_blk + kb;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t *) &blk->d));
                    wf[dm] = (float) blk->qs[lane] * d;
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float xv = s_x[t][b * 32 + lane];
#pragma unroll
                    for (int dm = 0; dm < 4; ++dm) {
                        acc[dm][t] = fmaf(wf[dm], xv, acc[dm][t]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
        const int row = m0 + dm;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float s = warp_reduce_sum<32>(acc[dm][t]);
            const int tok = tok0 + t;
            if (lane == 0 && tok < N) {
                y[(int64_t) tok * y_col_stride + row] = s;
            }
        }
    }
}

bool ggml_cuda_mul_mat_q8_small_m_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_SM60_Q8_SMALL_M") == nullptr || atoi(getenv("GGML_CUDA_SM60_Q8_SMALL_M")) != 0;
    if (!enabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[1] < 1 || src0->ne[1] > 16 || src0->ne[0] <= 0 || src0->ne[0] % QK8_0 != 0) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] || src1->ne[1] < 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q8_0) || src0->nb[1] % sizeof(block_q8_0) != 0 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_q8_small_m_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int n_blk        = (int) (src0->ne[0] / QK8_0);
    const int M            = (int) src0->ne[1];
    const int N            = (int) src1->ne[1];
    const int64_t w_row_b  = src0->nb[1] / (int64_t) sizeof(block_q8_0);
    const int64_t x_col_s  = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t y_col_s  = dst->nb[1]  / (int64_t) sizeof(float);
    const auto * w         = (const block_q8_0 *) src0->data;
    const auto * x         = (const float *) src1->data;
    auto * y               = (float *) dst->data;
    cudaStream_t stream    = ctx.stream();

    static const bool use_tn8 = getenv("GGML_CUDA_SM60_Q8_SMALL_M_TN8") == nullptr ||
        atoi(getenv("GGML_CUDA_SM60_Q8_SMALL_M_TN8")) != 0;

    if (N >= 16) {
        if (M == 4) {
            if (use_tn8) {
                mul_mat_q8_m4_prefill_tn8_sm60<<<(unsigned) ((N + 7) / 8), 128, 0, stream>>>(
                    w, x, y, N, n_blk, w_row_b, x_col_s, y_col_s);
            } else {
                mul_mat_q8_small_m_prefill_sm60<4><<<(unsigned) N, 128, 0, stream>>>(
                    w, x, y, n_blk, w_row_b, x_col_s, y_col_s);
            }
        } else if (M == 12) {
            if (use_tn8) {
                mul_mat_q8_m12_prefill_tn8_sm60<<<(unsigned) ((N + 7) / 8), 96, 0, stream>>>(
                    w, x, y, N, n_blk, w_row_b, x_col_s, y_col_s);
            } else {
                mul_mat_q8_small_m_prefill_sm60<12><<<(unsigned) N, 128, 0, stream>>>(
                    w, x, y, n_blk, w_row_b, x_col_s, y_col_s);
            }
        } else {
            mul_mat_q8_small_m_prefill_chunk4_sm60<<<(unsigned) N, 128, 0, stream>>>(
                w, x, y, M, n_blk, w_row_b, x_col_s, y_col_s);
        }
    } else if (a16_q8_sm60_enabled() && N <= 8 &&
            src0->ne[0] >= 64 && (src0->ne[0] % 64) == 0 && (src0->nb[1] % 4) == 0 &&
            src0->data != nullptr && ((uintptr_t) src0->data) % 4 == 0 &&
            src1->data != nullptr && dst->data != nullptr) {
        const bool vec4 = ((x_col_s & 3) == 0) && ((((uintptr_t) src1->data) & 15u) == 0);
        launch_q8_0_sm60_single_decode(
                w, x, y, n_blk, M, N, (int64_t) src0->nb[1], x_col_s, y_col_s, vec4, stream);
    } else {
        dim3 grid((unsigned) N, (unsigned) M, 1);
        mul_mat_q8_small_m_decode_sm60<<<grid, 256, 0, stream>>>(
            w, x, y, n_blk, w_row_b, x_col_s, y_col_s);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Fused dual small-M (1 <= M0, M1 <= 16) Q8_0 prefill matmul (N >= 16) on sm_60.
// Reads x ([K, N]) once per token CTA and computes both dst0 (M0) and dst1 (M1).
// ============================================================================

template <int M0, int M1>
static __global__ void __launch_bounds__(128)
mul_mat_q8_small_m_dual_prefill_sm60(
        const block_q8_0 * __restrict__ w0,
        const block_q8_0 * __restrict__ w1,
        const float * __restrict__ x,
        float * __restrict__ y0,
        float * __restrict__ y1,
        const int n_blk,
        const int64_t w0_row_blk,
        const int64_t w1_row_blk,
        const int64_t x_col_stride,
        const int64_t y0_col_stride,
        const int64_t y1_col_stride) {
    const int tok  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float * x_col = x + (int64_t) tok * x_col_stride;
    float acc0[M0];
    float acc1[M1];
#pragma unroll
    for (int m = 0; m < M0; ++m) {
        acc0[m] = 0.0f;
    }
#pragma unroll
    for (int m = 0; m < M1; ++m) {
        acc1[m] = 0.0f;
    }

    for (int ib = wid; ib < n_blk; ib += 4) {
        const float xv = x_col[ib * 32 + lane];
#pragma unroll
        for (int m = 0; m < M0; ++m) {
            const block_q8_0 * b = w0 + (int64_t) m * w0_row_blk + ib;
            const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
            acc0[m] = fmaf(xv * (float) b->qs[lane], d, acc0[m]);
        }
#pragma unroll
        for (int m = 0; m < M1; ++m) {
            const block_q8_0 * b = w1 + (int64_t) m * w1_row_blk + ib;
            const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
            acc1[m] = fmaf(xv * (float) b->qs[lane], d, acc1[m]);
        }
    }

    __shared__ float s_red0[M0][4];
    __shared__ float s_red1[M1][4];
#pragma unroll
    for (int m = 0; m < M0; ++m) {
        const float s = warp_reduce_sum<32>(acc0[m]);
        if (lane == 0) {
            s_red0[m][wid] = s;
        }
    }
#pragma unroll
    for (int m = 0; m < M1; ++m) {
        const float s = warp_reduce_sum<32>(acc1[m]);
        if (lane == 0) {
            s_red1[m][wid] = s;
        }
    }
    __syncthreads();

    if (wid == 0) {
        if (lane < M0) {
            y0[(int64_t) tok * y0_col_stride + lane] =
                s_red0[lane][0] + s_red0[lane][1] + s_red0[lane][2] + s_red0[lane][3];
        }
        if (lane < M1) {
            y1[(int64_t) tok * y1_col_stride + lane] =
                s_red1[lane][0] + s_red1[lane][1] + s_red1[lane][2] + s_red1[lane][3];
        }
    }
}

static __global__ void __launch_bounds__(128)
mul_mat_q8_small_m_dual_prefill_generic_sm60(
        const block_q8_0 * __restrict__ w0,
        const block_q8_0 * __restrict__ w1,
        const float * __restrict__ x,
        float * __restrict__ y0,
        float * __restrict__ y1,
        const int M0,
        const int M1,
        const int n_blk,
        const int64_t w0_row_blk,
        const int64_t w1_row_blk,
        const int64_t x_col_stride,
        const int64_t y0_col_stride,
        const int64_t y1_col_stride) {
    const int tok  = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int M    = M0 + M1;

    const float * x_col = x + (int64_t) tok * x_col_stride;
    __shared__ float s_red[4][4];

    for (int base = 0; base < M; base += 4) {
        const int m_rem = min(4, M - base);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int ib = wid; ib < n_blk; ib += 4) {
            const float xv = x_col[ib * 32 + lane];
#pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                if (dm < m_rem) {
                    const int idx = base + dm;
                    const block_q8_0 * b = (idx < M0)
                        ? (w0 + (int64_t) idx * w0_row_blk + ib)
                        : (w1 + (int64_t) (idx - M0) * w1_row_blk + ib);
                    const float d = __half2float(__ushort_as_half(*(const uint16_t *) &b->d));
                    acc[dm] = fmaf(xv * (float) b->qs[lane], d, acc[dm]);
                }
            }
        }
#pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
            const float s = warp_reduce_sum<32>(acc[dm]);
            if (lane == 0) {
                s_red[dm][wid] = s;
            }
        }
        __syncthreads();
        if (wid == 0 && lane < m_rem) {
            const int idx = base + lane;
            const float sum = s_red[lane][0] + s_red[lane][1] + s_red[lane][2] + s_red[lane][3];
            if (idx < M0) {
                y0[(int64_t) tok * y0_col_stride + idx] = sum;
            } else {
                y1[(int64_t) tok * y1_col_stride + (idx - M0)] = sum;
            }
        }
        if (base + 4 < M) {
            __syncthreads();
        }
    }
}

bool ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60_supported(
        const ggml_tensor * mm0, const ggml_tensor * mm1, const int cc) {
    static const bool dual_enabled = getenv("GGML_CUDA_FN_DUAL_MM_Q8_0") == nullptr || atoi(getenv("GGML_CUDA_FN_DUAL_MM_Q8_0")) != 0;
    static const bool enabled = getenv("GGML_CUDA_FN_DUAL_MM_Q8_0_SMALL_M_PREFILL") != nullptr &&
        atoi(getenv("GGML_CUDA_FN_DUAL_MM_Q8_0_SMALL_M_PREFILL")) != 0;
    if (!dual_enabled || !enabled || mm0 == nullptr || mm1 == nullptr) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (ggml_get_src_scale(mm0, 0) != nullptr || ggml_get_src_scale(mm0, 1) != nullptr ||
            ggml_get_src_scale(mm1, 0) != nullptr || ggml_get_src_scale(mm1, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * w0 = mm0->src[0];
    const ggml_tensor * w1 = mm1->src[0];
    const ggml_tensor * x  = mm0->src[1];
    if (w0 == nullptr || w1 == nullptr || x == nullptr || mm1->src[1] != x) {
        return false;
    }
    if (w0->type != GGML_TYPE_Q8_0 || w1->type != GGML_TYPE_Q8_0 ||
            x->type != GGML_TYPE_F32 || mm0->type != GGML_TYPE_F32 || mm1->type != GGML_TYPE_F32) {
        return false;
    }
    if ((w0->buffer != nullptr && ggml_backend_buffer_get_usage(w0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
            (w1->buffer != nullptr && ggml_backend_buffer_get_usage(w1->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        return false;
    }
    for (const ggml_tensor * t : { w0, w1, x, mm0, mm1 }) {
        if (t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    const int64_t K  = w0->ne[0];
    const int64_t M0 = w0->ne[1];
    const int64_t M1 = w1->ne[1];
    const int64_t N  = x->ne[1];
    if (K <= 0 || K % QK8_0 != 0 || w1->ne[0] != K || x->ne[0] != K) {
        return false;
    }
    if (M0 < 1 || M0 > 16 || M1 < 1 || M1 > 16 || N < 16) {
        return false;
    }
    if (mm0->ne[0] != M0 || mm1->ne[0] != M1 || mm0->ne[1] != N || mm1->ne[1] != N) {
        return false;
    }
    if (w0->nb[0] != sizeof(block_q8_0) || w1->nb[0] != sizeof(block_q8_0) ||
            w0->nb[1] % sizeof(block_q8_0) != 0 || w1->nb[1] % sizeof(block_q8_0) != 0 ||
            x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
            mm0->nb[0] != sizeof(float) || mm0->nb[1] % sizeof(float) != 0 ||
            mm1->nb[0] != sizeof(float) || mm1->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(w0) || !ggml_is_contiguous(w1) ||
            !ggml_is_contiguous(mm0) || !ggml_is_contiguous(mm1)) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm0, const ggml_tensor * mm1,
        ggml_tensor * dst0, ggml_tensor * dst1) {
    const ggml_tensor * w0 = mm0->src[0];
    const ggml_tensor * w1 = mm1->src[0];
    const ggml_tensor * x  = mm0->src[1];

    const int n_blk        = (int) (w0->ne[0] / QK8_0);
    const int M0           = (int) w0->ne[1];
    const int M1           = (int) w1->ne[1];
    const int N            = (int) x->ne[1];
    const int64_t w0_row_b = w0->nb[1]   / (int64_t) sizeof(block_q8_0);
    const int64_t w1_row_b = w1->nb[1]   / (int64_t) sizeof(block_q8_0);
    const int64_t x_col_s  = x->nb[1]    / (int64_t) sizeof(float);
    const int64_t y0_col_s = dst0->nb[1] / (int64_t) sizeof(float);
    const int64_t y1_col_s = dst1->nb[1] / (int64_t) sizeof(float);
    const auto * w0_d      = (const block_q8_0 *) w0->data;
    const auto * w1_d      = (const block_q8_0 *) w1->data;
    const auto * x_d       = (const float *) x->data;
    auto * y0_d            = (float *) dst0->data;
    auto * y1_d            = (float *) dst1->data;
    cudaStream_t stream    = ctx.stream();

    if (M0 == 12 && M1 == 4) {
        mul_mat_q8_small_m_dual_prefill_sm60<12, 4><<<(unsigned) N, 128, 0, stream>>>(
            w0_d, w1_d, x_d, y0_d, y1_d, n_blk, w0_row_b, w1_row_b, x_col_s, y0_col_s, y1_col_s);
    } else if (M0 == 4 && M1 == 12) {
        mul_mat_q8_small_m_dual_prefill_sm60<12, 4><<<(unsigned) N, 128, 0, stream>>>(
            w1_d, w0_d, x_d, y1_d, y0_d, n_blk, w1_row_b, w0_row_b, x_col_s, y1_col_s, y0_col_s);
    } else {
        mul_mat_q8_small_m_dual_prefill_generic_sm60<<<(unsigned) N, 128, 0, stream>>>(
            w0_d, w1_d, x_d, y0_d, y1_d, M0, M1, n_blk, w0_row_b, w1_row_b, x_col_s, y0_col_s, y1_col_s);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Fused multi (2..6) same-input Q5_0/F16/small-Q8_0 HFMA2 decode mat-vec (ne11 <= 8) on sm_60.
// Quantizes/reuses src1 (a16_cache) once and launches a single NW=2, RB=4 kernel
// covering rows 0 .. sum_M - 1; each CTA stays inside one segment so the
// Q5_0 vs F16 branch is uniform per CTA. Q5_0 inner dot product is bit-identical
// to mul_mat_vec_q5_0_a16. Small Q8_0 weights (ne01 <= 128) resolve through mm.cu's
// pinned F16 cache and run as standard F16 segments.
// ============================================================================

// Defined in mm.cu (pinned small Q8_0 -> F16 weight cache + fallback op).
bool ggml_cuda_q8_0_small_f16_cache_enabled();
bool ggml_cuda_q8_0_small_f16_weight_ok_ext(const ggml_tensor * src0);
const half * ggml_cuda_q8_0_small_f16_cache_get_ext(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, bool allow_populate);
void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

static constexpr int A16_MULTI_MAX_K = 6;

static __device__ __forceinline__ void a16_load_f16_halfblock(
        const char * __restrict__ xr, const int kb, const int kh, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    const uint4 * xp = (const uint4 *) ((const uint16_t *) xr + kb * A16_QK + kh * 8);
    const uint4 lo = __ldg(xp);
    const uint4 hi = __ldg(xp + 2);
    const int t0 = __byte_perm(lo.x, lo.y, 0x5410);
    const int t1 = __byte_perm(hi.x, hi.y, 0x5410);
    const int t2 = __byte_perm(lo.x, lo.y, 0x7632);
    const int t3 = __byte_perm(hi.x, hi.y, 0x7632);
    const int t4 = __byte_perm(lo.z, lo.w, 0x5410);
    const int t5 = __byte_perm(hi.z, hi.w, 0x5410);
    const int t6 = __byte_perm(lo.z, lo.w, 0x7632);
    const int t7 = __byte_perm(hi.z, hi.w, 0x7632);
    w[0] = *((const half2 *) &t0);
    w[1] = *((const half2 *) &t1);
    w[2] = *((const half2 *) &t2);
    w[3] = *((const half2 *) &t3);
    w[4] = *((const half2 *) &t4);
    w[5] = *((const half2 *) &t5);
    w[6] = *((const half2 *) &t6);
    w[7] = *((const half2 *) &t7);
#else
    GGML_UNUSED_VARS(xr, kb, kh, w);
    NO_DEVICE_CODE;
#endif
}

struct a16_q5_multi_args {
    const void * vx[A16_MULTI_MAX_K];
    float *      dst[A16_MULTI_MAX_K];
    int          row_off[A16_MULTI_MAX_K];
    int          stride_row[A16_MULTI_MAX_K];
    int          stride_dst[A16_MULTI_MAX_K];
    uint8_t      is_f16[A16_MULTI_MAX_K];
    int          k;
};

template <bool IS_F16, int ncols_dst, int nwarps, int nrows_block, bool IS_Q4 = false>
static __device__ __forceinline__ void a16_multi_k_loop(
        const char * const xbase, const int stride_row_bytes,
        const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int stride_col_aq, const int stride_col_ads,
        const int tid, const int nthreads,
        float (&sumf)[ncols_dst][nrows_block]) {
#if defined(FP16_AVAILABLE)
    const half2 magic = __float2half2_rn(IS_Q4 ? 1032.0f : 1040.0f);
    if constexpr (IS_F16) {
        GGML_UNUSED(magic);
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            sumf[j][i] = 0.0f;
        }
    }

    static_assert(A16_QK == 32 && (WARP_SIZE * nwarps) % 2 == 0, "expected A16_QK=32 and even nthreads");
    const size_t  aq_col_step  = (size_t) stride_col_aq;
    const size_t  ads_col_step = (size_t) stride_col_ads;
    const size_t  row_step     = (size_t) stride_row_bytes;
    if constexpr (ncols_dst == 1) {
        GGML_UNUSED_VARS(aq_col_step, ads_col_step);
    }
    if constexpr (nrows_block == 1) {
        GGML_UNUSED(row_step);
    }
    const half2 * aq_t  = aq  + (size_t) tid * (A16_QK / 4);
    const half2 * ads_t = ads + (tid >> 1);

    for (int t = tid; t < 2*nblocks; t += nthreads, aq_t += (size_t) nthreads * (A16_QK / 4), ads_t += (nthreads >> 1)) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];
        const half2 * ap   = aq_t;
        const half2 * adsp = ads_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int4 av = __ldg((const int4 *) (ap + 4*c2));
                a[j][4*c2 + 0] = *((const half2 *) &av.x);
                a[j][4*c2 + 1] = *((const half2 *) &av.y);
                a[j][4*c2 + 2] = *((const half2 *) &av.z);
                a[j][4*c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __half2float(a16_u16_to_half(__ldg((const uint16_t *) adsp)));
            if constexpr (ncols_dst > 1) {
                if (j + 1 < ncols_dst) {
                    ap   += aq_col_step;
                    adsp += ads_col_step;
                }
            }
        }

        const char * xr = xbase;
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            half2 w[8];
            float d = 1.0f;
            if constexpr (IS_F16) {
                GGML_UNUSED(d);
                a16_load_f16_halfblock(xr, kb, kh, w);
            } else if constexpr (IS_Q4) {
                d = a16_dequant_q4_halfblock(xr, kb, kh, magic, w);
            } else {
                d = a16_dequant_q5_halfblock(xr, kb, kh, magic, w);
            }

#pragma unroll
            for (int j = 0; j + 1 < ncols_dst; j += 2) {
                half2 s0 = __hmul2(w[0], a[j + 0][0]);
                half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    s0 = __hfma2(w[c], a[j + 0][c], s0);
                    s1 = __hfma2(w[c], a[j + 1][c], s1);
                }
                const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                if constexpr (IS_F16) {
                    sumf[j + 0][i] += yd[j + 0]*f2.x;
                    sumf[j + 1][i] += yd[j + 1]*f2.y;
                } else {
                    sumf[j + 0][i] += yd[j + 0]*(d*f2.x);
                    sumf[j + 1][i] += yd[j + 1]*(d*f2.y);
                }
            }
            if constexpr ((ncols_dst & 1) != 0) {
                constexpr int jt = ncols_dst - 1;
                half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    sacc = __hfma2(w[c], a[jt][c], sacc);
                }
                const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                if constexpr (IS_F16) {
                    sumf[jt][i] += yd[jt]*af;
                } else {
                    sumf[jt][i] += yd[jt]*(d*af);
                }
            }
            if constexpr (nrows_block > 1) {
                if (i + 1 < nrows_block) {
                    xr += row_step;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    NO_DEVICE_CODE;
#endif
}

template <int ncols_dst, int nwarps = 2, int nrows_block = 4>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        (ncols_dst >= 5 ? 2 : 4)*(A16_NWARPS/nwarps))
mul_mat_vec_q5_0_a16_multi(
        const a16_q5_multi_args args, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int stride_col_aq, const int stride_col_ads) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    const int g_row0   = blockIdx.x*nrows_block;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;

    const void * vx;
    float *      dst;
    int          row0;
    int          stride_row_bytes;
    int          stride_col_dst;
    bool         seg_is_f16;
    if (args.k > 5 && g_row0 >= args.row_off[5]) {
        vx               = args.vx[5];
        dst              = args.dst[5];
        row0             = g_row0 - args.row_off[5];
        stride_row_bytes = args.stride_row[5];
        stride_col_dst   = args.stride_dst[5];
        seg_is_f16       = args.is_f16[5] != 0;
    } else if (args.k > 4 && g_row0 >= args.row_off[4]) {
        vx               = args.vx[4];
        dst              = args.dst[4];
        row0             = g_row0 - args.row_off[4];
        stride_row_bytes = args.stride_row[4];
        stride_col_dst   = args.stride_dst[4];
        seg_is_f16       = args.is_f16[4] != 0;
    } else if (args.k > 3 && g_row0 >= args.row_off[3]) {
        vx               = args.vx[3];
        dst              = args.dst[3];
        row0             = g_row0 - args.row_off[3];
        stride_row_bytes = args.stride_row[3];
        stride_col_dst   = args.stride_dst[3];
        seg_is_f16       = args.is_f16[3] != 0;
    } else if (args.k > 2 && g_row0 >= args.row_off[2]) {
        vx               = args.vx[2];
        dst              = args.dst[2];
        row0             = g_row0 - args.row_off[2];
        stride_row_bytes = args.stride_row[2];
        stride_col_dst   = args.stride_dst[2];
        seg_is_f16       = args.is_f16[2] != 0;
    } else if (args.k > 1 && g_row0 >= args.row_off[1]) {
        vx               = args.vx[1];
        dst              = args.dst[1];
        row0             = g_row0 - args.row_off[1];
        stride_row_bytes = args.stride_row[1];
        stride_col_dst   = args.stride_dst[1];
        seg_is_f16       = args.is_f16[1] != 0;
    } else {
        vx               = args.vx[0];
        dst              = args.dst[0];
        row0             = g_row0;
        stride_row_bytes = args.stride_row[0];
        stride_col_dst   = args.stride_dst[0];
        seg_is_f16       = args.is_f16[0] != 0;
    }

    float sumf[ncols_dst][nrows_block];
    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    if (seg_is_f16) {
        a16_multi_k_loop<true, ncols_dst, nwarps, nrows_block>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    } else {
        a16_multi_k_loop<false, ncols_dst, nwarps, nrows_block>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == (unsigned int) i) {
                    dst[(size_t) j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                if (threadIdx.x == (unsigned int) i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][i];
                    }
                    dst[(size_t) j*stride_col_dst + row0 + i] = acc;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(args, aq, ads, nblocks, stride_col_aq, stride_col_ads);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Dedicated Q4_0/F16 multi-MM decode kernel (1 <= ncols_dst <= 4) so mul_mat_vec_q5_0_a16_multi
// remains untouched with zero register bloat.
template <int ncols_dst, int nwarps = 2, int nrows_block = 4>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        4*(A16_NWARPS/nwarps))
mul_mat_vec_q4_0_a16_multi(
        const a16_q5_multi_args args, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int stride_col_aq, const int stride_col_ads) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK4_0 && sizeof(block_q4_0) == 18, "unexpected block_q4_0 layout");
    static_assert(ncols_dst >= 1 && ncols_dst <= 4, "q4_0_a16_multi expects 1 <= ncols_dst <= 4");
    const int g_row0   = blockIdx.x*nrows_block;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;

    const void * vx;
    float *      dst;
    int          row0;
    int          stride_row_bytes;
    int          stride_col_dst;
    bool         seg_is_f16;
    if (args.k > 5 && g_row0 >= args.row_off[5]) {
        vx               = args.vx[5];
        dst              = args.dst[5];
        row0             = g_row0 - args.row_off[5];
        stride_row_bytes = args.stride_row[5];
        stride_col_dst   = args.stride_dst[5];
        seg_is_f16       = args.is_f16[5] != 0;
    } else if (args.k > 4 && g_row0 >= args.row_off[4]) {
        vx               = args.vx[4];
        dst              = args.dst[4];
        row0             = g_row0 - args.row_off[4];
        stride_row_bytes = args.stride_row[4];
        stride_col_dst   = args.stride_dst[4];
        seg_is_f16       = args.is_f16[4] != 0;
    } else if (args.k > 3 && g_row0 >= args.row_off[3]) {
        vx               = args.vx[3];
        dst              = args.dst[3];
        row0             = g_row0 - args.row_off[3];
        stride_row_bytes = args.stride_row[3];
        stride_col_dst   = args.stride_dst[3];
        seg_is_f16       = args.is_f16[3] != 0;
    } else if (args.k > 2 && g_row0 >= args.row_off[2]) {
        vx               = args.vx[2];
        dst              = args.dst[2];
        row0             = g_row0 - args.row_off[2];
        stride_row_bytes = args.stride_row[2];
        stride_col_dst   = args.stride_dst[2];
        seg_is_f16       = args.is_f16[2] != 0;
    } else if (args.k > 1 && g_row0 >= args.row_off[1]) {
        vx               = args.vx[1];
        dst              = args.dst[1];
        row0             = g_row0 - args.row_off[1];
        stride_row_bytes = args.stride_row[1];
        stride_col_dst   = args.stride_dst[1];
        seg_is_f16       = args.is_f16[1] != 0;
    } else {
        vx               = args.vx[0];
        dst              = args.dst[0];
        row0             = g_row0;
        stride_row_bytes = args.stride_row[0];
        stride_col_dst   = args.stride_dst[0];
        seg_is_f16       = args.is_f16[0] != 0;
    }

    float sumf[ncols_dst][nrows_block];
    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    if (seg_is_f16) {
        a16_multi_k_loop<true, ncols_dst, nwarps, nrows_block, true>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    } else {
        a16_multi_k_loop<false, ncols_dst, nwarps, nrows_block, true>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == (unsigned int) i) {
                    dst[(size_t) j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                if (threadIdx.x == (unsigned int) i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][i];
                    }
                    dst[(size_t) j*stride_col_dst + row0 + i] = acc;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(args, aq, ads, nblocks, stride_col_aq, stride_col_ads);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

static bool a16_multi_q4_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_MULTI_Q4") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_MULTI_Q4")) != 0;
    return enabled;
}

static bool a16_f16_seg_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % A16_QK != 0 || src0->ne[1] % 4 != 0) {
        return false;
    }
    if (src0->ne[0] / A16_QK > INT_MAX || src0->ne[1] > INT_MAX || src0->nb[1] > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src0->nb[0] != sizeof(ggml_fp16_t) || src0->nb[1] % 16 != 0) {
        return false;
    }
    if (src0->data == nullptr || ((uintptr_t) src0->data) % 16 != 0) {
        return false;
    }
    if (src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > A16_MAX_COLS) {
        return false;
    }
    return true;
}

bool ggml_cuda_mul_mat_vec_q5_0_a16_multi_supported(
        const ggml_tensor * const * mms, const int k, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_FN_MULTI_MM_DECODE") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_DECODE")) != 0;
    if (!enabled || mms == nullptr || k < 2 || k > A16_MULTI_MAX_K) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    const ggml_tensor * first = mms[0];
    if (first == nullptr || first->op != GGML_OP_MUL_MAT ||
            first->src[0] == nullptr || first->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1->ne[1] < 1 || src1->ne[1] > 8 || !ggml_is_contiguous(src1)) {
        return false;
    }
    const bool q8_small_f16_ok = ggml_cuda_q8_0_small_f16_cache_enabled();
    bool has_q4 = false;
    bool has_q5 = false;
    int64_t sum_M = 0;
    for (int idx = 0; idx < k; ++idx) {
        const ggml_tensor * mm = mms[idx];
        if (mm == nullptr || mm->op != GGML_OP_MUL_MAT ||
                mm->src[0] == nullptr || mm->src[1] != src1) {
            return false;
        }
        if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
            return false;
        }
        if (mm->src[0]->buffer != nullptr &&
                ggml_backend_buffer_get_usage(mm->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
        const ggml_tensor * w = mm->src[0];
        bool seg_ok = false;
        if (w->type == GGML_TYPE_F16) {
            seg_ok = a16_f16_seg_supported(w, src1, mm);
        } else if (w->type == GGML_TYPE_Q8_0) {
            seg_ok = q8_small_f16_ok &&
                     ggml_cuda_q8_0_small_f16_weight_ok_ext(w) &&
                     src1->type == GGML_TYPE_F32 &&
                     mm->type == GGML_TYPE_F32 &&
                     src1->data != nullptr &&
                     mm->data != nullptr &&
                     src1->ne[2] == 1 && src1->ne[3] == 1 &&
                     mm->ne[2] == 1 && mm->ne[3] == 1 &&
                     w->ne[0] == src1->ne[0] &&
                     mm->ne[0] == w->ne[1] &&
                     mm->ne[1] == src1->ne[1] &&
                     (w->ne[1] % 4) == 0 &&
                     (w->ne[0] * (int64_t) sizeof(half)) <= (int64_t) INT_MAX &&
                     src1->nb[0] == sizeof(float) && (src1->nb[1] % sizeof(float)) == 0 &&
                     mm->nb[0] == sizeof(float) && (mm->nb[1] % sizeof(float)) == 0 &&
                     ggml_is_contiguous(mm) &&
                     src1->ne[1] >= 1 && src1->ne[1] <= A16_MAX_COLS;
        } else if (w->type == GGML_TYPE_Q4_0) {
            if (!a16_multi_q4_enabled() || has_q5 || src1->ne[1] > 4) {
                return false;
            }
            has_q4 = true;
            seg_ok = ggml_cuda_mul_mat_vec_q4_0_a16_supported(w, src1, mm, cc);
        } else {
            if (has_q4) {
                return false;
            }
            has_q5 = true;
            seg_ok = ggml_cuda_mul_mat_vec_q5_0_a16_supported(w, src1, mm, cc);
        }
        if (!seg_ok) {
            return false;
        }
        if (w->ne[1] > INT_MAX - sum_M) {
            return false;
        }
        sum_M += w->ne[1];
    }
    return sum_M >= 64 && sum_M % 4 == 0;
}

static bool a16_multi_nw1_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_MULTI_NW1") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_MULTI_NW1")) != 0;
    return enabled;
}

static bool a16_multi_1rpw_enabled() {
    static const bool enabled = getenv("GGML_CUDA_A16_MULTI_1RPW") != nullptr &&
        atoi(getenv("GGML_CUDA_A16_MULTI_1RPW")) != 0;
    return enabled;
}

// 1-row-per-warp Q5_0/F16 multi-MM decode kernel (zero SMEM, zero __syncthreads(), lower register pressure).
template <int ncols_dst, int nwarps = 4>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        (ncols_dst >= 5 ? 2 : 4))
mul_mat_vec_q5_0_a16_multi_1rpw(
        const a16_q5_multi_args args, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int stride_col_aq, const int stride_col_ads) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    const int g_row0 = (int) blockIdx.x * nwarps;
    const int lane   = (int) threadIdx.x;
    const int wid    = (int) threadIdx.y;

    const void * vx;
    float *      dst;
    int          row0;
    int          stride_row_bytes;
    int          stride_col_dst;
    bool         seg_is_f16;
    if (args.k > 5 && g_row0 >= args.row_off[5]) {
        vx               = args.vx[5];
        dst              = args.dst[5];
        row0             = g_row0 - args.row_off[5];
        stride_row_bytes = args.stride_row[5];
        stride_col_dst   = args.stride_dst[5];
        seg_is_f16       = args.is_f16[5] != 0;
    } else if (args.k > 4 && g_row0 >= args.row_off[4]) {
        vx               = args.vx[4];
        dst              = args.dst[4];
        row0             = g_row0 - args.row_off[4];
        stride_row_bytes = args.stride_row[4];
        stride_col_dst   = args.stride_dst[4];
        seg_is_f16       = args.is_f16[4] != 0;
    } else if (args.k > 3 && g_row0 >= args.row_off[3]) {
        vx               = args.vx[3];
        dst              = args.dst[3];
        row0             = g_row0 - args.row_off[3];
        stride_row_bytes = args.stride_row[3];
        stride_col_dst   = args.stride_dst[3];
        seg_is_f16       = args.is_f16[3] != 0;
    } else if (args.k > 2 && g_row0 >= args.row_off[2]) {
        vx               = args.vx[2];
        dst              = args.dst[2];
        row0             = g_row0 - args.row_off[2];
        stride_row_bytes = args.stride_row[2];
        stride_col_dst   = args.stride_dst[2];
        seg_is_f16       = args.is_f16[2] != 0;
    } else if (args.k > 1 && g_row0 >= args.row_off[1]) {
        vx               = args.vx[1];
        dst              = args.dst[1];
        row0             = g_row0 - args.row_off[1];
        stride_row_bytes = args.stride_row[1];
        stride_col_dst   = args.stride_dst[1];
        seg_is_f16       = args.is_f16[1] != 0;
    } else {
        vx               = args.vx[0];
        dst              = args.dst[0];
        row0             = g_row0;
        stride_row_bytes = args.stride_row[0];
        stride_col_dst   = args.stride_dst[0];
        seg_is_f16       = args.is_f16[0] != 0;
    }

    const int row = row0 + wid;
    const char * const xbase = (const char *) vx + (size_t) row * (size_t) stride_row_bytes;
    float sumf[ncols_dst][1];
    if (seg_is_f16) {
        a16_multi_k_loop<true, ncols_dst, 1, 1>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, lane, WARP_SIZE, sumf);
    } else {
        a16_multi_k_loop<false, ncols_dst, 1, 1>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, lane, WARP_SIZE, sumf);
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float v = warp_reduce_sum(sumf[j][0]);
        if (lane == 0) {
            dst[(size_t) j * (size_t) stride_col_dst + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(args, aq, ads, nblocks, stride_col_aq, stride_col_ads);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// ============================================================================
// Fast sm_60 all-F16 multi-MM decode GEMV (ne11 <= 8, K % 32 == 0).
// Uses 100% coalesced 16B uint4 weight loads (512B/warp = 4x 128B cache lines),
// raw F32 src1 staged bank-conflict-free in SMEM (s_x[u][j][lane*9+c]), exact FP32
// FMA accumulation (zero FP16 overflow / activation-quant drift), and 1 warp/row
// (NWARPS=8 -> 160 CTAs / 22.9 warps/SM on M=512+768, 95.2% wave efficiency on 56 SMs).
// ============================================================================

template <int ncols_dst>
static __device__ __forceinline__ void f16_dot_u4_sm60(
        const uint4 wv,
        const float * __restrict__ s_x,
        const int lane,
        float (&sumf)[ncols_dst]) {
#if defined(FP16_AVAILABLE)
    const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&wv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&wv.w));
    const int off = lane * 9;
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float * xp = s_x + j * 288 + off;
        sumf[j] = fmaf(f0.x, xp[0], sumf[j]);
        sumf[j] = fmaf(f0.y, xp[1], sumf[j]);
        sumf[j] = fmaf(f1.x, xp[2], sumf[j]);
        sumf[j] = fmaf(f1.y, xp[3], sumf[j]);
        sumf[j] = fmaf(f2.x, xp[4], sumf[j]);
        sumf[j] = fmaf(f2.y, xp[5], sumf[j]);
        sumf[j] = fmaf(f3.x, xp[6], sumf[j]);
        sumf[j] = fmaf(f3.y, xp[7], sumf[j]);
    }
#else
    GGML_UNUSED_VARS(wv, s_x, lane, sumf);
    NO_DEVICE_CODE;
#endif
}

template <int ncols_dst, int NWARPS, int K_TILE_UNITS>
static __global__ void __launch_bounds__(WARP_SIZE * NWARPS,
        (ncols_dst >= 5 ? 2 : 3) * (8 / NWARPS))
mul_mat_vec_f16_multi_sm60(
        const a16_q5_multi_args args,
        const float * __restrict__ x,
        const int K,
        const int stride_col_x) {
#if defined(FP16_AVAILABLE)
    constexpr int K_TILE = 256 * K_TILE_UNITS;
    constexpr int NTHR   = WARP_SIZE * NWARPS;

    const int g_row0 = (int) blockIdx.x * NWARPS;
    const int tid    = (int) threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    // Each segment's row count is divisible by NWARPS (8 when all_div8, else 4),
    // so every CTA stays strictly within one segment.
    const void * vx;
    float *      dst;
    int          row0;
    int          stride_row_bytes;
    int          stride_col_dst;
    if (args.k > 5 && g_row0 >= args.row_off[5]) {
        vx               = args.vx[5];
        dst              = args.dst[5];
        row0             = g_row0 - args.row_off[5];
        stride_row_bytes = args.stride_row[5];
        stride_col_dst   = args.stride_dst[5];
    } else if (args.k > 4 && g_row0 >= args.row_off[4]) {
        vx               = args.vx[4];
        dst              = args.dst[4];
        row0             = g_row0 - args.row_off[4];
        stride_row_bytes = args.stride_row[4];
        stride_col_dst   = args.stride_dst[4];
    } else if (args.k > 3 && g_row0 >= args.row_off[3]) {
        vx               = args.vx[3];
        dst              = args.dst[3];
        row0             = g_row0 - args.row_off[3];
        stride_row_bytes = args.stride_row[3];
        stride_col_dst   = args.stride_dst[3];
    } else if (args.k > 2 && g_row0 >= args.row_off[2]) {
        vx               = args.vx[2];
        dst              = args.dst[2];
        row0             = g_row0 - args.row_off[2];
        stride_row_bytes = args.stride_row[2];
        stride_col_dst   = args.stride_dst[2];
    } else if (args.k > 1 && g_row0 >= args.row_off[1]) {
        vx               = args.vx[1];
        dst              = args.dst[1];
        row0             = g_row0 - args.row_off[1];
        stride_row_bytes = args.stride_row[1];
        stride_col_dst   = args.stride_dst[1];
    } else {
        vx               = args.vx[0];
        dst              = args.dst[0];
        row0             = g_row0;
        stride_row_bytes = args.stride_row[0];
        stride_col_dst   = args.stride_dst[0];
    }

    const int row = row0 + wid;
    const char * const row_ptr = (const char *) vx + (size_t) row * (size_t) stride_row_bytes;

    __shared__ float s_x[K_TILE_UNITS][ncols_dst][288];
    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    int k0 = 0;
    for (; k0 + K_TILE <= K; k0 += K_TILE) {
#pragma unroll
        for (int base = 0; base < K_TILE; base += NTHR) {
            const int idx     = base + tid;
            const int u       = idx >> 8;
            const int pos     = idx & 255;
            const int dst_off = (pos >> 3) * 9 + (pos & 7);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                s_x[u][j][dst_off] = __ldg(x + (size_t) j * (size_t) stride_col_x + k0 + idx);
            }
        }
        __syncthreads();

        const uint4 * wp = (const uint4 *) (row_ptr + (size_t) k0 * sizeof(uint16_t));
        uint4 wv[K_TILE_UNITS];
#pragma unroll
        for (int u = 0; u < K_TILE_UNITS; ++u) {
            wv[u] = __ldg(wp + u * 32 + lane);
        }
#pragma unroll
        for (int u = 0; u < K_TILE_UNITS; ++u) {
            f16_dot_u4_sm60<ncols_dst>(wv[u], &s_x[u][0][0], lane, sumf);
        }
        __syncthreads();
    }

    if (k0 < K) {
        const int k_rem = K - k0;
        for (int idx = tid; idx < k_rem; idx += NTHR) {
            const int u       = idx >> 8;
            const int pos     = idx & 255;
            const int dst_off = (pos >> 3) * 9 + (pos & 7);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                s_x[u][j][dst_off] = __ldg(x + (size_t) j * (size_t) stride_col_x + k0 + idx);
            }
        }
        __syncthreads();

        const uint4 * wp = (const uint4 *) (row_ptr + (size_t) k0 * sizeof(uint16_t));
#pragma unroll
        for (int u = 0; u < K_TILE_UNITS; ++u) {
            if (u * 256 + lane * 8 < k_rem) {
                const uint4 wv = __ldg(wp + u * 32 + lane);
                f16_dot_u4_sm60<ncols_dst>(wv, &s_x[u][0][0], lane, sumf);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float v = warp_reduce_sum<32>(sumf[j]);
        if (lane == 0) {
            dst[(size_t) j * (size_t) stride_col_dst + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(args, x, K, stride_col_x);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

static void launch_f16_multi_sm60(
        const a16_q5_multi_args & args, const float * x, const int K, const int stride_col_x,
        const int sum_M, const int ne11, const bool all_div8, cudaStream_t stream) {
    const bool use_nw8 = all_div8 && (sum_M >= 896);
    if (use_nw8) {
        const dim3 grid((unsigned int) (sum_M / 8), 1, 1);
        const dim3 block(8 * WARP_SIZE, 1, 1);
        switch (ne11) {
#define F16_MULTI_NW8_CASE(N)                                                                \
            case N:                                                                          \
                mul_mat_vec_f16_multi_sm60<N, 8, (N <= 4 ? 2 : 1)><<<grid, block, 0, stream>>>( \
                        args, x, K, stride_col_x);                                           \
                return;
            F16_MULTI_NW8_CASE(1) F16_MULTI_NW8_CASE(2) F16_MULTI_NW8_CASE(3) F16_MULTI_NW8_CASE(4)
            F16_MULTI_NW8_CASE(5) F16_MULTI_NW8_CASE(6) F16_MULTI_NW8_CASE(7) F16_MULTI_NW8_CASE(8)
#undef F16_MULTI_NW8_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 multi F16 nw8 mat-vec");
        }
    } else {
        const dim3 grid((unsigned int) (sum_M / 4), 1, 1);
        const dim3 block(4 * WARP_SIZE, 1, 1);
        switch (ne11) {
#define F16_MULTI_NW4_CASE(N)                                                                \
            case N:                                                                          \
                mul_mat_vec_f16_multi_sm60<N, 4, (N <= 4 ? 2 : 1)><<<grid, block, 0, stream>>>( \
                        args, x, K, stride_col_x);                                           \
                return;
            F16_MULTI_NW4_CASE(1) F16_MULTI_NW4_CASE(2) F16_MULTI_NW4_CASE(3) F16_MULTI_NW4_CASE(4)
            F16_MULTI_NW4_CASE(5) F16_MULTI_NW4_CASE(6) F16_MULTI_NW4_CASE(7) F16_MULTI_NW4_CASE(8)
#undef F16_MULTI_NW4_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 multi F16 nw4 mat-vec");
        }
    }
}

void ggml_cuda_mul_mat_vec_q5_0_a16_multi(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * mms, const int k) {
    GGML_ASSERT(k >= 2 && k <= A16_MULTI_MAX_K);
    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t ne00    = src1->ne[0];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);
    cudaStream_t  stream  = ctx.stream();

    a16_q5_multi_args args = {};
    args.k = k;
    int sum_M = 0;
    bool all_f16  = true;
    bool all_div8 = true;
    bool has_q4   = false;
    bool has_q5   = false;
    bool cap_checked = false;
    bool capturing   = false;
    const size_t src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1 = s0 + src1_bytes;
    bool any_dst_overlaps_src1 = false;
    for (int idx = 0; idx < k; ++idx) {
        const ggml_tensor * w = mms[idx]->src[0];
        ggml_tensor *       d = mms[idx];
        const void * vx_ptr     = nullptr;
        int          stride_row = 0;
        bool         seg_f16    = false;
        bool         seg_q4     = false;
        if (w->type == GGML_TYPE_F16) {
            vx_ptr     = w->data;
            stride_row = (int) w->nb[1];
            seg_f16    = true;
        } else if (w->type == GGML_TYPE_Q8_0) {
            if (!cap_checked) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
                    (void) cudaGetLastError();
                    capturing = true;
                } else {
                    capturing = (cap_status != cudaStreamCaptureStatusNone);
                }
                cap_checked = true;
            }
            const half * w_f16 = ggml_cuda_q8_0_small_f16_cache_get_ext(ctx, w, !capturing);
            if (w_f16 == nullptr) {
                for (int j = 0; j < k; ++j) {
                    ggml_cuda_op_mul_mat(ctx, mms[j]);
                }
                return;
            }
            vx_ptr     = w_f16;
            stride_row = (int) (w->ne[0] * (int64_t) sizeof(half));
            seg_f16    = true;
        } else if (w->type == GGML_TYPE_Q4_0) {
            vx_ptr     = w->data;
            stride_row = (int) w->nb[1];
            seg_q4     = true;
        } else {
            vx_ptr     = w->data;
            stride_row = (int) w->nb[1];
        }
        all_f16  &= seg_f16;
        has_q4   |= seg_q4;
        has_q5   |= (!seg_f16 && !seg_q4);
        all_div8 &= (w->ne[1] % 8 == 0);
        GGML_ASSERT(((uintptr_t) vx_ptr) % (seg_f16 ? 16 : 4) == 0);
        args.vx[idx]         = vx_ptr;
        args.dst[idx]        = (float *) d->data;
        args.row_off[idx]    = sum_M;
        args.stride_row[idx] = stride_row;
        args.stride_dst[idx] = (int) (d->nb[1] / ggml_type_size(d->type));
        args.is_f16[idx]     = seg_f16 ? 1u : 0u;
        sum_M += (int) w->ne[1];

        const uintptr_t d0 = reinterpret_cast<uintptr_t>(d->data);
        const uintptr_t d1 = d0 + ggml_nbytes(d);
        if (d0 < s1 && s0 < d1) {
            any_dst_overlaps_src1 = true;
        }
    }
    GGML_ASSERT(!(has_q4 && has_q5));
    GGML_ASSERT(!has_q4 || (a16_multi_q4_enabled() && ne11 <= 4));
    GGML_ASSERT(sum_M > 0 && sum_M % 4 == 0);

    if (all_f16 && f16_multi_sm60_enabled() &&
            ne00 > 0 && ne00 <= INT_MAX && (ne00 % 32) == 0 &&
            (src1->nb[1] / sizeof(float)) <= (size_t) INT_MAX &&
            src1->data != nullptr && !any_dst_overlaps_src1) {
        launch_f16_multi_sm60(args, (const float *) src1->data, (int) ne00,
                (int) (src1->nb[1] / sizeof(float)), sum_M, (int) ne11, all_div8, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;
    bool use_cache = false;
    bool dst0_overlaps_src1 = false;
    a16_prepare_activations(ctx, src1, mms[0], aq_scoped, ads_scoped, aq, ads, use_cache, dst0_overlaps_src1);
    any_dst_overlaps_src1 |= dst0_overlaps_src1;

    const int  stride_col_aq  = nblocks * (A16_QK / 2);
    const int  stride_col_ads = nblocks;
    const dim3 grid((unsigned) (sum_M / 4), 1, 1);

    if (has_q4) {
        if (a16_multi_nw1_enabled() && (sum_M / 4) >= 112) {
            const dim3 block(WARP_SIZE, 1, 1);
            switch ((int) ne11) {
#define A16_Q4_MULTI_NW1_CASE(N)                                                             \
                case N:                                                                      \
                    mul_mat_vec_q4_0_a16_multi<N, 1, 4><<<grid, block, 0, stream>>>(         \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads);              \
                    break;
                A16_Q4_MULTI_NW1_CASE(1) A16_Q4_MULTI_NW1_CASE(2)
                A16_Q4_MULTI_NW1_CASE(3) A16_Q4_MULTI_NW1_CASE(4)
#undef A16_Q4_MULTI_NW1_CASE
                default:
                    GGML_ABORT("unsupported width for the sm_60 multi Q4_0 nw1 mat-vec");
            }
        } else {
            const dim3 block(WARP_SIZE, 2, 1);
            switch ((int) ne11) {
#define A16_Q4_MULTI_CASE(N)                                                                 \
                case N:                                                                      \
                    mul_mat_vec_q4_0_a16_multi<N, 2, 4><<<grid, block, 0, stream>>>(         \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads);              \
                    break;
                A16_Q4_MULTI_CASE(1) A16_Q4_MULTI_CASE(2)
                A16_Q4_MULTI_CASE(3) A16_Q4_MULTI_CASE(4)
#undef A16_Q4_MULTI_CASE
                default:
                    GGML_ABORT("unsupported width for the sm_60 multi Q4_0 mat-vec");
            }
        }
    } else if (a16_multi_1rpw_enabled()) {
        const dim3 block(WARP_SIZE, 4, 1);
        switch ((int) ne11) {
#define A16_Q5_MULTI_1RPW_CASE(N)                                                            \
            case N:                                                                          \
                mul_mat_vec_q5_0_a16_multi_1rpw<N, 4><<<grid, block, 0, stream>>>(           \
                    args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                  \
                break;
            A16_Q5_MULTI_1RPW_CASE(1) A16_Q5_MULTI_1RPW_CASE(2)
            A16_Q5_MULTI_1RPW_CASE(3) A16_Q5_MULTI_1RPW_CASE(4)
            A16_Q5_MULTI_1RPW_CASE(5) A16_Q5_MULTI_1RPW_CASE(6)
            A16_Q5_MULTI_1RPW_CASE(7) A16_Q5_MULTI_1RPW_CASE(8)
#undef A16_Q5_MULTI_1RPW_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 multi Q5_0 1rpw mat-vec");
        }
    } else if (a16_multi_nw1_enabled() && ne11 <= 4 && (sum_M / 4) >= 112) {
        const dim3 block(WARP_SIZE, 1, 1);
        switch ((int) ne11) {
#define A16_Q5_MULTI_NW1_CASE(N)                                                             \
            case N:                                                                          \
                mul_mat_vec_q5_0_a16_multi<N, 1, 4><<<grid, block, 0, stream>>>(             \
                    args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                  \
                break;
            A16_Q5_MULTI_NW1_CASE(1) A16_Q5_MULTI_NW1_CASE(2)
            A16_Q5_MULTI_NW1_CASE(3) A16_Q5_MULTI_NW1_CASE(4)
#undef A16_Q5_MULTI_NW1_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 multi Q5_0 nw1 mat-vec");
        }
    } else {
        const dim3 block(WARP_SIZE, 2, 1);
        switch ((int) ne11) {
#define A16_Q5_MULTI_CASE(N)                                                                 \
            case N:                                                                          \
                mul_mat_vec_q5_0_a16_multi<N, 2, 4><<<grid, block, 0, stream>>>(             \
                    args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                  \
                break;
            A16_Q5_MULTI_CASE(1) A16_Q5_MULTI_CASE(2) A16_Q5_MULTI_CASE(3) A16_Q5_MULTI_CASE(4)
            A16_Q5_MULTI_CASE(5) A16_Q5_MULTI_CASE(6) A16_Q5_MULTI_CASE(7) A16_Q5_MULTI_CASE(8)
#undef A16_Q5_MULTI_CASE
            default:
                GGML_ABORT("unsupported width for the sm_60 multi Q5_0 mat-vec");
        }
    }
    if (use_cache && any_dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
}


// ============================================================================
// A3: Fused RMS_NORM(K=768) + MUL(w_norm) + MUL_MAT(Q5_0, [768, M]) for sm_60 (1 <= T <= 8).
// Eliminates both FUSED_RMS_NORM_MUL and quantize_a16 launches on NemoChonk MoE latent_up
// while keeping latent_up output intact so FUSED_ADD_HC_WRITE_READ[_DUAL] still fires 28/28x.
// Env kill-switch: GGML_CUDA_FN_NORM768_LATENT_UP (default 1, 0 disables).
// ============================================================================

static bool a16_norm768_latent_up_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_NORM768_LATENT_UP") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_NORM768_LATENT_UP")) != 0;
    return enabled;
}

bool ggml_cuda_rms_norm_mul_mm_q5_0_a16_supported(
        const ggml_tensor * x, const ggml_tensor * w_norm,
        const ggml_tensor * w_mm, const ggml_tensor * dst, int cc, bool check_ptrs);

void ggml_cuda_rms_norm_mul_mm_q5_0_a16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x, const ggml_tensor * w_norm,
        float eps, const ggml_tensor * w_mm, ggml_tensor * dst);

template <int ncols_dst>
static __global__ void __launch_bounds__(192, (ncols_dst >= 5 ? 2 : 3))
mul_mat_vec_q5_0_a16_norm768(
        const void * __restrict__ vx,
        const float * __restrict__ x,
        const float * __restrict__ w_norm,
        float * __restrict__ dst,
        const float eps,
        const int nrows,
        const int stride_row_bytes,
        const int stride_col_x,
        const int stride_col_dst) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    constexpr int NBLOCKS      = 24; // 768 / 32
    constexpr int NWARPS       = 6;  // 192 threads = 768 / 4 float4s = 24 blocks * 8 lanes
    constexpr int ROWS_PER_CTA = 24; // 6 warps * 4 groups of 8 lanes * 1 row/group

    __shared__ __align__(16) half2 s_aq[ncols_dst][NBLOCKS * 16];
    __shared__ half2               s_ads[ncols_dst][NBLOCKS];
    __shared__ float               s_rms[ncols_dst][NWARPS];

    const int tid  = (int) threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int ib_q = tid >> 3;
    const int l_q  = tid & 7;
    const unsigned int gmask = 0xFFu << (lane & ~7);

    // Phase 1: RMS_NORM(768) + MUL(w_norm) + quantize_a16 into SMEM (all 192 threads 100% active).
    const float4 wv = __ldg(((const float4 *) w_norm) + tid);

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float4 xv = __ldg(((const float4 *) (x + (size_t) j * (size_t) stride_col_x)) + tid);
        float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        ss = warp_reduce_sum<32>(ss);
        if (lane == 0) {
            s_rms[j][wid] = ss;
        }
        __syncthreads();

        const float sum_sq = (s_rms[j][0] + s_rms[j][1]) +
                             (s_rms[j][2] + s_rms[j][3]) +
                             (s_rms[j][4] + s_rms[j][5]);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 768.0f) + eps);
        const float v0 = (xv.x * inv_rms) * wv.x;
        const float v1 = (xv.y * inv_rms) * wv.y;
        const float v2 = (xv.z * inv_rms) * wv.z;
        const float v3 = (xv.w * inv_rms) * wv.w;
        ggml_cuda_a16_quantize_reg4(v0, v1, v2, v3, s_aq[j], s_ads[j], ib_q, l_q, gmask);
    }
    __syncthreads();

    // Phase 2: Q5_0 HFMA2 GEMV (8 lanes/row, 24 rows/CTA, 6 half-blocks/lane = exact 48 half-blocks).
    const int grp = tid >> 3;
    const int l   = tid & 7;
    const int row = (int) blockIdx.x * ROWS_PER_CTA + grp;
    if (row >= nrows) {
        return;
    }

    const half2        magic = __float2half2_rn(1040.0f);
    const char * const xr    = (const char *) vx + (size_t) row * (size_t) stride_row_bytes;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

#pragma unroll 1
    for (int step = 0; step < 6; ++step) {
        const int t  = l + step * 8;
        const int kb = t >> 1;
        const int kh = t & 1;

        half2 w[8];
        const float d = a16_dequant_q5_halfblock(xr, kb, kh, magic, w);

        const int aq_off = kb * (A16_QK / 2) + kh * 8;

#pragma unroll
        for (int j = 0; j + 1 < ncols_dst; j += 2) {
            const int4 av00 = *((const int4 *) (s_aq[j + 0] + aq_off + 0));
            const int4 av01 = *((const int4 *) (s_aq[j + 0] + aq_off + 4));
            const half s0   = a16_dot_half8(w, av00, av01);

            const int4 av10 = *((const int4 *) (s_aq[j + 1] + aq_off + 0));
            const int4 av11 = *((const int4 *) (s_aq[j + 1] + aq_off + 4));
            const half s1   = a16_dot_half8(w, av10, av11);

            const half   yd0 = __low2half(s_ads[j + 0][kb]);
            const half   yd1 = __low2half(s_ads[j + 1][kb]);
            const float2 y2  = __half22float2(make_half2(yd0, yd1));
            const float2 f2  = __half22float2(make_half2(s0, s1));
            sumf[j + 0] += y2.x * (d * f2.x);
            sumf[j + 1] += y2.y * (d * f2.y);
        }
        if constexpr ((ncols_dst & 1) != 0) {
            constexpr int jt = ncols_dst - 1;
            const int4  av0 = *((const int4 *) (s_aq[jt] + aq_off + 0));
            const int4  av1 = *((const int4 *) (s_aq[jt] + aq_off + 4));
            const half  s   = a16_dot_half8(w, av0, av1);
            const float yd  = __half2float(__low2half(s_ads[jt][kb]));
            sumf[jt] += yd * (d * __half2float(s));
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        float v = sumf[j];
#pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            v += __shfl_xor_sync(gmask, v, s, 8);
        }
        if (l == 0) {
            dst[(size_t) j * (size_t) stride_col_dst + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(vx, x, w_norm, dst, eps, nrows, stride_row_bytes, stride_col_x, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

bool ggml_cuda_rms_norm_mul_mm_q5_0_a16_supported(
        const ggml_tensor * x, const ggml_tensor * w_norm,
        const ggml_tensor * w_mm, const ggml_tensor * dst, const int cc, const bool check_ptrs) {
    if (!a16_norm768_latent_up_enabled()) {
        return false;
    }
    static const bool q5_a16_enabled = getenv("GGML_CUDA_MMVQ_Q5_0_A16") == nullptr ||
        atoi(getenv("GGML_CUDA_MMVQ_Q5_0_A16")) != 0;
    if (!q5_a16_enabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (x == nullptr || w_norm == nullptr || w_mm == nullptr || dst == nullptr) {
        return false;
    }
    if (w_mm->type != GGML_TYPE_Q5_0 || x->type != GGML_TYPE_F32 ||
            w_norm->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_mm->buffer != nullptr &&
            ggml_backend_buffer_get_usage(w_mm->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (x->ne[0] != 768 || w_norm->ne[0] != 768 || w_mm->ne[0] != 768) {
        return false;
    }
    if (x->ne[1] < 1 || x->ne[1] > 8 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w_norm->ne[1] != 1 || w_norm->ne[2] != 1 || w_norm->ne[3] != 1 ||
            w_mm->ne[2] != 1 || w_mm->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (w_mm->ne[1] < 4 || (w_mm->ne[1] % 4) != 0 || w_mm->ne[1] > INT_MAX ||
            dst->ne[0] != w_mm->ne[1] || dst->ne[1] != x->ne[1]) {
        return false;
    }
    if (!ggml_is_contiguous(w_mm) || w_mm->nb[0] != sizeof(block_q5_0) ||
            (w_mm->nb[1] % 4) != 0 || w_mm->nb[1] > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(w_norm) || w_norm->nb[0] != sizeof(float)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || (x->nb[1] % 16) != 0 ||
            x->nb[1] < 768 * sizeof(float) || (x->nb[1] / sizeof(float)) > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->nb[0] != sizeof(float) ||
            (dst->nb[1] % sizeof(float)) != 0 || (dst->nb[1] / sizeof(float)) > (size_t) INT_MAX) {
        return false;
    }
    if (check_ptrs) {
        if (w_mm->data == nullptr || x->data == nullptr || w_norm->data == nullptr || dst->data == nullptr) {
            return false;
        }
        if (((uintptr_t) w_mm->data & 3u) != 0u ||
                ((uintptr_t) x->data & 15u) != 0u ||
                ((uintptr_t) w_norm->data & 15u) != 0u) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_rms_norm_mul_mm_q5_0_a16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x, const ggml_tensor * w_norm,
        const float eps, const ggml_tensor * w_mm, ggml_tensor * dst) {
    GGML_ASSERT(w_mm->ne[0] == 768 && x->ne[0] == 768 && w_norm->ne[0] == 768);
    GGML_ASSERT(((uintptr_t) w_mm->data & 3u) == 0u);
    GGML_ASSERT(((uintptr_t) x->data & 15u) == 0u);
    GGML_ASSERT(((uintptr_t) w_norm->data & 15u) == 0u);

    const int nrows            = (int) w_mm->ne[1];
    const int ne11             = (int) x->ne[1];
    const int stride_row_bytes = (int) w_mm->nb[1];
    const int stride_col_x     = (int) (x->nb[1] / sizeof(float));
    const int stride_col_dst   = (int) (dst->nb[1] / sizeof(float));
    const dim3 grid((unsigned int) ((nrows + 23) / 24), 1, 1);
    const dim3 block(192, 1, 1);
    cudaStream_t stream = ctx.stream();

    switch (ne11) {
#define A16_NORM768_CASE(N)                                                                       \
        case N:                                                                                   \
            mul_mat_vec_q5_0_a16_norm768<N><<<grid, block, 0, stream>>>(                          \
                    w_mm->data, (const float *) x->data, (const float *) w_norm->data,            \
                    (float *) dst->data, eps, nrows, stride_row_bytes, stride_col_x,              \
                    stride_col_dst);                                                              \
            break;
        A16_NORM768_CASE(1) A16_NORM768_CASE(2) A16_NORM768_CASE(3) A16_NORM768_CASE(4)
        A16_NORM768_CASE(5) A16_NORM768_CASE(6) A16_NORM768_CASE(7) A16_NORM768_CASE(8)
#undef A16_NORM768_CASE
        default:
            GGML_ABORT("unsupported width for sm_60 fused norm768 Q5_0 mat-vec");
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// A4: Fused Router+Latent Multi-MM + TopK-MoE (512 experts, 1 <= T <= 8) for sm_60.
// seg0 = router [K, 512] (CTAs 0..127), seg1 = latent_down [K, M1] (CTAs 128..).
// The last-arriving router CTA resets the self-resetting device counter and runs
// topk_moe_512 in a single warp reading logits via __ldcg (L2-coherent on sm_60)
// while seg1 CTAs continue executing on the remaining SMs.
// Env toggle: GGML_CUDA_FN_ROUTER_TOPK (default 0, 1 enables).
// ============================================================================

static bool a16_router_topk_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_ROUTER_TOPK") != nullptr &&
        atoi(getenv("GGML_CUDA_FN_ROUTER_TOPK")) != 0;
    return enabled;
}

struct a16_router_topk_counter_entry {
    cudaStream_t stream = nullptr;
    uint32_t *   d_cnt  = nullptr;
};

static std::mutex g_router_topk_cnt_mu;
static std::vector<a16_router_topk_counter_entry> g_router_topk_cnt[GGML_CUDA_MAX_DEVICES];

static uint32_t * a16_router_topk_get_counter(const int device, cudaStream_t stream, const bool allow_alloc) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(g_router_topk_cnt_mu);
        for (const auto & e : g_router_topk_cnt[device]) {
            if (e.stream == stream) {
                return e.d_cnt;
            }
        }
    }
    if (!allow_alloc) {
        return nullptr;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cap_status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
    }
    std::lock_guard<std::mutex> lock(g_router_topk_cnt_mu);
    for (const auto & e : g_router_topk_cnt[device]) {
        if (e.stream == stream) {
            return e.d_cnt;
        }
    }
    int prev_dev = -1;
    (void) cudaGetDevice(&prev_dev);
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        return nullptr;
    }
    uint32_t * d_cnt = nullptr;
    if (cudaMalloc(&d_cnt, 64) != cudaSuccess || d_cnt == nullptr) {
        (void) cudaGetLastError();
        if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        return nullptr;
    }
    cudaError_t err = (stream != nullptr)
        ? cudaMemsetAsync(d_cnt, 0, 64, stream)
        : cudaMemset(d_cnt, 0, 64);
    if (err == cudaSuccess && stream != nullptr) {
        err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(d_cnt);
        if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        return nullptr;
    }
    g_router_topk_cnt[device].push_back({ stream, d_cnt });
    if (prev_dev >= 0 && prev_dev != device) {
        (void) cudaSetDevice(prev_dev);
    }
    return d_cnt;
}

void ggml_cuda_router_topk_ensure_counter(int device, cudaStream_t stream);
bool ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk_supported(
        const ggml_tensor * router_mm, const ggml_tensor * latent_mm,
        const ggml_tensor * weights, const ggml_tensor * ids, const ggml_tensor * bias,
        const ggml_cuda_topk_moe_args & topk_args, int cc);
void ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * router_mm, ggml_tensor * latent_mm,
        ggml_tensor * weights, ggml_tensor * ids,
        const ggml_tensor * denom, const ggml_tensor * scale, const ggml_tensor * bias,
        const ggml_cuda_topk_moe_args & topk_args);

void ggml_cuda_router_topk_ensure_counter(const int device, cudaStream_t stream) {
    if (!a16_router_topk_enabled()) {
        return;
    }
    (void) a16_router_topk_get_counter(device, stream, /*allow_alloc =*/ true);
}

struct a16_router_topk_cfg {
    const float * bias;
    float *       weights;
    int32_t *     ids;
    uint32_t *    d_counter;
    int           n_router_ctas;
    int           n_expert_used;
    float         clamp_val;
    float         norm_bias;
    float         scale_val;
    uint8_t       gating_mode; // 0 = softmax, 1 = sigmoid, 2 = sqrt_softplus
    uint8_t       with_norm;
};

static __device__ __forceinline__ void a16_topk_moe_512_1w_epilogue(
        const float * __restrict__ logits,
        float * __restrict__ s_wt,
        const a16_router_topk_cfg & cfg,
        const int ncols_dst,
        const int lane) {
    constexpr int N_EXP = 512;
    constexpr int EPT   = 16; // 512 / 32

    for (int row = 0; row < ncols_dst; ++row) {
        const float * logits_row = logits + (size_t) row * N_EXP;
        float sel[EPT];

        if (cfg.gating_mode == 1) {
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                const int e = i * 32 + lane;
                float v = __ldcg(logits_row + e);
                v = 1.0f / (1.0f + expf(-v));
                if (__isnanf(v)) {
                    v = -FLT_MAX;
                }
                s_wt[e] = v;
                sel[i]  = v;
            }
        } else if (cfg.gating_mode == 2) {
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                const int e = i * 32 + lane;
                float v = __ldcg(logits_row + e);
                v = sqrtf(v > 20.0f ? v : log1pf(expf(v)));
                if (__isnanf(v)) {
                    v = -FLT_MAX;
                }
                s_wt[e] = v;
                sel[i]  = v;
            }
        } else {
            float max_v = -INFINITY;
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                const int e = i * 32 + lane;
                const float v = __ldcg(logits_row + e);
                sel[i] = v;
                max_v = fmaxf(max_v, v);
            }
            max_v = warp_reduce_max<32>(max_v);
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                const float v = expf(sel[i] - max_v);
                sel[i] = v;
                sum += v;
            }
            sum = warp_reduce_sum<32>(sum);
            const float inv_sum = 1.0f / sum;
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                const int e = i * 32 + lane;
                float v = sel[i] * inv_sum;
                if (__isnanf(v)) {
                    v = -FLT_MAX;
                }
                s_wt[e] = v;
                sel[i]  = v;
            }
        }

        if (cfg.bias != nullptr) {
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                const int e = i * 32 + lane;
                float s = sel[i] + __ldg(cfg.bias + e);
                if (__isnanf(s)) {
                    s = -FLT_MAX;
                }
                sel[i] = s;
            }
        }

        __syncwarp();

        float *   weights_row = cfg.weights + (size_t) row * cfg.n_expert_used;
        int32_t * ids_row     = cfg.ids     + (size_t) row * N_EXP;
        float out_w  = 0.0f;
        float wt_sum = 0.0f;

        for (int k = 0; k < cfg.n_expert_used; ++k) {
            float max_s = sel[0];
            int   max_e = lane;
#pragma unroll
            for (int i = 1; i < EPT; ++i) {
                if (sel[i] > max_s) {
                    max_s = sel[i];
                    max_e = i * 32 + lane;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float os = __shfl_xor_sync(0xFFFFFFFFu, max_s, mask, 32);
                const int   oe = __shfl_xor_sync(0xFFFFFFFFu, max_e, mask, 32);
                if (os > max_s || (os == max_s && oe < max_e)) {
                    max_s = os;
                    max_e = oe;
                }
            }

            if ((max_e & 31) == lane) {
                const int slot = max_e >> 5;
#pragma unroll
                for (int i = 0; i < EPT; ++i) {
                    if (i == slot) {
                        sel[i] = -INFINITY;
                    }
                }
                ids_row[k] = max_e;
                if (cfg.with_norm) {
                    wt_sum += s_wt[max_e];
                }
            }
            if (k == lane) {
                out_w = s_wt[max_e];
            }
        }

        if (cfg.with_norm) {
            wt_sum = warp_reduce_sum<32>(wt_sum);
            wt_sum = fmaxf(wt_sum, cfg.clamp_val) + cfg.norm_bias;
            out_w *= (1.0f / wt_sum);
        }

        if (lane < cfg.n_expert_used) {
            weights_row[lane] = out_w * cfg.scale_val;
        }
        __syncwarp();
    }
}

template <int ncols_dst, int nwarps, int nrows_block = 4>
static __global__ void __launch_bounds__(WARP_SIZE * nwarps,
        (ncols_dst >= 5 ? 2 : 4) * (A16_NWARPS / nwarps))
mul_mat_vec_q5_0_a16_multi_router_topk(
        const a16_q5_multi_args args,
        const half2 * __restrict__ aq,
        const half2 * __restrict__ ads,
        const int nblocks,
        const int stride_col_aq,
        const int stride_col_ads,
        const a16_router_topk_cfg topk_cfg) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    const int  g_row0    = (int) blockIdx.x * nrows_block;
    const int  tid       = (int) threadIdx.x + (int) threadIdx.y * WARP_SIZE;
    const int  nthreads  = WARP_SIZE * nwarps;
    const bool is_router = ((int) blockIdx.x < topk_cfg.n_router_ctas);

    const void * vx               = is_router ? args.vx[0]         : args.vx[1];
    float *      dst              = is_router ? args.dst[0]        : args.dst[1];
    const int    row0             = is_router ? g_row0             : (g_row0 - args.row_off[1]);
    const int    stride_row_bytes = is_router ? args.stride_row[0] : args.stride_row[1];
    const int    stride_col_dst   = is_router ? args.stride_dst[0] : args.stride_dst[1];
    const bool   seg_is_f16       = (is_router ? args.is_f16[0]    : args.is_f16[1]) != 0;

    float sumf[ncols_dst][nrows_block];
    const char * const xbase = (const char *) vx + (size_t) row0 * (size_t) stride_row_bytes;

    if (seg_is_f16) {
        a16_multi_k_loop<true, ncols_dst, nwarps, nrows_block>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    } else {
        a16_multi_k_loop<false, ncols_dst, nwarps, nrows_block>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    }

    __shared__ union {
        float tmp[nwarps][ncols_dst][nrows_block];
        float wt[512];
    } s_smem;

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == (unsigned int) i) {
                    dst[(size_t) j * (size_t) stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    s_smem.tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                if (threadIdx.x == (unsigned int) i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += s_smem.tmp[w][j][i];
                    }
                    dst[(size_t) j * (size_t) stride_col_dst + row0 + i] = acc;
                }
            }
        }
    }

    if (is_router) {
        // Every lane that wrote logits (lanes 0..3) flushes stores to L2 before lane 0 increments d_counter.
        __threadfence();
        __syncwarp();
        int is_last = 0;
        if (threadIdx.x == 0) {
            const uint32_t old = atomicAdd(topk_cfg.d_counter, 1u);
            if (old == (uint32_t) (topk_cfg.n_router_ctas - 1)) {
                atomicExch(topk_cfg.d_counter, 0u);
                is_last = 1;
            }
        }
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last) {
            a16_topk_moe_512_1w_epilogue(args.dst[0], s_smem.wt, topk_cfg, ncols_dst, (int) threadIdx.x);
        }
    }
#else
    GGML_UNUSED_VARS(args, aq, ads, nblocks, stride_col_aq, stride_col_ads, topk_cfg);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

bool ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk_supported(
        const ggml_tensor * router_mm, const ggml_tensor * latent_mm,
        const ggml_tensor * weights, const ggml_tensor * ids, const ggml_tensor * bias,
        const ggml_cuda_topk_moe_args & topk_args, const int cc) {
    if (!a16_router_topk_enabled()) {
        return false;
    }
    if (router_mm == nullptr || latent_mm == nullptr || weights == nullptr || ids == nullptr) {
        return false;
    }
    if (topk_args.delayed_softmax || topk_args.n_groups != 0) {
        return false;
    }
    if (router_mm->ne[0] != 512 || router_mm->ne[1] < 1 || router_mm->ne[1] > 8) {
        return false;
    }
    if (weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            weights->ne[1] < 1 || weights->ne[1] > 32 ||
            ids->nb[1] / sizeof(int32_t) != 512) {
        return false;
    }
    if (bias != nullptr && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || bias->ne[0] != 512)) {
        return false;
    }
    const ggml_tensor * w0 = router_mm->src[0];
    const ggml_tensor * w1 = latent_mm->src[0];
    if (w0 == nullptr || w1 == nullptr) {
        return false;
    }
    if ((w0->type != GGML_TYPE_F16 && w0->type != GGML_TYPE_Q5_0) ||
            (w1->type != GGML_TYPE_F16 && w1->type != GGML_TYPE_Q5_0)) {
        return false;
    }
    if (router_mm->nb[1] / sizeof(float) != 512) {
        return false;
    }
    const ggml_tensor * mms[2] = { router_mm, latent_mm };
    return ggml_cuda_mul_mat_vec_q5_0_a16_multi_supported(mms, 2, cc);
}

void ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * router_mm, ggml_tensor * latent_mm,
        ggml_tensor * weights, ggml_tensor * ids,
        const ggml_tensor * denom, const ggml_tensor * scale, const ggml_tensor * bias,
        const ggml_cuda_topk_moe_args & topk_args) {
    cudaStream_t stream = ctx.stream();
    uint32_t * d_cnt = a16_router_topk_get_counter(ctx.device, stream, /*allow_alloc =*/ true);
    if (d_cnt == nullptr) {
        ggml_tensor * mms[2] = { router_mm, latent_mm };
        ggml_cuda_mul_mat_vec_q5_0_a16_multi(ctx, mms, 2);
        ggml_cuda_op_topk_moe(ctx, router_mm, weights, ids, denom, scale, bias, topk_args);
        return;
    }

    const ggml_tensor * src1 = router_mm->src[1];
    const int64_t ne00    = src1->ne[0];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / A16_QK);

    ggml_tensor * mms[2] = { router_mm, latent_mm };
    a16_q5_multi_args args = {};
    args.k = 2;
    int sum_M = 0;
    const size_t    src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1 = s0 + src1_bytes;
    bool any_dst_overlaps_src1 = false;
    for (int idx = 0; idx < 2; ++idx) {
        const ggml_tensor * w = mms[idx]->src[0];
        ggml_tensor *       d = mms[idx];
        const bool seg_f16 = (w->type == GGML_TYPE_F16);
        GGML_ASSERT(((uintptr_t) w->data) % (seg_f16 ? 16 : 4) == 0);
        args.vx[idx]         = w->data;
        args.dst[idx]        = (float *) d->data;
        args.row_off[idx]    = sum_M;
        args.stride_row[idx] = (int) w->nb[1];
        args.stride_dst[idx] = (int) (d->nb[1] / ggml_type_size(d->type));
        args.is_f16[idx]     = seg_f16 ? 1u : 0u;
        sum_M += (int) w->ne[1];

        const uintptr_t d0 = reinterpret_cast<uintptr_t>(d->data);
        const uintptr_t d1 = d0 + ggml_nbytes(d);
        if (d0 < s1 && s0 < d1) {
            any_dst_overlaps_src1 = true;
        }
    }
    GGML_ASSERT(args.row_off[1] == 512 && args.stride_dst[0] == 512);
    GGML_ASSERT(sum_M > 512 && (sum_M % 4) == 0);

    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;
    bool use_cache = false;
    bool dst0_overlaps_src1 = false;
    a16_prepare_activations(ctx, src1, router_mm, aq_scoped, ads_scoped, aq, ads, use_cache, dst0_overlaps_src1);
    any_dst_overlaps_src1 |= dst0_overlaps_src1;

    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom != nullptr) {
        if (denom->op == GGML_OP_SCALE) {
            norm_bias = ggml_get_op_params_f32(denom, 1);
        } else {
            clamp_val = ggml_get_op_params_f32(denom, 0);
        }
    }

    a16_router_topk_cfg topk_cfg = {};
    topk_cfg.bias          = bias ? (const float *) bias->data : nullptr;
    topk_cfg.weights       = (float *) weights->data;
    topk_cfg.ids           = (int32_t *) ids->data;
    topk_cfg.d_counter     = d_cnt;
    topk_cfg.n_router_ctas = 512 / 4; // 128 CTAs for seg0 (nrows_block=4)
    topk_cfg.n_expert_used = (int) weights->ne[1];
    topk_cfg.clamp_val     = clamp_val;
    topk_cfg.norm_bias     = norm_bias;
    topk_cfg.scale_val     = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    topk_cfg.gating_mode   = topk_args.sigmoid ? 1u : (topk_args.sqrt_softplus ? 2u : 0u);
    topk_cfg.with_norm     = denom != nullptr ? 1u : 0u;

    const int  stride_col_aq  = nblocks * (A16_QK / 2);
    const int  stride_col_ads = nblocks;
    const dim3 grid((unsigned int) (sum_M / 4), 1, 1);

    if (a16_multi_nw1_enabled() && ne11 <= 4 && (sum_M / 4) >= 112) {
        const dim3 block(WARP_SIZE, 1, 1);
        switch ((int) ne11) {
#define A16_RTOPK_NW1_CASE(N)                                                                     \
            case N:                                                                               \
                mul_mat_vec_q5_0_a16_multi_router_topk<N, 1, 4><<<grid, block, 0, stream>>>(      \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads, topk_cfg);         \
                break;
            A16_RTOPK_NW1_CASE(1) A16_RTOPK_NW1_CASE(2)
            A16_RTOPK_NW1_CASE(3) A16_RTOPK_NW1_CASE(4)
#undef A16_RTOPK_NW1_CASE
            default:
                GGML_ABORT("unsupported width for sm_60 router+topk nw1 mat-vec");
        }
    } else {
        const dim3 block(WARP_SIZE, 2, 1);
        switch ((int) ne11) {
#define A16_RTOPK_NW2_CASE(N)                                                                     \
            case N:                                                                               \
                mul_mat_vec_q5_0_a16_multi_router_topk<N, 2, 4><<<grid, block, 0, stream>>>(      \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads, topk_cfg);         \
                break;
            A16_RTOPK_NW2_CASE(1) A16_RTOPK_NW2_CASE(2) A16_RTOPK_NW2_CASE(3) A16_RTOPK_NW2_CASE(4)
            A16_RTOPK_NW2_CASE(5) A16_RTOPK_NW2_CASE(6) A16_RTOPK_NW2_CASE(7) A16_RTOPK_NW2_CASE(8)
#undef A16_RTOPK_NW2_CASE
            default:
                GGML_ABORT("unsupported width for sm_60 router+topk nw2 mat-vec");
        }
    }
    if (use_cache && any_dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Native sm_60 Q5_K HFMA2 mat-vec (reuses ctx.a16_cache aq/ads layout across ncols_dst=1..8).
// 16 threads per block_q5_K super-block (256 weights): 1 thread per 16-element half-block (kb, kh).
// Lanes (lane & ~15) share the same super-block sb: lane 0 of each 16-lane group loads dm+scales
// once and broadcasts via __shfl_sync; ql/qh are loaded with uint2 __ldg when 8-byte aligned.
//   kh=0 -> elements {0..7, 16..23}, kh=1 -> elements {8..15, 24..31}.
//   sum_{0..31} (d*sc*q5 - dmin*m) * (amax*ax) = amax * (d*sc*dot(q5, ax) - dmin*m*sum(ax)).
static __device__ __forceinline__ void a16_dequant_q5_K_sub(
        const uint32_t ql_lo0, const uint32_t ql_lo1, const uint32_t ql_hi0, const uint32_t ql_hi1,
        const uint32_t qh_lo0, const uint32_t qh_lo1, const uint32_t qh_hi0, const uint32_t qh_hi1,
        const int b, const int qsh, const half2 magic, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    const unsigned int lo0 = ((ql_lo0 >> qsh) & 0x0F0F0F0Fu) | (((qh_lo0 >> b) & 0x01010101u) << 4);
    const unsigned int hi0 = ((ql_hi0 >> qsh) & 0x0F0F0F0Fu) | (((qh_hi0 >> b) & 0x01010101u) << 4);
    const unsigned int lo1 = ((ql_lo1 >> qsh) & 0x0F0F0F0Fu) | (((qh_lo1 >> b) & 0x01010101u) << 4);
    const unsigned int hi1 = ((ql_hi1 >> qsh) & 0x0F0F0F0Fu) | (((qh_hi1 >> b) & 0x01010101u) << 4);

    const int t0 = __byte_perm(lo0, 0x64646464, 0x5240);
    const int t1 = __byte_perm(hi0, 0x64646464, 0x5240);
    const int t2 = __byte_perm(lo0, 0x64646464, 0x5341);
    const int t3 = __byte_perm(hi0, 0x64646464, 0x5341);
    const int t4 = __byte_perm(lo1, 0x64646464, 0x5240);
    const int t5 = __byte_perm(hi1, 0x64646464, 0x5240);
    const int t6 = __byte_perm(lo1, 0x64646464, 0x5341);
    const int t7 = __byte_perm(hi1, 0x64646464, 0x5341);
    w[0] = __hsub2(*((const half2 *) &t0), magic);
    w[1] = __hsub2(*((const half2 *) &t1), magic);
    w[2] = __hsub2(*((const half2 *) &t2), magic);
    w[3] = __hsub2(*((const half2 *) &t3), magic);
    w[4] = __hsub2(*((const half2 *) &t4), magic);
    w[5] = __hsub2(*((const half2 *) &t5), magic);
    w[6] = __hsub2(*((const half2 *) &t6), magic);
    w[7] = __hsub2(*((const half2 *) &t7), magic);
#else
    GGML_UNUSED_VARS(ql_lo0, ql_lo1, ql_hi0, ql_hi1, qh_lo0, qh_lo1, qh_hi0, qh_hi1, b, qsh, magic, w);
    NO_DEVICE_CODE;
#endif
}

template <int ncols_dst, int nrows_block>
static __device__ __forceinline__ void a16_q5_K_accum_sub(
        const half2 (&w)[8], const half2 (&a)[ncols_dst][8],
        const float (&yd)[ncols_dst], const float (&ys)[ncols_dst],
        const float d_sc, const float dmin_m, const int kh,
        const int i, float (&sumf)[ncols_dst][nrows_block]) {
#if defined(FP16_AVAILABLE)
#pragma unroll
    for (int j = 0; j + 1 < ncols_dst; j += 2) {
        half2 s0 = __hmul2(w[0], a[j + 0][0]);
        half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
        for (int c = 1; c < 8; ++c) {
            s0 = __hfma2(w[c], a[j + 0][c], s0);
            s1 = __hfma2(w[c], a[j + 1][c], s1);
        }
        const half2  lo2 = make_half2(__low2half(s0), __low2half(s1));
        const half2  hi2 = make_half2(__high2half(s0), __high2half(s1));
        const float2 f2  = __half22float2(__hadd2(lo2, hi2));
        if (kh == 0) {
            sumf[j + 0][i] += yd[j + 0] * (d_sc * f2.x - dmin_m * ys[j + 0]);
            sumf[j + 1][i] += yd[j + 1] * (d_sc * f2.y - dmin_m * ys[j + 1]);
        } else {
            sumf[j + 0][i] += yd[j + 0] * (d_sc * f2.x);
            sumf[j + 1][i] += yd[j + 1] * (d_sc * f2.y);
        }
    }
    if constexpr ((ncols_dst & 1) != 0) {
        constexpr int jt = ncols_dst - 1;
        half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
        for (int c = 1; c < 8; ++c) {
            sacc = __hfma2(w[c], a[jt][c], sacc);
        }
        const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
        if (kh == 0) {
            sumf[jt][i] += yd[jt] * (d_sc * af - dmin_m * ys[jt]);
        } else {
            sumf[jt][i] += yd[jt] * (d_sc * af);
        }
    }
#else
    GGML_UNUSED_VARS(w, a, yd, ys, d_sc, dmin_m, kh, i, sumf);
    NO_DEVICE_CODE;
#endif
}

template <int ncols_dst, int nwarps, int nrows_block>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        (ncols_dst >= 5 ? 2 : 3) * (A16_NWARPS / nwarps))
mul_mat_vec_q5_K_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
#if defined(FP16_AVAILABLE)
    static_assert(A16_QK == 32 && sizeof(block_q5_K) == 176, "unexpected block_q5_K layout");
    const int tid      = threadIdx.x + threadIdx.y * WARP_SIZE;
    const int nthreads = WARP_SIZE * nwarps;
    const int row0     = blockIdx.x * nrows_block;
    const int lane     = threadIdx.x;
    const int grp_base = lane & ~15;
    const int n_t      = 2 * nblocks;

    const half2 magic = __float2half2_rn(1024.0f);

    float sumf[ncols_dst][nrows_block] = {{0.0f}};

    const size_t aq_col_step  = (size_t) stride_col_aq;
    const size_t ads_col_step = (size_t) stride_col_ads;
    const size_t row_step     = (size_t) stride_row_bytes;

    for (int t_base = 0; t_base < n_t; t_base += nthreads) {
        const int  t      = t_base + tid;
        const bool active = t < n_t;
        const unsigned mask = __ballot_sync(0xffffffff, active);
        if (active) {
            const int kb  = t >> 1;
            const int kh  = t &  1;
            const int sb  = kb >> 3;
            const int b   = kb &  7;
            const int il  = b  >> 1;
            const int sub = b  &  1;

            const half2 * ap   = aq  + (size_t) t * (A16_QK / 4);
            const half2 * adsp = ads + kb;

            half2 a[ncols_dst][8];
            float yd[ncols_dst];
            float ys[ncols_dst];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int c2 = 0; c2 < 2; ++c2) {
                    const int4 av = __ldg((const int4 *) (ap + 4 * c2));
                    a[j][4 * c2 + 0] = *((const half2 *) &av.x);
                    a[j][4 * c2 + 1] = *((const half2 *) &av.y);
                    a[j][4 * c2 + 2] = *((const half2 *) &av.z);
                    a[j][4 * c2 + 3] = *((const half2 *) &av.w);
                }
                const uint32_t dsv = __ldg((const uint32_t *) adsp);
                const float2   fds = __half22float2(*((const half2 *) &dsv));
                yd[j] = fds.x;
                ys[j] = fds.y;
                if constexpr (ncols_dst > 1) {
                    if (j + 1 < ncols_dst) {
                        ap   += aq_col_step;
                        adsp += ads_col_step;
                    }
                }
            }

            const char * xr = (const char *) vx + (size_t) row0 * row_step;
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const int row = row0 + i;
                if (row >= nrows) {
                    break;
                }
                const char * blk = xr + (size_t) sb * sizeof(block_q5_K);
                xr += row_step;

                uint32_t dm_bits = 0, sc0 = 0, sc1 = 0, sc2 = 0;
                if ((lane & 15) == 0) {
                    if ((((uintptr_t) blk) & 15u) == 0) {
                        const uint4 hdr = __ldg((const uint4 *) blk);
                        dm_bits = hdr.x;
                        sc0     = hdr.y;
                        sc1     = hdr.z;
                        sc2     = hdr.w;
                    } else {
                        dm_bits = __ldg((const uint32_t *) blk);
                        sc0     = __ldg((const uint32_t *) (blk + 4));
                        sc1     = __ldg((const uint32_t *) (blk + 8));
                        sc2     = __ldg((const uint32_t *) (blk + 12));
                    }
                }
                dm_bits = __shfl_sync(mask, dm_bits, grp_base);
                sc0     = __shfl_sync(mask, sc0,     grp_base);
                sc1     = __shfl_sync(mask, sc1,     grp_base);
                sc2     = __shfl_sync(mask, sc2,     grp_base);

                const float2 dmf = __half22float2(*((const half2 *) &dm_bits));
                uint32_t sc_u, m_u;
                if (b < 4) {
                    const uint32_t sh = b * 8;
                    sc_u = (sc0 >> sh) & 0x3Fu;
                    m_u  = (sc1 >> sh) & 0x3Fu;
                } else {
                    const uint32_t sh    = (b - 4) * 8;
                    const uint32_t sb_hi = (sc2 >> sh) & 0xFFu;
                    const uint32_t sb_0  = (sc0 >> sh) & 0xFFu;
                    const uint32_t sb_1  = (sc1 >> sh) & 0xFFu;
                    sc_u = (sb_hi & 0x0Fu) | ((sb_0 >> 6) << 4);
                    m_u  = (sb_hi >> 4)    | ((sb_1 >> 6) << 4);
                }

                const char * qlp = blk + 48 + 32 * il + 8 * kh;
                const char * qhp = blk + 16 + 8 * kh;
                uint32_t ql_lo0, ql_lo1, ql_hi0, ql_hi1;
                uint32_t qh_lo0, qh_lo1, qh_hi0, qh_hi1;
                if ((((uintptr_t) blk) & 7u) == 0) {
                    const uint2 ql_lo = __ldg((const uint2 *) (qlp +  0));
                    const uint2 ql_hi = __ldg((const uint2 *) (qlp + 16));
                    const uint2 qh_lo = __ldg((const uint2 *) (qhp +  0));
                    const uint2 qh_hi = __ldg((const uint2 *) (qhp + 16));
                    ql_lo0 = ql_lo.x; ql_lo1 = ql_lo.y;
                    ql_hi0 = ql_hi.x; ql_hi1 = ql_hi.y;
                    qh_lo0 = qh_lo.x; qh_lo1 = qh_lo.y;
                    qh_hi0 = qh_hi.x; qh_hi1 = qh_hi.y;
                } else {
                    ql_lo0 = __ldg((const uint32_t *) (qlp +  0));
                    ql_lo1 = __ldg((const uint32_t *) (qlp +  4));
                    ql_hi0 = __ldg((const uint32_t *) (qlp + 16));
                    ql_hi1 = __ldg((const uint32_t *) (qlp + 20));
                    qh_lo0 = __ldg((const uint32_t *) (qhp +  0));
                    qh_lo1 = __ldg((const uint32_t *) (qhp +  4));
                    qh_hi0 = __ldg((const uint32_t *) (qhp + 16));
                    qh_hi1 = __ldg((const uint32_t *) (qhp + 20));
                }

                half2 w[8];
                a16_dequant_q5_K_sub(ql_lo0, ql_lo1, ql_hi0, ql_hi1, qh_lo0, qh_lo1, qh_hi0, qh_hi1,
                        b, sub ? 4 : 0, magic, w);
                a16_q5_K_accum_sub<ncols_dst, nrows_block>(
                        w, a, yd, ys, dmf.x * (float) sc_u, dmf.y * (float) m_u, kh, i, sumf);
            }
        }
    }

    __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const float v = warp_reduce_sum(sumf[j][i]);
            if (threadIdx.x == 0) {
                tmp[threadIdx.y][j][i] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.y != 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            if (threadIdx.x == (unsigned int) i && (row0 + i) < nrows) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    acc += tmp[w][j][i];
                }
                dst[(size_t) j * stride_col_dst + row0 + i] = acc;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

template <int ncols_dst>
static void launch_a16_q5_K(
        const void * vx, const half2 * aq, const half2 * ads, float * dst,
        const int nblocks, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst,
        cudaStream_t stream) {
    const bool use_w2 = ncols_dst >= 5 || 2 * nblocks <= 96;
    if (nrows >= 2048) {
        const dim3 grid((unsigned int) ((nrows + 7) / 8), 1, 1);
        if (use_w2) {
            mul_mat_vec_q5_K_a16<ncols_dst, 2, 8><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                    vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
        } else {
            mul_mat_vec_q5_K_a16<ncols_dst, 4, 8><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                    vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
        }
    } else if (nrows > 512) {
        const dim3 grid((unsigned int) ((nrows + 3) / 4), 1, 1);
        if (use_w2) {
            mul_mat_vec_q5_K_a16<ncols_dst, 2, 4><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                    vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
        } else {
            mul_mat_vec_q5_K_a16<ncols_dst, 4, 4><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                    vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
        }
    } else {
        const dim3 grid((unsigned int) ((nrows + 1) / 2), 1, 1);
        if (use_w2) {
            mul_mat_vec_q5_K_a16<ncols_dst, 2, 2><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                    vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
        } else {
            mul_mat_vec_q5_K_a16<ncols_dst, 4, 2><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                    vx, aq, ads, dst, nblocks, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
        }
    }
}

bool ggml_cuda_mul_mat_vec_q5_K_a16_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_Q5_K_A16") == nullptr || atoi(getenv("GGML_CUDA_Q5_K_A16")) != 0;
    if (!enabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q5_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] != src1->ne[2] || dst->ne[2] != src0->ne[2] || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % QK_K != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q5_K) || src0->nb[1] % 4 != 0) {
        return false;
    }
    if (src0->ne[2] == 1) {
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
            return false;
        }
    } else {
        if (src0->nb[2] % 4 != 0 || src1->nb[2] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0) {
            return false;
        }
    }
    if (src0->data == nullptr || ((uintptr_t) src0->data) % 4 != 0) {
        return false;
    }
    if (src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > A16_MAX_COLS) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_vec_q5_K_a16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(((uintptr_t) src0->data) % 4 == 0);
    cudaStream_t stream = ctx.stream();

    const int64_t ne00    = src0->ne[0];
    const int64_t ne01    = src0->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int64_t ne2     = src0->ne[2];
    const int     nblocks = (int) (ne00 / A16_QK);

    const int stride_row_bytes = (int) src0->nb[1];
    const int stride_col_dst   = (int) (dst->nb[1] / ggml_type_size(dst->type));
    const int stride_col_aq    = nblocks * (A16_QK / 2);
    const int stride_col_ads   = nblocks;

    ggml_cuda_pool_alloc<half2> aq_scoped(ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());

    if (ne2 == 1) {
        const half2 * aq  = nullptr;
        const half2 * ads = nullptr;
        bool use_cache = false;
        bool dst_overlaps_src1 = false;
        a16_prepare_activations(ctx, src1, dst, aq_scoped, ads_scoped, aq, ads, use_cache, dst_overlaps_src1);

        for (int64_t c0 = 0; c0 < ne11; ) {
            const int n = a16_next_pass(ne11 - c0, /*allow_8 =*/ true);
            const half2 * aq_c  = aq  + c0 * stride_col_aq;
            const half2 * ads_c = ads + c0 * stride_col_ads;
            float *       dst_c = (float *) dst->data + c0 * stride_col_dst;
            switch (n) {
#define A16_Q5K_CASE(N)                                                                       \
                case N:                                                                       \
                    launch_a16_q5_K<N>(src0->data, aq_c, ads_c, dst_c, nblocks, (int) ne01,   \
                            stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,  \
                            stream);                                                          \
                    break;
                A16_Q5K_CASE(1) A16_Q5K_CASE(2) A16_Q5K_CASE(3) A16_Q5K_CASE(4)
                A16_Q5K_CASE(5) A16_Q5K_CASE(6) A16_Q5K_CASE(7) A16_Q5K_CASE(8)
#undef A16_Q5K_CASE
                default:
                    GGML_ABORT("unsupported width for the sm_60 Q5_K mat-vec");
            }
            c0 += n;
        }
        if (use_cache && dst_overlaps_src1) {
            ctx.a16_cache_clear();
        }
    } else {
        const size_t  aq_elems  = (size_t) ne11 * stride_col_aq;
        const size_t  ads_elems = (size_t) ne11 * stride_col_ads;
        half2 * aq_w  = aq_scoped.alloc(aq_elems);
        half2 * ads_w = ads_scoped.alloc(ads_elems);
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int     nthreads = nblocks * A16_QG;
        const dim3    qgrid((nthreads + A16_QBLOCK - 1) / A16_QBLOCK, (int) ne11, 1);

        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const float * x2 = (const float *) ((const char *) src1->data + i2 * src1->nb[2]);
            const void  * w2 = (const char *) src0->data + i2 * src0->nb[2];
            float       * d2 = (float *) ((char *) dst->data + i2 * dst->nb[2]);
            const bool vec4 = (s11 % 4 == 0) && (((uintptr_t) x2) % 16 == 0);
            if (vec4) {
                quantize_a16<true> <<<qgrid, A16_QBLOCK, 0, stream>>>(x2, aq_w, ads_w, s11, nblocks);
            } else {
                quantize_a16<false><<<qgrid, A16_QBLOCK, 0, stream>>>(x2, aq_w, ads_w, s11, nblocks);
            }
            for (int64_t c0 = 0; c0 < ne11; ) {
                const int n = a16_next_pass(ne11 - c0, /*allow_8 =*/ true);
                const half2 * aq_c  = aq_w  + c0 * stride_col_aq;
                const half2 * ads_c = ads_w + c0 * stride_col_ads;
                float *       dst_c = d2 + c0 * stride_col_dst;
                switch (n) {
#define A16_Q5K_CH_CASE(N)                                                                    \
                    case N:                                                                   \
                        launch_a16_q5_K<N>(w2, aq_c, ads_c, dst_c, nblocks, (int) ne01,       \
                                stride_row_bytes, stride_col_aq, stride_col_ads,              \
                                stride_col_dst, stream);                                      \
                        break;
                    A16_Q5K_CH_CASE(1) A16_Q5K_CH_CASE(2) A16_Q5K_CH_CASE(3) A16_Q5K_CH_CASE(4)
                    A16_Q5K_CH_CASE(5) A16_Q5K_CH_CASE(6) A16_Q5K_CH_CASE(7) A16_Q5K_CH_CASE(8)
#undef A16_Q5K_CH_CASE
                    default:
                        GGML_ABORT("unsupported width for the sm_60 Q5_K mat-vec");
                }
                c0 += n;
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
