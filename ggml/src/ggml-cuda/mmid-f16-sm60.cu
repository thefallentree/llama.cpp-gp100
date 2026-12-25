// Q2_0 MUL_MAT_ID for prompt batches on sm_60 (GP100).
//
// GP100 has no DP4A, so MMQ emulates every 4-way int8 dot product with byte extracts and integer multiplies.
// HFMA2 does two FP16 MACs per instruction at full rate instead. Here each 64x(16*NJ) tile of one expert is
// computed with HFMA2: the 2-bit codes are decoded to half in shared memory with LOP3 magic constants (exact),
// activations are scaled per 64 values into [-1, 1] and stored as half, and each 64-value block is summed in
// half2 before its weight and activation scales are applied in FP32.
//
// Pair order: half2 pair j of a 16-value group g holds elements (16g + j, 16g + j + 8). This is the order the
// LOP3 decode produces; the activations are converted to the same order, so the dot product is unchanged.

#include "mmid-f16-sm60.cuh"
#include "common-arch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "graph.cuh"
#include "mmq-few.cuh"
#include "moe-host.cuh"
#include "mmvq.cuh"
#include "mmid.cuh"
#include "unary.cuh"

#define MMID16_TM      64
#define MMID16_THREADS 256
#define MMID16_LDS     36 // words per shared row: 32 half2 + 4 pad keeps LDS.128 aligned and conflict free

// Scale 64 activations into [-1, 1] and store them as half2 pairs in the decode order.
static __device__ __forceinline__ void mmid16_convert_block(const float * __restrict__ x, half2 * __restrict__ out, float * __restrict__ scale) {
    const float4 * xp = (const float4 *) x;
    float v[64];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 t = xp[i];
        v[4*i + 0] = t.x; v[4*i + 1] = t.y; v[4*i + 2] = t.z; v[4*i + 3] = t.w;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    const float s  = amax > 0.0f ? amax : 1.0f;
    const float id = 1.0f/s;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[8*g + j] = make_half2(__float2half(v[16*g + j]*id), __float2half(v[16*g + j + 8]*id));
        }
    }
    *scale = s;
}

// one compact (expert-sorted) slot per block, one 64-value block per thread (GGML_CUDA_MMID16_CONV=1: strided
// 256-byte reads and 128-byte writes per thread, ~95 GB/s)
static __global__ void mmid16_convert_act_v1(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ bounds_end,
        half2 * __restrict__ xh, float * __restrict__ xs, const int64_t stride_row, const int nkb) {
    const int c = blockIdx.x;
    if (c >= *bounds_end) {
        return;
    }
    const float * x = src1 + (int64_t) ids_src1[c]*stride_row;
    for (int kb = threadIdx.x; kb < nkb; kb += blockDim.x) {
        mmid16_convert_block(x + kb*64, xh + ((int64_t) c*nkb + kb)*32, xs + (int64_t) c*nkb + kb);
    }
}

static __device__ __forceinline__ uint32_t mmid16_u32(const half2 v) {
    return *((const uint32_t *) &v);
}

// one compact slot per block, one 64-value block per warp: the lanes read float2 (256 B coalesced), reduce the amax
// with shuffles, and the lanes with lane%8 < 4 write a uint2 of two half2 pairs (own elements 2l, 2l+1 as the low
// halves, lane l+4's as the high halves: pair 8g + j = elements (16g + j, 16g + j + 8)), 128 B coalesced. 4.9x the
// bandwidth of v1 (0.59 vs 2.9 ms for 15360 slots x 2560), bit-identical output.
static __global__ void mmid16_convert_act(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ bounds_end,
        half2 * __restrict__ xh, float * __restrict__ xs, const int64_t stride_row, const int nkb) {
    const int c = blockIdx.x;
    if (c >= *bounds_end) {
        return;
    }
    const float * x    = src1 + (int64_t) ids_src1[c]*stride_row;
    const int     lane = threadIdx.x % WARP_SIZE;
    const int     wid  = threadIdx.x / WARP_SIZE;
    const int     nw   = blockDim.x / WARP_SIZE;
    for (int kb = wid; kb < nkb; kb += nw) {
        const float2 v = ((const float2 *) (x + kb*64))[lane];
        float amax = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        const float    s   = amax > 0.0f ? amax : 1.0f;
        const float    id  = 1.0f/s;
        const uint32_t own = mmid16_u32(make_half2(__float2half(v.x*id), __float2half(v.y*id)));
        const uint32_t hi  = __shfl_down_sync(0xffffffff, own, 4);
        if ((lane & 7) < 4) {
            const int g = lane / 8, j = 2*(lane % 8);
            uint2 o;
            o.x = __byte_perm(own, hi, 0x5410);
            o.y = __byte_perm(own, hi, 0x7632);
            ((uint2 *) (xh + ((int64_t) c*nkb + kb)*32))[(8*g + j)/2] = o;
        }
        if (lane == 0) {
            xs[(int64_t) c*nkb + kb] = s;
        }
    }
}

// one src1 row (i11, i12) per block, in src1 order
static __global__ void mmid16_convert_rows(
        const float * __restrict__ src1, half2 * __restrict__ xh, float * __restrict__ xs,
        const int64_t s11, const int64_t s12, const int ne11, const int nkb) {
    const int     r = blockIdx.x;
    const float * x = src1 + (int64_t) (r / ne11)*s12 + (int64_t) (r % ne11)*s11;
    for (int kb = threadIdx.x; kb < nkb; kb += blockDim.x) {
        mmid16_convert_block(x + kb*64, xh + ((int64_t) r*nkb + kb)*32, xs + (int64_t) r*nkb + kb);
    }
}

// One block: exclusive scan of the per-expert tile counts, then a tile -> (expert, first slot) table.
// MODE 0: ceil(count/TN) tiles per expert; MODE 1: only the full groups of TN slots (count/TN tiles); MODE 2: the
// remainder after full groups of 2*TN slots, in tiles of TN (the mixed launch: wide tiles on the full groups, narrow
// tiles on the remainder; the kernel bounds every tile by the expert's last slot)
template <int TN, int MODE = 0>
static __global__ void mmid16_tiles(
        const int32_t * __restrict__ expert_bounds, int32_t * __restrict__ tile_expert,
        int32_t * __restrict__ tile_col0, const int n_experts, const int n_hot = 0, const int part_h = 0, const int part_k = 0) {
    __shared__ int scan[1024];
    const int e   = threadIdx.x;
    // a shared prompt batch: no tiles for the host tier's cold experts (their rows come from the collect)
    const bool host = part_k > 0 && e >= n_hot && (e - n_hot) % part_k < part_h;
    const int cnt = e < n_experts && !host ? expert_bounds[e + 1] - expert_bounds[e] : 0;
    int nt  = (cnt + TN - 1)/TN;
    int off = 0;
    if (MODE == 1) {
        nt = cnt/TN;
    } else if (MODE == 2) {
        off = (cnt/(2*TN))*(2*TN);
        nt  = (cnt - off + TN - 1)/TN;
    }
    scan[e] = nt;
    __syncthreads();
    for (int off = 1; off < (int) blockDim.x; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start = scan[e] - nt;
    for (int i = 0; i < nt; ++i) {
        tile_expert[start + i] = e;
        tile_col0[start + i]   = expert_bounds[e] + off + i*TN;
    }
}

static __device__ __forceinline__ half2 mmid16_h2(const uint32_t v) {
    return *((const half2 *) &v);
}

// Q4_0 (the MTP layer's experts, resident): 32-value blocks of 18 B (half d + 16 nibble bytes: element j = low
// nibble of byte j, j + 16 = high nibble), two blocks per 64-value k-block. Word w (0..7) of a k-block = block w/4,
// bytes 4(w%4)..+3, decoded to 4 half2 pairs t0 = (e, e+2) low nibbles of bytes 0/2, t1 = (e+16, e+18) high nibbles
// of bytes 0/2, t2 = (e+1, e+3), t3 = (e+17, e+19) with e = 32(w/4) + 4(w%4); activation pair 4w + t holds the same
// elements (mmid16_convert_act_q4). Bench: runs/fn-m2/qpf/bench/mmid_bench.cu (q4 argument).
static __device__ __forceinline__ void mmid16_decode_q4_0(const uint32_t q, half2 * h) {
    const uint32_t q4  = q >> 4;
    const uint32_t q8  = q >> 8;
    const uint32_t q12 = q >> 12;
    uint32_t t[4];
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[0]) : "r"(q),   "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[1]) : "r"(q4),  "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[2]) : "r"(q8),  "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[3]) : "r"(q12), "n"(0x000f000f), "n"(0x64006400));
    const half2 m = __float2half2_rn(1032.0f); // 1024 + 8: code n -> n - 8
    h[0] = __hsub2(mmid16_h2(t[0]), m);
    h[1] = __hsub2(mmid16_h2(t[1]), m);
    h[2] = __hsub2(mmid16_h2(t[2]), m);
    h[3] = __hsub2(mmid16_h2(t[3]), m);
}

// one compact slot per block, one 64-value k-block per warp; even lane l pairs with lane l+1: A = (2l, 2l+2) and
// B = (2l+1, 2l+3); with 2l = 32b + 16h + 4m: A is pair t = h of word 4b + m, B is pair t = 2 + h
static __global__ void mmid16_convert_act_q4(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ bounds_end,
        half2 * __restrict__ xh, float * __restrict__ xs, const int64_t stride_row, const int nkb) {
    const int c = blockIdx.x;
    if (c >= *bounds_end) {
        return;
    }
    const float * x    = src1 + (int64_t) ids_src1[c]*stride_row;
    const int     lane = threadIdx.x % 32;
    const int     wid  = threadIdx.x / 32;
    const int     nw   = blockDim.x / 32;
    for (int kb = wid; kb < nkb; kb += nw) {
        const float2 v = ((const float2 *) (x + kb*64))[lane];
        float amax = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        const float    s   = amax > 0.0f ? amax : 1.0f;
        const float    id  = 1.0f/s;
        const uint32_t own = mmid16_u32(make_half2(__float2half(v.x*id), __float2half(v.y*id)));
        const uint32_t nbr = __shfl_down_sync(0xffffffff, own, 1);
        if ((lane & 1) == 0) {
            const int b = lane / 16, h = (lane / 8) & 1, m = (lane / 2) & 3;
            const int w = 4*b + m;
            uint32_t * o = (uint32_t *) (xh + ((int64_t) c*nkb + kb)*32);
            o[4*w + h]     = __byte_perm(own, nbr, 0x5410); // (own.x, nbr.x)
            o[4*w + 2 + h] = __byte_perm(own, nbr, 0x7632); // (own.y, nbr.y)
        }
        if (lane == 0) {
            xs[(int64_t) c*nkb + kb] = s;
        }
    }
}


// 16 Q2_0 codes (one 32-bit word) -> 8 half2 holding c - 1, pair j = elements (j, j + 8)
static __device__ __forceinline__ void mmid16_decode_q2_0(const uint32_t q, half2 * h) {
    const uint32_t qs = q >> 8;
    uint32_t t[8];
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[0]) : "r"(q),  "n"(0x00030003), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[1]) : "r"(q),  "n"(0x000c000c), "n"(0x5c005c00));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[2]) : "r"(q),  "n"(0x00300030), "n"(0x54005400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[3]) : "r"(q),  "n"(0x00c000c0), "n"(0x4c004c00));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[4]) : "r"(qs), "n"(0x00030003), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[5]) : "r"(qs), "n"(0x000c000c), "n"(0x5c005c00));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[6]) : "r"(qs), "n"(0x00300030), "n"(0x54005400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[7]) : "r"(qs), "n"(0x00c000c0), "n"(0x4c004c00));
    // code c sits on a magic base B (1024, 256, 64, 16 by bit position); B + 1 maps it to c - 1
    const half2 m0 = __float2half2_rn(1025.0f);
    const half2 m1 = __float2half2_rn( 257.0f);
    const half2 m2 = __float2half2_rn(  65.0f);
    const half2 m3 = __float2half2_rn(  17.0f);
    h[0] = __hsub2(mmid16_h2(t[0]), m0);
    h[1] = __hsub2(mmid16_h2(t[1]), m1);
    h[2] = __hsub2(mmid16_h2(t[2]), m2);
    h[3] = __hsub2(mmid16_h2(t[3]), m3);
    h[4] = __hsub2(mmid16_h2(t[4]), m0);
    h[5] = __hsub2(mmid16_h2(t[5]), m1);
    h[6] = __hsub2(mmid16_h2(t[6]), m2);
    h[7] = __hsub2(mmid16_h2(t[7]), m3);
}

// NT threads as 16 row groups of 4 rows x NT/16 slot groups of NJ slots: a tile is 64 weight rows x (NT/16)*NJ slots.
// (256, 2) = 32 slots, (256, 4) = 64, (128, 4) = 32 slots with 4 x 4 outputs per thread: 8 LDS.128 per 64 HFMA2 instead
// of 6 per 32 (the kernel is shared-memory bound)
template <int NJ, int NT = MMID16_THREADS>
static __global__ void __launch_bounds__(NT, 512/NT)
mmid16_q2_0_gemm(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02, const int64_t stride_dst,
        const char * __restrict__ w_cold, const int n_hot, const int e_lo, const int e_hi, const int cold_base) {
#if defined(FP16_AVAILABLE)
    constexpr int TX = NT/16;  // slot groups
    constexpr int TN = TX*NJ;  // slots per tile

    const int e = tile_expert[blockIdx.y];
    if (e < 0 || e < e_lo || e >= e_hi || (e >= n_hot && w_cold == nullptr)) {
        return; // no tile, an expert outside this launch's range, or a cold expert the host computes (moe-host.cuh)
    }
    const int c0   = tile_col0[blockIdx.y];
    const int cend = expert_bounds[e + 1];
    const int row0 = blockIdx.x*MMID16_TM;

    __shared__ __align__(16) uint32_t ws [MMID16_TM][MMID16_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID16_LDS];
    __shared__ float wd [MMID16_TM];
    __shared__ float xsc[TN];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;

    const char * wexp = e < n_hot ? w + (int64_t) e*nb02 : w_cold + (int64_t) (e - cold_base)*nb02;

    float acc[4][NJ];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
        for (int w0 = 0; w0 < MMID16_TM*4; w0 += NT) {
            const int lr = (w0 + tid) / 4; // weight row loaded by this thread
            const int lq = (w0 + tid) % 4; // 16-value group loaded by this thread
            // block_q2_0 is 18 bytes, so the codes are only 2-byte aligned
            const char *     blk = wexp + (int64_t) (row0 + lr)*nb01 + (int64_t) kb*18;
            const uint16_t * q16 = (const uint16_t *) (blk + 2 + 4*lq);
            const uint32_t   q   = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);

            half2 h[8];
            mmid16_decode_q2_0(q, h);

            uint4 * wsp = (uint4 *) &ws[lr][8*lq];
            wsp[0] = make_uint4(mmid16_u32(h[0]), mmid16_u32(h[1]), mmid16_u32(h[2]), mmid16_u32(h[3]));
            wsp[1] = make_uint4(mmid16_u32(h[4]), mmid16_u32(h[5]), mmid16_u32(h[6]), mmid16_u32(h[7]));
            if (lq == 0) {
                wd[lr] = __half2float(*((const half *) blk));
            }
        }
#pragma unroll
        for (int i0 = 0; i0 < TN*8; i0 += NT) {
            const int i    = i0 + tid;
            const int col  = i / 8;
            const int part = i % 8;
            const int c    = c0 + col;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (i < TN*8 && c < cend) {
                v = ((const uint4 *) (xh + ((int64_t) c*nkb + kb)*32))[part];
            }
            if (i < TN*8) {
                *((uint4 *) &xsm[col][4*part]) = v;
            }
        }
        if (tid < TN) {
            const int c = c0 + tid;
            xsc[tid] = c < cend ? xs[(int64_t) c*nkb + kb] : 0.0f;
        }
        __syncthreads();

        half2 hacc[4][NJ];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                hacc[i][j] = make_half2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int p4 = 0; p4 < 8; ++p4) {
            uint4 wv[4];
            uint4 xv[NJ];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wv[i] = *((const uint4 *) &ws[ty + 16*i][4*p4]);
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                xv[j] = *((const uint4 *) &xsm[tx + TX*j][4*p4]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].x), mmid16_h2(xv[j].x), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].y), mmid16_h2(xv[j].y), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].z), mmid16_h2(xv[j].z), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].w), mmid16_h2(xv[j].w), hacc[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float dw = wd[ty + 16*i];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] += dw*xsc[tx + TX*j]*__half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int c = c0 + tx + TX*j;
        if (c < cend) {
            float * d = dst + (int64_t) ids_dst[c]*stride_dst + row0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                d[ty + 16*i] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_dst, expert_bounds, tile_expert, tile_col0, dst, nkb, nb01, nb02, stride_dst, w_cold, n_hot, e_lo, e_hi, cold_base);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// The pipelined narrow tile (the default since qp9, GGML_CUDA_MMID16_TILE=16): 64 rows x TN = (NT/(64/RPT))*NJ slots,
// RPT x NJ outputs per thread, the next k-block's global loads issued into registers before the compute of the
// current one (one shared buffer, two barriers per k-block). <64, 4, 4> = 16-slot tiles of 2 warps: at 20-30 slots
// per expert the 16-slot tiles fill 0.81 against 0.65 for 32-slot ones, and the hoisted loads hide the strided
// 2-byte weight loads: 3.14 vs 4.12 ms per gate op per card at 1536 tokens, 2.34 vs 3.06 at 1024 (bench:
// runs/fn-m2/qpf/bench/mmid_bench.cu; taller tiles and double-buffered shared memory measured slower there).
template <int NT, int RPT, int NJ>
struct mmid16_tile_cfg {
    static constexpr int TM   = MMID16_TM;
    static constexpr int RG   = TM/RPT;                 // row groups
    static constexpr int TX   = NT/RG;                  // slot groups
    static constexpr int TN   = TX*NJ;                  // slots per tile
    static constexpr int WI   = TM*4/NT;                // weight words per thread per k-block
    static constexpr int XI   = (TN*8 + NT - 1)/NT;     // activation uint4 per thread per k-block
    static constexpr int SMEM = TM*MMID16_LDS*4 + TN*MMID16_LDS*4 + TM*4 + TN*4;
    static constexpr int MINB = (65536/SMEM) < (512/NT) ? (65536/SMEM) : (512/NT);
    static_assert(TM*4 % NT == 0, "weight words per thread");
    static_assert(NT % RG == 0, "thread mapping");
};

template <int NT, int RPT, int NJ>
static __global__ void __launch_bounds__(NT, mmid16_tile_cfg<NT, RPT, NJ>::MINB)
mmid16_q2_0_gemm_p(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02, const int64_t stride_dst,
        const char * __restrict__ w_cold, const int n_hot, const int e_lo, const int e_hi, const int cold_base) {
#if defined(FP16_AVAILABLE)
    using C = mmid16_tile_cfg<NT, RPT, NJ>;
    constexpr int TM = C::TM, RG = C::RG, TX = C::TX, TN = C::TN, WI = C::WI, XI = C::XI;

    const int e = tile_expert[blockIdx.y];
    if (e < 0 || e < e_lo || e >= e_hi || (e >= n_hot && w_cold == nullptr)) {
        return; // no tile, an expert outside this launch's range, or a cold expert the host computes (moe-host.cuh)
    }
    const int c0   = tile_col0[blockIdx.y];
    const int cend = expert_bounds[e + 1];
    const int row0 = blockIdx.x*TM;

    __shared__ __align__(16) uint32_t ws [TM][MMID16_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID16_LDS];
    __shared__ float wd [TM];
    __shared__ float xsc[TN];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const char * wexp = e < n_hot ? w + (int64_t) e*nb02 : w_cold + (int64_t) (e - cold_base)*nb02;

    float acc[RPT][NJ];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    uint32_t rq[WI];
    float    rd[WI];
    uint4    rx[XI];
    float    rxs = 0.0f;

    // Running pointers per thread, advanced by one k-block per load (weights 18 B, activations 128 B, scales 4 B),
    // with the slot predicates hoisted: the index form (expert row * nb01 + kb*18 etc. in every load) cost ~90
    // integer instructions per k-block next to the 512 HFMA2 (SASS count); this form 23 fewer than that, -4.5% on
    // the gate op and -3.9% on down at 1536 tokens (bench runs/fn-m2/qp7/ex/bench/mmid_bench.cu, variant P).
    // wq[i] points at the k-block's 18-byte block + 4*lq: the codes are wq[i][1..2], the scale at wq[i] - 2*lq.
    const uint16_t * wq[WI];
    const uint4 *    xp[XI];
    bool             xok[XI];
#pragma unroll
    for (int i = 0; i < WI; ++i) {
        const int lr = (i*NT + tid) / 4; const int lq = (i*NT + tid) % 4;
        wq[i] = (const uint16_t *) (wexp + (int64_t) (row0 + lr)*nb01 + 4*lq);
    }
#pragma unroll
    for (int i = 0; i < XI; ++i) {
        const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; const int c = c0 + col;
        xok[i] = idx < TN*8 && c < cend;
        xp[i]  = (const uint4 *) (xh + (int64_t) (xok[i] ? c : c0)*nkb*32) + part;
    }
    const bool    xsok = tid < TN && c0 + tid < cend;
    const float * xsp  = xs + (int64_t) (xsok ? c0 + tid : c0)*nkb;

    // the next k-block's global loads into registers
#define MMID16_LOAD() do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lq = (i*NT + tid) % 4; \
            rq[i] = (uint32_t) wq[i][1] | ((uint32_t) wq[i][2] << 16); \
            rd[i] = __half2float(*((const half *) (wq[i] - 2*lq))); \
            wq[i] += 9; \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            rx[i] = xok[i] ? *xp[i] : make_uint4(0, 0, 0, 0); \
            xp[i] += 8; \
        } \
        rxs = xsok ? *xsp : 0.0f; xsp++; \
    } while (0)
    // the registers decoded into shared memory
#define MMID16_STORE() do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lr = (i*NT + tid) / 4; const int lq = (i*NT + tid) % 4; \
            half2 h[8]; mmid16_decode_q2_0(rq[i], h); \
            uint4 * wsp = (uint4 *) &ws[lr][8*lq]; \
            wsp[0] = make_uint4(mmid16_u32(h[0]), mmid16_u32(h[1]), mmid16_u32(h[2]), mmid16_u32(h[3])); \
            wsp[1] = make_uint4(mmid16_u32(h[4]), mmid16_u32(h[5]), mmid16_u32(h[6]), mmid16_u32(h[7])); \
            if (lq == 0) { wd[lr] = rd[i]; } \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; \
            if (idx < TN*8) { *((uint4 *) &xsm[col][4*part]) = rx[i]; } \
        } \
        if (tid < TN) { xsc[tid] = rxs; } \
    } while (0)

    MMID16_LOAD();
    for (int kb = 0; kb < nkb; ++kb) {
        MMID16_STORE();
        __syncthreads();
        if (kb + 1 < nkb) {
            MMID16_LOAD();
        }
        half2 hacc[RPT][NJ];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                hacc[i][j] = make_half2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int p4 = 0; p4 < 8; ++p4) {
            uint4 wv[RPT];
            uint4 xv[NJ];
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                wv[i] = *((const uint4 *) &ws[ty + RG*i][4*p4]);
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                xv[j] = *((const uint4 *) &xsm[tx + TX*j][4*p4]);
            }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].x), mmid16_h2(xv[j].x), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].y), mmid16_h2(xv[j].y), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].z), mmid16_h2(xv[j].z), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].w), mmid16_h2(xv[j].w), hacc[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const float dw = wd[ty + RG*i];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] += dw*xsc[tx + TX*j]*__half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
            }
        }
        __syncthreads();
    }
#undef MMID16_LOAD
#undef MMID16_STORE

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int c = c0 + tx + TX*j;
        if (c < cend) {
            float * d = dst + (int64_t) ids_dst[c]*stride_dst + row0;
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                d[ty + RG*i] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_dst, expert_bounds, tile_expert, tile_col0, dst, nkb, nb01, nb02, stride_dst, w_cold, n_hot, e_lo, e_hi, cold_base);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// ---------------------------------------------------------------------------------------------------------------
// I-quant experts (IQ2_XXS, IQ2_XS, IQ1_M: the GSQ-RCO DeepSeek-V4.1 Coder) in the pipelined 16-slot tile. sm_60 has
// no DP4A, and the generic path (dequantize each expert to F16 + cuBLAS per expert, the ids read on the host) ran at
// ~3 TFLOPS with ~78 ms per 1536-token op. Here the codes of a 64-value k-block are decoded into shared memory as half,
// in the Q2_0 pair order (pair j of a 16-value chunk = elements (j, j + 8)), so the activation conversion, the tile
// table and the cold-expert staging/prefetch of the Q2_0 path are shared. A 16-value chunk is two 8-value grid groups
// of one 32-value sub-block; the sub-block scale goes into the half values (exact: (2s+1)/32 times a grid value of
// 8/25/43, or (2s+1) times q + delta for IQ1_M), the super-block scale is the per-k-block float scale of the tile
// (IQ2: 4*d, since d*(0.5+s)/4 = 4*d * (2s+1)/32; IQ1_M: d). |half| <= 41.7 (IQ2) / 16.9 (IQ1_M), so a 64-product
// half2 sum of activations in [-1, 1] stays far below the half range.

template <int LUT>
static __device__ __forceinline__ uint32_t mmid16_lop3(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}
#define MMID16_LUT_AB_OR_C   0xea  // (a & b) | c
#define MMID16_LUT_A_XOR_BC  0x78  // a ^ (b & c)
#define MMID16_LUT_A_OR_BC   0xf8  // a | (b & c)

static __device__ __forceinline__ uint32_t mmid16_ksigns(const uint32_t i) {
    // ksigns_iq2xs[i] = i | parity(i) << 7
    return mmid16_lop3<MMID16_LUT_A_OR_BC>(i, (uint32_t) __popc(i) << 7, 0x80u);
}

// the sub-block scale as a half2 pair (both halves equal), indexed in shared memory: IQ2: (2s + 1)/32 for s = 0..15,
// IQ1_M: 2s + 1 for s = 0..7 (one LDS instead of I2F + FMUL + F2F per chunk; a __constant__ table would serialize on the
// divergent index per chunk). MMID16_IQ_NSC words, filled by the block before its first barrier.
#define MMID16_IQ_NSC 24
static __constant__ uint32_t mmid16_iq_sc_tab[MMID16_IQ_NSC] = {
    0x28002800u, 0x2e002e00u, 0x31003100u, 0x33003300u, 0x34803480u, 0x35803580u, 0x36803680u, 0x37803780u,
    0x38403840u, 0x38c038c0u, 0x39403940u, 0x39c039c0u, 0x3a403a40u, 0x3ac03ac0u, 0x3b403b40u, 0x3bc03bc0u,
    0x3c003c00u, 0x42004200u, 0x45004500u, 0x47004700u, 0x48804880u, 0x49804980u, 0x4a804a80u, 0x4b804b80u };

// Layout of the i-quant super-blocks (256 values = 4 k-blocks of 64, 8 sub-blocks of 32 = 16 chunks of 16): chunk lq of
// k-block kb is sub-block ib32 = 2*(kb & 3) + (lq >> 1), half h = lq & 1. A thread's WI chunks share lq and kb, so one set of
// in-row byte offsets serves them all, advanced per k-block (+16 B for the next pair of sub-blocks, the super-block size minus
// 3*16 at the wrap). The super-block scales are read once per 4 k-blocks.
template <ggml_type T>
struct mmid16_iq_layout;
template <> struct mmid16_iq_layout<GGML_TYPE_IQ2_XXS> {
    static constexpr int SB = 66;                                                        // d (2) + 8 x (4 x u16: 2 grid words + signs/scale)
    static __device__ __forceinline__ int qoff(const int lq) { return 2 + 8*(lq >> 1); } // the sub-block's q2[0..3]; a = q2[h], b = q2[2..3]
    static __device__ __forceinline__ int soff(const int)    { return 0; }
    static constexpr int QSTEP = 16, QWRAP = SB - 48, SSTEP = 0, SWRAP = 0;
};
template <> struct mmid16_iq_layout<GGML_TYPE_IQ2_XS> {
    static constexpr int SB = 74;                                                                 // d (2) + 8 x (4 x u16) + 8 scale bytes
    static __device__ __forceinline__ int qoff(const int lq) { return 2 + 8*(lq >> 1) + 4*(lq & 1); } // a = q2[2h..2h+1]
    static __device__ __forceinline__ int soff(const int lq) { return 66 + (lq >> 1); }               // the sub-block's scale byte (nibble h)
    static constexpr int QSTEP = 16, QWRAP = SB - 48, SSTEP = 2, SWRAP = SB - 6;
};
template <> struct mmid16_iq_layout<GGML_TYPE_IQ1_M> {
    static constexpr int SB = 56;                                                                 // 32 qs + 16 qh + 8 scale bytes
    static __device__ __forceinline__ int qoff(const int lq) { return 4*(lq >> 1) + 2*(lq & 1); }   // the chunk's qs (u16)
    static __device__ __forceinline__ int soff(const int lq) { return 32 + 2*(lq >> 1) + (lq & 1); } // the chunk's qh byte
    static constexpr int QSTEP = 8, QWRAP = SB - 24, SSTEP = 4, SWRAP = SB - 12;
};

// the super-block scale words of IQ1_M (4 x u16) -> the float scale d
static __device__ __forceinline__ float mmid16_iq1m_d(const uint2 sc) {
    const uint32_t s0 = sc.x & 0xffff, s1 = sc.x >> 16, s2 = sc.y & 0xffff, s3 = sc.y >> 16;
    const uint16_t u = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
    return __half2float(__ushort_as_half(u));
}

// the 16 values of a chunk as 8 half2 pairs (v[j], v[j + 8]); h = lq & 1 selects the sign bits of IQ2_XXS; fu = the
// sub-block scale half2 pair (from the shared table).
// Integer magic: a byte x (< 1024) in the mantissa of 0x6400 is the half 1024 + x, minus 1024 exactly x; the sign of each
// pair goes into the scale pair (one LOP3), the scale and sign in with one HMUL2: 6 instructions per pair.
template <ggml_type T>
static __device__ __forceinline__ void mmid16_iq_decode(const uint32_t a, const uint32_t b, const int h, const uint32_t fu, half2 * out) {
    const half2 k1024 = __float2half2_rn(1024.0f);
    if constexpr (T == GGML_TYPE_IQ2_XXS || T == GGML_TYPE_IQ2_XS) {
        uint2    g0, g1;
        uint32_t s0, s1;
        if constexpr (T == GGML_TYPE_IQ2_XXS) {
            g0 = *((const uint2 *) &iq2xxs_grid[a & 0xff]);
            g1 = *((const uint2 *) &iq2xxs_grid[(a >> 8) & 0xff]);
            s0 = mmid16_ksigns((b >> (14*h))     & 127);
            s1 = mmid16_ksigns((b >> (14*h + 7)) & 127);
        } else {
            g0 = *((const uint2 *) &iq2xs_grid[a & 511]);
            g1 = *((const uint2 *) &iq2xs_grid[(a >> 16) & 511]);
            s0 = mmid16_ksigns((a >> 9)  & 127);
            s1 = mmid16_ksigns((a >> 25) & 127);
        }
        const uint32_t S = s0 | (s1 << 16);   // pair j's signs: bits j and 16 + j
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t lo = j < 4 ? g0.x : g0.y;
            const uint32_t hi = j < 4 ? g1.x : g1.y;
            // byte j%4 of lo into byte 0, of hi into byte 2 (selector nibbles: 4 = hi's byte 0)
            const uint32_t sel = (uint32_t) (j & 3) | ((uint32_t) (4 + (j & 3)) << 8);
            const uint32_t w   = mmid16_lop3<MMID16_LUT_AB_OR_C>(__byte_perm(lo, hi, sel), 0x00ff00ffu, 0x64006400u);
            const uint32_t fs  = mmid16_lop3<MMID16_LUT_A_XOR_BC>(fu, S << (15 - j), 0x80008000u);  // bits j, 16 + j -> 15, 31
            out[j] = __hmul2(__hsub2(mmid16_h2(w), k1024), mmid16_h2(fs));
        }
    } else {
        const uint32_t qh = a >> 16;
        const uint32_t g0 = iq1s_grid_gpu[(a & 0xff)        | ((qh & 7) << 8)];
        const uint32_t g1 = iq1s_grid_gpu[((a >> 8) & 0xff) | (((qh >> 4) & 7) << 8)];
        const half2 dd = __floats2half2_rn(qh & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA,
                                           qh & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
        GGML_UNUSED(b);
        // value j of a group: j < 4 the low nibble of byte j, else the high nibble of byte j - 4
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t lo = j < 4 ? g0 : g0 >> 4;
            const uint32_t hi = j < 4 ? g1 : g1 >> 4;
            const uint32_t sel = (uint32_t) (j & 3) | ((uint32_t) (4 + (j & 3)) << 8);
            const uint32_t w   = mmid16_lop3<MMID16_LUT_AB_OR_C>(__byte_perm(lo, hi, sel), 0x000f000fu, 0x64006400u);
            out[j] = __hmul2(__hadd2(__hsub2(mmid16_h2(w), k1024), dd), mmid16_h2(fu));
        }
    }
}

template <int NT, int RPT, int NJ, ggml_type T>
static __global__ void __launch_bounds__(NT, mmid16_tile_cfg<NT, RPT, NJ>::MINB)
mmid16_iq_gemm_p(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02, const int64_t stride_dst,
        const char * __restrict__ w_cold, const int n_hot, const int e_lo, const int e_hi, const int cold_base) {
#if defined(FP16_AVAILABLE)
    using C = mmid16_tile_cfg<NT, RPT, NJ>;
    constexpr int TM = C::TM, RG = C::RG, TX = C::TX, TN = C::TN, WI = C::WI, XI = C::XI;

    const int e = tile_expert[blockIdx.y];
    if (e < 0 || e < e_lo || e >= e_hi || (e >= n_hot && w_cold == nullptr)) {
        return;
    }
    const int c0   = tile_col0[blockIdx.y];
    const int cend = expert_bounds[e + 1];
    const int row0 = blockIdx.x*TM;

    __shared__ __align__(16) uint32_t ws [TM][MMID16_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID16_LDS];
    __shared__ float wd [TM];
    __shared__ float xsc[TN];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const char * wexp = e < n_hot ? w + (int64_t) e*nb02 : w_cold + (int64_t) (e - cold_base)*nb02;

    float acc[RPT][NJ];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    using L = mmid16_iq_layout<T>;
    static_assert(NT % 4 == 0, "a thread's chunks share lq");
    const int lq = tid % 4;   // == (i*NT + tid) % 4 for every chunk i of the thread
    const int h  = lq & 1;
    int qoff = L::qoff(lq), soff = L::soff(lq), doff = 0;   // in-row byte offsets of the next load's k-block
    uint32_t ra[WI], rb[WI];
    float    rd[WI];
    [[maybe_unused]] uint2 rsc[WI];   // IQ1_M: the super-block's scale words
    uint4    rx[XI];
    float    rxs = 0.0f;

    const char *  wr[WI];
    const uint4 * xp[XI];
    bool          xok[XI];
#pragma unroll
    for (int i = 0; i < WI; ++i) {
        const int lr = (i*NT + tid) / 4;
        wr[i] = wexp + (int64_t) (row0 + lr)*nb01;
    }
    __shared__ uint32_t sct[MMID16_IQ_NSC];   // the sub-block scale half2 pairs
    if (tid < MMID16_IQ_NSC) {
        sct[tid] = mmid16_iq_sc_tab[tid];
    }
#pragma unroll
    for (int i = 0; i < XI; ++i) {
        const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; const int c = c0 + col;
        xok[i] = idx < TN*8 && c < cend;
        xp[i]  = (const uint4 *) (xh + (int64_t) (xok[i] ? c : c0)*nkb*32) + part;
    }
    const bool    xsok = tid < TN && c0 + tid < cend;
    const float * xsp  = xs + (int64_t) (xsok ? c0 + tid : c0)*nkb;

    int kl = 0; // the k-block of the next load
#define MMID16_IQ_LOAD() do { \
        if ((kl & 3) == 0) { /* a new super-block: its scales (uniform branch) */ \
            _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
                if constexpr (T == GGML_TYPE_IQ1_M) { \
                    rsc[i] = *((const uint2 *) (wr[i] + doff + 48)); rd[i] = mmid16_iq1m_d(rsc[i]); \
                } else { \
                    rd[i] = 4.0f*__half2float(*((const half *) (wr[i] + doff))); \
                } \
            } \
            doff += L::SB; \
        } \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const char * q = wr[i] + qoff; \
            if constexpr (T == GGML_TYPE_IQ2_XXS) { \
                ra[i] = *((const uint16_t *) (q + 2*h)); \
                rb[i] = (uint32_t) *((const uint16_t *) (q + 4)) | ((uint32_t) *((const uint16_t *) (q + 6)) << 16); \
            } else if constexpr (T == GGML_TYPE_IQ2_XS) { \
                ra[i] = (uint32_t) *((const uint16_t *) q) | ((uint32_t) *((const uint16_t *) (q + 2)) << 16); \
                rb[i] = ((uint32_t) *((const uint8_t *) (wr[i] + soff)) >> (4*h)) & 0xf; \
            } else { /* IQ1_M: qs + qh, and the 3-bit scale of chunk ib16 = 4*(kl & 3) + lq from scale word kl & 3 */ \
                ra[i] = (uint32_t) *((const uint16_t *) q) | ((uint32_t) *((const uint8_t *) (wr[i] + soff)) << 16); \
                const uint32_t sw = ((kl & 2) ? rsc[i].y : rsc[i].x) >> (16*(kl & 1)); \
                rb[i] = (sw >> (3*lq)) & 7; \
            } \
        } \
        { const bool wrap = (kl & 3) == 3; qoff += wrap ? L::QWRAP : L::QSTEP; soff += wrap ? L::SWRAP : L::SSTEP; } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            rx[i] = xok[i] ? *xp[i] : make_uint4(0, 0, 0, 0); \
            xp[i] += 8; \
        } \
        rxs = xsok ? *xsp : 0.0f; xsp++; kl++; \
    } while (0)
#define MMID16_IQ_STORE() do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lr = (i*NT + tid) / 4; \
            uint32_t fu; \
            if constexpr (T == GGML_TYPE_IQ2_XXS) { \
                fu = sct[rb[i] >> 28]; \
            } else if constexpr (T == GGML_TYPE_IQ2_XS) { \
                fu = sct[rb[i]]; \
            } else { \
                fu = sct[16 + rb[i]]; \
            } \
            half2 hv[8]; mmid16_iq_decode<T>(ra[i], rb[i], h, fu, hv); \
            uint4 * wsp = (uint4 *) &ws[lr][8*lq]; \
            wsp[0] = make_uint4(mmid16_u32(hv[0]), mmid16_u32(hv[1]), mmid16_u32(hv[2]), mmid16_u32(hv[3])); \
            wsp[1] = make_uint4(mmid16_u32(hv[4]), mmid16_u32(hv[5]), mmid16_u32(hv[6]), mmid16_u32(hv[7])); \
            if (lq == 0) { wd[lr] = rd[i]; } \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; \
            if (idx < TN*8) { *((uint4 *) &xsm[col][4*part]) = rx[i]; } \
        } \
        if (tid < TN) { xsc[tid] = rxs; } \
    } while (0)

    MMID16_IQ_LOAD();
    __syncthreads(); // sct
    for (int kb = 0; kb < nkb; ++kb) {
        MMID16_IQ_STORE();
        __syncthreads();
        if (kb + 1 < nkb) {
            MMID16_IQ_LOAD();
        }
        half2 hacc[RPT][NJ];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                hacc[i][j] = make_half2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int p4 = 0; p4 < 8; ++p4) {
            uint4 wv[RPT];
            uint4 xv[NJ];
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                wv[i] = *((const uint4 *) &ws[ty + RG*i][4*p4]);
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                xv[j] = *((const uint4 *) &xsm[tx + TX*j][4*p4]);
            }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].x), mmid16_h2(xv[j].x), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].y), mmid16_h2(xv[j].y), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].z), mmid16_h2(xv[j].z), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].w), mmid16_h2(xv[j].w), hacc[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const float dw = wd[ty + RG*i];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] += dw*xsc[tx + TX*j]*__half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
            }
        }
        __syncthreads();
    }
#undef MMID16_IQ_LOAD
#undef MMID16_IQ_STORE

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int c = c0 + tx + TX*j;
        if (c < cend) {
            float * d = dst + (int64_t) ids_dst[c]*stride_dst + row0;
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                d[ty + RG*i] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_dst, expert_bounds, tile_expert, tile_col0, dst, nkb, nb01, nb02, stride_dst, w_cold, n_hot, e_lo, e_hi, cold_base);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ uint32_t mmid16_ld_u32_2b(const void * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

static __device__ __forceinline__ void mmid16_kq_scale_min(
        const uint32_t s0, const uint32_t s1, const uint32_t s2, const int j, uint32_t & sc, uint32_t & mn) {
    if (j < 4) {
        sc = (s0 >> (8*j)) & 63;
        mn = (s1 >> (8*j)) & 63;
    } else {
        const int b = 8*(j - 4);
        const uint32_t lo = (s2 >> b) & 0xFF;
        sc = (lo & 0x0F) | (((s0 >> (b + 6)) & 3) << 4);
        mn = (lo >>   4) | (((s1 >> (b + 6)) & 3) << 4);
    }
}

// K-quant prefill GEMM (Q4_K / Q5_K / Q6_K) on sm_60:
//   - USE_LOP3 == true (default, GGML_CUDA_MMID16_LOP3=1): PRMT + LOP3 + HSUB2 + HFMA2 direct half2 unpack into
//     (16*g+j, 16*g+j+8) layout with analytical per-row max|w|, eliminating float w16[16] + 16 I2F + 16 F2H per thread
//     and restoring MINB = 4 (512 thr/SM, STACK = 0) on Q5_K NT = 128;
//   - USE_LOP3 == false (GGML_CUDA_MMID16_LOP3=0): legacy FP32 scalar unpack fallback.
template <int NT, int RPT, int NJ, ggml_type T, bool USE_LOP3 = true>
static __global__ void __launch_bounds__(NT, (!USE_LOP3 && T == GGML_TYPE_Q5_K && NT == 128) ? 3 : mmid16_tile_cfg<NT, RPT, NJ>::MINB)
mmid16_kq_gemm_p(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02, const int64_t stride_dst,
        const int e_lo, const int e_hi) {
#if defined(FP16_AVAILABLE)
    using C = mmid16_tile_cfg<NT, RPT, NJ>;
    constexpr int TM = C::TM, RG = C::RG, TX = C::TX, TN = C::TN, WI = C::WI, XI = C::XI;

    const int e = tile_expert[blockIdx.y];
    if (e < 0 || e < e_lo || e >= e_hi) {
        return;
    }
    const int c0   = tile_col0[blockIdx.y];
    const int cend = expert_bounds[e + 1];
    const int row0 = blockIdx.x*TM;

    __shared__ __align__(16) uint32_t ws [TM][MMID16_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID16_LDS];
    __shared__ float wd [TM];
    __shared__ float xsc[TN];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const char * wexp = w + (int64_t) e*nb02;

    float acc[RPT][NJ];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    static_assert(NT % 4 == 0, "a thread's chunks share lq");
    const int lq = tid & 3;
    int doff = 0;
    uint4 rql[WI];
    [[maybe_unused]] uint4  rqh[WI];
    [[maybe_unused]] float2 rdm[WI];
    [[maybe_unused]] float  rd_sc[WI];
    uint4 rx[XI];
    float rxs = 0.0f;

    static_assert(NT % 8 == 0, "xp0 stride assumes NT % 8 == 0");
    const char *  wr0 = wexp + (int64_t) (row0 + (tid >> 2))*nb01;
    const uint4 * xp0 = (const uint4 *) (xh + (int64_t) (c0 + (tid >> 3))*nkb*32) + (tid & 7);
    bool          xok[XI];
#pragma unroll
    for (int i = 0; i < XI; ++i) {
        const int idx = i*NT + tid; const int col = idx / 8;
        xok[i] = idx < TN*8 && (c0 + col) < cend;
    }
    const bool    xsok = tid < TN && c0 + tid < cend;
    const float * xsp  = xs + (int64_t) (xsok ? c0 + tid : c0)*nkb;

    int kl = 0;
#define MMID16_KQ_LOAD() do { \
        const int c4_l = kl & 3; \
        if constexpr (T == GGML_TYPE_Q6_K) { \
            const int nh = c4_l >> 1; \
            const int c2 = c4_l & 1; \
            const int lb = 16*(lq & 1); \
            _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
                const char * wb  = wr0 + (int64_t) (i*(NT/4))*nb01 + doff; \
                const char * qlp = wb + 64*nh + 32*(lq >> 1) + lb; \
                const char * qhp = wb + 128 + 32*nh + lb; \
                rql[i]   = make_uint4(mmid16_ld_u32_2b(qlp), mmid16_ld_u32_2b(qlp + 4), mmid16_ld_u32_2b(qlp + 8), mmid16_ld_u32_2b(qlp + 12)); \
                rqh[i]   = make_uint4(mmid16_ld_u32_2b(qhp), mmid16_ld_u32_2b(qhp + 4), mmid16_ld_u32_2b(qhp + 8), mmid16_ld_u32_2b(qhp + 12)); \
                rd_sc[i] = __half2float(*(const half *) (wb + 208)) * (float) *(const int8_t *) (wb + 192 + 8*nh + 4*c2 + lq); \
            } \
            if (c4_l == 3) { doff += 210; } \
        } else { \
            constexpr int qs_off = (T == GGML_TYPE_Q5_K) ? 48 : 16; \
            constexpr int sb_sz  = (T == GGML_TYPE_Q5_K) ? 176 : 144; \
            const int     sb_l   = 2*c4_l + (lq >> 1); \
            _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
                const char * wb  = wr0 + (int64_t) (i*(NT/4))*nb01 + doff; \
                const int4   hdr = __ldg((const int4 *) wb); \
                uint32_t s8, m8; \
                mmid16_kq_scale_min((uint32_t) hdr.y, (uint32_t) hdr.z, (uint32_t) hdr.w, sb_l, s8, m8); \
                const float2 dm  = __half22float2(*(const half2 *) &hdr.x); \
                rdm[i] = make_float2(dm.x * (float) s8, dm.y * (float) m8); \
                rql[i] = __ldg((const uint4 *) (wb + qs_off + 32*c4_l + 16*(lq & 1))); \
                if constexpr (T == GGML_TYPE_Q5_K) { \
                    rqh[i] = __ldg((const uint4 *) (wb + 16 + 16*(lq & 1))); \
                } \
            } \
            if (c4_l == 3) { doff += sb_sz; } \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            rx[i] = xok[i] ? *(xp0 + (int64_t) (i*(NT/8))*nkb*8) : make_uint4(0, 0, 0, 0); \
        } \
        xp0 += 8; \
        rxs = xsok ? *xsp : 0.0f; xsp++; kl++; \
    } while (0)

#define MMID16_KQ_STORE(kb_cur) do { \
        const int c4_s = (kb_cur) & 3; \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lr = (i*NT + tid) / 4; \
            half2 hv[8]; \
            float mx = 0.0f; \
            if constexpr (USE_LOP3) { \
                if constexpr (T == GGML_TYPE_Q6_K) { \
                    const float ds = rd_sc[i]; \
                    mx = 32.0f * fabsf(ds); \
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1)); \
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2)); \
                    const float inv  = mx > 0.0f ? (32.0f / mx) : 0.0f; \
                    const int   c2   = c4_s & 1; \
                    const int   ql_s = 4 * c2; \
                    const int   qh_s = 2 * (lq >> 1) + 4 * c2; \
                    const uint32_t ql0 = rql[i].x >> ql_s, ql1 = rql[i].y >> ql_s; \
                    const uint32_t ql2 = rql[i].z >> ql_s, ql3 = rql[i].w >> ql_s; \
                    const uint32_t qh0 = rqh[i].x >> qh_s, qh1 = rqh[i].y >> qh_s; \
                    const uint32_t qh2 = rqh[i].z >> qh_s, qh3 = rqh[i].w >> qh_s; \
                    const uint32_t pl[4] = { \
                        __byte_perm(ql0, ql2, 0x5410), __byte_perm(ql0, ql2, 0x7632), \
                        __byte_perm(ql1, ql3, 0x5410), __byte_perm(ql1, ql3, 0x7632)  \
                    }; \
                    const uint32_t ph[4] = { \
                        __byte_perm(qh0, qh2, 0x5410), __byte_perm(qh0, qh2, 0x7632), \
                        __byte_perm(qh1, qh3, 0x5410), __byte_perm(qh1, qh3, 0x7632)  \
                    }; \
                    const half2 magic = __float2half2_rn(1056.0f); \
                    const half2 h_sc  = __float2half2_rn(ds * inv); \
                    _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
                        uint32_t t0, t1, u0, u1; \
                        asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(pl[g]),      "n"(0x000f000f), "n"(0x64006400)); \
                        asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(pl[g] >> 8), "n"(0x000f000f), "n"(0x64006400)); \
                        asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u0) : "r"(ph[g] << 4), "n"(0x00300030), "r"(t0)); \
                        asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u1) : "r"(ph[g] >> 4), "n"(0x00300030), "r"(t1)); \
                        hv[2*g + 0] = __hmul2(__hsub2(mmid16_h2(u0), magic), h_sc); \
                        hv[2*g + 1] = __hmul2(__hsub2(mmid16_h2(u1), magic), h_sc); \
                    } \
                } else { \
                    [[maybe_unused]] const int sb = 2*c4_s + (lq >> 1); \
                    const float ds = rdm[i].x; \
                    const float ms = rdm[i].y; \
                    constexpr float qmax = (T == GGML_TYPE_Q5_K) ? 31.0f : 15.0f; \
                    mx = fmaxf(fabsf(ms), fabsf(ds * qmax - ms)); \
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2)); \
                    const float  inv  = mx > 0.0f ? (32.0f / mx) : 0.0f; \
                    const int    qsh  = (lq >= 2) ? 4 : 0; \
                    const uint32_t ql0 = rql[i].x >> qsh, ql1 = rql[i].y >> qsh; \
                    const uint32_t ql2 = rql[i].z >> qsh, ql3 = rql[i].w >> qsh; \
                    const uint32_t pl[4] = { \
                        __byte_perm(ql0, ql2, 0x5410), __byte_perm(ql0, ql2, 0x7632), \
                        __byte_perm(ql1, ql3, 0x5410), __byte_perm(ql1, ql3, 0x7632)  \
                    }; \
                    const half2 magic = __float2half2_rn(1024.0f); \
                    const half2 h_ds  = __float2half2_rn(ds * inv); \
                    const half2 h_ms  = __float2half2_rn(-ms * inv); \
                    if constexpr (T == GGML_TYPE_Q4_K) { \
                        _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
                            uint32_t t0, t1; \
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(pl[g]),      "n"(0x000f000f), "n"(0x64006400)); \
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(pl[g] >> 8), "n"(0x000f000f), "n"(0x64006400)); \
                            hv[2*g + 0] = __hfma2(__hsub2(mmid16_h2(t0), magic), h_ds, h_ms); \
                            hv[2*g + 1] = __hfma2(__hsub2(mmid16_h2(t1), magic), h_ds, h_ms); \
                        } \
                    } else { \
                        const uint32_t qh0 = rqh[i].x >> sb, qh1 = rqh[i].y >> sb; \
                        const uint32_t qh2 = rqh[i].z >> sb, qh3 = rqh[i].w >> sb; \
                        const uint32_t ph[4] = { \
                            __byte_perm(qh0, qh2, 0x5410), __byte_perm(qh0, qh2, 0x7632), \
                            __byte_perm(qh1, qh3, 0x5410), __byte_perm(qh1, qh3, 0x7632)  \
                        }; \
                        _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
                            uint32_t t0, t1, u0, u1; \
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(pl[g]),      "n"(0x000f000f), "n"(0x64006400)); \
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(pl[g] >> 8), "n"(0x000f000f), "n"(0x64006400)); \
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u0) : "r"(ph[g] << 4), "n"(0x00100010), "r"(t0)); \
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u1) : "r"(ph[g] >> 4), "n"(0x00100010), "r"(t1)); \
                            hv[2*g + 0] = __hfma2(__hsub2(mmid16_h2(u0), magic), h_ds, h_ms); \
                            hv[2*g + 1] = __hfma2(__hsub2(mmid16_h2(u1), magic), h_ds, h_ms); \
                        } \
                    } \
                } \
            } else { \
                float w16[16]; \
                const uint32_t qlw[4] = { rql[i].x, rql[i].y, rql[i].z, rql[i].w }; \
                if constexpr (T == GGML_TYPE_Q6_K) { \
                    const uint32_t qhw[4] = { rqh[i].x, rqh[i].y, rqh[i].z, rqh[i].w }; \
                    const int c2       = c4_s & 1; \
                    const int ql_shift = 4*c2; \
                    const int qh_shift = 2*(lq >> 1) + 4*c2; \
                    const float ds     = rd_sc[i]; \
                    _Pragma("unroll") for (int u = 0; u < 4; ++u) { \
                        _Pragma("unroll") for (int b = 0; b < 4; ++b) { \
                            const int q6 = (int) (((qlw[u] >> (8*b + ql_shift)) & 0xF) | (((qhw[u] >> (8*b + qh_shift)) & 3) << 4)) - 32; \
                            w16[4*u + b] = ds*(float) q6; \
                        } \
                    } \
                } else { \
                    [[maybe_unused]] const int sb = 2*c4_s + (lq >> 1); \
                    const float ds  = rdm[i].x; \
                    const float ms  = rdm[i].y; \
                    const int   qsh = (lq >= 2) ? 4 : 0; \
                    [[maybe_unused]] const uint32_t qhw[4] = { rqh[i].x, rqh[i].y, rqh[i].z, rqh[i].w }; \
                    _Pragma("unroll") for (int u = 0; u < 4; ++u) { \
                        const uint32_t qw = qlw[u] >> qsh; \
                        [[maybe_unused]] const uint32_t hw = qhw[u]; \
                        _Pragma("unroll") for (int b = 0; b < 4; ++b) { \
                            uint32_t qv = (qw >> (8*b)) & 0xF; \
                            if constexpr (T == GGML_TYPE_Q5_K) { \
                                qv += ((hw >> (8*b + sb)) & 1u) << 4; \
                            } \
                            w16[4*u + b] = ds*(float) qv - ms; \
                        } \
                    } \
                } \
                _Pragma("unroll") for (int j = 0; j < 16; ++j) { mx = fmaxf(mx, fabsf(w16[j])); } \
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1)); \
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2)); \
                const float inv = mx > 0.0f ? (32.0f/mx) : 0.0f; \
                _Pragma("unroll") for (int j = 0; j < 8; ++j) { \
                    hv[j] = make_half2(__float2half(w16[j]*inv), __float2half(w16[j + 8]*inv)); \
                } \
            } \
            uint4 * wsp = (uint4 *) &ws[lr][8*lq]; \
            wsp[0] = make_uint4(mmid16_u32(hv[0]), mmid16_u32(hv[1]), mmid16_u32(hv[2]), mmid16_u32(hv[3])); \
            wsp[1] = make_uint4(mmid16_u32(hv[4]), mmid16_u32(hv[5]), mmid16_u32(hv[6]), mmid16_u32(hv[7])); \
            if (lq == 0) { wd[lr] = mx*(1.0f/32.0f); } \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; \
            if (idx < TN*8) { *((uint4 *) &xsm[col][4*part]) = rx[i]; } \
        } \
        if (tid < TN) { xsc[tid] = rxs; } \
    } while (0)

    MMID16_KQ_LOAD();
    for (int kb = 0; kb < nkb; ++kb) {
        MMID16_KQ_STORE(kb);
        __syncthreads();
        if (kb + 1 < nkb) {
            MMID16_KQ_LOAD();
        }
        half2 hacc[RPT][NJ];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                hacc[i][j] = make_half2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int p4 = 0; p4 < 8; ++p4) {
            uint4 wv[RPT];
            uint4 xv[NJ];
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                wv[i] = *((const uint4 *) &ws[ty + RG*i][4*p4]);
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                xv[j] = *((const uint4 *) &xsm[tx + TX*j][4*p4]);
            }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].x), mmid16_h2(xv[j].x), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].y), mmid16_h2(xv[j].y), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].z), mmid16_h2(xv[j].z), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].w), mmid16_h2(xv[j].w), hacc[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const float dw = wd[ty + RG*i];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] += dw*xsc[tx + TX*j]*__half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
            }
        }
        __syncthreads();
    }
#undef MMID16_KQ_LOAD
#undef MMID16_KQ_STORE

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int c = c0 + tx + TX*j;
        if (c < cend) {
            float * d = dst + (int64_t) ids_dst[c]*stride_dst + row0;
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                d[ty + RG*i] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_dst, expert_bounds, tile_expert, tile_col0, dst, nkb, nb01, nb02, stride_dst, e_lo, e_hi);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// The Q4_0 variant of the pipelined tile: 8 words and two scales per row per k-block, one half2 accumulator per
// 32-value block (GGML_CUDA_MMID16_Q4TILE selects the instantiation).
template <int NT, int RPT, int NJ, int MINB = mmid16_tile_cfg<NT, RPT, NJ>::MINB>
static __global__ void __launch_bounds__(NT, MINB)
mmid16_q4_0_gemm_p(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02, const int64_t stride_dst,
        const int e_lo, const int e_hi) {
#if defined(FP16_AVAILABLE)
    using C = mmid16_tile_cfg<NT, RPT, NJ>;
    constexpr int TM = C::TM, RG = C::RG, TX = C::TX, TN = C::TN, XI = C::XI;
    constexpr int WI = TM*8/NT; // 8 words per row per k-block
    static_assert(TM*8 % NT == 0, "weight words per thread");

    const int e = tile_expert[blockIdx.y];
    if (e < 0 || e < e_lo || e >= e_hi) {
        return;
    }
    const int c0   = tile_col0[blockIdx.y];
    const int cend = expert_bounds[e + 1];
    const int row0 = blockIdx.x*TM;

    __shared__ __align__(16) uint32_t ws [TM][MMID16_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID16_LDS];
    __shared__ float wd [2][TM];
    __shared__ float xsc[TN];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const char * wexp = w + (int64_t) e*nb02;

    float acc[RPT][NJ];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    uint32_t rq[WI];
    float    rd[WI];
    uint4    rx[XI];
    float    rxs = 0.0f;

#define MMID16_LOADQ4(kb) do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lr = (i*NT + tid) / 8; const int lw = (i*NT + tid) % 8; \
            const char * blk = wexp + (int64_t) (row0 + lr)*nb01 + (int64_t) (kb)*36 + (lw/4)*18; \
            const uint16_t * q16 = (const uint16_t *) (blk + 2 + 4*(lw%4)); \
            rq[i] = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16); \
            rd[i] = __half2float(*((const half *) blk)); \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; const int c = c0 + col; \
            rx[i] = make_uint4(0, 0, 0, 0); \
            if (idx < TN*8 && c < cend) { rx[i] = ((const uint4 *) (xh + ((int64_t) c*nkb + (kb))*32))[part]; } \
        } \
        if (tid < TN) { const int c = c0 + tid; rxs = c < cend ? xs[(int64_t) c*nkb + (kb)] : 0.0f; } \
    } while (0)
#define MMID16_STOREQ4() do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lr = (i*NT + tid) / 8; const int lw = (i*NT + tid) % 8; \
            half2 h[4]; mmid16_decode_q4_0(rq[i], h); \
            *((uint4 *) &ws[lr][4*lw]) = make_uint4(mmid16_u32(h[0]), mmid16_u32(h[1]), mmid16_u32(h[2]), mmid16_u32(h[3])); \
            if ((lw & 3) == 0) { wd[lw/4][lr] = rd[i]; } \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; \
            if (idx < TN*8) { *((uint4 *) &xsm[col][4*part]) = rx[i]; } \
        } \
        if (tid < TN) { xsc[tid] = rxs; } \
    } while (0)

    MMID16_LOADQ4(0);
    for (int kb = 0; kb < nkb; ++kb) {
        MMID16_STOREQ4();
        __syncthreads();
        if (kb + 1 < nkb) {
            MMID16_LOADQ4(kb + 1);
        }
        half2 hacc0[RPT][NJ];
        half2 hacc1[RPT][NJ];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                hacc0[i][j] = make_half2(0.0f, 0.0f);
                hacc1[i][j] = make_half2(0.0f, 0.0f);
            }
        }
#define MMID16_Q4_HALF(HACC, P0) do { \
        _Pragma("unroll") for (int p4 = P0; p4 < P0 + 4; ++p4) { \
            uint4 wv[RPT]; uint4 xv[NJ]; \
            _Pragma("unroll") for (int i = 0; i < RPT; ++i) { wv[i] = *((const uint4 *) &ws[ty + RG*i][4*p4]); } \
            _Pragma("unroll") for (int j = 0; j < NJ; ++j) { xv[j] = *((const uint4 *) &xsm[tx + TX*j][4*p4]); } \
            _Pragma("unroll") for (int i = 0; i < RPT; ++i) { \
                _Pragma("unroll") for (int j = 0; j < NJ; ++j) { \
                    HACC[i][j] = __hfma2(mmid16_h2(wv[i].x), mmid16_h2(xv[j].x), HACC[i][j]); \
                    HACC[i][j] = __hfma2(mmid16_h2(wv[i].y), mmid16_h2(xv[j].y), HACC[i][j]); \
                    HACC[i][j] = __hfma2(mmid16_h2(wv[i].z), mmid16_h2(xv[j].z), HACC[i][j]); \
                    HACC[i][j] = __hfma2(mmid16_h2(wv[i].w), mmid16_h2(xv[j].w), HACC[i][j]); \
                } \
            } \
        } \
    } while (0)
        MMID16_Q4_HALF(hacc0, 0);
        MMID16_Q4_HALF(hacc1, 4);
#undef MMID16_Q4_HALF
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const float d0 = wd[0][ty + RG*i];
            const float d1 = wd[1][ty + RG*i];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] += xsc[tx + TX*j]*(d0*__half2float(__hadd(__low2half(hacc0[i][j]), __high2half(hacc0[i][j])))
                                           + d1*__half2float(__hadd(__low2half(hacc1[i][j]), __high2half(hacc1[i][j]))));
            }
        }
        __syncthreads();
    }
#undef MMID16_LOADQ4
#undef MMID16_STOREQ4

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int c = c0 + tx + TX*j;
        if (c < cend) {
            float * d = dst + (int64_t) ids_dst[c]*stride_dst + row0;
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                d[ty + RG*i] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_dst, expert_bounds, tile_expert, tile_col0, dst, nkb, nb01, nb02, stride_dst, e_lo, e_hi);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Decode one NVFP4 byte (lo nibble -> low half, hi nibble -> high half) into kvalues_fp4 half2 using PRMT.
// Bits 8..31 of b are ignored by the masks so shifted words can be passed directly.
static __device__ __forceinline__ half2 mmid16_decode_nvfp4_byte(const uint32_t b) {
    const uint32_t sel = ((b << 4) & 0x0070u) | ((b << 8) & 0x7000u);
    const uint32_t mag = __byte_perm(0x42403C00u, 0x4A484644u, sel);
    const uint32_t sgn = ((b << 12) & 0x00008000u) | ((b << 24) & 0x80000000u);
    return mmid16_h2(mag | sgn);
}

// Match ggml_cuda_ue4m3_to_fp32 on sm_60 (exponent bias 7 + 0.5x kvalues factor) without ldexpf.
static __device__ __forceinline__ float mmid16_ue4m3_to_fp32(const uint32_t x) {
    if (x == 0u || (x & 0x7Fu) == 0x7Fu) {
        return 0.0f;
    }
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    if (exp == 0u) {
        return (float) man * (1.0f / 1024.0f);
    }
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

// Exact UE4M3 scale / 16.0f as FP16 (max product with kvalues_fp4=12 is 84.0; 64-elem sum <= 5376 << 65504,
// min non-zero product is 2^-14 = smallest normal FP16 -> zero overflow, zero subnormal underflow).
static __device__ __forceinline__ half mmid16_ue4m3_to_half_div16(const uint32_t x) {
    if (x == 0u || (x & 0x7Fu) == 0x7Fu) {
        return __ushort_as_half(0);
    }
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    if (exp == 0u) {
        return __float2half((float) man * (1.0f / 16384.0f));
    }
    return __ushort_as_half((uint16_t) (((exp + 3u) << 10) | (man << 7)));
}

// NVFP4 (64-element blocks of 36 B: 4 UE4M3 sub-block scales + 32 nibble bytes) on the pipelined HFMA2 tile.
// Sub-block scales (/16) are baked into the FP16 weights in shared memory and restored as 16.0f * xsc in epilogue.
template <int NT, int RPT, int NJ, int MINB = mmid16_tile_cfg<NT, RPT, NJ>::MINB>
static __global__ void __launch_bounds__(NT, MINB)
mmid16_nvfp4_gemm_p(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02, const int64_t stride_dst,
        const int e_lo, const int e_hi, const float * __restrict__ expert_scale) {
#if defined(FP16_AVAILABLE)
    using C = mmid16_tile_cfg<NT, RPT, NJ>;
    constexpr int TM = C::TM, RG = C::RG, TX = C::TX, TN = C::TN, WI = C::WI, XI = C::XI;

    const int e = tile_expert[blockIdx.y];
    if (e < 0 || e < e_lo || e >= e_hi) {
        return;
    }
    const int c0   = tile_col0[blockIdx.y];
    const int cend = expert_bounds[e + 1];
    const int row0 = blockIdx.x*TM;

    __shared__ __align__(16) uint32_t ws [TM][MMID16_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID16_LDS];
    __shared__ float xsc[TN];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const char * wexp = w + (int64_t) e*nb02;

    float acc[RPT][NJ];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    uint32_t rq0[WI];
    uint32_t rq1[WI];
    uint32_t rd [WI];
    uint4    rx [XI];
    float    rxs = 0.0f;

    const uint32_t * wq[WI];
    const uint4 *    xp[XI];
    bool             xok[XI];
#pragma unroll
    for (int i = 0; i < WI; ++i) {
        const int lr = (i*NT + tid) / 4;
        wq[i] = (const uint32_t *) (wexp + (int64_t) (row0 + lr)*nb01);
    }
#pragma unroll
    for (int i = 0; i < XI; ++i) {
        const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; const int c = c0 + col;
        xok[i] = idx < TN*8 && c < cend;
        xp[i]  = (const uint4 *) (xh + (int64_t) (xok[i] ? c : c0)*nkb*32) + part;
    }
    const bool    xsok = tid < TN && c0 + tid < cend;
    const float * xsp  = xs + (int64_t) (xsok ? c0 + tid : c0)*nkb;

#define MMID16_NVFP4_LOAD() do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lq = (i*NT + tid) & 3; \
            const uint32_t dw = wq[i][0]; \
            rd[i]  = (dw >> (8*lq)) & 0xFFu; \
            rq0[i] = wq[i][1 + 2*lq]; \
            rq1[i] = wq[i][2 + 2*lq]; \
            wq[i] += 9; \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            rx[i] = xok[i] ? *xp[i] : make_uint4(0, 0, 0, 0); \
            xp[i] += 8; \
        } \
        rxs = xsok ? *xsp : 0.0f; xsp++; \
    } while (0)
#define MMID16_NVFP4_STORE() do { \
        _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
            const int lr = (i*NT + tid) / 4; const int lq = (i*NT + tid) & 3; \
            const half2 ds = __half2half2(mmid16_ue4m3_to_half_div16(rd[i])); \
            const half2 h0 = __hmul2(mmid16_decode_nvfp4_byte(rq0[i]),       ds); \
            const half2 h1 = __hmul2(mmid16_decode_nvfp4_byte(rq0[i] >> 8),  ds); \
            const half2 h2 = __hmul2(mmid16_decode_nvfp4_byte(rq0[i] >> 16), ds); \
            const half2 h3 = __hmul2(mmid16_decode_nvfp4_byte(rq0[i] >> 24), ds); \
            const half2 h4 = __hmul2(mmid16_decode_nvfp4_byte(rq1[i]),       ds); \
            const half2 h5 = __hmul2(mmid16_decode_nvfp4_byte(rq1[i] >> 8),  ds); \
            const half2 h6 = __hmul2(mmid16_decode_nvfp4_byte(rq1[i] >> 16), ds); \
            const half2 h7 = __hmul2(mmid16_decode_nvfp4_byte(rq1[i] >> 24), ds); \
            uint4 * wsp = (uint4 *) &ws[lr][8*lq]; \
            wsp[0] = make_uint4(mmid16_u32(h0), mmid16_u32(h1), mmid16_u32(h2), mmid16_u32(h3)); \
            wsp[1] = make_uint4(mmid16_u32(h4), mmid16_u32(h5), mmid16_u32(h6), mmid16_u32(h7)); \
        } \
        _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
            const int idx = i*NT + tid; const int col = idx / 8; const int part = idx % 8; \
            if (idx < TN*8) { *((uint4 *) &xsm[col][4*part]) = rx[i]; } \
        } \
        if (tid < TN) { xsc[tid] = rxs; } \
    } while (0)

    MMID16_NVFP4_LOAD();
    for (int kb = 0; kb < nkb; ++kb) {
        MMID16_NVFP4_STORE();
        __syncthreads();
        if (kb + 1 < nkb) {
            MMID16_NVFP4_LOAD();
        }
        half2 hacc[RPT][NJ];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                hacc[i][j] = make_half2(0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int p4 = 0; p4 < 8; ++p4) {
            uint4 wv[RPT]; uint4 xv[NJ];
#pragma unroll
            for (int i = 0; i < RPT; ++i) { wv[i] = *((const uint4 *) &ws[ty + RG*i][4*p4]); }
#pragma unroll
            for (int j = 0; j < NJ; ++j) { xv[j] = *((const uint4 *) &xsm[tx + TX*j][4*p4]); }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].x), mmid16_h2(xv[j].x), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].y), mmid16_h2(xv[j].y), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].z), mmid16_h2(xv[j].z), hacc[i][j]);
                    hacc[i][j] = __hfma2(mmid16_h2(wv[i].w), mmid16_h2(xv[j].w), hacc[i][j]);
                }
            }
        }
        float xsc_j[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            xsc_j[j] = 16.0f * xsc[tx + TX*j];
        }
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] += xsc_j[j]*__half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
            }
        }
        __syncthreads();
    }
#undef MMID16_NVFP4_LOAD
#undef MMID16_NVFP4_STORE

    const float es = expert_scale != nullptr ? expert_scale[e] : 1.0f;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int c = c0 + tx + TX*j;
        if (c < cend) {
            float * d = dst + (int64_t) ids_dst[c]*stride_dst + row0;
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                d[ty + RG*i] = es * acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_dst, expert_bounds, tile_expert, tile_col0, dst, nkb, nb01, nb02, stride_dst, e_lo, e_hi, expert_scale);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Mat-vec for up to MMVQ_MAX_BATCH_SIZE tokens: one token slot per blockIdx.y, MMID16V_RW rows per warp.
// A lane owns one 16-weight word of a block at a time for all rows of its warp, so the activation load is
// shared by the rows and every row adds independent loads in flight (the kernel is latency bound otherwise).
#define MMID16V_RW   8
#define MMID16V_ROWS (4*MMID16V_RW)
static __global__ void __launch_bounds__(128, 4)
mmid16_q2_0_vec(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02,
        const int ne11, const int n_used, const int si1, const int64_t stride_dst,
        const char * __restrict__ w_cold, const int n_hot, const int skip_cold) {
#if defined(FP16_AVAILABLE)
    const int c = blockIdx.y;
    const int t = c / n_used;
    const int s = c % n_used;
    const int e = ids[t*si1 + s];
    if (e < 0) {
        const int row0 = blockIdx.x*MMID16V_ROWS + threadIdx.y*MMID16V_RW;
        if (threadIdx.x < MMID16V_RW) {
            dst[(int64_t) c*stride_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const int r = t*ne11 + s % ne11;
    if (skip_cold && e >= n_hot) {
        return;
    }

    const half2 * xr   = xh + (int64_t) r*nkb*32;
    const float * xsr  = xs + (int64_t) r*nkb;
    const int     lane = threadIdx.x;
    const int     row0 = blockIdx.x*MMID16V_ROWS + threadIdx.y*MMID16V_RW;
    const char *  wexp = e < n_hot ? w + (int64_t) e*nb02 : w_cold + (int64_t) c*nb02; // w_cold: per-slot staging
    const char *  wr   = wexp + (int64_t) row0*nb01;

    float acc[MMID16V_RW];
#pragma unroll
    for (int i = 0; i < MMID16V_RW; ++i) {
        acc[i] = 0.0f;
    }

    for (int it = lane; it < 4*nkb; it += WARP_SIZE) {
        const int kb = it >> 2;
        const int q  = it &  3;

        const uint4 * xp  = (const uint4 *) (xr + kb*32 + 8*q);
        const uint4   a0  = xp[0];
        const uint4   a1  = xp[1];
        const float   xsk = xsr[kb];

        uint32_t qq[MMID16V_RW];
        float    dd[MMID16V_RW];
#pragma unroll
        for (int i = 0; i < MMID16V_RW; ++i) {
            const char *     blk = wr + i*nb01 + kb*18;
            const uint16_t * q16 = (const uint16_t *) (blk + 2 + 4*q);
            qq[i] = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
            dd[i] = __half2float(*(const half *) blk);
        }
#pragma unroll
        for (int i = 0; i < MMID16V_RW; ++i) {
            half2 h[8];
            mmid16_decode_q2_0(qq[i], h);
            half2 sacc = make_half2(0.0f, 0.0f);
            sacc = __hfma2(h[0], mmid16_h2(a0.x), sacc);
            sacc = __hfma2(h[1], mmid16_h2(a0.y), sacc);
            sacc = __hfma2(h[2], mmid16_h2(a0.z), sacc);
            sacc = __hfma2(h[3], mmid16_h2(a0.w), sacc);
            sacc = __hfma2(h[4], mmid16_h2(a1.x), sacc);
            sacc = __hfma2(h[5], mmid16_h2(a1.y), sacc);
            sacc = __hfma2(h[6], mmid16_h2(a1.z), sacc);
            sacc = __hfma2(h[7], mmid16_h2(a1.w), sacc);
            acc[i] += dd[i]*xsk*__half2float(__hadd(__low2half(sacc), __high2half(sacc)));
        }
    }

#pragma unroll
    for (int i = 0; i < MMID16V_RW; ++i) {
        const float v = warp_reduce_sum(acc[i]);
        if (lane == i) {
            dst[(int64_t) c*stride_dst + row0 + i] = v;
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, dst, nkb, nb01, nb02, ne11, n_used, si1, stride_dst, w_cold, n_hot, skip_cold);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// NVFP4 mat-vec for up to MMVQ_MAX_BATCH_SIZE tokens: one token slot per blockIdx.y, MMID16V_RW rows per warp.
static __global__ void __launch_bounds__(128, 4)
mmid16_nvfp4_vec(
        const char * __restrict__ w, const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nkb, const int64_t nb01, const int64_t nb02,
        const int ne11, const int n_used, const int si1, const int64_t stride_dst,
        const float * __restrict__ expert_scale) {
#if defined(FP16_AVAILABLE)
    const int c = blockIdx.y;
    const int t = c / n_used;
    const int s = c % n_used;
    const int e = ids[t*si1 + s];
    if (e < 0) {
        const int row0 = blockIdx.x*MMID16V_ROWS + threadIdx.y*MMID16V_RW;
        if (threadIdx.x < MMID16V_RW) {
            dst[(int64_t) c*stride_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const int r = t*ne11 + s % ne11;

    const half2 * xr   = xh + (int64_t) r*nkb*32;
    const float * xsr  = xs + (int64_t) r*nkb;
    const int     lane = threadIdx.x;
    const int     row0 = blockIdx.x*MMID16V_ROWS + threadIdx.y*MMID16V_RW;
    const char *  wr   = w + (int64_t) e*nb02 + (int64_t) row0*nb01;

    float acc[MMID16V_RW];
#pragma unroll
    for (int i = 0; i < MMID16V_RW; ++i) {
        acc[i] = 0.0f;
    }

    for (int it = lane; it < 4*nkb; it += WARP_SIZE) {
        const int kb = it >> 2;
        const int q  = it &  3;

        const uint4 * xp  = (const uint4 *) (xr + kb*32 + 8*q);
        const uint4   a0  = xp[0];
        const uint4   a1  = xp[1];
        const float   xsk = xsr[kb];

        uint32_t q0[MMID16V_RW];
        uint32_t q1[MMID16V_RW];
        float    dd[MMID16V_RW];
#pragma unroll
        for (int i = 0; i < MMID16V_RW; ++i) {
            const uint32_t * blk = (const uint32_t *) (wr + (int64_t) i*nb01 + (int64_t) kb*36);
            dd[i] = mmid16_ue4m3_to_fp32((blk[0] >> (8*q)) & 0xFFu);
            q0[i] = blk[1 + 2*q];
            q1[i] = blk[2 + 2*q];
        }
#pragma unroll
        for (int i = 0; i < MMID16V_RW; ++i) {
            half2 sacc = make_half2(0.0f, 0.0f);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q0[i]),       mmid16_h2(a0.x), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q0[i] >> 8),  mmid16_h2(a0.y), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q0[i] >> 16), mmid16_h2(a0.z), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q0[i] >> 24), mmid16_h2(a0.w), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q1[i]),       mmid16_h2(a1.x), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q1[i] >> 8),  mmid16_h2(a1.y), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q1[i] >> 16), mmid16_h2(a1.z), sacc);
            sacc = __hfma2(mmid16_decode_nvfp4_byte(q1[i] >> 24), mmid16_h2(a1.w), sacc);
            acc[i] += dd[i]*xsk*__half2float(__hadd(__low2half(sacc), __high2half(sacc)));
        }
    }

    const float es = expert_scale != nullptr ? expert_scale[e] : 1.0f;
#pragma unroll
    for (int i = 0; i < MMID16V_RW; ++i) {
        const float v = warp_reduce_sum(acc[i]);
        if (lane == i) {
            dst[(int64_t) c*stride_dst + row0 + i] = es * v;
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, dst, nkb, nb01, nb02, ne11, n_used, si1, stride_dst, expert_scale);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Cold experts live in pinned host memory. Reading them in place from the mat-vec/GEMM kernels uses 2-byte loads
// spread over 18-byte blocks, which wastes most of each PCIe transaction (~2-3 GB/s measured), so the experts an op
// needs are first copied to VRAM with 16-byte loads. Per token slot for the mat-vec, per used cold expert for the GEMM.
// PCIe reads of pinned memory need many requests in flight: 4 independent 16-byte loads per thread before the stores
static __device__ __forceinline__ void mmid16_copy_pcie(const uint4 * __restrict__ src, uint4 * __restrict__ dst, const int64_t n16) {
    const int64_t stride = (int64_t) gridDim.x*blockDim.x;
    for (int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i0 < n16; i0 += 4*stride) {
        uint4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t i = i0 + k*stride;
            if (i < n16) {
                v[k] = src[i];
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t i = i0 + k*stride;
            if (i < n16) {
                dst[i] = v[k];
            }
        }
    }
}

static __global__ void mmid16_stage_cold_slots(
        const int32_t * __restrict__ ids, const int si1, const int n_used, const int n_hot,
        const uint4 * __restrict__ w_cold, const int64_t n16, uint4 * __restrict__ stage) {
    const int c = blockIdx.y;
    const int e = ids[(c / n_used)*si1 + c % n_used];
    if (e < n_hot) {
        return;
    }
    const uint4 * src = w_cold + (int64_t) (e - n_hot)*n16;
    uint4 *       dst = stage  + (int64_t) c*n16;
    mmid16_copy_pcie(src, dst, n16);
}

static __global__ void mmid16_stage_cold_experts(
        const int32_t * __restrict__ expert_bounds, const int n_hot,
        const uint4 * __restrict__ w_cold, const int64_t n16, uint4 * __restrict__ stage, const int part_h, const int part_k) {
    const int ec = blockIdx.y;
    if (expert_bounds[n_hot + ec + 1] == expert_bounds[n_hot + ec] || (part_k > 0 && ec % part_k < part_h)) {
        return;   // not routed to, or the host tier's in a shared batch
    }
    const uint4 * src = w_cold + (int64_t) ec*n16;
    uint4 *       dst = stage  + (int64_t) ec*n16;
    mmid16_copy_pcie(src, dst, n16);
}

bool ggml_cuda_mmid_f16_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_SM60_MMID_F16") == nullptr || atoi(getenv("GGML_CUDA_SM60_MMID_F16")) != 0;
    if (!enabled || ids == nullptr) {
        return false;
    }
    // GGML_CUDA_SM60_MMID_Q4=0: the Q4_0 experts (the MTP layer's, all resident) stay on MMQ
    static const bool q4 = getenv("GGML_CUDA_SM60_MMID_Q4") == nullptr || atoi(getenv("GGML_CUDA_SM60_MMID_Q4")) != 0;
    // GGML_CUDA_SM60_MMID_NVFP4=0: the NVFP4 experts stay on generic MMVQ / MMQ
    static const bool nvfp4 = getenv("GGML_CUDA_SM60_MMID_NVFP4") == nullptr || atoi(getenv("GGML_CUDA_SM60_MMID_NVFP4")) != 0;
    // GGML_CUDA_SM60_MMID_IQ=0: the IQ2_XXS / IQ2_XS / IQ1_M experts stay on the generic path (dequantize + cuBLAS per expert)
    static const bool iq = getenv("GGML_CUDA_SM60_MMID_IQ") == nullptr || atoi(getenv("GGML_CUDA_SM60_MMID_IQ")) != 0;
    // GGML_CUDA_SM60_MMID_KQUANT=0: prefill Q4_K / Q5_K / Q6_K experts stay on MMQ
    static const bool kq = getenv("GGML_CUDA_SM60_MMID_KQUANT") == nullptr || atoi(getenv("GGML_CUDA_SM60_MMID_KQUANT")) != 0;
    const bool is_iq = iq && ggml_cuda_mmid_iq_type(src0->type);
    const bool is_kq = kq && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K);
    if ((src0->type != GGML_TYPE_Q2_0 && !(q4 && src0->type == GGML_TYPE_Q4_0) && !(nvfp4 && src0->type == GGML_TYPE_NVFP4) && !is_iq && !is_kq) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if ((is_iq || is_kq) && src0->ne[0] % QK_K != 0) {
        return false;
    }
    if (is_kq && dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        return false; // K-quant GEMM is strictly prefill-only; decode stays on mmvq-f16-sm60 / mmvq
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    int n_cold = 0;
    ggml_cuda_mmid_cold(dst, nullptr, &n_cold);
    if ((src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_NVFP4 || is_kq) && n_cold > 0) {
        return false; // the cold staging and the cold mat-vec are Q2_0 / IQ only
    }
    if (src0->type == GGML_TYPE_NVFP4 && (src0->nb[1] % 4 != 0 || src0->nb[2] % 4 != 0 || ((uintptr_t) src0->data & 3) != 0)) {
        return false;
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
            (src0->nb[1] % 16 != 0 || src0->nb[2] % 16 != 0 || ((uintptr_t) src0->data & 15) != 0)) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q6_K &&
            (src0->nb[1] % 2 != 0 || src0->nb[2] % 2 != 0 || ((uintptr_t) src0->data & 1) != 0)) {
        return false;
    }
    if (src0->ne[0] % 64 != 0 || src0->ne[1] % MMID16_TM != 0 || src0->ne[2] + n_cold > 1024 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 ||
            src1->ne[3] != 1 || src1->nb[2] % src1->nb[1] != 0) {
        return false;
    }
    if (is_kq && (ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 || dst->ne[3] != 1 ||
                  src1->ne[0] != src0->ne[0] || src1->ne[2] != ids->ne[1] ||
                  dst->ne[0] != src0->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1] ||
                  (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || ids->nb[1] % sizeof(int32_t) != 0)) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    return true;
}

// The per-op setup of the GEMM (sorted ids, converted activations, the tile table), then one or more launches over
// expert ranges: the whole op at once, or a range per staged piece of the cold experts (the prefetch below).
struct mmid16_gemm_plan {
    // declared in allocation order: the pool wants its allocations released in reverse order (members are destroyed last first)
    ggml_cuda_pool_alloc<int32_t> ids_src1, ids_dst, bounds;
    ggml_cuda_pool_alloc<char>    stage;
    ggml_cuda_pool_alloc<half2>   xh;
    ggml_cuda_pool_alloc<float>   xs;
    ggml_cuda_pool_alloc<int32_t> tile_expert, tile_col0;
    ggml_cuda_pool_alloc<int32_t> tile_expert2, tile_col02; // the mixed launch's remainder tiles (narrow)
    const ggml_tensor * src0 = nullptr;
    ggml_tensor *       dst  = nullptr;
    const char * w_cold = nullptr;
    int     n_hot  = 0;
    int     n_cold = 0;
    int64_t ne02   = 0;
    int     nkb    = 0;
    bool    narrow = false;
    bool    mixed  = false; // wide tiles on the full 64-slot groups of every expert, narrow tiles on the remainders
    bool    narrow128 = false; // the narrow tiles with 128 threads
    bool    tile16 = false; // the pipelined 16-slot tiles (mmid16_q2_0_gemm_p<64, 4, 4>)
    int     q4     = 0;     // Q4_0 experts: 1 + the GGML_CUDA_MMID16_Q4TILE instantiation (0 = Q2_0)
    ggml_type iq   = GGML_TYPE_COUNT; // the i-quant experts (mmid16_iq_gemm_p), else GGML_TYPE_COUNT
    int     iq_tile = 129;  // i-quant tile mode (GGML_CUDA_MMID16_IQ_TILE): 16 = <64,4,4> 16-slot tiles, 32 = <64,4,8> 32-slot,
                            // 128 = <128,4,4> 32-slot, 33 / 129 = mixed: <64,4,8> / <128,4,4> on the full 32-slot groups + <64,4,4> on the remainders
    ggml_type kq   = GGML_TYPE_COUNT; // K-quant prefill experts (Q4_K / Q5_K / Q6_K)
    int     kq_tile = 129;
    bool    nvfp4      = false;
    int     nvfp4_tile = 129;
    const float * expert_scale = nullptr;
    const half2 * xh_ptr = nullptr; // the converted activations: the pool allocation above or the context's cache
    const float * xs_ptr = nullptr;
    dim3    grid;
    dim3    grid2;

    mmid16_gemm_plan(ggml_backend_cuda_context & ctx) :
        ids_src1(ctx.pool()), ids_dst(ctx.pool()), bounds(ctx.pool()), stage(ctx.pool()),
        xh(ctx.pool()), xs(ctx.pool()), tile_expert(ctx.pool()), tile_col0(ctx.pool()),
        tile_expert2(ctx.pool()), tile_col02(ctx.pool()) {}
};

static void mmid16_gemm_setup(
        ggml_backend_cuda_context & ctx, mmid16_gemm_plan & p, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const bool skip_cold, const char * cold_vram,
        const float * expert_scale = nullptr) {
    cudaStream_t stream = ctx.stream();

    const int64_t ne00     = src0->ne[0];
    const int64_t ne01     = src0->ne[1];
    const char *  w_cold   = nullptr;
    int           n_cold   = 0;
    ggml_cuda_mmid_cold(dst, &w_cold, &n_cold);
    const int     n_hot    = src0->ne[2];
    const int64_t ne02     = src0->ne[2] + n_cold; // experts addressed by ids
    const int64_t ne11     = src1->ne[1];
    const int64_t ne12     = src1->ne[2];
    const int     n_used   = ids->ne[0];
    const int64_t n_assign = ne12*n_used;
    const int     nkb      = ne00/64;

    p.src0 = src0; p.dst = dst; p.n_hot = n_hot; p.n_cold = n_cold; p.ne02 = ne02; p.nkb = nkb;
    // GGML_CUDA_MMID16_Q4TILE: 0 = 64x16 tiles of 2 warps (4x4 per thread, 4 blocks per SM), 1 = 64x16 of 4 warps
    // (4x2), 2 = 64x32 of 4 warps (4x4, 3 blocks per SM)
    static const int q4tile = getenv("GGML_CUDA_MMID16_Q4TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_Q4TILE")) : 0;
    p.q4 = src0->type == GGML_TYPE_Q4_0 ? 1 + q4tile : 0;
    p.iq = ggml_cuda_mmid_iq_type(src0->type) ? src0->type : GGML_TYPE_COUNT;
    p.kq = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K) ? src0->type : GGML_TYPE_COUNT;
    p.nvfp4 = src0->type == GGML_TYPE_NVFP4;
    p.expert_scale = expert_scale;
    GGML_ASSERT(p.q4 == 0 || n_cold == 0);
    GGML_ASSERT(p.kq == GGML_TYPE_COUNT || n_cold == 0);
    GGML_ASSERT(!p.nvfp4 || n_cold == 0);
    GGML_ASSERT(expert_scale == nullptr || p.nvfp4);

    p.ids_src1.alloc(n_assign);
    p.ids_dst.alloc(n_assign);
    p.bounds.alloc(ne02 + 1);

    const int si1  = ids->nb[1]/sizeof(int32_t);
    const int sis1 = src1->nb[2]/src1->nb[1];
    ggml_cuda_launch_mm_ids_bounds_helper((const int32_t *) ids->data, p.ids_src1.get(), p.ids_dst.get(), p.bounds.get(),
        ne02, ne12, n_used, ne11, si1, sis1, /*write_inverse =*/ false,
        (float *) dst->data, (int) ne01, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), stream);

    if (n_cold > 0 && skip_cold) {
        w_cold = nullptr; // the GEMM skips the cold experts' tiles
    } else if (n_cold > 0 && cold_vram != nullptr) {
        w_cold = cold_vram; // staged by the caller (the prefetch below hands a buffer per launch: MMID16_COLD_BY_LAUNCH)
    } else if (n_cold > 0) {
        GGML_ASSERT(src0->nb[2] % 16 == 0);
        const int64_t n16 = src0->nb[2]/16;
        p.stage.alloc((size_t) n_cold*src0->nb[2]);
        mmid16_stage_cold_experts<<<dim3(16, n_cold, 1), 256, 0, stream>>>(
            p.bounds.get(), n_hot, (const uint4 *) w_cold, n16, (uint4 *) p.stage.get(), ctx.mmid_part_h, ctx.mmid_part_k);
        w_cold = p.stage.get();
    }
    p.w_cold = w_cold;

    // The converted activations: per op from the pool. GGML_CUDA_MMID16_SHARE=1 keeps them in the context instead
    // (cleared at every graph start, like the mat-vec's) so that up hits gate's conversion: off by default since
    // qp12, the buffer is a cudaMalloc outside the pool (81 MiB at 1536 tokens, +27 MiB for the MTP experts) for
    // ~0.6 ms per layer, and the gate run at -ub 1536 ran out of VRAM with it (qp8 itself ends a 200K prompt +
    // restore at 16.2 of 16.4 GB). GGML_CUDA_MMID16_CONV=1 takes the old strided conversion kernel.
    static const bool share    = getenv("GGML_CUDA_MMID16_SHARE") != nullptr && atoi(getenv("GGML_CUDA_MMID16_SHARE")) != 0;
    static const int  conv_env = getenv("GGML_CUDA_MMID16_CONV") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_CONV")) : 2;
    const auto convert = [&](half2 * xh, float * xs) {
        const int32_t * bounds_end = p.bounds.get() + ne02;
        if (p.q4) {
            mmid16_convert_act_q4<<<n_assign, 128, 0, stream>>>(
                (const float *) src1->data, p.ids_src1.get(), bounds_end, xh, xs, src1->nb[1]/sizeof(float), nkb);
        } else if (conv_env == 1) {
            mmid16_convert_act_v1<<<n_assign, nkb <= 32 ? 32 : 64, 0, stream>>>(
                (const float *) src1->data, p.ids_src1.get(), bounds_end, xh, xs, src1->nb[1]/sizeof(float), nkb);
        } else {
            mmid16_convert_act<<<n_assign, 128, 0, stream>>>(
                (const float *) src1->data, p.ids_src1.get(), bounds_end, xh, xs, src1->nb[1]/sizeof(float), nkb);
        }
    };
    if (share) {
        const size_t  xh_size = (size_t) n_assign*nkb*32*sizeof(half2);
        const size_t  total   = xh_size + (size_t) n_assign*nkb*sizeof(float);
        const int64_t key     = (n_assign << 20) ^ ((int64_t) nkb << 8) ^ ((int64_t) src1->nb[1] << 32) ^ (int64_t) ids->nb[1] ^ ((int64_t) p.q4 << 60);
        const bool hit = ctx.mmid16_pcache_mem != nullptr && ctx.mmid16_pcache_src1 == src1 && ctx.mmid16_pcache_data == src1->data &&
                         ctx.mmid16_pcache_ids == ids->data && ctx.mmid16_pcache_key == key;
        if (!hit) {
            if (total > ctx.mmid16_pcache_cap) {
                ctx.retire_mem(ctx.mmid16_pcache_mem, ctx.mmid16_pcache_cap);
                ctx.mmid16_pcache_src1 = nullptr;
                ggml_cuda_set_device(ctx.device);
                CUDA_CHECK(cudaMalloc((void **) &ctx.mmid16_pcache_mem, total));
                ctx.mmid16_pcache_cap = total;
            }
            convert((half2 *) ctx.mmid16_pcache_mem, (float *) (ctx.mmid16_pcache_mem + xh_size));
            ctx.mmid16_pcache_src1 = src1;
            ctx.mmid16_pcache_data = src1->data;
            ctx.mmid16_pcache_ids  = ids->data;
            ctx.mmid16_pcache_key  = key;
        }
        p.xh_ptr = (const half2 *) ctx.mmid16_pcache_mem;
        p.xs_ptr = (const float *) (ctx.mmid16_pcache_mem + xh_size);
    } else {
        p.xh.alloc(n_assign*nkb*32);
        p.xs.alloc(n_assign*nkb);
        convert(p.xh.get(), p.xs.get());
        p.xh_ptr = p.xh.get();
        p.xs_ptr = p.xs.get();
    }

    // GGML_CUDA_MMID16_MIXED=1: every expert's full groups of 64 slots take wide tiles (NJ=4: more HFMA2 per shared
    // load), the remainder narrow ones; else one tile width for the op: narrow when experts see few slots each
    static const bool mixed = getenv("GGML_CUDA_MMID16_MIXED") != nullptr && atoi(getenv("GGML_CUDA_MMID16_MIXED")) != 0;
    // GGML_CUDA_MMID16_NARROW128=1: the narrow (32-slot) tiles with 128 threads of 4 x 4 outputs
    static const bool narrow128 = getenv("GGML_CUDA_MMID16_NARROW128") != nullptr && atoi(getenv("GGML_CUDA_MMID16_NARROW128")) != 0;
    // GGML_CUDA_MMID16_TILE=16 (default): the pipelined 16-slot tiles instead of the 32-slot ones in the narrow case
    static const int tile_env = getenv("GGML_CUDA_MMID16_TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_TILE")) : 16;
    p.mixed     = mixed;
    p.narrow128 = narrow128;
    p.tile16    = !mixed && tile_env == 16 && n_assign < 48*ne02;
    p.narrow    = !mixed && !p.tile16 && n_assign < 48*ne02;
    if (p.q4) {
        p.mixed = false; p.narrow = p.q4 == 3; p.tile16 = p.q4 != 3; p.narrow128 = false;
    }
    // GGML_CUDA_MMID16_IQ_TILE (default 129): the i-quant tile mode, see mmid16_gemm_plan::iq_tile. 129 = <128,4,4> on the full
    // 32-slot groups + <64,4,4> on the remainders: the same fill as the 16-slot tiles, the decode shared by twice the slots and
    // 16 warps/SM instead of 10 (DP3-IQ: 1536-token Coder ops 6.2 -> ~7.5 TFLOPS)
    static const int iq_tile_env = getenv("GGML_CUDA_MMID16_IQ_TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_IQ_TILE")) : 129;
    if (p.iq != GGML_TYPE_COUNT) {
        p.mixed = false; p.narrow = false; p.tile16 = true; p.narrow128 = false;
        p.iq_tile = iq_tile_env;
        if (p.iq_tile == 32 || p.iq_tile == 128) {
            p.tile16 = false; p.narrow = true;
        }
    }
    static const int nvfp4_tile_env = getenv("GGML_CUDA_MMID16_NVFP4_TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_NVFP4_TILE")) : 129;
    if (p.nvfp4) {
        p.mixed = false; p.narrow = false; p.tile16 = true; p.narrow128 = false;
        p.nvfp4_tile = nvfp4_tile_env;
        if (p.nvfp4_tile == 128) {
            p.tile16 = false; p.narrow = true;
        }
    }
    static const int kq_tile_env = getenv("GGML_CUDA_MMID16_KQ_TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_KQ_TILE")) : 129;
    if (p.kq != GGML_TYPE_COUNT) {
        p.mixed = false; p.narrow = false; p.tile16 = true; p.narrow128 = false;
        p.kq_tile = kq_tile_env;
        if (p.kq_tile == 32 || p.kq_tile == 128) {
            p.tile16 = false; p.narrow = true;
        }
    }
    const bool    iq_mixed    = p.iq != GGML_TYPE_COUNT && (p.iq_tile == 33 || p.iq_tile == 129);
    const bool    kq_mixed    = p.kq != GGML_TYPE_COUNT && (p.kq_tile == 33 || p.kq_tile == 129);
    const bool    nvfp4_mixed = p.nvfp4 && p.nvfp4_tile == 129;
    const bool    mixed32     = iq_mixed || kq_mixed || nvfp4_mixed;
    const int     tn     = mixed32 ? 32 : p.tile16 ? 16 : p.narrow ? 32 : 64;
    const int64_t t_max  = (n_assign + tn - 1)/tn + ne02;
    GGML_ASSERT(t_max <= 65535);

    p.tile_expert.alloc(t_max);
    p.tile_col0.alloc(t_max);
    ggml_cuda_fill_async(p.tile_expert.get(), 0xFF, t_max*sizeof(int32_t), stream); // a kernel, not a memset node (PP1 finding)

    int nthr = 32;
    while (nthr < ne02) {
        nthr *= 2;
    }
    p.grid = dim3(ne01/MMID16_TM, t_max, 1);
    const int ph = ctx.mmid_part_h, pk = ctx.mmid_part_k;
    if (mixed32) {
        // 32-slot tiles on the full groups of 32 slots of every expert, 16-slot tiles on the remainders (at most 2 per expert)
        const int64_t t_max2 = 2*ne02;
        p.tile_expert2.alloc(t_max2);
        p.tile_col02.alloc(t_max2);
        ggml_cuda_fill_async(p.tile_expert2.get(), 0xFF, t_max2*sizeof(int32_t), stream);
        p.grid2 = dim3(ne01/MMID16_TM, t_max2, 1);
        mmid16_tiles<32, 1><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(),  p.tile_col0.get(),  ne02, n_hot, ph, pk);
        mmid16_tiles<16, 2><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert2.get(), p.tile_col02.get(), ne02, n_hot, ph, pk);
    } else if (mixed) {
        // wide tiles: at most n_assign/64 of them; narrow remainder tiles: at most 2 per expert
        const int64_t t_max2 = 2*ne02;
        p.tile_expert2.alloc(t_max2);
        p.tile_col02.alloc(t_max2);
        ggml_cuda_fill_async(p.tile_expert2.get(), 0xFF, t_max2*sizeof(int32_t), stream);
        p.grid2 = dim3(ne01/MMID16_TM, t_max2, 1);
        mmid16_tiles<64, 1><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(),  p.tile_col0.get(),  ne02, n_hot, ph, pk);
        mmid16_tiles<32, 2><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert2.get(), p.tile_col02.get(), ne02, n_hot, ph, pk);
    } else if (p.tile16) {
        mmid16_tiles<16><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(), ne02, n_hot, ph, pk);
    } else if (p.narrow) {
        mmid16_tiles<32><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(), ne02, n_hot, ph, pk);
    } else {
        mmid16_tiles<64><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(), ne02, n_hot, ph, pk);
    }
    CUDA_CHECK(cudaGetLastError());
}

// a non-null cold_vram for mmid16_gemm_setup that means "the launches bring their own staged cold experts"
#define MMID16_COLD_BY_LAUNCH ((const char *) 1)

// the tiles of experts [e_lo, e_hi); cold expert e is read at w_cold + (e - cold_base)*nb02
static void mmid16_gemm_launch(
        ggml_backend_cuda_context & ctx, mmid16_gemm_plan & p, const int e_lo, const int e_hi,
        const char * w_cold, const int cold_base) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * src0 = p.src0;
    ggml_tensor *       dst  = p.dst;
    if (p.iq != GGML_TYPE_COUNT) {
#define MMID16_IQ_ARGS(TE, TC) (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), TE, TC, \
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base
#define MMID16_IQ_LAUNCH(T) do { \
            switch (p.iq_tile) { \
                case 32: \
                    mmid16_iq_gemm_p<64, 4, 8, T><<<p.grid, 64, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); break; \
                case 128: \
                    mmid16_iq_gemm_p<128, 4, 4, T><<<p.grid, 128, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); break; \
                case 33: \
                    mmid16_iq_gemm_p<64, 4, 8, T><<<p.grid, 64, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); \
                    mmid16_iq_gemm_p<64, 4, 4, T><<<p.grid2, 64, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert2.get(), p.tile_col02.get())); break; \
                case 129: \
                    mmid16_iq_gemm_p<128, 4, 4, T><<<p.grid, 128, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); \
                    mmid16_iq_gemm_p<64, 4, 4, T><<<p.grid2, 64, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert2.get(), p.tile_col02.get())); break; \
                default: \
                    mmid16_iq_gemm_p<64, 4, 4, T><<<p.grid, 64, 0, stream>>>(MMID16_IQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); break; \
            } \
        } while (0)
        switch (p.iq) {
            case GGML_TYPE_IQ2_XXS: MMID16_IQ_LAUNCH(GGML_TYPE_IQ2_XXS); break;
            case GGML_TYPE_IQ2_XS:  MMID16_IQ_LAUNCH(GGML_TYPE_IQ2_XS);  break;
            case GGML_TYPE_IQ1_M:   MMID16_IQ_LAUNCH(GGML_TYPE_IQ1_M);   break;
            default: GGML_ABORT("mmid16: no i-quant kernel for %s", ggml_type_name(p.iq));
        }
#undef MMID16_IQ_LAUNCH
#undef MMID16_IQ_ARGS
    } else if (p.kq != GGML_TYPE_COUNT) {
        static const bool lop3_on = getenv("GGML_CUDA_MMID16_LOP3") == nullptr || atoi(getenv("GGML_CUDA_MMID16_LOP3")) != 0;
#define MMID16_KQ_ARGS(TE, TC) (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), TE, TC, \
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), e_lo, e_hi
#define MMID16_KQ_LAUNCH_MODE(T, LOP3_V) do { \
            switch (p.kq_tile) { \
                case 32: \
                    mmid16_kq_gemm_p<64, 4, 8, T, LOP3_V><<<p.grid, 64, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); break; \
                case 128: \
                    mmid16_kq_gemm_p<128, 4, 4, T, LOP3_V><<<p.grid, 128, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); break; \
                case 33: \
                    mmid16_kq_gemm_p<64, 4, 8, T, LOP3_V><<<p.grid, 64, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); \
                    mmid16_kq_gemm_p<64, 4, 4, T, LOP3_V><<<p.grid2, 64, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert2.get(), p.tile_col02.get())); break; \
                case 129: \
                    mmid16_kq_gemm_p<128, 4, 4, T, LOP3_V><<<p.grid, 128, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); \
                    mmid16_kq_gemm_p<64, 4, 4, T, LOP3_V><<<p.grid2, 64, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert2.get(), p.tile_col02.get())); break; \
                default: \
                    mmid16_kq_gemm_p<64, 4, 4, T, LOP3_V><<<p.grid, 64, 0, stream>>>(MMID16_KQ_ARGS(p.tile_expert.get(), p.tile_col0.get())); break; \
            } \
        } while (0)
#define MMID16_KQ_LAUNCH(T) do { \
            if (lop3_on) { MMID16_KQ_LAUNCH_MODE(T, true); } else { MMID16_KQ_LAUNCH_MODE(T, false); } \
        } while (0)
        switch (p.kq) {
            case GGML_TYPE_Q4_K: MMID16_KQ_LAUNCH(GGML_TYPE_Q4_K); break;
            case GGML_TYPE_Q5_K: MMID16_KQ_LAUNCH(GGML_TYPE_Q5_K); break;
            case GGML_TYPE_Q6_K: MMID16_KQ_LAUNCH(GGML_TYPE_Q6_K); break;
            default: GGML_ABORT("mmid16: no k-quant kernel for %s", ggml_type_name(p.kq));
        }
#undef MMID16_KQ_LAUNCH
#undef MMID16_KQ_LAUNCH_MODE
#undef MMID16_KQ_ARGS
        GGML_UNUSED(w_cold); GGML_UNUSED(cold_base);
    } else if (p.q4) {
        switch (p.q4) {
            case 2:
                mmid16_q4_0_gemm_p<128, 4, 2><<<p.grid, 128, 0, stream>>>(
                    (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
                    (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), e_lo, e_hi);
                break;
            case 3:
                mmid16_q4_0_gemm_p<128, 4, 4, 3><<<p.grid, 128, 0, stream>>>(
                    (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
                    (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), e_lo, e_hi);
                break;
            default:
                mmid16_q4_0_gemm_p<64, 4, 4, 4><<<p.grid, 64, 0, stream>>>(
                    (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
                    (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), e_lo, e_hi);
                break;
        }
        GGML_UNUSED(w_cold); GGML_UNUSED(cold_base);
    } else if (p.nvfp4) {
#define MMID16_NVFP4_ARGS(TE, TC) (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), TE, TC, \
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), e_lo, e_hi, p.expert_scale
        switch (p.nvfp4_tile) {
            case 128:
                mmid16_nvfp4_gemm_p<128, 4, 4><<<p.grid, 128, 0, stream>>>(MMID16_NVFP4_ARGS(p.tile_expert.get(), p.tile_col0.get()));
                break;
            case 129:
                mmid16_nvfp4_gemm_p<128, 4, 4><<<p.grid, 128, 0, stream>>>(MMID16_NVFP4_ARGS(p.tile_expert.get(), p.tile_col0.get()));
                mmid16_nvfp4_gemm_p<64, 4, 4><<<p.grid2, 64, 0, stream>>>(MMID16_NVFP4_ARGS(p.tile_expert2.get(), p.tile_col02.get()));
                break;
            default:
                mmid16_nvfp4_gemm_p<64, 4, 4><<<p.grid, 64, 0, stream>>>(MMID16_NVFP4_ARGS(p.tile_expert.get(), p.tile_col0.get()));
                break;
        }
#undef MMID16_NVFP4_ARGS
        GGML_UNUSED(w_cold); GGML_UNUSED(cold_base);
    } else if (p.mixed) {
        mmid16_q2_0_gemm<4><<<p.grid, MMID16_THREADS, 0, stream>>>(
            (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
        if (p.narrow128) {
            mmid16_q2_0_gemm<4, 128><<<p.grid2, 128, 0, stream>>>(
                (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert2.get(), p.tile_col02.get(),
                (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
        } else {
            mmid16_q2_0_gemm<2><<<p.grid2, MMID16_THREADS, 0, stream>>>(
                (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert2.get(), p.tile_col02.get(),
                (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
        }
    } else if (p.tile16) {
        mmid16_q2_0_gemm_p<64, 4, 4><<<p.grid, 64, 0, stream>>>(
            (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
    } else if (p.narrow && p.narrow128) {
        mmid16_q2_0_gemm<4, 128><<<p.grid, 128, 0, stream>>>(
            (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
    } else if (p.narrow) {
        mmid16_q2_0_gemm<2><<<p.grid, MMID16_THREADS, 0, stream>>>(
            (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
    } else {
        mmid16_q2_0_gemm<4><<<p.grid, MMID16_THREADS, 0, stream>>>(
            (const char *) src0->data, p.xh_ptr, p.xs_ptr, p.ids_dst.get(), p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(),
            (float *) dst->data, p.nkb, src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), w_cold, p.n_hot, e_lo, e_hi, cold_base);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mmid_f16_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const bool skip_cold, const char * cold_vram, const float * expert_scale) {
    mmid16_gemm_plan p(ctx);
    mmid16_gemm_setup(ctx, p, src0, src1, ids, dst, skip_cold, cold_vram, expert_scale);
    mmid16_gemm_launch(ctx, p, 0, (int) p.ne02, p.w_cold, p.n_hot);
}

// Fast-exit skipped-slot (id < 0) dst zeroing when reusing bounds across gate/up/down prefill ops:
// returns on instruction 1 when *bounds_end == n_assign (100% of real prompts).
static __global__ void mmid16_zero_skipped_dst(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ bounds_end,
        float * __restrict__ dst, const int n_tokens, const int n_used, const int si1,
        const int64_t n_assign, const int nrows, const int64_t stride_chan_dst, const int64_t stride_col_dst) {
    if ((int64_t) (*bounds_end) == n_assign) {
        return;
    }
    for (int it = blockIdx.x; it < n_tokens; it += gridDim.x) {
        for (int iex = 0; iex < n_used; ++iex) {
            if (ids[it * si1 + iex] < 0) {
                float * dst_row = dst + (int64_t) it * stride_col_dst + (int64_t) iex * stride_chan_dst;
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    dst_row[i] = 0.0f;
                }
            }
        }
    }
}

static inline bool mmid16_is_kq_type(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static bool mmid16_prefill_node_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * node, const int cc) {
    if (!node || node->op != GGML_OP_MUL_MAT_ID || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (ggml_is_empty(node) || ggml_cuda_mmid_cold(node) || ctx.mmid_skip_from >= 0) {
        return false;
    }
    if (ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(node, 1) != GGML_HINT_NONE) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const ggml_tensor * ids  = node->src[2];
    if (!src0 || !src1 || !ids || src1->type != GGML_TYPE_F32 || node->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    if (ggml_cuda_should_use_mmq_few(src0, src1, ids, node, cc)) {
        return false;
    }
    return ggml_cuda_mmid_f16_sm60_supported(src0, src1, ids, node);
}

static bool mmid16_same_tile_family(const ggml_type a, const ggml_type b) {
    if (a == b) {
        return true;
    }
    if (mmid16_is_kq_type(a) && mmid16_is_kq_type(b)) {
        return true;
    }
    if (ggml_cuda_mmid_iq_type(a) && ggml_cuda_mmid_iq_type(b)) {
        return true;
    }
    return false;
}

static void mmid16_configure_plan_op(
        mmid16_gemm_plan & p, const ggml_tensor * src0, ggml_tensor * dst, const int64_t n_assign) {
    static const int  q4tile         = getenv("GGML_CUDA_MMID16_Q4TILE")     != nullptr ? atoi(getenv("GGML_CUDA_MMID16_Q4TILE"))     : 0;
    static const bool mixed          = getenv("GGML_CUDA_MMID16_MIXED")      != nullptr && atoi(getenv("GGML_CUDA_MMID16_MIXED"))     != 0;
    static const bool narrow128      = getenv("GGML_CUDA_MMID16_NARROW128")  != nullptr && atoi(getenv("GGML_CUDA_MMID16_NARROW128")) != 0;
    static const int  tile_env       = getenv("GGML_CUDA_MMID16_TILE")       != nullptr ? atoi(getenv("GGML_CUDA_MMID16_TILE"))       : 16;
    static const int  iq_tile_env    = getenv("GGML_CUDA_MMID16_IQ_TILE")    != nullptr ? atoi(getenv("GGML_CUDA_MMID16_IQ_TILE"))    : 129;
    static const int  nvfp4_tile_env = getenv("GGML_CUDA_MMID16_NVFP4_TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_NVFP4_TILE")) : 129;
    static const int  kq_tile_env    = getenv("GGML_CUDA_MMID16_KQ_TILE")    != nullptr ? atoi(getenv("GGML_CUDA_MMID16_KQ_TILE"))    : 129;

    p.src0  = src0;
    p.dst   = dst;
    p.n_hot = (int) src0->ne[2];
    p.ne02  = src0->ne[2];
    p.nkb   = (int) (src0->ne[0] / 64);
    p.q4    = src0->type == GGML_TYPE_Q4_0 ? 1 + q4tile : 0;
    p.iq    = ggml_cuda_mmid_iq_type(src0->type) ? src0->type : GGML_TYPE_COUNT;
    p.kq    = mmid16_is_kq_type(src0->type) ? src0->type : GGML_TYPE_COUNT;
    p.nvfp4 = src0->type == GGML_TYPE_NVFP4;

    p.mixed     = mixed;
    p.narrow128 = narrow128;
    p.tile16    = !mixed && tile_env == 16 && n_assign < 48 * p.ne02;
    p.narrow    = !mixed && !p.tile16 && n_assign < 48 * p.ne02;
    if (p.q4) {
        p.mixed = false; p.narrow = p.q4 == 3; p.tile16 = p.q4 != 3; p.narrow128 = false;
    }
    if (p.iq != GGML_TYPE_COUNT) {
        p.mixed = false; p.narrow = false; p.tile16 = true; p.narrow128 = false;
        p.iq_tile = iq_tile_env;
        if (p.iq_tile == 32 || p.iq_tile == 128) { p.tile16 = false; p.narrow = true; }
    }
    if (p.nvfp4) {
        p.mixed = false; p.narrow = false; p.tile16 = true; p.narrow128 = false;
        p.nvfp4_tile = nvfp4_tile_env;
        if (p.nvfp4_tile == 128) { p.tile16 = false; p.narrow = true; }
    }
    if (p.kq != GGML_TYPE_COUNT) {
        p.mixed = false; p.narrow = false; p.tile16 = true; p.narrow128 = false;
        p.kq_tile = kq_tile_env;
        if (p.kq_tile == 32 || p.kq_tile == 128) { p.tile16 = false; p.narrow = true; }
    }
    p.grid.x  = (unsigned) (src0->ne[1] / MMID16_TM);
    p.grid2.x = p.grid.x;
}

static void mmid16_run_glu(ggml_backend_cuda_context & ctx, ggml_tensor * glu) {
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_REGLU:        ggml_cuda_op_reglu(ctx, glu);        break;
        case GGML_GLU_OP_GEGLU:        ggml_cuda_op_geglu(ctx, glu);        break;
        case GGML_GLU_OP_SWIGLU:       ggml_cuda_op_swiglu(ctx, glu);       break;
        case GGML_GLU_OP_SWIGLU_OAI:   ggml_cuda_op_swiglu_oai(ctx, glu);   break;
        case GGML_GLU_OP_SWIGLU_CLAMP: ggml_cuda_op_swiglu_clamp(ctx, glu); break;
        case GGML_GLU_OP_GEGLU_ERF:    ggml_cuda_op_geglu_erf(ctx, glu);    break;
        case GGML_GLU_OP_GEGLU_QUICK:  ggml_cuda_op_geglu_quick(ctx, glu);  break;
        default: GGML_ABORT("unsupported GLU op");
    }
}

int ggml_cuda_try_mmid16_prefill_group(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool enabled = getenv("GGML_CUDA_MMID16_REUSE") == nullptr ||
                                atoi(getenv("GGML_CUDA_MMID16_REUSE")) != 0;
    if (!enabled || i + 1 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }

    const int     cc = ggml_cuda_info().devices[ctx.device].cc;
    ggml_tensor * n0 = cgraph->nodes[i];
    ggml_tensor * n1 = cgraph->nodes[i + 1];
    if (!mmid16_prefill_node_ok(ctx, n0, cc) || !mmid16_prefill_node_ok(ctx, n1, cc)) {
        return 0;
    }
    if (n0->src[1] != n1->src[1] || n0->src[2] != n1->src[2] ||
            n0->src[0]->ne[0] != n1->src[0]->ne[0] || n0->src[0]->ne[2] != n1->src[0]->ne[2] ||
            !mmid16_same_tile_family(n0->src[0]->type, n1->src[0]->type)) {
        return 0;
    }

    const ggml_tensor * ids      = n0->src[2];
    const int64_t       ne02     = n0->src[0]->ne[2];
    const int64_t       ne12     = n0->src[1]->ne[2];
    const int           n_used   = (int) ids->ne[0];
    const int64_t       n_assign = ne12 * n_used;
    const int           si1      = (int) (ids->nb[1] / sizeof(int32_t));
    const int           sis1_01  = (int) (n0->src[1]->nb[2] / n0->src[1]->nb[1]);

    // Check optional 4-node {n0, n1, GLU, down_exps} extension.
    ggml_tensor * n2 = nullptr;
    ggml_tensor * n3 = nullptr;
    int           n3_use_dst_ids = 0; // 1: use p.ids_dst as ids_src1, 2: use p.ids_src1
    if (i + 3 < cgraph->n_nodes) {
        ggml_tensor * cand_glu  = cgraph->nodes[i + 2];
        ggml_tensor * cand_down = cgraph->nodes[i + 3];
        if (cand_glu && cand_glu->op == GGML_OP_GLU && (cand_glu->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                cand_glu->type == GGML_TYPE_F32 &&
                ((cand_glu->src[0] == n0 && cand_glu->src[1] == n1) ||
                 (cand_glu->src[0] == n1 && cand_glu->src[1] == n0)) &&
                mmid16_prefill_node_ok(ctx, cand_down, cc) &&
                cand_down->src[1] == cand_glu && cand_down->src[2] == ids &&
                cand_down->src[0]->ne[2] == ne02 &&
                mmid16_same_tile_family(n0->src[0]->type, cand_down->src[0]->type)) {
            const int ne11_3 = (int) cand_glu->ne[1];
            const int sis1_3 = (int) (cand_glu->nb[2] / cand_glu->nb[1]);
            if (ne11_3 == n_used && sis1_3 == n_used) {
                n2 = cand_glu;
                n3 = cand_down;
                n3_use_dst_ids = 1;
            } else if (ne11_3 == (int) n0->src[1]->ne[1] && sis1_3 == sis1_01) {
                n2 = cand_glu;
                n3 = cand_down;
                n3_use_dst_ids = 2;
            }
        }
    }

    cudaStream_t stream = ctx.stream();
    static const int conv_env = getenv("GGML_CUDA_MMID16_CONV") != nullptr ? atoi(getenv("GGML_CUDA_MMID16_CONV")) : 2;

    // Outer LIFO scope: shared bounds, ids_src1, ids_dst, and tile tables (p.xh & p.xs stay unallocated so
    // inner per-stage activation buffers push and pop cleanly on top of the pool stack).
    mmid16_gemm_plan p(ctx);
    mmid16_configure_plan_op(p, n0->src[0], n0, n_assign);

    p.ids_src1.alloc(n_assign);
    p.ids_dst.alloc(n_assign);
    p.bounds.alloc(ne02 + 1);
    ggml_cuda_launch_mm_ids_bounds_helper(
        (const int32_t *) ids->data, p.ids_src1.get(), p.ids_dst.get(), p.bounds.get(),
        ne02, ne12, n_used, n0->src[1]->ne[1], si1, sis1_01, /*write_inverse =*/ false,
        (float *) n0->data, (int) n0->src[0]->ne[1], n0->nb[1] / sizeof(float), n0->nb[2] / sizeof(float), stream);

    const bool    iq_mixed    = p.iq != GGML_TYPE_COUNT && (p.iq_tile == 33 || p.iq_tile == 129);
    const bool    kq_mixed    = p.kq != GGML_TYPE_COUNT && (p.kq_tile == 33 || p.kq_tile == 129);
    const bool    nvfp4_mixed = p.nvfp4 && p.nvfp4_tile == 129;
    const bool    mixed32     = iq_mixed || kq_mixed || nvfp4_mixed;
    const int     tn          = mixed32 ? 32 : p.tile16 ? 16 : p.narrow ? 32 : 64;
    const int64_t t_max       = (n_assign + tn - 1) / tn + ne02;
    GGML_ASSERT(t_max <= 65535);

    p.tile_expert.alloc(t_max);
    p.tile_col0.alloc(t_max);
    ggml_cuda_fill_async(p.tile_expert.get(), 0xFF, t_max * sizeof(int32_t), stream);

    int nthr = 32;
    while (nthr < ne02) {
        nthr *= 2;
    }
    p.grid = dim3((unsigned) (n0->src[0]->ne[1] / MMID16_TM), (unsigned) t_max, 1);
    if (mixed32) {
        const int64_t t_max2 = 2 * ne02;
        p.tile_expert2.alloc(t_max2);
        p.tile_col02.alloc(t_max2);
        ggml_cuda_fill_async(p.tile_expert2.get(), 0xFF, t_max2 * sizeof(int32_t), stream);
        p.grid2 = dim3(p.grid.x, (unsigned) t_max2, 1);
        mmid16_tiles<32, 1><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(),  p.tile_col0.get(),  ne02, p.n_hot, 0, 0);
        mmid16_tiles<16, 2><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert2.get(), p.tile_col02.get(), ne02, p.n_hot, 0, 0);
    } else if (p.mixed) {
        const int64_t t_max2 = 2 * ne02;
        p.tile_expert2.alloc(t_max2);
        p.tile_col02.alloc(t_max2);
        ggml_cuda_fill_async(p.tile_expert2.get(), 0xFF, t_max2 * sizeof(int32_t), stream);
        p.grid2 = dim3(p.grid.x, (unsigned) t_max2, 1);
        mmid16_tiles<64, 1><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(),  p.tile_col0.get(),  ne02, p.n_hot, 0, 0);
        mmid16_tiles<32, 2><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert2.get(), p.tile_col02.get(), ne02, p.n_hot, 0, 0);
    } else if (p.tile16) {
        mmid16_tiles<16><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(), ne02, p.n_hot, 0, 0);
    } else if (p.narrow) {
        mmid16_tiles<32><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(), ne02, p.n_hot, 0, 0);
    } else {
        mmid16_tiles<64><<<1, nthr, 0, stream>>>(p.bounds.get(), p.tile_expert.get(), p.tile_col0.get(), ne02, p.n_hot, 0, 0);
    }

    const int32_t * bounds_end = p.bounds.get() + ne02;
    const auto convert_act = [&](const ggml_tensor * src1_t, const int32_t * map_src1, const int nkb, const int q4,
                                 half2 * xh, float * xs) {
        if (q4) {
            mmid16_convert_act_q4<<<n_assign, 128, 0, stream>>>(
                (const float *) src1_t->data, map_src1, bounds_end, xh, xs, src1_t->nb[1] / sizeof(float), nkb);
        } else if (conv_env == 1) {
            mmid16_convert_act_v1<<<n_assign, nkb <= 32 ? 32 : 64, 0, stream>>>(
                (const float *) src1_t->data, map_src1, bounds_end, xh, xs, src1_t->nb[1] / sizeof(float), nkb);
        } else {
            mmid16_convert_act<<<n_assign, 128, 0, stream>>>(
                (const float *) src1_t->data, map_src1, bounds_end, xh, xs, src1_t->nb[1] / sizeof(float), nkb);
        }
    };

    // Inner LIFO scope 1: shared converted activations for (n0, n1), popped immediately before GLU / down_exps.
    {
        const int nkb01 = p.nkb;
        ggml_cuda_pool_alloc<half2> xh01(ctx.pool(), (size_t) n_assign * nkb01 * 32);
        ggml_cuda_pool_alloc<float> xs01(ctx.pool(), (size_t) n_assign * nkb01);
        convert_act(n0->src[1], p.ids_src1.get(), nkb01, p.q4, xh01.get(), xs01.get());
        p.xh_ptr = xh01.get();
        p.xs_ptr = xs01.get();

        mmid16_gemm_launch(ctx, p, 0, (int) ne02, nullptr, p.n_hot);

        mmid16_configure_plan_op(p, n1->src[0], n1, n_assign);
        mmid16_zero_skipped_dst<<<16, 128, 0, stream>>>(
            (const int32_t *) ids->data, bounds_end, (float *) n1->data, (int) ne12, n_used, si1,
            n_assign, (int) n1->src[0]->ne[1], (int64_t) (n1->nb[1] / sizeof(float)), (int64_t) (n1->nb[2] / sizeof(float)));
        mmid16_gemm_launch(ctx, p, 0, (int) ne02, nullptr, p.n_hot);
    }

    if (n2 != nullptr && n3 != nullptr) {
        mmid16_run_glu(ctx, n2);

        // Inner LIFO scope 2: converted GLU activations for n3 (down_exps), reusing bounds, ids_dst, and tiles.
        mmid16_configure_plan_op(p, n3->src[0], n3, n_assign);
        const int nkb3 = p.nkb;
        ggml_cuda_pool_alloc<half2> xh3(ctx.pool(), (size_t) n_assign * nkb3 * 32);
        ggml_cuda_pool_alloc<float> xs3(ctx.pool(), (size_t) n_assign * nkb3);
        const int32_t * map3 = (n3_use_dst_ids == 1) ? p.ids_dst.get() : p.ids_src1.get();
        convert_act(n3->src[1], map3, nkb3, p.q4, xh3.get(), xs3.get());
        p.xh_ptr = xh3.get();
        p.xs_ptr = xs3.get();

        mmid16_zero_skipped_dst<<<16, 128, 0, stream>>>(
            (const int32_t *) ids->data, bounds_end, (float *) n3->data, (int) ne12, n_used, si1,
            n_assign, (int) n3->src[0]->ne[1], (int64_t) (n3->nb[1] / sizeof(float)), (int64_t) (n3->nb[2] / sizeof(float)));
        mmid16_gemm_launch(ctx, p, 0, (int) ne02, nullptr, p.n_hot);
        CUDA_CHECK(cudaGetLastError());
        return 3;
    }

    CUDA_CHECK(cudaGetLastError());
    return 1;
}

bool ggml_cuda_mmid_vec_f16_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_SM60_MMID_VEC_F16") == nullptr || atoi(getenv("GGML_CUDA_SM60_MMID_VEC_F16")) != 0;
    if (!enabled || (src0->type != GGML_TYPE_Q2_0 && src0->type != GGML_TYPE_NVFP4) || !ggml_cuda_mmid_f16_sm60_supported(src0, src1, ids, dst)) {
        return false;
    }
    return src0->ne[1] % MMID16V_ROWS == 0 && src1->nb[2] % 16 == 0;
}

void ggml_cuda_mmid_vec_f16_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const bool skip_cold, const float * expert_scale) {
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(expert_scale == nullptr || src0->type == GGML_TYPE_NVFP4);

    const int64_t ne00   = src0->ne[0];
    const int64_t ne01   = src0->ne[1];
    const int64_t ne11   = src1->ne[1];
    const int64_t ne12   = src1->ne[2];
    const int     n_used = ids->ne[0];
    const int     nkb    = ne00/64;
    const int     si1    = ids->nb[1]/sizeof(int32_t);
    const char *  w_cold = nullptr;
    ggml_cuda_pool_alloc<char> stage(ctx.pool());
    if (ggml_cuda_mmid_cold(dst, &w_cold) && !skip_cold) {
        GGML_ASSERT(src0->nb[2] % 16 == 0);
        const int64_t n16    = src0->nb[2]/16;
        const int     nslots = ne12*n_used;
        stage.alloc((size_t) nslots*src0->nb[2]);
        mmid16_stage_cold_slots<<<dim3(64, nslots, 1), 256, 0, stream>>>(
            (const int32_t *) ids->data, si1, n_used, (int) src0->ne[2], (const uint4 *) w_cold, n16, (uint4 *) stage.get());
        w_cold = stage.get();
    }
    const int64_t s11    = src1->nb[1]/sizeof(float);
    const int64_t s12    = src1->nb[2]/sizeof(float);
    const int64_t sd     = dst->nb[1]/sizeof(float);
    const int64_t nrows1  = ne11*ne12;
    const size_t  xh_size = nrows1*nkb*32*sizeof(half2);
    const size_t  total   = xh_size + nrows1*nkb*sizeof(float);
    const int64_t key     = (nrows1 << 20) ^ ((int64_t) nkb << 8) ^ (s11 << 32) ^ s12;

    const bool hit = ctx.mmid16_cache_mem != nullptr && ctx.mmid16_cache_src1 == src1 &&
                     ctx.mmid16_cache_data == src1->data && ctx.mmid16_cache_key == key;
    if (!hit) {
        if (total > ctx.mmid16_cache_cap) {
            ctx.retire_mem(ctx.mmid16_cache_mem, ctx.mmid16_cache_cap);
            ctx.mmid16_cache_clear();
            ggml_cuda_set_device(ctx.device);
            // Floor initial alloc at 1 MiB so b=1 warmup covers b=2..8 inside captured CUDA graph windows.
            const size_t alloc_size = std::max(total, (size_t) (1024 * 1024));
            CUDA_CHECK(cudaMalloc((void **) &ctx.mmid16_cache_mem, alloc_size));
            ctx.mmid16_cache_cap = alloc_size;
        }
        mmid16_convert_rows<<<nrows1, nkb <= 32 ? 32 : 64, 0, stream>>>(
            (const float *) src1->data, (half2 *) ctx.mmid16_cache_mem, (float *) (ctx.mmid16_cache_mem + xh_size),
            s11, s12, ne11, nkb);
        ctx.mmid16_cache_src1 = src1;
        ctx.mmid16_cache_data = src1->data;
        ctx.mmid16_cache_key  = key;
    }
    const half2 * xh = (const half2 *) ctx.mmid16_cache_mem;
    const float * xs = (const float *) (ctx.mmid16_cache_mem + xh_size);

    const dim3 grid(ne01/MMID16V_ROWS, ne12*n_used, 1);
    if (src0->type == GGML_TYPE_NVFP4) {
        mmid16_nvfp4_vec<<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
            (const char *) src0->data, xh, xs, (const int32_t *) ids->data, (float *) dst->data, nkb,
            src0->nb[1], src0->nb[2], ne11, n_used, si1, sd, expert_scale);
    } else {
        mmid16_q2_0_vec<<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
            (const char *) src0->data, xh, xs, (const int32_t *) ids->data, (float *) dst->data, nkb,
            src0->nb[1], src0->nb[2], ne11, n_used, si1, sd, w_cold, (int) src0->ne[2], (int) skip_cold);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------
// prefetch of the cold experts for prompt batches

bool ggml_cuda_mmid_iq_prompt(const ggml_tensor * node) {
    // not the batches the host tier takes (GGML_CUDA_MOE_HOST_PROMPT=1 up to _MAX_TOK): those go through the generic path,
    // which reads the ids on the host and must stay out of CUDA graph capture (ggml_cuda_mul_mat_id_needs_sync via
    // ggml_cuda_cold_kq_node; an earlier version captured them and faulted on stale ids at the 89-token tail ubatch)
    return node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmid_cold(node) && node->ne[2] > MMVQ_MAX_BATCH_SIZE &&
           !ggml_cuda_moe_host_takes_prompt((int) node->ne[2]) && ggml_cuda_mmid_iq_type(node->src[0]->type) &&
           ggml_cuda_mmid_f16_sm60_supported(node->src[0], node->src[1], node->src[2], node);
}

bool ggml_cuda_mmid_cold_prompt(const ggml_tensor * node) {
    // Q2_K / Q3_K cold experts have their own staging (cold-kq.cuh), not through the sm_60 Q2_0 GEMM
    return node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmid_cold(node) && node->ne[2] > MMVQ_MAX_BATCH_SIZE &&
           (!ggml_cuda_moe_host_ktype(node->src[0]->type) || ggml_cuda_mmid_iq_prompt(node));
}

static bool ggml_cuda_cold_prefetch_enabled() {
    static const bool enabled = getenv("GGML_CUDA_COLD_PREFETCH") == nullptr || atoi(getenv("GGML_CUDA_COLD_PREFETCH")) != 0;
    return enabled;
}

// GGML_CUDA_COLD_PREFETCH_SLOTS=n: slots of the ring (n x the largest op's cold bytes: 63-69 MiB per card at 272 cold
// experts of a 2560 x 640 Q2_0 slice); 2 = one op ahead within a graph (the depth before the ring ran across graphs)
static int cold_n_slots() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_COLD_PREFETCH_SLOTS");
        return std::max(2, e != nullptr ? atoi(e) : 3);
    }();
    return n;
}

// GGML_CUDA_COLD_PREFETCH_AHEAD=n: pieces of later graphs a graph with cold ops of its own issues (after its GEMMs free
// slots), default 1: the FFN graph of a layer copies the first piece of the next layer, the attention graph in between
// (no cold ops, copy engine idle) the rest; a graph without own ops fills every free slot. 0 = no copies across graphs.
static int cold_ahead_own() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_COLD_PREFETCH_AHEAD");
        return std::max(0, e != nullptr ? atoi(e) : 1);
    }();
    return n;
}

// GGML_CUDA_COLD_COPY_CHUNK_MB=n: a piece is copied as ceil(bytes / n MiB) commands (the AllReduce chunks and the other
// small copies interleave at that granularity instead of waiting behind a 7 ms piece); 0 = one command
static size_t cold_chunk_bytes() {
    static const size_t bytes = [] {
        const char * e = getenv("GGML_CUDA_COLD_COPY_CHUNK_MB");
        return (size_t) std::max(0, e != nullptr ? atoi(e) : 8)*1048576;
    }();
    return bytes;
}

static bool cold_check_enabled() {
    static const bool f = getenv("GGML_CUDA_COLD_PREFETCH_CHECK") != nullptr && atoi(getenv("GGML_CUDA_COLD_PREFETCH_CHECK")) != 0;
    return f;
}

// GGML_CUDA_COLD_PREFETCH_PART_MIN_TOK=n: minimum tokens of a HOST_PART shared prompt batch to use the prefetch ring
// (default 512; <= 0 disables the prefetch ring on HOST_PART batches)
static int64_t cold_prefetch_part_min_tok() {
    static const int64_t n = getenv("GGML_CUDA_COLD_PREFETCH_PART_MIN_TOK") != nullptr ? atoll(getenv("GGML_CUDA_COLD_PREFETCH_PART_MIN_TOK")) : 512;
    return n;
}

static ggml_cuda_cold_prefetch::piece cold_piece_of(const ggml_tensor * op) {
    const char * host = nullptr;
    int n_cold = 0;
    ggml_cuda_mmid_cold(op, &host, &n_cold);
    const int ntok = (int) op->src[2]->ne[1];
    int ph = 0, pk = 0;
    if (ggml_cuda_moe_host_partitions(ntok)) {
        ggml_cuda_moe_host_part(ntok, &ph, &pk);
    }
    return { host, (size_t) n_cold*op->src[0]->nb[2], op->src[0]->nb[2], n_cold, ph, pk };
}

static bool operator==(const ggml_cuda_cold_prefetch::piece & a, const ggml_cuda_cold_prefetch::piece & b) {
    return a.host == b.host && a.bytes == b.bytes && a.nb02 == b.nb02 &&
           a.n_cold == b.n_cold && a.part_h == b.part_h && a.part_k == b.part_k;
}

// every 64th 16-byte word of a slot against the host piece (pinned, read over PCIe): a stale or torn slot counts
static __global__ void cold_check_kernel(const uint4 * __restrict__ dev, const uint4 * __restrict__ host, const size_t n16, int * __restrict__ bad) {
    const size_t i = ((size_t) blockIdx.x*blockDim.x + threadIdx.x)*64;
    if (i >= n16) {
        return;
    }
    const uint4 a = dev[i];
    const uint4 b = host[i];
    if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {
        atomicAdd(bad, 1);
    }
}

// forget the filled slots (bookkeeping only: a later copy into a slot is stream-ordered after every earlier copy and
// read of it, as the graphs of one stream serialize and each graph joins its copy stream)
static void cold_ring_reset(ggml_cuda_cold_prefetch & pf) {
    for (auto & s : pf.slots) {
        s.filled = false;
    }
    pf.n_filled   = 0;
    pf.seq_issued = pf.seq_pos;
}

// copy piece seq[seq_issued] into the slot after the filled ones; the slot's last reader in this graph gates it
static void cold_issue_next(ggml_cuda_cold_prefetch & pf) {
    GGML_ASSERT(pf.n_filled < (int) pf.slots.size() && pf.seq_issued < (int) pf.seq.size());
    const int si = (pf.head + pf.n_filled) % (int) pf.slots.size();
    ggml_cuda_cold_prefetch::slot & s = pf.slots[si];
    const ggml_cuda_cold_prefetch::piece & pc = pf.seq[pf.seq_issued];
    if (s.freed_in == pf.graph_no) {
        CUDA_CHECK(cudaStreamWaitEvent(pf.copy, s.freed, 0));
    }
    const size_t chunk = cold_chunk_bytes();
    if (pc.part_k > 0 && pc.part_h > 0 && pc.part_h < pc.part_k) {
        for (int c0 = 0; c0 < pc.n_cold; c0 += pc.part_k) {
            const int lo = c0 + pc.part_h;
            const int hi = std::min(c0 + pc.part_k, pc.n_cold);
            if (lo < hi) {
                const size_t base = (size_t) lo*pc.nb02;
                const size_t len  = (size_t) (hi - lo)*pc.nb02;
                const size_t step = chunk > 0 ? chunk : len;
                for (size_t off = 0; off < len; off += step) {
                    CUDA_CHECK(cudaMemcpyAsync(s.buf + base + off, pc.host + base + off, std::min(step, len - off), cudaMemcpyHostToDevice, pf.copy));
                }
            }
        }
    } else {
        const size_t step = chunk > 0 ? chunk : pc.bytes;
        for (size_t off = 0; off < pc.bytes; off += step) {
            CUDA_CHECK(cudaMemcpyAsync(s.buf + off, pc.host + off, std::min(step, pc.bytes - off), cudaMemcpyHostToDevice, pf.copy));
        }
    }
    CUDA_CHECK(cudaEventRecord(s.ready, pf.copy));
    s.key       = pc;
    s.filled    = true;
    s.issued_in = pf.graph_no;
    pf.n_filled++;
    pf.seq_issued++;
}

static void cold_issue_ahead(ggml_cuda_cold_prefetch & pf) {
    while (pf.budget > 0 && pf.n_filled < (int) pf.slots.size() && pf.seq_issued < (int) pf.seq.size()) {
        cold_issue_next(pf);
        pf.budget--;
    }
}

bool ggml_cuda_cold_prefetch_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_cold_prefetch & pf = ctx.cold_pf;
    pf.active  = false;
    pf.started = false;
    pf.next    = 0;
    pf.budget  = 0;
    pf.ops.clear();
    if (!ggml_cuda_cold_prefetch_enabled()) {
        return false;
    }
    static const int64_t cold_prefetch_min_tok = getenv("GGML_CUDA_COLD_PREFETCH_MIN_TOK") != nullptr ? atoll(getenv("GGML_CUDA_COLD_PREFETCH_MIN_TOK")) : 1024;
    size_t need = pf.cap;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        // the prompt batches the host tier takes (GGML_CUDA_MOE_HOST_PROMPT=1, up to its MAX_TOK) need no prefetch; the
        // larger ones keep it (it was off for every batch with the host prompts on: 16K cold prefill +8-11%)
        // a batch below GGML_CUDA_COLD_PREFETCH_MIN_TOK tokens (default 1024) stages only the cold experts it routes to
        // (mmid16_stage_cold_experts) instead of copying every cold expert of the op: 269-616-token prompt batches took
        // 14-18% less that way on Qwen3.8 (the prefetch wins at 1536 tokens, where nearly every expert is routed to)
        // for HOST_PART shared prompt batches, only GPU-owned cold stripes are prefetched when ntok >= GGML_CUDA_COLD_PREFETCH_PART_MIN_TOK (default 512)
        if (ggml_cuda_mmid_cold_prompt(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            const int ntok = (int) n->src[2]->ne[1];
            const bool is_part = ggml_cuda_moe_host_partitions(ntok);
            const int64_t p_min = is_part ? cold_prefetch_part_min_tok() : cold_prefetch_min_tok;
            if (!ggml_cuda_moe_host_takes_prompt(ntok) && p_min > 0 && ntok >= p_min &&
                ggml_cuda_mmid_f16_sm60_supported(n->src[0], n->src[1], n->src[2], n)) {
                pf.ops.push_back(n);
                need = std::max(need, cold_piece_of(n).bytes);
            }
        }
    }
    if (pf.ops.empty() && (!pf.in_ubatch || pf.seq_issued >= (int) pf.seq.size() || pf.cap == 0)) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    if (pf.copy == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&pf.copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&pf.fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pf.join, cudaEventDisableTiming));
        pf.slots.resize(cold_n_slots());
        for (auto & s : pf.slots) {
            CUDA_CHECK(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.freed, cudaEventDisableTiming));
        }
        if (cold_check_enabled()) {
            CUDA_CHECK(cudaMalloc((void **) &pf.check, sizeof(int)));
            CUDA_CHECK(cudaMemset(pf.check, 0, sizeof(int)));
        }
    }
    if (need > pf.cap) {
        // larger buffers are only needed at the first prompt: wait for the old ones' copies and users
        CUDA_CHECK(cudaStreamSynchronize(pf.copy));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        for (auto & s : pf.slots) {
            if (s.buf != nullptr) {
                CUDA_CHECK(cudaFree(s.buf));
                s.buf = nullptr;
            }
        }
        pf.cap = 0;
        cold_ring_reset(pf);
        for (auto & s : pf.slots) {
            if (cudaMalloc((void **) &s.buf, need) != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_WARN("%s: no VRAM for the cold-expert prefetch (%d x %.1f MiB), staging per op\n", __func__, (int) pf.slots.size(), need/1048576.0);
                for (auto & c : pf.slots) {
                    if (c.buf != nullptr) {
                        CUDA_CHECK(cudaFree(c.buf));
                        c.buf = nullptr;
                    }
                }
                pf.ops.clear();
                pf.seq.clear();
                pf.seq_pos = pf.seq_issued = 0;
                return false;
            }
        }
        pf.cap = need;
        static bool once = false;
        if (!once) {
            once = true;
            GGML_LOG_WARN("%s: dev%d cold-expert prefetch ring %d x %.1f MiB (%d ops in this graph, chunks of %.1f MiB, %d ahead)\n", __func__,
                          ctx.device, (int) pf.slots.size(), need/1048576.0, (int) pf.ops.size(), cold_chunk_bytes()/1048576.0, cold_ahead_own());
        }
    }
    // the graph's ops against the sequence: in place, or resynchronized (an ubatch boundary, a changed graph), or learned
    if (!pf.ops.empty()) {
        const bool continuing = pf.in_ubatch; // a graph with cold ops ran since the last synchronize: the same ubatch
        pf.in_ubatch = true;
        pf.n_own_graphs++;
        pf.n_pieces += (int64_t) pf.ops.size();
        pf.ntok = pf.ops[0]->ne[2];
        const ggml_cuda_cold_prefetch::piece first = cold_piece_of(pf.ops[0]);
        bool in_place = pf.seq_pos < (int) pf.seq.size() && pf.seq[pf.seq_pos] == first;
        if (!in_place) {
            int j = 0;
            while (j < (int) pf.seq.size() && !(pf.seq[j] == first)) {
                j++;
            }
            if (j < (int) pf.seq.size() && continuing && pf.seq_pos == (int) pf.seq.size() && j < pf.ub_start) {
                // the ubatch runs past the end of the sequence into a piece that sits before the point where it started:
                // the entries before that point are an older layer range's, learned before it (the load-time warm-up
                // runs several ranges in a row). The sequence is one ubatch's order, so the stale prefix goes and the
                // ubatch's pieces are appended. (Jumping to the earlier copy instead left the ubatch mid-sequence at its
                // end, and every decode step then refilled the ring for nobody: +17 ms/step, finding 243.)
                GGML_ASSERT(pf.seq_issued >= pf.ub_start);
                pf.seq.erase(pf.seq.begin(), pf.seq.begin() + pf.ub_start);
                pf.seq_pos    -= pf.ub_start;
                pf.seq_issued -= pf.ub_start;
                pf.ub_start    = 0;
                pf.n_trunc++;
            } else if (j < (int) pf.seq.size()) {
                pf.seq_pos  = j;              // the sequence starts over (next ubatch) or skipped
                pf.ub_start = j;
                pf.n_resync++;
            } else if (pf.seq_pos < (int) pf.seq.size()) {
                pf.seq.clear();               // an op the sequence does not know mid-way: a changed graph, learn it again
                pf.seq_pos  = 0;
                pf.ub_start = 0;
                pf.n_relearn++;
            } else {
                pf.ub_start = pf.seq_pos;     // appended at the end: a new ubatch's order starts here
            }
            cold_ring_reset(pf);
        }
        for (size_t k = 0; k < pf.ops.size(); ++k) {
            const ggml_cuda_cold_prefetch::piece pc = cold_piece_of(pf.ops[k]);
            const int at = pf.seq_pos + (int) k;
            if (at == (int) pf.seq.size()) {
                pf.seq.push_back(pc);
            } else if (!(pf.seq[at] == pc)) {
                // the tail of the known sequence differs from here on: cut it and learn the rest
                pf.seq.resize(at);
                pf.seq.push_back(pc);
                if (pf.seq_issued > at) {
                    cold_ring_reset(pf);
                }
            }
        }
        // the ring must hold exactly the next pieces of the sequence, in order
        for (int k = 0; k < pf.n_filled; ++k) {
            const auto & s = pf.slots[(pf.head + k) % (int) pf.slots.size()];
            if (pf.seq_pos + k >= (int) pf.seq.size() || !(s.key == pf.seq[pf.seq_pos + k])) {
                cold_ring_reset(pf);
                break;
            }
        }
        if (pf.seq_issued != pf.seq_pos + pf.n_filled) {
            cold_ring_reset(pf);
        }
        pf.budget = cold_ahead_own();
    } else {
        pf.budget = (int) pf.slots.size();
    }
    pf.active = !pf.ops.empty() || (pf.n_filled < (int) pf.slots.size() && pf.seq_issued < (int) pf.seq.size());
    if (pf.active && pf.ops.empty()) {
        pf.n_ahead_graphs++;
    }
    return pf.active;
}

void ggml_cuda_cold_prefetch_start(ggml_backend_cuda_context & ctx) {
    ggml_cuda_cold_prefetch & pf = ctx.cold_pf;
    if (!pf.active || pf.started) {
        return;
    }
    // the copy stream follows everything issued before this graph, so the slots nobody fills in this graph are free
    // (also when captured: a CUDA graph starts after the previous work on its stream, and the fork makes the copy
    // stream part of it)
    CUDA_CHECK(cudaEventRecord(pf.fork, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(pf.copy, pf.fork, 0));
    // the graph's own pieces that no earlier graph copied, as far as the slots go (the rest as the GEMMs free slots)
    const int own_end = pf.seq_pos + (int) pf.ops.size();
    while (pf.seq_issued < own_end && pf.n_filled < (int) pf.slots.size()) {
        cold_issue_next(pf);
    }
    if (pf.ops.empty()) {
        cold_issue_ahead(pf);
    }
    pf.started = true;
}

void ggml_cuda_cold_prefetch_finish(ggml_backend_cuda_context & ctx) {
    ggml_cuda_cold_prefetch & pf = ctx.cold_pf;
    if (!pf.started) {
        return;
    }
    CUDA_CHECK(cudaEventRecord(pf.join, pf.copy));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), pf.join, 0));
    pf.started = false;
    pf.active  = false;
    pf.graph_no++;
}

bool ggml_cuda_cold_prefetch_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_cold_prefetch & pf = ctx.cold_pf;
    if (!pf.started) {
        return false;
    }
    int j = pf.next;
    while (j < (int) pf.ops.size() && pf.ops[j] != dst) {
        j++;
    }
    if (j == (int) pf.ops.size()) {
        return false;
    }
    // ops of this graph skipped (not computed): their pieces are consumed unread (the copies are stream-ordered
    // before any later copy into the slot; the issuing below refills the ring)
    for (; pf.next < j; pf.next++) {
        GGML_ASSERT(pf.n_filled > 0);
        pf.slots[pf.head].filled = false;
        pf.head = (pf.head + 1) % (int) pf.slots.size();
        pf.n_filled--;
        pf.seq_pos++;
    }
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_cold_prefetch::piece pc = cold_piece_of(dst);
    if (!(pf.n_filled > 0 && pf.slots[pf.head].key == pc)) {
        // the ring holds something else (a graph that changed under the sequence): drop it, re-learn from here and copy
        // this graph's remaining pieces now (their slots' last readers in this graph gate the copies)
        static int n_warn = 0;
        pf.n_oos++;
        if (n_warn++ < 4) {
            GGML_LOG_WARN("%s: dev%d cold-expert prefetch ring out of sequence at piece %d of %d: copying per op\n", __func__,
                          ctx.device, pf.seq_pos, (int) pf.seq.size());
        }
        cold_ring_reset(pf);
        pf.seq.resize(pf.seq_pos);
        for (size_t k = j; k < pf.ops.size(); ++k) {
            pf.seq.push_back(cold_piece_of(pf.ops[k]));
        }
        while (pf.seq_issued < (int) pf.seq.size() && pf.n_filled < (int) pf.slots.size()) {
            cold_issue_next(pf);
        }
    }
    ggml_cuda_cold_prefetch::slot & s = pf.slots[pf.head];
    if (pc.part_h != ctx.mmid_part_h || pc.part_k != ctx.mmid_part_k) {
        // defensive: if moe-host did not partition this op at runtime (e.g. ALLGPU or failed open), do not read a stripe-only slot
        s.filled = false;
        pf.head  = (pf.head + 1) % (int) pf.slots.size();
        pf.n_filled--;
        pf.seq_pos++;
        pf.next = j + 1;
        const int own_end = pf.seq_pos + (int) pf.ops.size() - pf.next;
        while (pf.seq_issued < own_end && pf.n_filled < (int) pf.slots.size()) {
            cold_issue_next(pf);
        }
        if (pf.seq_issued >= own_end) {
            cold_issue_ahead(pf);
        }
        return false;
    }
    mmid16_gemm_plan p(ctx);
    // the cold experts come from the prefetched slot: the setup must not stage them again (it did in qp1-qp3:
    // a second copy of every op's cold experts through UVA loads, +22% prefill time and +228 MiB of pool)
    mmid16_gemm_setup(ctx, p, dst->src[0], dst->src[1], dst->src[2], dst, /*skip_cold =*/ false, MMID16_COLD_BY_LAUNCH);
    if (s.issued_in == pf.graph_no) {
        // copied in this graph: wait for it (a copy of an earlier graph is done: that graph joined its copy stream)
        CUDA_CHECK(cudaStreamWaitEvent(stream, s.ready, 0));
    }
    if (pf.check != nullptr) {
        if (pc.part_k > 0 && pc.part_h > 0 && pc.part_h < pc.part_k) {
            for (int c0 = 0; c0 < pc.n_cold; c0 += pc.part_k) {
                const int lo = c0 + pc.part_h;
                const int hi = std::min(c0 + pc.part_k, pc.n_cold);
                if (lo < hi) {
                    const size_t base = (size_t) lo*pc.nb02;
                    const size_t n16  = ((size_t) (hi - lo)*pc.nb02)/16;
                    if (n16 > 0) {
                        cold_check_kernel<<<(unsigned) (((n16 + 63)/64 + 255)/256), 256, 0, stream>>>(
                            (const uint4 *) (s.buf + base), (const uint4 *) (pc.host + base), n16, pf.check);
                    }
                }
            }
        } else {
            const size_t n16 = pc.bytes/16;
            if (n16 > 0) {
                cold_check_kernel<<<(unsigned) (((n16 + 63)/64 + 255)/256), 256, 0, stream>>>((const uint4 *) s.buf, (const uint4 *) pc.host, n16, pf.check);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        pf.n_checked++;
    }
    const int n_hot = (int) dst->src[0]->ne[2];
    int n_cold = 0;
    ggml_cuda_mmid_cold(dst, nullptr, &n_cold);
    mmid16_gemm_launch(ctx, p, 0, n_hot + n_cold, s.buf, n_hot);
    CUDA_CHECK(cudaEventRecord(s.freed, stream));
    s.freed_in = pf.graph_no;
    s.filled   = false;
    pf.head    = (pf.head + 1) % (int) pf.slots.size();
    pf.n_filled--;
    pf.seq_pos++;
    pf.next = j + 1;
    // the rest of this graph's own pieces first, then the ones ahead within the budget
    const int own_end = pf.seq_pos + (int) pf.ops.size() - pf.next;
    while (pf.seq_issued < own_end && pf.n_filled < (int) pf.slots.size()) {
        cold_issue_next(pf);
    }
    if (pf.seq_issued >= own_end) {
        cold_issue_ahead(pf);
    }
    return true;
}

void ggml_cuda_cold_prefetch_sync(ggml_backend_cuda_context & ctx, const bool invalidate) {
    ggml_cuda_cold_prefetch & pf = ctx.cold_pf;
    if (invalidate && pf.n_filled > 0) {
        cold_ring_reset(pf);
    }
    // a synchronize ends the ubatch as far as the graphs without cold ops are concerned (there is also one in the middle
    // of a prompt ubatch, at layer 24: the attention graph after it does not copy ahead, the FFN graph does again)
    pf.in_ubatch = false;
    if (pf.check != nullptr && pf.n_checked > 0) {
        int bad = 0;
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMemcpy(&bad, pf.check, sizeof(int), cudaMemcpyDeviceToHost));
        if (bad != 0) {
            GGML_LOG_ERROR("%s: dev%d cold-expert prefetch: %d stale 16-byte words in %lld checked pieces\n", __func__, ctx.device, bad, (long long) pf.n_checked);
            CUDA_CHECK(cudaMemset(pf.check, 0, sizeof(int)));
        }
        pf.n_checked = 0;
    }
}

void ggml_cuda_cold_prefetch_free(ggml_backend_cuda_context & ctx) {
    ggml_cuda_cold_prefetch & pf = ctx.cold_pf;
    if (pf.n_own_graphs > 0) {
        GGML_LOG_WARN("cold-prefetch: dev%d graphs with cold ops %lld (%lld pieces), copy-ahead graphs %lld, resync %lld, relearn %lld, prefix-cut %lld, out-of-sequence %lld, sequence %d\n",
                      ctx.device, (long long) pf.n_own_graphs, (long long) pf.n_pieces, (long long) pf.n_ahead_graphs, (long long) pf.n_resync,
                      (long long) pf.n_relearn, (long long) pf.n_trunc, (long long) pf.n_oos, (int) pf.seq.size());
    }
    if (pf.copy != nullptr) {
        cudaStreamSynchronize(pf.copy);
    }
    for (auto & s : pf.slots) {
        if (s.buf != nullptr) {
            cudaFree(s.buf);
        }
        if (s.ready != nullptr) {
            cudaEventDestroy(s.ready);
        }
        if (s.freed != nullptr) {
            cudaEventDestroy(s.freed);
        }
    }
    if (pf.check != nullptr) {
        cudaFree(pf.check);
    }
    if (pf.fork != nullptr) {
        cudaEventDestroy(pf.fork);
    }
    if (pf.join != nullptr) {
        cudaEventDestroy(pf.join);
    }
    if (pf.copy != nullptr) {
        cudaStreamDestroy(pf.copy);
    }
    pf = {};
}
