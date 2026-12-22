// Q4_K / Q5_K / Q6_K / Q8_0 mat-vec specialised for sm_60 (GP100), built on HFMA2.
//
// GP100 has no DP4A, so the generic mmvq path emulates the 4x int8 dot product with a chain of
// PTX vmad.  Measured instruction throughput on this card:
//     VMAD  = 32   lane-op/clk/SM (half rate)
//     HFMA2 = 61.5 lane-op/clk/SM (full rate, two MACs per instruction)
//     LOP3  = full rate;  I2F / F2F = 1/4 rate
// Per issue slot that makes HFMA2 worth ~4x VMAD in MACs.
//
// Activations are quantized once to half2 pairs plus per-block (scale, sum) metadata and cached in
// `ggml_backend_cuda_context::a16_cache_*` across sibling projections (e.g. gate + up).

#include "mmvq-kquant-sm60.cuh"
#include "mmid-f16-sm60.cuh"
#include "mmvq.cuh"
#include "common.cuh"
#include "common-reduce.cuh"

#define A16_QK     32 // elements per block
#define A16_NWARPS  4
#define A16_QG      8 // lanes cooperating on one block in the quantize kernel
#define A16_QBLOCK 128 // ... and its block size

// Quantize the f32 activations.  A16_QG lanes cooperate on one block of A16_QK elements.
//
// Originally one thread owned a whole block.  This kernel launches as often as the GEMV itself
// (18,094 times in one trace window) yet cost 4.78 us per call, and TRIPLING its work
// (gridX 2 -> 6) did not change that time -- so it was limited neither by SM count nor by
// bandwidth, but by the dependency chain inside a thread: a 32-step sequential max followed by a
// 32-step sequential sum.  Spreading a block over G lanes cuts the chain by G and lands at
// 2.0-2.6 us/call, essentially the 1.9 us launch floor measured for small kernels on this card.
//
// G = 8 is optimal: elements 4k..4k+3 and 4k+16..4k+19 each fall inside a single lane, so the
// output permutation below stays lane-local and needs no shuffle.  Splitting across the whole warp
// (G = 32) needs a shuffle to collect the output and is slower.  Measured us/call
// (4096x5 / 12288x5): G=1 4.88/6.29, G=2 2.63/3.62, G=4 2.29/2.99, G=8 2.25/2.64, G=32 2.62/3.90.
//
// Keeping one thread per block and turning the sum into a tree instead is 20% slower (5.84 us at
// 4096x5): 32 partial sums have to live in registers, and registers bind before the chain does.
// Break the chain by splitting threads, not by restructuring within a thread.
template <bool vec4, int G, int E>
static __device__ __forceinline__ void quantize_a16_block(
        const float * __restrict__ xp, half2 * __restrict__ aq_row, half2 * __restrict__ ads_row,
        const int ib, const int l, const unsigned int gmask) {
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
static __global__ void quantize_a16_mmid(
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

// ---- Q8_0 on the same HFMA2 pipeline --------------------------------------------------------
//
// block_q8_0 is {half d; int8 qs[32]} = 34 bytes, so `qs` is 4-byte aligned on odd blocks only.
// Each thread still owns one half-block (kh) of one block (kb) for nrows_block rows, with the same
// element order the quantizer writes: half kh covers elements 8kh..8kh+7 (chunk A) and
// 16+8kh..16+8kh+7 (chunk B).  Both 8-byte chunks are read through a 4-byte-aligned window that
// starts 0 or 2 bytes early; the parity is the same for A and B and is decided by kb alone, so the
// realignment is one PRMT per word.  The window's third word is only fetched when it is needed
// (even kb); the last block of a row is odd because rows are required to hold an even number of
// blocks, so no read passes the end of the tensor.
//
// Bytes become halves with one LOP3 (flip the sign bit: b ^ 0x80 = b + 128 mod 256) and one PRMT
// per half2 that places two bytes under a 0x64 exponent byte: the half 0x64XX is exactly 1024 + XX,
// so subtracting 1152 leaves the signed weight exactly.  There is no min term, so the epilogue is
// yd * d * dot.
template <int ncols_dst, int nwarps, int nrows_block = 8, int min_blocks_tpl = 0>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        min_blocks_tpl != 0 ? min_blocks_tpl : (ncols_dst >= 6 ? 2 : 4)*(A16_NWARPS/nwarps))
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
                const int4 av = *((const int4 *) (ap + 4*c2));
                a[j][4*c2 + 0] = *((const half2 *) &av.x);
                a[j][4*c2 + 1] = *((const half2 *) &av.y);
                a[j][4*c2 + 2] = *((const half2 *) &av.z);
                a[j][4*c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __low2float(ads[j*stride_col_ads + kb]);
        }

        // byte offsets inside the row: block kb starts at 34*kb; chunk A at +2+8kh, chunk B at +18+8kh
        const int  boff  = kb*(int) sizeof(block_q8_0);
        const int  shift = (kb & 1) ? 0 : 2;             // (34kb + 2) mod 4
        const int  sel   = shift ? 0x5432 : 0x3210;      // PRMT selector realigning two words
        const int  offA  = boff + 2 + 8*kh - shift;      // 4-byte aligned
        const int  offB  = offA + 16;

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const char * xr = xbase + (size_t) i*stride_row_bytes;
            const float  d  = __half2float(*(const half *) (xr + boff));
            const int * pA = (const int *) (xr + offA);
            const int * pB = (const int *) (xr + offB);
            const int uA0 = pA[0], uA1 = pA[1];
            const int uB0 = pB[0], uB1 = pB[1];
            const int uA2 = shift ? pA[2] : 0;
            const int uB2 = shift ? pB[2] : 0;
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
            for (int j = 0; j < ncols_dst; ++j) {
                half2 sacc = make_half2(0.0f, 0.0f);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    sacc = __hfma2(w[c], a[j][c], sacc);
                }
                const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                sumf[j][i] += yd[j]*(d*af);
            }
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == i) {
                    dst[j*stride_col_dst + row0 + i] = v;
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
                if (threadIdx.x == i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][i];
                    }
                    dst[j*stride_col_dst + row0 + i] = acc;
                }
            }
        }
    }

#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int ncols_dst>
static void launch_a16_q8(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nblocks,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream) {
    const dim3 grid(nrows/8, 1, 1);
    switch (a16_pick_nwarps(nblocks, nrows/8)) {
        case 1:
            mul_mat_vec_q8_0_a16<ncols_dst, 1><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        case 2:
            mul_mat_vec_q8_0_a16<ncols_dst, 2><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        default:
            mul_mat_vec_q8_0_a16<ncols_dst, A16_NWARPS><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
    }
}

// ---- Q4_K on the same HFMA2 pipeline --------------------------------------------------------
//
// block_q4_K packs 256 weights as [half2 dm][12 B of 6-bit (sc,min) pairs][128 B nibbles].
// The nibbles interleave two 32-weight sub-blocks per 32-byte chunk: low nibbles belong to
// sub-block 2c, high nibbles to 2c+1.  The Q4_1 decode above already splits low and high
// nibbles into separate half2 lanes (that is what the two LOP3 magic constants do), so the
// only structural change is keeping two accumulators per iteration and applying each
// sub-block's (d*sc, dmin*m) pair in the epilogue: w = d*sc*q - dmin*m.
// The per-32-weight activation sums in `ads` line up with Q4_K sub-blocks as-is.
//
// This trades a handful of scale-extraction instructions per 8 weights for 10% fewer streamed
// bytes (144 vs 160 per 256 weights) on a kernel that is bytes-bound, not instruction-bound.

// Extract the j-th 6-bit (scale, min) pair from the three 32-bit words of block_q4_K.scales.
// Register-side: the caller loads dm+scales as one 16-byte transaction; byte-granular global
// loads here measured a 40% kernel slowdown (48 single-byte transactions per iteration).
static __device__ __forceinline__ void a16_scale_min_k4(uint32_t s0, uint32_t s1, uint32_t s2,
                                                        int j, float & sc, float & mn) {
    uint32_t s8, m8;
    if (j < 4) {
        s8 = (s0 >> (8*j)) & 63;
        m8 = (s1 >> (8*j)) & 63;
    } else {
        const int  b  = 8*(j - 4);
        const uint32_t lo = (s2 >> b) & 0xFF;
        s8 = (lo & 0x0F) | (((s0 >> (b + 6)) & 3) << 4);
        m8 = (lo >>   4) | (((s1 >> (b + 6)) & 3) << 4);
    }
    sc = (float) s8;
    mn = (float) m8;
}

// Accumulate one 8-weight sub-block pair (jA = 2*c4, jB = 2*c4 + 1) of one super-block row of Q4_K (144 B) or Q5_K (176 B).
template <bool is_q5, int ncols_dst>
static __device__ __forceinline__ void a16_k45_accum_row(
        const char * __restrict__ xblk, const int c4, const int q8, const int jA, const int jB,
        const half2 (&aA)[ncols_dst][4], const half2 (&aB)[ncols_dst][4],
        const float (&ydA)[ncols_dst], const float (&ydB)[ncols_dst],
        const float (&ysA)[ncols_dst], const float (&ysB)[ncols_dst],
        const half2 magic_lo, const half2 magic_hi, float (&sumf_row)[ncols_dst]) {
    // dm (half2) + 12 scale bytes = 16 bytes at a 16-aligned offset (144/176 % 16 == 0): one int4 transaction.
    const int4 hdr = *(const int4 *) xblk;
    const float2 dm = __half22float2(*(const half2 *) &hdr.x);
    float scA, mnA, scB, mnB;
    a16_scale_min_k4((uint32_t) hdr.y, (uint32_t) hdr.z, (uint32_t) hdr.w, jA, scA, mnA);
    a16_scale_min_k4((uint32_t) hdr.y, (uint32_t) hdr.z, (uint32_t) hdr.w, jB, scB, mnB);
    const float DA = dm.x*scA, MA = dm.y*mnA;
    const float DB = dm.x*scB, MB = dm.y*mnB;

    constexpr int qs_off = is_q5 ? 48 : 16;
    const uint2 wq = *(const uint2 *) (xblk + qs_off + c4*32 + q8*8);
    [[maybe_unused]] uint2 wh = make_uint2(0u, 0u);
    if constexpr (is_q5) {
        wh = *(const uint2 *) (xblk + 16 + q8*8);
    }
    half2 wlo[4], whi[4];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t w32  = k == 0 ? wq.x : wq.y;
        const uint32_t w32s = w32 >> 8;
        uint32_t t0, t1, t2, t3;
        if constexpr (is_q5) {
            const uint32_t hs = (k == 0 ? wh.x : wh.y) >> (2*c4);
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
        wlo[2*k + 0] = __hsub2(*((const half2 *) &t0), magic_lo);
        whi[2*k + 0] = __hsub2(*((const half2 *) &t1), magic_hi);
        wlo[2*k + 1] = __hsub2(*((const half2 *) &t2), magic_lo);
        whi[2*k + 1] = __hsub2(*((const half2 *) &t3), magic_hi);
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        half2 sA = make_half2(0.0f, 0.0f);
        half2 sB = make_half2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            sA = __hfma2(wlo[c], aA[j][c], sA);
            sB = __hfma2(whi[c], aB[j][c], sB);
        }
        const float afA = __half2float(__hadd(__low2half(sA), __high2half(sA)));
        const float afB = __half2float(__hadd(__low2half(sB), __high2half(sB)));
        sumf_row[j] += ydA[j]*(DA*afA - MA*ysA[j]) + ydB[j]*(DB*afB - MB*ysB[j]);
    }
}

template <int ncols_dst>
static __device__ __forceinline__ void a16_k45_load_act_row(
        const half2 * __restrict__ aq_row, const half2 * __restrict__ ads_row,
        const int sb_base, const int q8, const int jA, const int jB, const int col,
        half2 (&aA)[ncols_dst][4], half2 (&aB)[ncols_dst][4],
        float (&ydA)[ncols_dst], float (&ydB)[ncols_dst],
        float (&ysA)[ncols_dst], float (&ysB)[ncols_dst]) {
    const int m0 = 2*q8;
    int slot[4];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int m = m0 + k;
        slot[2*k + 0] = m < 4 ? 4*m     : 4*(m - 4) + 1;
        slot[2*k + 1] = m < 4 ? 4*m + 2 : 4*(m - 4) + 3;
    }
    const half2 * apA = aq_row  + (sb_base + jA)*16;
    const half2 * apB = aq_row  + (sb_base + jB)*16;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        aA[col][c] = apA[slot[c]];
        aB[col][c] = apB[slot[c]];
    }
    const half2 dsA = ads_row[sb_base + jA];
    const half2 dsB = ads_row[sb_base + jB];
    ydA[col] = __low2float(dsA);
    ydB[col] = __low2float(dsB);
    ysA[col] = __high2float(dsA)*0.25f;
    ysB[col] = __high2float(dsB)*0.25f;
}

template <bool is_q5, int ncols_dst, int nwarps, int nrows_block = 8, int min_blocks_tpl = 0>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        min_blocks_tpl != 0 ? min_blocks_tpl : (ncols_dst >= 5 ? 2 : 4)*(A16_NWARPS/nwarps))
mul_mat_vec_k45_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nsuper, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
#if defined(FP16_AVAILABLE)
    constexpr int blk_bytes = is_q5 ? 176 : 144;
    const int row0     = blockIdx.x*nrows_block;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;

    const half2 magic_lo = __float2half2_rn(1024.0f);
    const half2 magic_hi = __float2half2_rn(  64.0f);

    float sumf[nrows_block][ncols_dst] = {{0.0f}};

    const int nvalid = nrows - row0;
    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    const int niter = nsuper*16;
    for (int t = tid; t < niter; t += nthreads) {
        const int sblk    = t >> 4;
        const int rem     = t & 15;
        const int c4      = rem >> 2;
        const int q8      = rem & 3;
        const int jA      = 2*c4;
        const int jB      = 2*c4 + 1;
        const int sb_base = sblk*8;

        half2 aA[ncols_dst][4], aB[ncols_dst][4];
        float ydA[ncols_dst], ydB[ncols_dst], ysA[ncols_dst], ysB[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            a16_k45_load_act_row<ncols_dst>(
                aq + (size_t) j*stride_col_aq, ads + (size_t) j*stride_col_ads,
                sb_base, q8, jA, jB, j, aA, aB, ydA, ydB, ysA, ysB);
        }

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const int ri_off = (i < nvalid ? i : nvalid - 1)*stride_row_bytes;
            a16_k45_accum_row<is_q5, ncols_dst>(
                xbase + (size_t) ri_off + (size_t) sblk*blk_bytes,
                c4, q8, jA, jB, aA, aB, ydA, ydB, ysA, ysB, magic_lo, magic_hi, sumf[i]);
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[i][j]);
                if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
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
                const float v = warp_reduce_sum(sumf[i][j]);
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
                if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        v += tmp[w][j][i];
                    }
                    dst[(size_t) j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// Fast path for nsuper == 1 (K = 256, e.g., tensor-parallel Qwen4 ffn_down_exps):
// splits one warp into two 16-lane half-warps, each computing 8 rows across 16 iterations in 1 pass.
template <bool is_q5, int nrows_block = 8>
static __global__ void __launch_bounds__(WARP_SIZE, 16)
mul_mat_vec_k45_mmid_ns1_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nrows, const int ne02,
        const int64_t stride_row_bytes, const int64_t stride_expert_bytes,
        const int ne11, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_channel_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE)
    const int c     = blockIdx.y;
    const int t_tok = c / n_used;
    const int s     = c % n_used;
    const int e     = ids[t_tok*si1 + s];

    const int tid   = threadIdx.x;
    const int half  = tid >> 4;
    const int rem   = tid & 15;
    const int row0  = blockIdx.x*(2*nrows_block) + half*nrows_block;

    float * const out = dst + (size_t) t_tok*stride_col_dst + (size_t) s*stride_channel_dst;
    if (e < 0) {
        if (rem < nrows_block && row0 + rem < nrows) {
            out[row0 + rem] = 0.0f;
        }
        return;
    }
    if (e >= ne02) {
        return;
    }

    const half2 magic_lo = __float2half2_rn(1024.0f);
    const half2 magic_hi = __float2half2_rn(  64.0f);

    const int c4 = rem >> 2;
    const int q8 = rem & 3;
    const int jA = 2*c4;
    const int jB = 2*c4 + 1;

    const int r = t_tok*ne11 + (s % ne11);
    half2 aA[1][4], aB[1][4];
    float ydA[1], ydB[1], ysA[1], ysB[1];
    a16_k45_load_act_row<1>(
        aq + (size_t) r*stride_col_aq, ads + (size_t) r*stride_col_ads,
        0, q8, jA, jB, 0, aA, aB, ydA, ydB, ysA, ysB);

    const int ri_base = row0 < nrows ? row0 : nrows - 1;
    const char * const xbase = (const char *) vx + (size_t) e*stride_expert_bytes + (size_t) ri_base*stride_row_bytes;

    float sumf[nrows_block][1] = {{0.0f}};
#pragma unroll
    for (int i = 0; i < nrows_block; ++i) {
        const int ri = row0 + i < nrows ? row0 + i : nrows - 1;
        a16_k45_accum_row<is_q5, 1>(
            xbase + (size_t) (ri - ri_base)*stride_row_bytes,
            c4, q8, jA, jB, aA, aB, ydA, ydB, ysA, ysB, magic_lo, magic_hi, sumf[i]);
    }

#pragma unroll
    for (int i = 0; i < nrows_block; ++i) {
        float v = sumf[i][0];
        v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
        if (rem == i && row0 + i < nrows) {
            out[row0 + i] = v;
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, ids, dst, nrows, ne02, stride_row_bytes, stride_expert_bytes, ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <bool is_q5, int nwarps, int nrows_block = 8>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, 4*(A16_NWARPS/nwarps))
mul_mat_vec_k45_mmid_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nsuper, const int nrows, const int ne02,
        const int64_t stride_row_bytes, const int64_t stride_expert_bytes,
        const int ne11, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_channel_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE)
    constexpr int blk_bytes = is_q5 ? 176 : 144;
    const int c     = blockIdx.y;
    const int t_tok = c / n_used;
    const int s     = c % n_used;
    const int e     = ids[t_tok*si1 + s];
    const int row0  = blockIdx.x*nrows_block;

    float * const out = dst + (size_t) t_tok*stride_col_dst + (size_t) s*stride_channel_dst;
    if (e < 0) {
        if (threadIdx.y == 0 && threadIdx.x < (unsigned) nrows_block && row0 + (int) threadIdx.x < nrows) {
            out[row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    if (e >= ne02) {
        return;
    }

    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;
    const int r        = t_tok*ne11 + (s % ne11);

    const half2 magic_lo = __float2half2_rn(1024.0f);
    const half2 magic_hi = __float2half2_rn(  64.0f);

    float sumf[nrows_block][1] = {{0.0f}};

    const char * const xbase = (const char *) vx + (size_t) e*stride_expert_bytes + (size_t) row0*stride_row_bytes;
    int rowoff[nrows_block];
#pragma unroll
    for (int i = 0; i < nrows_block; ++i) {
        const int ri = row0 + i < nrows ? row0 + i : nrows - 1;
        rowoff[i] = (ri - row0)*(int) stride_row_bytes;
    }

    const half2 * const aq_r  = aq  + (size_t) r*stride_col_aq;
    const half2 * const ads_r = ads + (size_t) r*stride_col_ads;

    const int niter = nsuper*16;
    for (int t = tid; t < niter; t += nthreads) {
        const int sblk    = t >> 4;
        const int rem     = t & 15;
        const int c4      = rem >> 2;
        const int q8      = rem & 3;
        const int jA      = 2*c4;
        const int jB      = 2*c4 + 1;
        const int sb_base = sblk*8;

        half2 aA[1][4], aB[1][4];
        float ydA[1], ydB[1], ysA[1], ysB[1];
        a16_k45_load_act_row<1>(aq_r, ads_r, sb_base, q8, jA, jB, 0, aA, aB, ydA, ydB, ysA, ysB);

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            a16_k45_accum_row<is_q5, 1>(
                xbase + (size_t) rowoff[i] + (size_t) sblk*blk_bytes,
                c4, q8, jA, jB, aA, aB, ydA, ydB, ysA, ysB, magic_lo, magic_hi, sumf[i]);
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const float v = warp_reduce_sum(sumf[i][0]);
            if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
                out[row0 + i] = v;
            }
        }
    } else {
        __shared__ float tmp[nwarps][nrows_block];
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const float v = warp_reduce_sum(sumf[i][0]);
            if (threadIdx.x == 0) {
                tmp[threadIdx.y][i] = v;
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    v += tmp[w][i];
                }
                out[row0 + i] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes, ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <bool is_q5, int ncols_dst>
static void launch_a16_k45(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nsuper,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream) {
    const int  ngrid = (nrows + 7)/8;
    const dim3 grid(ngrid, 1, 1);
    switch (a16_pick_nwarps(nsuper*8, ngrid)) {
        case 1:
            mul_mat_vec_k45_a16<is_q5, ncols_dst, 1><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        case 2:
            mul_mat_vec_k45_a16<is_q5, ncols_dst, 2><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        default:
            mul_mat_vec_k45_a16<is_q5, ncols_dst, A16_NWARPS><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
    }
}

template <bool is_q5>
static void launch_a16_mmid_k45(
        const void * vx, const half2 * aq, const half2 * ads, const int32_t * ids, float * dst,
        const int nsuper, const int nrows, const int ne02,
        const int64_t stride_row_bytes, const int64_t stride_expert_bytes,
        const int ne11, const int ne12, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    const int npairs = ne12*n_used;
    if (nsuper == 1) {
        const dim3 grid((nrows + 15)/16, npairs, 1);
        mul_mat_vec_k45_mmid_ns1_a16<is_q5><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
            vx, aq, ads, ids, dst, nrows, ne02, stride_row_bytes, stride_expert_bytes,
            ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
        return;
    }
    const int nblocks_row  = (nrows + 7)/8;
    const int total_blocks = nblocks_row*npairs;
    const int niter        = nsuper*16;
    const int nw           = (niter >= 128 && total_blocks < 448) ? 4 :
                             (niter >= 64  && total_blocks < 896) ? 2 : 1;
    const dim3 grid(nblocks_row, npairs, 1);
    switch (nw) {
        case 4:
            mul_mat_vec_k45_mmid_a16<is_q5, 4><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes,
                ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
            return;
        case 2:
            mul_mat_vec_k45_mmid_a16<is_q5, 2><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes,
                ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
            return;
        default:
            mul_mat_vec_k45_mmid_a16<is_q5, 1><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes,
                ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
            return;
    }
}


static __device__ __forceinline__ uint32_t a16_ld_u32_2b(const void * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

// Load 2 quarter-blocks of activations (qA, qB in {0..3} + 4*n) at position (h in {0,1}, p in {0..3}).
// qA = 4*n + g1 (low nibble of ql[g1]), qB = 4*n + 2 + g1 (high nibble of ql[g1]), matching quantize_a16 slots:
// for h=0 (l=0..15): slot0 = 4*p, slot1 = 4*p + 2; for h=1 (l=16..31): slot0 = 4*p + 1, slot1 = 4*p + 3.
template <int ncols_dst>
static __device__ __forceinline__ void a16_q6k_load_act_row(
        const half2 * __restrict__ aq_row, const half2 * __restrict__ ads_row,
        const int sb_base, const int qA, const int qB, const int h, const int p, const int col,
        half2 (&aA)[ncols_dst][2], half2 (&aB)[ncols_dst][2],
        float (&ydA)[ncols_dst], float (&ydB)[ncols_dst]) {
    const int s0 = 4*p + h;
    const int s1 = 4*p + 2 + h;
    const half2 * apA = aq_row + (sb_base + qA)*16;
    const half2 * apB = aq_row + (sb_base + qB)*16;
    aA[col][0] = apA[s0];
    aA[col][1] = apA[s1];
    aB[col][0] = apB[s0];
    aB[col][1] = apB[s1];
    ydA[col] = __low2float(ads_row[sb_base + qA]);
    ydB[col] = __low2float(ads_row[sb_base + qB]);
}

// Decode & accumulate 2 quarter-blocks (qA = 4*n + g1, qB = 4*n + 2 + g1) of one super-block of Q6_K (210 B).
// g1=0: reads ql0 (ql+64*n+l); g1=1: reads ql1 (ql+64*n+32+l). Both share qh0 (qh+32*n+l) and scales+8*n.
template <int ncols_dst>
static __device__ __forceinline__ void a16_q6k_accum_row(
        const char * __restrict__ xblk, const int n, const int g1, const int h, const int l,
        const half2 (&aA)[ncols_dst][2], const half2 (&aB)[ncols_dst][2],
        const float (&ydA)[ncols_dst], const float (&ydB)[ncols_dst],
        const half2 magic, float (&sumf_row)[ncols_dst]) {
    const float d = __half2float(*(const half *) (xblk + 208));
    const uint32_t sc_lo = a16_ld_u32_2b(xblk + 192 + 8*n);
    const uint32_t sc_hi = a16_ld_u32_2b(xblk + 192 + 8*n + 4);
    const int s_offA = 8*(2*g1 + h);
    const int s_offB = 8*(2*g1 + h);
    const float dA = d * (float) (int8_t) ((sc_lo >> s_offA) & 0xFF);
    const float dB = d * (float) (int8_t) ((sc_hi >> s_offB) & 0xFF);

    const uint32_t qlw = a16_ld_u32_2b(xblk + 64*n + 32*g1 + l);
    const uint32_t qhw = a16_ld_u32_2b(xblk + 128 + 32*n + l);

    // Bytes 0,2 -> half2 pair 0; bytes 1,3 -> half2 pair 1.
    // Bits in qh: g1=0 uses bits 0..1 (A) & 4..5 (B); g1=1 uses bits 2..3 (A) & 6..7 (B).
    const int qh_shA0 = g1 == 0 ? 4 : 2;
    const int qh_shB0 = g1 == 0 ? 0 : -2;
    const uint32_t qhA0 = qhw << qh_shA0;
    const uint32_t qhA1 = qhw >> (8 - qh_shA0);
    const uint32_t qhB0 = (qh_shB0 >= 0) ? (qhw << qh_shB0) : (qhw >> (-qh_shB0));
    const uint32_t qhB1 = qhw >> (8 - qh_shB0);

    uint32_t tmpA0, tmpA1, tmpB0, tmpB1, uA0, uA1, uB0, uB1;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpA0) : "r"(qlw),       "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpA1) : "r"(qlw >> 8),  "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpB0) : "r"(qlw >> 4),  "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(tmpB1) : "r"(qlw >> 12), "n"(0x000f000f), "n"(0x64006400));

    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uA0) : "r"(qhA0), "n"(0x00300030), "r"(tmpA0));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uA1) : "r"(qhA1), "n"(0x00300030), "r"(tmpA1));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uB0) : "r"(qhB0), "n"(0x00300030), "r"(tmpB0));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(uB1) : "r"(qhB1), "n"(0x00300030), "r"(tmpB1));

    const half2 wA0 = __hsub2(*((const half2 *) &uA0), magic);
    const half2 wA1 = __hsub2(*((const half2 *) &uA1), magic);
    const half2 wB0 = __hsub2(*((const half2 *) &uB0), magic);
    const half2 wB1 = __hsub2(*((const half2 *) &uB1), magic);

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const half2 sA = __hfma2(wA1, aA[j][1], __hmul2(wA0, aA[j][0]));
        const half2 sB = __hfma2(wB1, aB[j][1], __hmul2(wB0, aB[j][0]));
        const float afA = __half2float(__hadd(__low2half(sA), __high2half(sA)));
        const float afB = __half2float(__hadd(__low2half(sB), __high2half(sB)));
        sumf_row[j] += ydA[j]*dA*afA + ydB[j]*dB*afB;
    }
}

template <int ncols_dst, int nwarps, int nrows_block = (ncols_dst >= 5 ? 4 : 8), int min_blocks_tpl = 0>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps,
        min_blocks_tpl != 0 ? min_blocks_tpl : (ncols_dst >= 5 ? 2 : 4)*(A16_NWARPS/nwarps))
mul_mat_vec_q6_k_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nsuper, const int nrows, const int stride_row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
#if defined(FP16_AVAILABLE)
    const int row0     = blockIdx.x*nrows_block;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;
    const half2 magic  = __float2half2_rn(1056.0f); // 1024 + 32

    float sumf[nrows_block][ncols_dst] = {{0.0f}};

    const int nvalid = nrows - row0;
    const char * const xbase = (const char *) vx + (size_t) row0*stride_row_bytes;

    const int niter = nsuper*32;
    for (int t = tid; t < niter; t += nthreads) {
        const int sblk    = t >> 5;
        const int rem     = t & 31;
        const int n       = rem >> 4;
        const int g1      = (rem >> 3) & 1;
        const int h       = (rem >> 2) & 1;
        const int p       = rem & 3;
        const int l       = 16*h + 4*p;
        const int qA      = 4*n + g1;
        const int qB      = 4*n + 2 + g1;
        const int sb_base = sblk*8;

        half2 aA[ncols_dst][2], aB[ncols_dst][2];
        float ydA[ncols_dst], ydB[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            a16_q6k_load_act_row<ncols_dst>(
                aq + (size_t) j*stride_col_aq, ads + (size_t) j*stride_col_ads,
                sb_base, qA, qB, h, p, j, aA, aB, ydA, ydB);
        }

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const int ri_off = (i < nvalid ? i : nvalid - 1)*stride_row_bytes;
            a16_q6k_accum_row<ncols_dst>(
                xbase + (size_t) ri_off + (size_t) sblk*sizeof(block_q6_K),
                n, g1, h, l, aA, aB, ydA, ydB, magic, sumf[i]);
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[i][j]);
                if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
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
                const float v = warp_reduce_sum(sumf[i][j]);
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
                if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        v += tmp[w][j][i];
                    }
                    dst[(size_t) j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int nrows_block = 8>
static __global__ void __launch_bounds__(WARP_SIZE, 16)
mul_mat_vec_q6_k_mmid_ns1_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nrows, const int ne02,
        const int64_t stride_row_bytes, const int64_t stride_expert_bytes,
        const int ne11, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_channel_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE)
    const int c     = blockIdx.y;
    const int t_tok = c / n_used;
    const int s     = c % n_used;
    const int e     = ids[t_tok*si1 + s];

    const int tid  = threadIdx.x;
    const int half = tid >> 4;
    const int rem  = tid & 15;
    const int row0 = blockIdx.x*(2*nrows_block) + half*nrows_block;

    float * const out = dst + (size_t) t_tok*stride_col_dst + (size_t) s*stride_channel_dst;
    if (e < 0) {
        if (rem < nrows_block && row0 + rem < nrows) {
            out[row0 + rem] = 0.0f;
        }
        return;
    }
    if (e >= ne02) {
        return;
    }

    const half2 magic = __float2half2_rn(1056.0f);
    const int n = rem >> 3;
    const int h = (rem >> 2) & 1;
    const int p = rem & 3;
    const int l = 16*h + 4*p;

    const int r = t_tok*ne11 + (s % ne11);
    const half2 * const aq_r  = aq  + (size_t) r*stride_col_aq;
    const half2 * const ads_r = ads + (size_t) r*stride_col_ads;

    half2 a0A[1][2], a0B[1][2], a1A[1][2], a1B[1][2];
    float yd0A[1], yd0B[1], yd1A[1], yd1B[1];
    a16_q6k_load_act_row<1>(aq_r, ads_r, 0, 4*n + 0, 4*n + 2, h, p, 0, a0A, a0B, yd0A, yd0B);
    a16_q6k_load_act_row<1>(aq_r, ads_r, 0, 4*n + 1, 4*n + 3, h, p, 0, a1A, a1B, yd1A, yd1B);

    const int ri_base = row0 < nrows ? row0 : nrows - 1;
    const char * const xbase = (const char *) vx + (size_t) e*stride_expert_bytes + (size_t) ri_base*stride_row_bytes;

    float sumf[nrows_block][1] = {{0.0f}};
#pragma unroll
    for (int i = 0; i < nrows_block; ++i) {
        const int ri = row0 + i < nrows ? row0 + i : nrows - 1;
        const char * const xblk = xbase + (size_t) (ri - ri_base)*stride_row_bytes;
        a16_q6k_accum_row<1>(xblk, n, 0, h, l, a0A, a0B, yd0A, yd0B, magic, sumf[i]);
        a16_q6k_accum_row<1>(xblk, n, 1, h, l, a1A, a1B, yd1A, yd1B, magic, sumf[i]);
    }

#pragma unroll
    for (int i = 0; i < nrows_block; ++i) {
        float v = sumf[i][0];
        v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
        if (rem == i && row0 + i < nrows) {
            out[row0 + i] = v;
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, ids, dst, nrows, ne02, stride_row_bytes, stride_expert_bytes, ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int nwarps, int nrows_block = 8>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, 4*(A16_NWARPS/nwarps))
mul_mat_vec_q6_k_mmid_a16(
        const void * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int nsuper, const int nrows, const int ne02,
        const int64_t stride_row_bytes, const int64_t stride_expert_bytes,
        const int ne11, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_channel_dst, const int64_t stride_col_dst) {
#if defined(FP16_AVAILABLE)
    const int c     = blockIdx.y;
    const int t_tok = c / n_used;
    const int s     = c % n_used;
    const int e     = ids[t_tok*si1 + s];
    const int row0  = blockIdx.x*nrows_block;

    float * const out = dst + (size_t) t_tok*stride_col_dst + (size_t) s*stride_channel_dst;
    if (e < 0) {
        if (threadIdx.y == 0 && threadIdx.x < (unsigned) nrows_block && row0 + (int) threadIdx.x < nrows) {
            out[row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    if (e >= ne02) {
        return;
    }

    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;
    const int r        = t_tok*ne11 + (s % ne11);
    const half2 magic  = __float2half2_rn(1056.0f);

    float sumf[nrows_block][1] = {{0.0f}};

    const char * const xbase = (const char *) vx + (size_t) e*stride_expert_bytes + (size_t) row0*stride_row_bytes;
    int rowoff[nrows_block];
#pragma unroll
    for (int i = 0; i < nrows_block; ++i) {
        const int ri = row0 + i < nrows ? row0 + i : nrows - 1;
        rowoff[i] = (ri - row0)*(int) stride_row_bytes;
    }

    const half2 * const aq_r  = aq  + (size_t) r*stride_col_aq;
    const half2 * const ads_r = ads + (size_t) r*stride_col_ads;

    const int niter = nsuper*32;
    for (int t = tid; t < niter; t += nthreads) {
        const int sblk    = t >> 5;
        const int rem     = t & 31;
        const int n       = rem >> 4;
        const int g1      = (rem >> 3) & 1;
        const int h       = (rem >> 2) & 1;
        const int p       = rem & 3;
        const int l       = 16*h + 4*p;
        const int qA      = 4*n + g1;
        const int qB      = 4*n + 2 + g1;
        const int sb_base = sblk*8;

        half2 aA[1][2], aB[1][2];
        float ydA[1], ydB[1];
        a16_q6k_load_act_row<1>(aq_r, ads_r, sb_base, qA, qB, h, p, 0, aA, aB, ydA, ydB);

#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            a16_q6k_accum_row<1>(
                xbase + (size_t) rowoff[i] + (size_t) sblk*sizeof(block_q6_K),
                n, g1, h, l, aA, aB, ydA, ydB, magic, sumf[i]);
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const float v = warp_reduce_sum(sumf[i][0]);
            if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
                out[row0 + i] = v;
            }
        }
    } else {
        __shared__ float tmp[nwarps][nrows_block];
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            const float v = warp_reduce_sum(sumf[i][0]);
            if (threadIdx.x == 0) {
                tmp[threadIdx.y][i] = v;
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            if (threadIdx.x == (unsigned) (i % WARP_SIZE) && row0 + i < nrows) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    v += tmp[w][i];
                }
                out[row0 + i] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes, ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int ncols_dst>
static void launch_a16_q6k(
        const void * vx, const half2 * aq, const half2 * ads, float * dst, const int nsuper,
        const int nrows, const int stride_row_bytes, const int stride_col_aq, const int stride_col_ads,
        const int stride_col_dst, cudaStream_t stream) {
    constexpr int nrows_block = ncols_dst >= 5 ? 4 : 8;
    const int  ngrid = (nrows + nrows_block - 1)/nrows_block;
    const dim3 grid(ngrid, 1, 1);
    switch (a16_pick_nwarps(nsuper*16, ngrid)) {
        case 1:
            mul_mat_vec_q6_k_a16<ncols_dst, 1><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        case 2:
            mul_mat_vec_q6_k_a16<ncols_dst, 2><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
        default:
            mul_mat_vec_q6_k_a16<ncols_dst, A16_NWARPS><<<grid, dim3(WARP_SIZE, A16_NWARPS, 1), 0, stream>>>(
                vx, aq, ads, dst, nsuper, nrows, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            return;
    }
}

static void launch_a16_mmid_q6k(
        const void * vx, const half2 * aq, const half2 * ads, const int32_t * ids, float * dst,
        const int nsuper, const int nrows, const int ne02,
        const int64_t stride_row_bytes, const int64_t stride_expert_bytes,
        const int ne11, const int ne12, const int n_used, const int si1,
        const int stride_col_aq, const int stride_col_ads,
        const int stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    const int npairs = ne12*n_used;
    if (nsuper == 1) {
        const dim3 grid((nrows + 15)/16, npairs, 1);
        mul_mat_vec_q6_k_mmid_ns1_a16<<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
            vx, aq, ads, ids, dst, nrows, ne02, stride_row_bytes, stride_expert_bytes,
            ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
        return;
    }
    const int nblocks_row  = (nrows + 7)/8;
    const int total_blocks = nblocks_row*npairs;
    const int niter        = nsuper*32;
    const int nw           = (niter >= 128 && total_blocks < 448) ? 4 :
                             (niter >= 64  && total_blocks < 896) ? 2 : 1;
    const dim3 grid(nblocks_row, npairs, 1);
    switch (nw) {
        case 4:
            mul_mat_vec_q6_k_mmid_a16<4><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes,
                ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
            return;
        case 2:
            mul_mat_vec_q6_k_mmid_a16<2><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes,
                ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
            return;
        default:
            mul_mat_vec_q6_k_mmid_a16<1><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, ids, dst, nsuper, nrows, ne02, stride_row_bytes, stride_expert_bytes,
                ne11, n_used, si1, stride_col_aq, stride_col_ads, stride_channel_dst, stride_col_dst);
            return;
    }
}

// Widest batch served by this path. The kernels are instantiated for 1..8 columns; wider batches run as
// passes of <= 8 columns over the same quantized activations. Without DP4A the generic MMQ path is ~6x slower
// per decode than these passes (measured on a P100: width 8 = 63 ms, width 9 via MMQ = 360 ms), so the
// passes stay ahead well beyond 16 columns even though each re-reads the weights.
static constexpr int64_t A16_MAX_COLS = 32;

// Split ne11 columns into passes of at most 8 (returns 1..8).
static inline int a16_next_pass(int64_t remaining) {
    if (remaining <= 8) {
        return (int) remaining;
    }
    return remaining == 9 ? 5 : 8;
}

bool ggml_cuda_mmvq_f16_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst) {
    static const bool q5k_enabled      = getenv("GGML_CUDA_MMVQ_Q5K_SM60")          == nullptr || atoi(getenv("GGML_CUDA_MMVQ_Q5K_SM60"))          != 0;
    static const bool q5k_n1_enabled   = getenv("GGML_CUDA_MMVQ_Q5K_N1_SM60")       == nullptr || atoi(getenv("GGML_CUDA_MMVQ_Q5K_N1_SM60"))       != 0;
    static const bool q4k_n1_enabled   = getenv("GGML_CUDA_MMVQ_Q4K_N1_SM60")       != nullptr && atoi(getenv("GGML_CUDA_MMVQ_Q4K_N1_SM60"))       != 0;
    static const bool q6k_en           = getenv("GGML_CUDA_SM60_A16_Q6K")           == nullptr || atoi(getenv("GGML_CUDA_SM60_A16_Q6K"))           != 0;
    static const bool q6k_dense_en     = getenv("GGML_CUDA_SM60_A16_Q6K_DENSE")     == nullptr || atoi(getenv("GGML_CUDA_SM60_A16_Q6K_DENSE"))     != 0;
    static const int  q6k_dense_min    = getenv("GGML_CUDA_SM60_A16_Q6K_DENSE_MIN") != nullptr ? atoi(getenv("GGML_CUDA_SM60_A16_Q6K_DENSE_MIN")) : 2;
    static const bool q6k_mmid_en      = getenv("GGML_CUDA_SM60_A16_Q6K_MMID")      == nullptr || atoi(getenv("GGML_CUDA_SM60_A16_Q6K_MMID"))      != 0;
    static const bool q6k_mmid_alln    = getenv("GGML_CUDA_SM60_A16_Q6K_MMID_ALLN") != nullptr && atoi(getenv("GGML_CUDA_SM60_A16_Q6K_MMID_ALLN")) != 0;
    static const bool mmid_k45_en      = getenv("GGML_CUDA_MMID_K45_SM60")          == nullptr || atoi(getenv("GGML_CUDA_MMID_K45_SM60"))          != 0;
    static const bool mmid_k45_alln    = getenv("GGML_CUDA_MMID_K45_ALLN_SM60")     != nullptr && atoi(getenv("GGML_CUDA_MMID_K45_ALLN_SM60"))     != 0;

    const bool is_q4_k = src0->type == GGML_TYPE_Q4_K;
    const bool is_q5_k = src0->type == GGML_TYPE_Q5_K;
    const bool is_q6_k = src0->type == GGML_TYPE_Q6_K;
    const bool is_q8_0 = src0->type == GGML_TYPE_Q8_0;
    if ((!is_q4_k && !is_q5_k && !is_q6_k && !is_q8_0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (is_q5_k && !q5k_enabled) {
        return false;
    }
    if (is_q6_k && !q6k_en) {
        return false;
    }
    // No DP4A but full-rate HFMA2 means GP100 only.  Everywhere else the generic kernel wins.
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    if (ids != nullptr) {
        const bool type_ok = (is_q6_k && q6k_mmid_en) || ((is_q4_k || is_q5_k) && mmid_k45_en);
        const bool alln_ok = is_q6_k ? q6k_mmid_alln : mmid_k45_alln;
        if (!type_ok || ggml_cuda_mmid_cold(dst) || ids->type != GGML_TYPE_I32) {
            return false;
        }
        // Measured on P100: nsuper == 1 (K=256) wins 1.78-2.15x across all widths; nsuper >= 2 wins at n=1,
        // while generic mul_mat_vec_q_moe wins on batched nsuper >= 2 (e.g. m=256 k=2048 at n=3: 24.7 vs 29.9 us).
        if (!alln_ok && src0->ne[0] != 256 && dst->ne[2] != 1) {
            return false;
        }
        if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
            return false;
        }
        if (src0->ne[0] % 256 != 0 || src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1]) {
            return false;
        }
        if (src1->ne[2] != ids->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1]) {
            return false;
        }
        if (dst->ne[2] > MMVQ_MAX_BATCH_SIZE || ids->ne[0]*ids->ne[1] > 65535) {
            return false;
        }
        if (src0->nb[0] != ggml_type_size(src0->type)) {
            return false;
        }
        if (is_q6_k) {
            if (src0->nb[1] % 2 != 0 || src0->nb[2] % 2 != 0 || ((uintptr_t) src0->data) % 2 != 0) {
                return false;
            }
        } else {
            if (src0->nb[1] % 16 != 0 || src0->nb[2] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0) {
                return false;
            }
        }
        if (ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
            return false;
        }
        if (src1->nb[1] % sizeof(float) != 0 || src1->nb[2] % sizeof(float) != 0 ||
                dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0) {
            return false;
        }
        return true;
    }

    const bool k45_flat_fold = (is_q4_k || is_q5_k) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
                               (src1->ne[2] > 1 || src1->ne[3] > 1) &&
                               ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                               dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] &&
                               dst->ne[2] == src1->ne[2] && dst->ne[3] == src1->ne[3];
    if (!k45_flat_fold &&
            (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1)) {
        return false;
    }
    if (src0->ne[0] % A16_QK != 0) {
        return false;
    }
    // The Q4_K / Q5_K variants iterate 256-weight super-blocks on 16-byte-aligned row strides.
    if ((is_q4_k || is_q5_k) && (src0->ne[0] % 256 != 0 || src0->nb[0] != ggml_type_size(src0->type) ||
            src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0)) {
        return false;
    }
    if (is_q6_k && (!q6k_dense_en || src0->ne[0] % 256 != 0 || src0->nb[0] != ggml_type_size(src0->type) ||
            src0->nb[1] % 2 != 0 || ((uintptr_t) src0->data) % 2 != 0)) {
        return false;
    }
    // The Q8_0 variant reads its 34-byte blocks through an aligned window, which needs an even
    // number of blocks per row (a 4-byte row stride) and % 8 rows to saturate SMs (m=260 uses generic).
    if (is_q8_0 && (src0->ne[0] % 64 != 0 || src0->ne[1] % 8 != 0 || !ggml_is_contiguous(src0))) {
        return false;
    }
    const int64_t eff_cols = k45_flat_fold ? src1->ne[1]*src1->ne[2]*src1->ne[3] : src1->ne[1];
    const int64_t max_cols = A16_MAX_COLS;
    const int64_t min_cols = is_q6_k ? q6k_dense_min :
                             (is_q8_0 || (is_q5_k && q5k_n1_enabled) || (is_q4_k && q4k_n1_enabled)) ? 1 : 2;
    if (eff_cols < min_cols || eff_cols > max_cols) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
}

void ggml_cuda_mmvq_f16_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int64_t ne00     = src0->ne[0];
    const int64_t ne01     = src0->ne[1];
    const bool    is_mmid  = ids != nullptr;
    const bool    k45_flat = !is_mmid && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
                             src0->ne[2] == 1 && src0->ne[3] == 1 && (src1->ne[2] > 1 || src1->ne[3] > 1);
    const int64_t ne11     = is_mmid ? src1->ne[1] :
                             (k45_flat ? src1->ne[1]*src1->ne[2]*src1->ne[3] : src1->ne[1]);
    const int64_t ne12    = is_mmid ? src1->ne[2] : 1;
    const int64_t nrows1  = ne11*ne12;
    const int     nblocks = (int) (ne00/A16_QK);

    // Activations are quantized to half2 pairs plus a per-block (scale, sum) pair.  The sum lets
    // the K-quant `m` term be applied once per block in the epilogue instead of per weight.
    const size_t aq_size  = (size_t) nrows1*nblocks*(A16_QK/2)*sizeof(half2);
    const size_t ads_size = (size_t) nrows1*nblocks*sizeof(half2);

    const int64_t s11 = src1->nb[1]/ggml_type_size(src1->type);
    const int64_t s12 = is_mmid ? src1->nb[2]/ggml_type_size(src1->type) : 0;

    // Gate and up projections consume the same activation tensor back to back; cache the
    // quantized form so the second mat-vec skips the quantize launch (see common.cuh).
    // A second concurrent stream falls back to scoped pool storage.
    ggml_cuda_pool_alloc<half2> aq_scoped (ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    half2 * aq  = nullptr;
    half2 * ads = nullptr;
    const size_t total_size = aq_size + ads_size;

    const bool cacheable = ctx.a16_cache_stream == nullptr || ctx.a16_cache_stream == stream;
    const bool hit = cacheable &&
                     ctx.a16_cache_mem != nullptr &&
                     ctx.a16_cache_src1     == src1 &&
                     ctx.a16_cache_data     == src1->data &&
                     ctx.a16_cache_stream   == stream &&
                     ctx.a16_cache_aq_size  == aq_size &&
                     ctx.a16_cache_ads_size == ads_size &&
                     ctx.a16_cache_s[0]     == nblocks &&
                     ctx.a16_cache_s[1]     == ne11 &&
                     ctx.a16_cache_s[2]     == ne12 &&
                     ctx.a16_cache_s[3]     == s11 &&
                     ctx.a16_cache_s[4]     == s12;

    if (hit) {
        aq  = (half2 *) ctx.a16_cache_mem;
        ads = (half2 *) (ctx.a16_cache_mem + aq_size);
    } else if (!cacheable) {
        aq  = aq_scoped.alloc(aq_size/sizeof(half2));
        ads = ads_scoped.alloc(ads_size/sizeof(half2));
    } else {
        if (total_size > ctx.a16_cache_cap) {
            ctx.retire_mem(ctx.a16_cache_mem, ctx.a16_cache_cap);
            ctx.a16_cache_clear();
            ggml_cuda_set_device(ctx.device);
            // 2 MiB floor prevents cudaMalloc during pre-Volta CUDA graph captures across decode widths.
            const size_t alloc_size = std::max(total_size, (size_t) (2*1024*1024));
            CUDA_CHECK(cudaMalloc((void **) &ctx.a16_cache_mem, alloc_size));
            ctx.a16_cache_cap = alloc_size;
        }
        aq  = (half2 *) ctx.a16_cache_mem;
        ads = (half2 *) (ctx.a16_cache_mem + aq_size);
    }

    if (!hit) {
        const int  nthreads = nblocks*A16_QG;
        const dim3 grid((nthreads + A16_QBLOCK - 1)/A16_QBLOCK, (int) nrows1, 1);
        const bool vec4 = s11 % 4 == 0 && (!is_mmid || s12 % 4 == 0) && ((uintptr_t) src1->data) % 16 == 0;
        if (is_mmid) {
            if (vec4) {
                quantize_a16_mmid<true> <<<grid, A16_QBLOCK, 0, stream>>>(
                    (const float *) src1->data, aq, ads, s11, s12, (int) ne11, nblocks);
            } else {
                quantize_a16_mmid<false><<<grid, A16_QBLOCK, 0, stream>>>(
                    (const float *) src1->data, aq, ads, s11, s12, (int) ne11, nblocks);
            }
        } else {
            if (vec4) {
                quantize_a16<true> <<<grid, A16_QBLOCK, 0, stream>>>(
                    (const float *) src1->data, aq, ads, s11, nblocks);
            } else {
                quantize_a16<false><<<grid, A16_QBLOCK, 0, stream>>>(
                    (const float *) src1->data, aq, ads, s11, nblocks);
            }
        }
        if (cacheable) {
            ctx.a16_cache_src1     = src1;
            ctx.a16_cache_data     = src1->data;
            ctx.a16_cache_stream   = stream;
            ctx.a16_cache_aq_size  = aq_size;
            ctx.a16_cache_ads_size = ads_size;
            ctx.a16_cache_s[0]     = nblocks;
            ctx.a16_cache_s[1]     = ne11;
            ctx.a16_cache_s[2]     = ne12;
            ctx.a16_cache_s[3]     = s11;
            ctx.a16_cache_s[4]     = s12;
        }
    }

    const int stride_col_aq  = nblocks*(A16_QK/2);
    const int stride_col_ads = nblocks;

    if (is_mmid) {
        const int     nsuper             = (int) (ne00/256);
        const int     n_used             = (int) ids->ne[0];
        const int     si1                = (int) (ids->nb[1]/sizeof(int32_t));
        const int     stride_channel_dst = (int) (dst->nb[1]/sizeof(float));
        const int64_t stride_col_dst     = (int64_t) (dst->nb[2]/sizeof(float));
        if (src0->type == GGML_TYPE_Q6_K) {
            launch_a16_mmid_q6k(
                src0->data, aq, ads, (const int32_t *) ids->data, (float *) dst->data,
                nsuper, (int) ne01, (int) src0->ne[2], (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                (int) ne11, (int) ne12, n_used, si1, stride_col_aq, stride_col_ads,
                stride_channel_dst, stride_col_dst, stream);
        } else if (src0->type == GGML_TYPE_Q5_K) {
            launch_a16_mmid_k45<true>(
                src0->data, aq, ads, (const int32_t *) ids->data, (float *) dst->data,
                nsuper, (int) ne01, (int) src0->ne[2], (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                (int) ne11, (int) ne12, n_used, si1, stride_col_aq, stride_col_ads,
                stride_channel_dst, stride_col_dst, stream);
        } else {
            launch_a16_mmid_k45<false>(
                src0->data, aq, ads, (const int32_t *) ids->data, (float *) dst->data,
                nsuper, (int) ne01, (int) src0->ne[2], (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                (int) ne11, (int) ne12, n_used, si1, stride_col_aq, stride_col_ads,
                stride_channel_dst, stride_col_dst, stream);
        }
        return;
    }

    const int stride_col_dst = (int) (dst->nb[1]/ggml_type_size(dst->type));

    if (src0->type == GGML_TYPE_Q8_0) {
        const int stride_row_bytes = (int) src0->nb[1];
        for (int64_t c0 = 0; c0 < ne11; ) {
            const int n = a16_next_pass(ne11 - c0);
            const half2 * aq_c  = aq  + c0*stride_col_aq;
            const half2 * ads_c = ads + c0*stride_col_ads;
            float *       dst_c = (float *) dst->data + c0*stride_col_dst;
            switch (n) {
#define A16_Q8_CASE(N)                                                                            \
                case N:                                                                           \
                    launch_a16_q8<N>(src0->data, aq_c, ads_c, dst_c, nblocks, ne01,               \
                            stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,      \
                            stream);                                                              \
                    break;
                A16_Q8_CASE(1) A16_Q8_CASE(2) A16_Q8_CASE(3) A16_Q8_CASE(4)
                A16_Q8_CASE(5) A16_Q8_CASE(6) A16_Q8_CASE(7) A16_Q8_CASE(8)
#undef A16_Q8_CASE
                default:
                    GGML_ABORT("unsupported width for the sm_60 Q8_0 mat-vec");
            }
            c0 += n;
        }
        return;
    }

    if (src0->type == GGML_TYPE_Q6_K) {
        const int nsuper           = (int) (ne00/256);
        const int stride_row_bytes = (int) src0->nb[1];
        for (int64_t c0 = 0; c0 < ne11; ) {
            const int n = a16_next_pass(ne11 - c0);
            const half2 * aq_c  = aq  + c0*stride_col_aq;
            const half2 * ads_c = ads + c0*stride_col_ads;
            float *       dst_c = (float *) dst->data + c0*stride_col_dst;
            switch (n) {
#define A16_Q6K_CASE(N)                                                                             \
                case N:                                                                             \
                    launch_a16_q6k<N>(src0->data, aq_c, ads_c, dst_c, nsuper,                       \
                            ne01, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,  \
                            stream);                                                                \
                    break;
                A16_Q6K_CASE(1) A16_Q6K_CASE(2) A16_Q6K_CASE(3) A16_Q6K_CASE(4)
                A16_Q6K_CASE(5) A16_Q6K_CASE(6) A16_Q6K_CASE(7) A16_Q6K_CASE(8)
#undef A16_Q6K_CASE
                default:
                    GGML_ABORT("unsupported width for the sm_60 Q6_K mat-vec");
            }
            c0 += n;
        }
        return;
    }

    if (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) {
        const bool is_q5            = src0->type == GGML_TYPE_Q5_K;
        const int  nsuper           = (int) (ne00/256);
        const int  stride_row_bytes = (int) src0->nb[1];
        for (int64_t c0 = 0; c0 < ne11; ) {
            const int n = a16_next_pass(ne11 - c0);
            const half2 * aq_c  = aq  + c0*stride_col_aq;
            const half2 * ads_c = ads + c0*stride_col_ads;
            float *       dst_c = (float *) dst->data + c0*stride_col_dst;
            switch (n) {
#define A16_K_CASE(N)                                                                                     \
                case N:                                                                                   \
                    if (is_q5) {                                                                          \
                        launch_a16_k45<true, N>(src0->data, aq_c, ads_c, dst_c, nsuper,                   \
                                ne01, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,    \
                                stream);                                                                  \
                    } else {                                                                              \
                        launch_a16_k45<false, N>(src0->data, aq_c, ads_c, dst_c, nsuper,                  \
                                ne01, stride_row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,    \
                                stream);                                                                  \
                    }                                                                                     \
                    break;
                A16_K_CASE(1) A16_K_CASE(2) A16_K_CASE(3) A16_K_CASE(4)
                A16_K_CASE(5) A16_K_CASE(6) A16_K_CASE(7) A16_K_CASE(8)
#undef A16_K_CASE
                default:
                    GGML_ABORT("unsupported width for the sm_60 Q4_K/Q5_K mat-vec");
            }
            c0 += n;
        }
        return;
    }

    GGML_ABORT("unsupported type in ggml_cuda_mmvq_f16_sm60");
}
