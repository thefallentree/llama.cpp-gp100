#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "convert.cuh"

#include <climits>
#include <cstdlib>

static bool mmvf_f32_sm60_env_enabled() {
    static const bool enabled = getenv("GGML_CUDA_MMVF_F32_SM60") == nullptr || atoi(getenv("GGML_CUDA_MMVF_F32_SM60")) != 0;
    return enabled;
}

static bool mmvf_f32_sm60_tune_enabled() {
    static const bool enabled = getenv("GGML_CUDA_MMVF_SM60_TUNE") == nullptr || atoi(getenv("GGML_CUDA_MMVF_SM60_TUNE")) != 0;
    return enabled;
}

// GP100 (sm_60) F32 float4 2-rows-per-block split-K GEMV:
//   - Cuts src1 L1/L2 traffic and LDG.E.128 issue count in half by sharing each b vector across 2 rows.
//   - Splits K across KWARPS warps/block to lift SM occupancy from ~9 warps/SM to 32-40 warps/SM
//     and cut the 56-SM tail imbalance on ne01=512 from 1.31x (128 blocks) to 1.09x (256 blocks).
//   - __launch_bounds__ ensures STACK=0: <=64 regs/thr for ncols_dst<=4 (32+ warps/SM),
//     <=128 regs/thr for ncols_dst>=5 (16+ warps/SM).
template <int ncols_dst, int KWARPS>
static __global__ void __launch_bounds__(KWARPS * 32, (ncols_dst <= 4 ? 32 : 16) / KWARPS)
mul_mat_vec_f32_sm60_r2(
        const float * __restrict__ src0, const float * __restrict__ src1, float * __restrict__ dst,
        const int ne00, const int ne01, const int64_t s01, const int64_t s11_4, const int64_t sdd) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= ne01) {
        return;
    }
    const bool has_r1 = (row0 + 1 < ne01);
    const int  wid    = threadIdx.x >> 5;
    const int  lane   = threadIdx.x & 31;
    const int  n4     = ne00 >> 2;

    const float4 * __restrict__ x4_0 = (const float4 *) (src0 + (int64_t) row0 * s01);
    const float4 * __restrict__ x4_1 = has_r1 ? (const float4 *) (src0 + (int64_t) (row0 + 1) * s01) : x4_0;
    const float4 * __restrict__ y4   = (const float4 *) src1;

    float acc[2][ncols_dst];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    constexpr int kstep = KWARPS * 32;
    for (int kb = wid * 32 + lane; kb < n4; kb += kstep) {
        const float4 a0 = __ldg(x4_0 + kb);
        const float4 a1 = has_r1 ? __ldg(x4_1 + kb) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 b = __ldg(y4 + (int64_t) j * s11_4 + kb);
            acc[0][j] = fmaf(a0.x, b.x, acc[0][j]);
            acc[0][j] = fmaf(a0.y, b.y, acc[0][j]);
            acc[0][j] = fmaf(a0.z, b.z, acc[0][j]);
            acc[0][j] = fmaf(a0.w, b.w, acc[0][j]);
            if (has_r1) {
                acc[1][j] = fmaf(a1.x, b.x, acc[1][j]);
                acc[1][j] = fmaf(a1.y, b.y, acc[1][j]);
                acc[1][j] = fmaf(a1.z, b.z, acc[1][j]);
                acc[1][j] = fmaf(a1.w, b.w, acc[1][j]);
            }
        }
    }

    __shared__ float smem[KWARPS][2][ncols_dst];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float sum = warp_reduce_sum<32>(acc[r][j]);
            if (lane == 0) {
                smem[wid][r][j] = sum;
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        constexpr int nout = 2 * ncols_dst;
        if (lane < nout) {
            const int r = lane / ncols_dst;
            const int j = lane % ncols_dst;
            if (row0 + r < ne01) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < KWARPS; ++w) {
                    total += smem[w][r][j];
                }
                dst[(int64_t) j * sdd + row0 + r] = total;
            }
        }
    }
}

// GP100 (sm_60) F32 float4 warp-per-row GEMV: zero SMEM, zero __syncthreads(), STACK=0.
template <int ncols_dst, int NWARPS = 4>
static __global__ void __launch_bounds__(NWARPS * 32)
mul_mat_vec_f32_sm60(
        const float * __restrict__ src0, const float * __restrict__ src1, float * __restrict__ dst,
        const int ne00, const int ne01, const int64_t s01, const int64_t s11_4, const int64_t sdd) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * NWARPS + (threadIdx.x >> 5);
    if (row >= ne01) {
        return;
    }

    const int n4 = ne00 >> 2;
    const float4 * __restrict__ x4 = (const float4 *) (src0 + (int64_t) row * s01);
    const float4 * __restrict__ y4 = (const float4 *) src1;

    float acc[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        acc[j] = 0.0f;
    }

    int kb = 0;
    for (; kb + 64 <= n4; kb += 64) {
        const float4 a0 = __ldg(x4 + kb + lane);
        const float4 a1 = __ldg(x4 + kb + 32 + lane);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * yj = y4 + (int64_t) j * s11_4 + kb;
            const float4 b0 = __ldg(yj + lane);
            const float4 b1 = __ldg(yj + 32 + lane);
            acc[j] = fmaf(a0.x, b0.x, acc[j]);
            acc[j] = fmaf(a0.y, b0.y, acc[j]);
            acc[j] = fmaf(a0.z, b0.z, acc[j]);
            acc[j] = fmaf(a0.w, b0.w, acc[j]);
            acc[j] = fmaf(a1.x, b1.x, acc[j]);
            acc[j] = fmaf(a1.y, b1.y, acc[j]);
            acc[j] = fmaf(a1.z, b1.z, acc[j]);
            acc[j] = fmaf(a1.w, b1.w, acc[j]);
        }
    }
    for (; kb < n4; kb += 32) {
        const int k4 = kb + lane;
        if (k4 < n4) {
            const float4 a0 = __ldg(x4 + k4);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 b0 = __ldg(y4 + (int64_t) j * s11_4 + k4);
                acc[j] = fmaf(a0.x, b0.x, acc[j]);
                acc[j] = fmaf(a0.y, b0.y, acc[j]);
                acc[j] = fmaf(a0.z, b0.z, acc[j]);
                acc[j] = fmaf(a0.w, b0.w, acc[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float sum = warp_reduce_sum<32>(acc[j]);
        if (lane == 0) {
            dst[(int64_t) j * sdd + row] = sum;
        }
    }
}

static void mul_mat_vec_f32_sm60_launch(
        const float * src0, const float * src1, float * dst,
        const int ne00, const int ne01, const int ncols_dst,
        const int64_t s01, const int64_t s11_4, const int64_t sdd, cudaStream_t stream) {
    const int n4 = ne00 >> 2;
    if (mmvf_f32_sm60_tune_enabled() && n4 >= 128) {
        const dim3 grid((unsigned int) (((int64_t) ne01 + 1) / 2), 1, 1);
        if (n4 >= 512 && ne01 <= 1024) {
            constexpr int KWARPS = 8;
            const dim3 block(KWARPS * 32, 1, 1);
            switch (ncols_dst) {
#define MMVF_F32_SM60_R2_CASE(N) \
                case N: \
                    mul_mat_vec_f32_sm60_r2<N, KWARPS><<<grid, block, 0, stream>>>(src0, src1, dst, ne00, ne01, s01, s11_4, sdd); \
                    break;
                MMVF_F32_SM60_R2_CASE(1) MMVF_F32_SM60_R2_CASE(2) MMVF_F32_SM60_R2_CASE(3) MMVF_F32_SM60_R2_CASE(4)
                MMVF_F32_SM60_R2_CASE(5) MMVF_F32_SM60_R2_CASE(6) MMVF_F32_SM60_R2_CASE(7) MMVF_F32_SM60_R2_CASE(8)
#undef MMVF_F32_SM60_R2_CASE
                default:
                    GGML_ABORT("unsupported ncols_dst for sm_60 F32 mmvf: %d", ncols_dst);
            }
        } else {
            constexpr int KWARPS = 4;
            const dim3 block(KWARPS * 32, 1, 1);
            switch (ncols_dst) {
#define MMVF_F32_SM60_R2_CASE(N) \
                case N: \
                    mul_mat_vec_f32_sm60_r2<N, KWARPS><<<grid, block, 0, stream>>>(src0, src1, dst, ne00, ne01, s01, s11_4, sdd); \
                    break;
                MMVF_F32_SM60_R2_CASE(1) MMVF_F32_SM60_R2_CASE(2) MMVF_F32_SM60_R2_CASE(3) MMVF_F32_SM60_R2_CASE(4)
                MMVF_F32_SM60_R2_CASE(5) MMVF_F32_SM60_R2_CASE(6) MMVF_F32_SM60_R2_CASE(7) MMVF_F32_SM60_R2_CASE(8)
#undef MMVF_F32_SM60_R2_CASE
                default:
                    GGML_ABORT("unsupported ncols_dst for sm_60 F32 mmvf: %d", ncols_dst);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int NWARPS = 4;
    const dim3 grid((unsigned int) (((int64_t) ne01 + NWARPS - 1) / NWARPS), 1, 1);
    const dim3 block(NWARPS * 32, 1, 1);
    switch (ncols_dst) {
#define MMVF_F32_SM60_CASE(N) \
        case N: \
            mul_mat_vec_f32_sm60<N, NWARPS><<<grid, block, 0, stream>>>(src0, src1, dst, ne00, ne01, s01, s11_4, sdd); \
            break;
        MMVF_F32_SM60_CASE(1) MMVF_F32_SM60_CASE(2) MMVF_F32_SM60_CASE(3) MMVF_F32_SM60_CASE(4)
        MMVF_F32_SM60_CASE(5) MMVF_F32_SM60_CASE(6) MMVF_F32_SM60_CASE(7) MMVF_F32_SM60_CASE(8)
#undef MMVF_F32_SM60_CASE
        default:
            GGML_ABORT("unsupported ncols_dst for sm_60 F32 mmvf: %d", ncols_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

// GP100 (sm_60) F16 uint4 (8 halves) 2-rows-per-block split-K GEMV (F32 accumulation):
//   - Mirrors mul_mat_vec_f32_sm60_r2: shares each F32 src1 vector across 2 rows and splits K
//     across KWARPS warps/block to eliminate tail imbalance on router shapes (e.g. K=3072, N=512).
//   - For ncols_dst >= 2, processes each uint4 in two 4-half chunks so each half->float conversion
//     (1/4 rate F2F on sm_60) executes once per weight while staying well inside STACK=0 register budgets.
template <int ncols_dst, int KWARPS>
static __global__ void __launch_bounds__(KWARPS * 32, (ncols_dst <= 4 ? 32 : 16) / KWARPS)
mul_mat_vec_f16_sm60_r2(
        const half * __restrict__ src0, const float * __restrict__ src1, float * __restrict__ dst,
        const int ne00, const int ne01, const int64_t s01, const int64_t s11_4, const int64_t sdd) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= ne01) {
        return;
    }
    const bool has_r1 = (row0 + 1 < ne01);
    const int  wid    = threadIdx.x >> 5;
    const int  lane   = threadIdx.x & 31;
    const int  n8     = ne00 >> 3;

    const uint4  * __restrict__ x8_0 = (const uint4  *) (src0 + (int64_t) row0 * s01);
    const uint4  * __restrict__ x8_1 = has_r1 ? (const uint4 *) (src0 + (int64_t) (row0 + 1) * s01) : x8_0;
    const float4 * __restrict__ y4   = (const float4 *) src1;

    float acc[2][ncols_dst];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    constexpr int kstep = KWARPS * 32;
    for (int kb = wid * 32 + lane; kb < n8; kb += kstep) {
        const uint4 a0 = __ldg(x8_0 + kb);
        const uint4 a1 = has_r1 ? __ldg(x8_1 + kb) : make_uint4(0u, 0u, 0u, 0u);

        if constexpr (ncols_dst == 1) {
            const float4 b0 = __ldg(y4 + 2 * kb + 0);
            const float4 b1 = __ldg(y4 + 2 * kb + 1);
            const float2 a0_0 = __half22float2(*reinterpret_cast<const half2 *>(&a0.x));
            const float2 a0_1 = __half22float2(*reinterpret_cast<const half2 *>(&a0.y));
            const float2 a0_2 = __half22float2(*reinterpret_cast<const half2 *>(&a0.z));
            const float2 a0_3 = __half22float2(*reinterpret_cast<const half2 *>(&a0.w));
            acc[0][0] = fmaf(a0_0.x, b0.x, acc[0][0]);
            acc[0][0] = fmaf(a0_0.y, b0.y, acc[0][0]);
            acc[0][0] = fmaf(a0_1.x, b0.z, acc[0][0]);
            acc[0][0] = fmaf(a0_1.y, b0.w, acc[0][0]);
            acc[0][0] = fmaf(a0_2.x, b1.x, acc[0][0]);
            acc[0][0] = fmaf(a0_2.y, b1.y, acc[0][0]);
            acc[0][0] = fmaf(a0_3.x, b1.z, acc[0][0]);
            acc[0][0] = fmaf(a0_3.y, b1.w, acc[0][0]);
            if (has_r1) {
                const float2 a1_0 = __half22float2(*reinterpret_cast<const half2 *>(&a1.x));
                const float2 a1_1 = __half22float2(*reinterpret_cast<const half2 *>(&a1.y));
                const float2 a1_2 = __half22float2(*reinterpret_cast<const half2 *>(&a1.z));
                const float2 a1_3 = __half22float2(*reinterpret_cast<const half2 *>(&a1.w));
                acc[1][0] = fmaf(a1_0.x, b0.x, acc[1][0]);
                acc[1][0] = fmaf(a1_0.y, b0.y, acc[1][0]);
                acc[1][0] = fmaf(a1_1.x, b0.z, acc[1][0]);
                acc[1][0] = fmaf(a1_1.y, b0.w, acc[1][0]);
                acc[1][0] = fmaf(a1_2.x, b1.x, acc[1][0]);
                acc[1][0] = fmaf(a1_2.y, b1.y, acc[1][0]);
                acc[1][0] = fmaf(a1_3.x, b1.z, acc[1][0]);
                acc[1][0] = fmaf(a1_3.y, b1.w, acc[1][0]);
            }
        } else {
            {
                const float2 a0_0 = __half22float2(*reinterpret_cast<const half2 *>(&a0.x));
                const float2 a0_1 = __half22float2(*reinterpret_cast<const half2 *>(&a0.y));
                const float2 a1_0 = has_r1 ? __half22float2(*reinterpret_cast<const half2 *>(&a1.x)) : make_float2(0.0f, 0.0f);
                const float2 a1_1 = has_r1 ? __half22float2(*reinterpret_cast<const half2 *>(&a1.y)) : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float4 b = __ldg(y4 + (int64_t) j * s11_4 + 2 * kb + 0);
                    acc[0][j] = fmaf(a0_0.x, b.x, acc[0][j]);
                    acc[0][j] = fmaf(a0_0.y, b.y, acc[0][j]);
                    acc[0][j] = fmaf(a0_1.x, b.z, acc[0][j]);
                    acc[0][j] = fmaf(a0_1.y, b.w, acc[0][j]);
                    if (has_r1) {
                        acc[1][j] = fmaf(a1_0.x, b.x, acc[1][j]);
                        acc[1][j] = fmaf(a1_0.y, b.y, acc[1][j]);
                        acc[1][j] = fmaf(a1_1.x, b.z, acc[1][j]);
                        acc[1][j] = fmaf(a1_1.y, b.w, acc[1][j]);
                    }
                }
            }
            {
                const float2 a0_2 = __half22float2(*reinterpret_cast<const half2 *>(&a0.z));
                const float2 a0_3 = __half22float2(*reinterpret_cast<const half2 *>(&a0.w));
                const float2 a1_2 = has_r1 ? __half22float2(*reinterpret_cast<const half2 *>(&a1.z)) : make_float2(0.0f, 0.0f);
                const float2 a1_3 = has_r1 ? __half22float2(*reinterpret_cast<const half2 *>(&a1.w)) : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float4 b = __ldg(y4 + (int64_t) j * s11_4 + 2 * kb + 1);
                    acc[0][j] = fmaf(a0_2.x, b.x, acc[0][j]);
                    acc[0][j] = fmaf(a0_2.y, b.y, acc[0][j]);
                    acc[0][j] = fmaf(a0_3.x, b.z, acc[0][j]);
                    acc[0][j] = fmaf(a0_3.y, b.w, acc[0][j]);
                    if (has_r1) {
                        acc[1][j] = fmaf(a1_2.x, b.x, acc[1][j]);
                        acc[1][j] = fmaf(a1_2.y, b.y, acc[1][j]);
                        acc[1][j] = fmaf(a1_3.x, b.z, acc[1][j]);
                        acc[1][j] = fmaf(a1_3.y, b.w, acc[1][j]);
                    }
                }
            }
        }
    }

    __shared__ float smem[KWARPS][2][ncols_dst];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float sum = warp_reduce_sum<32>(acc[r][j]);
            if (lane == 0) {
                smem[wid][r][j] = sum;
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        constexpr int nout = 2 * ncols_dst;
        if (lane < nout) {
            const int r = lane / ncols_dst;
            const int j = lane % ncols_dst;
            if (row0 + r < ne01) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < KWARPS; ++w) {
                    total += smem[w][r][j];
                }
                dst[(int64_t) j * sdd + row0 + r] = total;
            }
        }
    }
}

static void mul_mat_vec_f16_sm60_launch(
        const half * src0, const float * src1, float * dst,
        const int ne00, const int ne01, const int ncols_dst,
        const int64_t s01, const int64_t s11_4, const int64_t sdd, cudaStream_t stream) {
    const int n8 = ne00 >> 3;
    const dim3 grid((unsigned int) (((int64_t) ne01 + 1) / 2), 1, 1);
    if (n8 >= 512 && ne01 <= 1024) {
        constexpr int KWARPS = 8;
        const dim3 block(KWARPS * 32, 1, 1);
        switch (ncols_dst) {
#define MMVF_F16_SM60_R2_CASE(N) \
            case N: \
                mul_mat_vec_f16_sm60_r2<N, KWARPS><<<grid, block, 0, stream>>>(src0, src1, dst, ne00, ne01, s01, s11_4, sdd); \
                break;
            MMVF_F16_SM60_R2_CASE(1) MMVF_F16_SM60_R2_CASE(2) MMVF_F16_SM60_R2_CASE(3) MMVF_F16_SM60_R2_CASE(4)
            MMVF_F16_SM60_R2_CASE(5) MMVF_F16_SM60_R2_CASE(6) MMVF_F16_SM60_R2_CASE(7) MMVF_F16_SM60_R2_CASE(8)
#undef MMVF_F16_SM60_R2_CASE
            default:
                GGML_ABORT("unsupported ncols_dst for sm_60 F16 mmvf: %d", ncols_dst);
        }
    } else {
        constexpr int KWARPS = 4;
        const dim3 block(KWARPS * 32, 1, 1);
        switch (ncols_dst) {
#define MMVF_F16_SM60_R2_CASE(N) \
            case N: \
                mul_mat_vec_f16_sm60_r2<N, KWARPS><<<grid, block, 0, stream>>>(src0, src1, dst, ne00, ne01, s01, s11_4, sdd); \
                break;
            MMVF_F16_SM60_R2_CASE(1) MMVF_F16_SM60_R2_CASE(2) MMVF_F16_SM60_R2_CASE(3) MMVF_F16_SM60_R2_CASE(4)
            MMVF_F16_SM60_R2_CASE(5) MMVF_F16_SM60_R2_CASE(6) MMVF_F16_SM60_R2_CASE(7) MMVF_F16_SM60_R2_CASE(8)
#undef MMVF_F16_SM60_R2_CASE
            default:
                GGML_ABORT("unsupported ncols_dst for sm_60 F16 mmvf: %d", ncols_dst);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float, typename T_dst = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    static_assert(std::is_same_v<T_dst, float> || (std::is_same_v<T_dst, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 dst needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    T_dst         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_bias_bf16 = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        if constexpr (!std::is_same_v<T_dst, float> && !is_multi_token_id) {
            // a BF16 result can have a BF16 bias (e.g. the residual), MUL_MAT_ID gets an F32 one
            use_bias_bf16 = use_bias && fusion.x_bias_type == GGML_TYPE_BF16;
            use_bias      = use_bias && !use_bias_bf16;
        }
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
                    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
                    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
#else
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
#endif
        } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            const T_y2 * y2 = (const T_y2 *) y;
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = mmvf_load_fp8x2(x, col2);
                [[maybe_unused]] float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst[tid*stride_col_dst + row] = 0.0f;
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }
        if (use_bias_bf16) {
            // a BF16 bias has the layout of dst
            const int64_t i_bias = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst + tid*stride_col_dst + row;
            value += ggml_cuda_cast<float>(static_cast<const nv_bfloat16 *>(fusion.x_bias)[i_bias]);
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = ggml_cuda_cast<T_dst>(value);

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_bias_bf16, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

#if !defined(GGML_USE_HIP)
// one warp per row at niter == 1; lane 0 replays mul_mat_vec_f's cross-warp reduction, so results are bitwise equal
template <int nw>
static __global__ void mul_mat_vec_f_bf16_warp_rows(
        const nv_bfloat16 * x_ptr, const float * y_ptr, const float * x_bias, float * dst_ptr,
        const int ncols2, const int nrows, const int stride_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the replayed butterfly assumes 32 lanes");
    static_assert(nw >= 2 && nw <= 8, "the replayed butterfly covers at most 8 warps");

    const nv_bfloat16 * GGML_CUDA_RESTRICT x   = x_ptr;
    const float       * GGML_CUDA_RESTRICT y   = y_ptr;
    float             * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int row  = blockIdx.x*(blockDim.x/warp_size) + threadIdx.x/warp_size;
    const int lane = threadIdx.x % warp_size;

    ggml_cuda_pdl_sync();
    if (row >= nrows) {
        return;
    }

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (x + int64_t(row)*stride_row);
    const float2       * y2 = (const float2 *) y;

    float sumw[nw];
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        float sumf = 0.0f;
        const int col2 = w*warp_size + lane;
        if (col2 < ncols2) {
            const nv_bfloat162 tmpx = x2[col2];
            const float2       tmpy = y2[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        sumw[w] = sumf;
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        sumw[w] = warp_reduce_sum<warp_size, true>(sumw[w]);
    }

    if (lane != 0) {
        return;
    }

    // replays warp_reduce_sum over mul_mat_vec_f's buf_iw: offsets 16 and 8 add the zero lanes (+ 0.0f keeps signed zeros equal), offsets 4, 2 and 1 combine the warp sums
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = ((j < nw ? sumw[j] : 0.0f) + 0.0f) + 0.0f;
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = v[j] + v[j ^ offset];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = t[j];
        }
    }

    float value = v[0];
    if (x_bias) {
        value += x_bias[row];
    }
    dst[row] = value;
}
#endif // !defined(GGML_USE_HIP)

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float,
    typename T_dst = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y, T_dst>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y, T_dst>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float, typename T_dst = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

#if !defined(GGML_USE_HIP)
    if constexpr (ncols_dst == 1 && !is_multi_token_id && std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float> &&
                  std::is_same_v<T_dst, float>) {
        // short BF16 rows (e.g. a vocab-wide projection of a small rank): one warp per row instead of a block-wide reduction through shared memory
        if (warp_size == 32 && !ids && niter_best == 1 && block_size_best > warp_size && nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                !fusion.gate && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale) {
            constexpr int rows_per_block = 8;
            const ggml_cuda_kernel_launch_params launch_params = {
                dim3((nrows + rows_per_block - 1) / rows_per_block, 1, 1), dim3(rows_per_block*warp_size, 1, 1), 0, stream};
            const float * x_bias = (const float *) fusion.x_bias;
            switch (block_size_best / warp_size) {
                case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<2>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<3>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<4>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<5>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<6>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<7>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<8>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                default: break;
            }
        }
    }
#endif // !defined(GGML_USE_HIP)

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y, typename T_dst>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// GP100 (sm_60) 16-byte coalesced multi-row BF16 x F32 -> F32 GEMV (ple_key, ple_value, index_q_proj).
// Streams 8 nv_bfloat16 weights per uint4 load across R rows simultaneously, reusing float4 activations in registers.
template <int ncols_dst, int nwarps, int R>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, (ncols_dst <= 4 ? 16 : 8)/nwarps)
mul_mat_vec_bf16_sm60(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_col_y, const int64_t stride_col_dst) {
    const int row0 = blockIdx.x*R;
    if (row0 >= nrows) {
        return;
    }
    const int lane     = threadIdx.x;
    const int tid      = lane + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;
    const int ncols8   = ncols >> 3;

    const nv_bfloat16 * xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ri = row0 + r < nrows ? row0 + r : nrows - 1;
        xr[r] = x + (size_t) ri*stride_row;
    }

    float sumf[R][ncols_dst] = {{0.0f}};

    for (int c8 = tid; c8 < ncols8; c8 += nthreads) {
        uint4 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = __ldg((const uint4 *) xr[r] + c8);
        }

        float wf[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wf[r][0] = __uint_as_float(wv[r].x << 16);
            wf[r][1] = __uint_as_float(wv[r].x & 0xffff0000u);
            wf[r][2] = __uint_as_float(wv[r].y << 16);
            wf[r][3] = __uint_as_float(wv[r].y & 0xffff0000u);
            wf[r][4] = __uint_as_float(wv[r].z << 16);
            wf[r][5] = __uint_as_float(wv[r].z & 0xffff0000u);
            wf[r][6] = __uint_as_float(wv[r].w << 16);
            wf[r][7] = __uint_as_float(wv[r].w & 0xffff0000u);
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * yp = (const float4 *) (y + (size_t) j*stride_col_y + (c8 << 3));
            const float4 y0 = __ldg(yp + 0);
            const float4 y1 = __ldg(yp + 1);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float acc = sumf[r][j];
                acc = fmaf(wf[r][0], y0.x, acc);
                acc = fmaf(wf[r][1], y0.y, acc);
                acc = fmaf(wf[r][2], y0.z, acc);
                acc = fmaf(wf[r][3], y0.w, acc);
                acc = fmaf(wf[r][4], y1.x, acc);
                acc = fmaf(wf[r][5], y1.y, acc);
                acc = fmaf(wf[r][6], y1.z, acc);
                acc = fmaf(wf[r][7], y1.w, acc);
                sumf[r][j] = acc;
            }
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v = warp_reduce_sum<WARP_SIZE>(sumf[r][j]);
                if (lane == r && row0 + r < nrows) {
                    dst[(size_t) j*stride_col_dst + row0 + r] = v;
                }
            }
        }
    } else {
        __shared__ float sh[nwarps][ncols_dst][R];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v = warp_reduce_sum<WARP_SIZE>(sumf[r][j]);
                if (lane == 0) {
                    sh[threadIdx.y][j][r] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y == 0 && lane < R && row0 + lane < nrows) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    v += sh[w][j][lane];
                }
                dst[(size_t) j*stride_col_dst + row0 + lane] = v;
            }
        }
    }
}

template <int ncols_dst>
static void launch_mul_mat_vec_bf16_sm60_n(
        const nv_bfloat16 * x, const float * y, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_col_y, const int64_t stride_col_dst,
        const int nsm, cudaStream_t stream) {
    constexpr int R     = ncols_dst == 1 ? 8 : 4; // R = 8 only where each converted weight is used once (STACK 0 margin)
    const int     ngrid = (nrows + R - 1)/R;
    const int     nc8   = ncols >> 3;
    const int     nw    = (nc8 >= 128 && ngrid < 4*nsm) ? 4 : ((nc8 >= 64 && ngrid < 12*nsm) ? 2 : 1);
    const dim3    grid(ngrid, 1, 1);
    switch (nw) {
        case 4:
            mul_mat_vec_bf16_sm60<ncols_dst, 4, R><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst);
            break;
        case 2:
            mul_mat_vec_bf16_sm60<ncols_dst, 2, R><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst);
            break;
        default:
            mul_mat_vec_bf16_sm60<ncols_dst, 1, R><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst);
            break;
    }
}

static void launch_mul_mat_vec_bf16_sm60(
        const nv_bfloat16 * x, const float * y, float * dst,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t stride_col_y, const int64_t stride_col_dst,
        const int ncols_dst, const int nsm, cudaStream_t stream) {
    switch (ncols_dst) {
        case 1: launch_mul_mat_vec_bf16_sm60_n<1>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 2: launch_mul_mat_vec_bf16_sm60_n<2>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 3: launch_mul_mat_vec_bf16_sm60_n<3>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 4: launch_mul_mat_vec_bf16_sm60_n<4>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 5: launch_mul_mat_vec_bf16_sm60_n<5>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 6: launch_mul_mat_vec_bf16_sm60_n<6>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 7: launch_mul_mat_vec_bf16_sm60_n<7>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        case 8: launch_mul_mat_vec_bf16_sm60_n<8>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, nsm, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y, typename T_dst>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr (std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float>) {
        static const bool sm60_bf16_en = getenv("GGML_CUDA_SM60_BF16_GEMV") == nullptr || atoi(getenv("GGML_CUDA_SM60_BF16_GEMV")) != 0;
        if (sm60_bf16_en && ids == nullptr &&
            fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
            fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
            nchannels_x == 1 && nchannels_y == 1 && nchannels_dst == 1 &&
            nsamples_x == 1 && nsamples_dst == 1 &&
            ncols >= 256 && ncols % 8 == 0 && nrows >= 1 &&
            ncols_dst >= 1 && ncols_dst <= 8 &&
            stride_row % 8 == 0 && stride_col_y % 4 == 0 &&
            ((uintptr_t) x) % 16 == 0 && ((uintptr_t) y) % 16 == 0) {
            const int dev = ggml_cuda_get_device();
            const int cc  = ggml_cuda_info().devices[dev].cc;
            if constexpr (std::is_same_v<T_dst, float>) {
                if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A) {
                    launch_mul_mat_vec_bf16_sm60(
                        x, y, dst, (int) ncols, (int) nrows, stride_row, stride_col_y, stride_col_dst,
                        (int) ncols_dst, ggml_cuda_info().devices[dev].nsm, stream);
                    return;
                }
            }
        }
    }

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 and a BF16 dst only for BF16 and FP8 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32 ||
                       ( dst->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = fast_fp16_available(cc) && !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // BF16 and FP8 weights: an F32 or a BF16 src1, an F32 or a BF16 dst
    const auto launch_bf16_fp8 = [&](const auto * src0_d) {
        const auto launch = [&](const auto * y, auto * d) {
            mul_mat_vec_f_cuda(src0_d, y, ids_d, fusion_local, d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        };
        if (src1->type == GGML_TYPE_BF16) {
            if (dst->type == GGML_TYPE_BF16) {
                launch((const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data);
            } else {
                launch((const nv_bfloat16 *) src1->data, (float *) dst->data);
            }
        } else {
            if (dst->type == GGML_TYPE_BF16) {
                launch((const float *) src1->data, (nv_bfloat16 *) dst->data);
            } else {
                launch((const float *) src1->data, (float *) dst->data);
            }
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32: {
            if (!fusion && !ids &&
                    mmvf_f32_sm60_env_enabled() &&
                    GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
                    src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                    ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                    ne00 >= 256 && ne00 % 4 == 0 && ne00 <= INT_MAX && ne10 == ne00 &&
                    ne01 >= 64 && ne01 <= INT_MAX &&
                    ne11 >= 1 && ne11 <= MMVF_MAX_BATCH_SIZE &&
                    dst->ne[0] == ne01 && dst->ne[1] == ne11 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
                    src1->nb[0] == sizeof(float) && (src1->nb[1] % 16 == 0) &&
                    (((uintptr_t) src0->data) % 16 == 0) && (((uintptr_t) src1->data) % 16 == 0)) {
                mul_mat_vec_f32_sm60_launch(
                    (const float *) src0->data, src1_d, dst_d,
                    (int) ne00, (int) ne01, (int) ne11,
                    s01, s11 / 4, s1, ctx.stream());
                return;
            }
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            if (!fusion && !ids &&
                    mmvf_f32_sm60_tune_enabled() &&
                    GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
                    src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                    ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                    ne00 >= 256 && ne00 % 8 == 0 && ne00 <= INT_MAX && ne10 == ne00 &&
                    ne01 >= 64 && ne01 <= INT_MAX &&
                    ne11 >= 1 && ne11 <= MMVF_MAX_BATCH_SIZE &&
                    dst->ne[0] == ne01 && dst->ne[1] == ne11 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
                    src1->nb[0] == sizeof(float) && (src0->nb[1] % 16 == 0) && (src1->nb[1] % 16 == 0) &&
                    (((uintptr_t) src0->data) % 16 == 0) && (((uintptr_t) src1->data) % 16 == 0)) {
                mul_mat_vec_f16_sm60_launch(
                    (const half *) src0->data, src1_d, dst_d,
                    (int) ne00, (int) ne01, (int) ne11,
                    s01, s11 / 4, s1, ctx.stream());
                return;
            }
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            launch_bf16_fp8((const nv_bfloat16 *) src0->data);
        } break;
        case GGML_TYPE_F8_E4M3: {
            launch_bf16_fp8((const ggml_fp8_e4m3_t *) src0->data);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, ggml_type type_dst, int cc, int warp_size, int64_t ne11,
        bool mul_mat_id, int64_t nchannels_y) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 and writes a BF16 dst only for BF16 and FP8 weights
    if ((type_src1 == GGML_TYPE_BF16 || type_dst == GGML_TYPE_BF16) && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
    const bool src0_mmf   = src0_small && ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false);

    // MMF uses 32 rows per block, so a matrix with few rows leaves most SMs idle: with a long K, MMVF (one block per row) is faster at small batch sizes while rows x batch is small relative to the SM count
    // F32 only when src0 and src1 are 2D, because the budget does not count channels
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && src0_mmf && src0_ne[0] >= 1024 &&
            (type_src0 == GGML_TYPE_BF16 || (type_src0 == GGML_TYPE_F32 && src0_ne[2]*src0_ne[3] == 1 && nchannels_y == 1))) {
        const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
        const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        // F32 MMF runs as TF32 at half the BF16 MMA rate, so F32 keeps the 8-column limit below cc 12.0 too (measured on an RTX 3090 Ti)
        const int64_t max_ncols = (blackwell || type_src0 == GGML_TYPE_F32) ? MMVF_MAX_BATCH_SIZE : 5;
        const int64_t max_k     = blackwell ? 6144 : 4096;
        if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
            return true;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (mmvf_f32_sm60_env_enabled() &&
                        cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
                        type_src1 == GGML_TYPE_F32 && type_dst == GGML_TYPE_F32 &&
                        src0_ne[0] >= 256 && src0_ne[0] % 4 == 0 && src0_ne[1] >= 64 &&
                        src0_ne[2] == 1 && src0_ne[3] == 1 && nchannels_y == 1 &&
                        ne11 >= 1 && ne11 <= MMVF_MAX_BATCH_SIZE &&
                        ggml_is_contiguous(src0) && ggml_cuda_is_aligned(src0, 16)) {
                    return true;
                }
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !src0_mmf) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !src0_mmf) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}

// A few output rows over a long row (Qwen3.8's hyper-connection inject, BF16 [10240, 4], 96 per decode step): the
// one-block-per-row kernel above runs 4 blocks on 56 SMs, ~13 us of latency for 40 KB of weights. Here every block
// takes a K-slice of all rows and columns and writes its partial sums; a second kernel adds the slices in order, so the
// result does not depend on the block schedule.
#define MMVF_SKINNY_THREADS 128
#define MMVF_SKINNY_K       (2*MMVF_SKINNY_THREADS) // per block: one pair of values per thread

static __device__ __forceinline__ float2 mmvf_skinny_load2(const float * x)         { return *(const float2 *) x; }
static __device__ __forceinline__ float2 mmvf_skinny_load2(const half * x)          { return __half22float2(*(const half2 *) x); }
static __device__ __forceinline__ float2 mmvf_skinny_load2(const nv_bfloat16 * x)   {
    const uint32_t u = *(const uint32_t *) x;
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

template <typename T, int R, int C>
static __global__ void __launch_bounds__(MMVF_SKINNY_THREADS)
mul_mat_vec_f_skinny_part(const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ part,
                          const int ncols, const int64_t stride_row, const int64_t stride_col_y) {
    const int k = blockIdx.x*MMVF_SKINNY_K + 2*threadIdx.x;
    float acc[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    if (k < ncols) {
        float2 yv[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            yv[c] = *(const float2 *) (y + c*stride_col_y + k);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 xv = mmvf_skinny_load2(x + r*stride_row + k);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                acc[r][c] = fmaf(xv.x, yv[c].x, fmaf(xv.y, yv[c].y, acc[r][c]));
            }
        }
    }
    __shared__ float sh[MMVF_SKINNY_THREADS/WARP_SIZE][R*C];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float v = warp_reduce_sum<WARP_SIZE>(acc[r][c]);
            if (lane == 0) {
                sh[warp][r*C + c] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < R*C) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < MMVF_SKINNY_THREADS/WARP_SIZE; ++w) {
            s += sh[w][threadIdx.x];
        }
        part[(int64_t) blockIdx.x*R*C + threadIdx.x] = s;
    }
}

// dst[c*stride_col_dst + r] = sum over the blocks of part[b][r*C + c], in block order
static __global__ void mul_mat_vec_f_skinny_sum(const float * __restrict__ part, float * __restrict__ dst, const int nblocks,
                                                const int R, const int C, const int64_t stride_col_dst) {
    const int i = threadIdx.x;
    if (i >= R*C) {
        return;
    }
    float s = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        s += part[(int64_t) b*R*C + i];
    }
    dst[(i % C)*stride_col_dst + i / C] = s;
}

bool ggml_cuda_mul_mat_vec_f_skinny_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // off by default: no measurable gain in the model (x15, 1K step_bench x 20 alternating: 20.02 / 19.84 ms/step on vs
    // 19.64 / 20.38 off; test-backend-ops perf 9.3 vs 8.7 us at n = 3, two launches against one)
    static const bool on = getenv("GGML_CUDA_MMVF_SKINNY") != nullptr && atoi(getenv("GGML_CUDA_MMVF_SKINNY")) != 0;
    if (!on) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t R = src0->ne[1];
    const int64_t C = src1->ne[1];
    return (R == 4 || R == 8) && C >= 1 && C <= 4 && src0->ne[0] >= 2048 && src0->ne[0] % 2 == 0 &&
           src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ggml_nrows(src0) == R && ggml_nrows(src1) == C && ggml_nrows(dst) == C && dst->ne[0] == R &&
           src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
           src0->nb[1] % (2*ggml_type_size(src0->type)) == 0 && src1->nb[1] % (2*sizeof(float)) == 0 &&
           (uintptr_t) src0->data % (2*ggml_type_size(src0->type)) == 0 && (uintptr_t) src1->data % (2*sizeof(float)) == 0;
}

template <typename T, int R>
static void mul_mat_vec_f_skinny_launch(const T * x, const float * y, float * part, const int ncols, const int64_t stride_row,
                                        const int64_t stride_col_y, const int C, const int nblocks, cudaStream_t stream) {
    switch (C) {
        case 1: mul_mat_vec_f_skinny_part<T, R, 1><<<nblocks, MMVF_SKINNY_THREADS, 0, stream>>>(x, y, part, ncols, stride_row, stride_col_y); break;
        case 2: mul_mat_vec_f_skinny_part<T, R, 2><<<nblocks, MMVF_SKINNY_THREADS, 0, stream>>>(x, y, part, ncols, stride_row, stride_col_y); break;
        case 3: mul_mat_vec_f_skinny_part<T, R, 3><<<nblocks, MMVF_SKINNY_THREADS, 0, stream>>>(x, y, part, ncols, stride_row, stride_col_y); break;
        case 4: mul_mat_vec_f_skinny_part<T, R, 4><<<nblocks, MMVF_SKINNY_THREADS, 0, stream>>>(x, y, part, ncols, stride_row, stride_col_y); break;
        default: GGML_ABORT("fatal error");
    }
}

template <typename T>
static void mul_mat_vec_f_skinny_type(const T * x, const float * y, float * part, const int ncols, const int64_t stride_row,
                                      const int64_t stride_col_y, const int R, const int C, const int nblocks, cudaStream_t stream) {
    if (R == 4) {
        mul_mat_vec_f_skinny_launch<T, 4>(x, y, part, ncols, stride_row, stride_col_y, C, nblocks, stream);
    } else {
        mul_mat_vec_f_skinny_launch<T, 8>(x, y, part, ncols, stride_row, stride_col_y, C, nblocks, stream);
    }
}

void ggml_cuda_mul_mat_vec_f_skinny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int     R       = (int) src0->ne[1];
    const int     C       = (int) src1->ne[1];
    const int     ncols   = (int) src0->ne[0];
    const int     nblocks = (ncols + MMVF_SKINNY_K - 1) / MMVF_SKINNY_K;
    const int64_t stride_row   = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t stride_col_y = src1->nb[1] / sizeof(float);
    cudaStream_t  stream  = ctx.stream();

    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) nblocks*R*C);
    switch (src0->type) {
        case GGML_TYPE_BF16:
            mul_mat_vec_f_skinny_type((const nv_bfloat16 *) src0->data, (const float *) src1->data, part.get(), ncols, stride_row, stride_col_y, R, C, nblocks, stream);
            break;
        case GGML_TYPE_F16:
            mul_mat_vec_f_skinny_type((const half *) src0->data, (const float *) src1->data, part.get(), ncols, stride_row, stride_col_y, R, C, nblocks, stream);
            break;
        default:
            mul_mat_vec_f_skinny_type((const float *) src0->data, (const float *) src1->data, part.get(), ncols, stride_row, stride_col_y, R, C, nblocks, stream);
            break;
    }
    mul_mat_vec_f_skinny_sum<<<1, 32, 0, stream>>>(part.get(), (float *) dst->data, nblocks, R, C, dst->nb[1] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}
