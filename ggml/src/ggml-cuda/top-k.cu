#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "lightning-indexer.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered_bits(uint32_t bits) {
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    return top_k_float_to_ordered_bits(__float_as_uint(value));
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if constexpr (BLOCK_SIZE == 256 && NBINS == 256) {
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        if constexpr (warp_size == 32) {
            constexpr int nwarps = BLOCK_SIZE / 32;
            __shared__ int warp_sums[nwarps];
            __shared__ int s_rank;
            const int lane = tid & 31;
            const int warp = tid >> 5;
            if (tid == 0) {
                s_rank = states[row].rank;
            }
            __syncthreads();
            const int rank = s_rank;
            const int rbin = NBINS - 1 - tid;
            const int v = histogram[rbin];
            int scan = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) {
                    scan += n;
                }
            }
            if (lane == 31) {
                warp_sums[warp] = scan;
            }
            __syncthreads();
            int w_off = 0;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                if (w < warp) {
                    w_off += warp_sums[w];
                }
            }
            const int incl = scan + w_off;
            const int excl = incl - v;
            if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
                top_k_radix_state state = states[row];
                state.rank = rank - excl;
                state.prefix |= (uint32_t) rbin << shift;
                state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
                states[row] = state;
            }
            return;
        }
    }
    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_gt[nwarps];
    __shared__ int warp_ties[nwarps];
    __shared__ int s_gt_base;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int my_gt = 0;
    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            my_gt++;
        } else if (key == threshold) {
            nties++;
        }
    }
    my_gt = warp_reduce_sum<warp_size>(my_gt);
    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_gt[warp] = my_gt;
        warp_ties[warp] = nties;
    }
    __syncthreads();

    int gt_total = 0;
    int warp_gt_off = 0;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        if (w < warp) {
            warp_gt_off += warp_gt[w];
        }
        gt_total += warp_gt[w];
    }
    if (gt_total > 0) {
        if (threadIdx.x == 0) {
            s_gt_base = atomicAdd(&state->greater_count, gt_total);
        }
        __syncthreads();
        if (warp_gt[warp] > 0) {
            int gt_pos = s_gt_base + warp_gt_off;
            for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
                const int64_t col   = tile + lane;
                const bool    is_gt = col < warp_end && top_k_float_to_ordered(row_src[col]) > threshold;
                const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
                if (is_gt) {
                    const int pos = gt_pos + ggml_cuda_popc(gt_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
                    row_dst[pos] = col;
                }
                gt_pos += ggml_cuda_popc(gt_mask);
            }
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// Single-block-per-row fused radix top-k (0 global atomics, 0 pool allocs, exact ascending tie order).
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_1blk_per_row(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE == 256 && NBINS == 256 && warp_size == 32, "1blk assumes 256 threads / 256 bins / 32-lane warp");

    __shared__ int histogram[NBINS];
    __shared__ int warp_sums[nwarps];
    __shared__ int warp_gt[nwarps];
    __shared__ int warp_tie[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_rank;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;

    if (tid == 0) {
        s_prefix = 0;
        s_prefix_mask = 0;
        s_rank = k;
    }

    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        histogram[tid] = 0;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t prefix_mask = s_prefix_mask;
        const int rank = s_rank;

        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        const int rbin = NBINS - 1 - tid;
        const int v = histogram[rbin];
        int scan = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) {
                scan += n;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = scan;
        }
        __syncthreads();

        int w_off = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            if (w < warp) {
                w_off += warp_sums[w];
            }
        }
        const int incl = scan + w_off;
        const int excl = incl - v;
        if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
            s_rank = rank - excl;
            s_prefix = prefix | ((uint32_t) rbin << shift);
            s_prefix_mask = prefix_mask | ((uint32_t) (NBINS - 1) << shift);
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int gt_target = k - s_rank;
    int gt_pos = 0;
    int tie_pos = gt_target;

    for (int tile = 0; tile < ncols; tile += BLOCK_SIZE) {
        const int col = tile + tid;
        const bool valid = col < ncols;
        const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
        const bool is_gt  = valid && (gt_pos < gt_target) && (key > threshold);
        const bool is_tie = valid && (tie_pos < k) && (key == threshold);

        const ggml_cuda_thread_mask_t gt_mask  = ggml_cuda_ballot(is_gt);
        const ggml_cuda_thread_mask_t tie_mask = ggml_cuda_ballot(is_tie);
        if (lane == 0) {
            warp_gt[warp]  = ggml_cuda_popc(gt_mask);
            warp_tie[warp] = ggml_cuda_popc(tie_mask);
        }
        __syncthreads();

        int gt_base = gt_pos;
        int tile_gt = 0;
        int tie_base = tie_pos;
        int tile_tie = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            if (w < warp) {
                gt_base += warp_gt[w];
                tie_base += warp_tie[w];
            }
            tile_gt += warp_gt[w];
            tile_tie += warp_tie[w];
        }
        if (is_gt) {
            const int pos = gt_base + ggml_cuda_popc(gt_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            row_dst[pos] = col;
        }
        if (is_tie) {
            const int pos = tie_base + ggml_cuda_popc(tie_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            if (pos < k) {
                row_dst[pos] = col;
            }
        }
        gt_pos += tile_gt;
        tie_pos += tile_tie;
        if (gt_pos >= gt_target && tie_pos >= k) {
            return;
        }
        __syncthreads();
    }
}

static bool top_k_1blk_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_1BLK") == nullptr || atoi(getenv("GGML_CUDA_TOPK_1BLK")) != 0;
    return enabled;
}

static bool top_k_sm60_fast11_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_FAST11") == nullptr || atoi(getenv("GGML_CUDA_TOPK_SM60_FAST11")) != 0;
    return enabled;
}

static bool top_k_sm60_fast12_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_FAST12") == nullptr || atoi(getenv("GGML_CUDA_TOPK_SM60_FAST12")) != 0;
    return enabled;
}

static bool top_k_sm60_decode_12b_mcta_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_DECODE_12B_MCTA") == nullptr || atoi(getenv("GGML_CUDA_TOPK_SM60_DECODE_12B_MCTA")) != 0;
    return enabled;
}

static bool top_k_sm60_decode_mcta_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_DECODE_MCTA") != nullptr && atoi(getenv("GGML_CUDA_TOPK_SM60_DECODE_MCTA")) != 0;
    return enabled;
}

static bool top_k_sm60_decode_fast12_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_DECODE_FAST12") == nullptr || atoi(getenv("GGML_CUDA_TOPK_SM60_DECODE_FAST12")) != 0;
    return enabled;
}

static bool top_k_sm60_kv_clamp_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_KV_CLAMP") == nullptr || atoi(getenv("GGML_CUDA_TOPK_SM60_KV_CLAMP")) != 0;
    return enabled;
}

static bool top_k_sm60_smallk_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_SM60_SMALLK") != nullptr && atoi(getenv("GGML_CUDA_TOPK_SM60_SMALLK")) != 0;
    return enabled;
}

static __global__ void top_k_iota_sm60(int * __restrict__ dst, int k, int64_t dst_row_stride) {
    const int64_t row = blockIdx.x;
    int * row_dst = dst + (size_t) row * dst_row_stride;
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        row_dst[j] = j;
    }
}

// 2-pass 11-bit SMEM-compacting top-k for Pascal sm_60 (ncols in [2048, 65536], k >= 256).
// Skips -INF entries in Pass 1 (2048-bin histogram, 8 KB SMEM) and compacts pivot-bin items into
// 1024-entry SMEM (8 KB) when count(b_piv) <= 1024, falling back inside the same CTA for
// +INF/NaN rows or degenerate pivot bins (> 1024 items). Exact ascending tie order.
static __global__ void __launch_bounds__(256, 3)
top_k_radix_11bit_smem_sm60(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int ncols_scan,
        int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS11    = 2048;
    constexpr int NBINS8     = 256;
    constexpr int PIV_CAP    = 1024;
    constexpr int NWARPS     = 8;

    __shared__ int      hist[NBINS11];     // 8 KB
    __shared__ uint32_t piv_ord[PIV_CAP];  // 4 KB
    __shared__ int32_t  piv_col[PIV_CAP];  // 4 KB
    __shared__ int      warp_sums[NWARPS];
    __shared__ int      warp_gt[NWARPS];
    __shared__ int      warp_tie[NWARPS];
    __shared__ int      s_total_finite;
    __shared__ int      s_b_piv;
    __shared__ int      s_gt_count;
    __shared__ int      s_piv_count;
    __shared__ int      s_out_gt;
    __shared__ int      s_piv_write;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;
    __shared__ int      s_ties_total;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;
    const bool    vec4_ok = ((ncols_scan & 3) == 0) && (((uintptr_t) row_src & 15) == 0);

    // Pass 1: zero 11-bit histogram and scan row skipping -INF
#pragma unroll
    for (int i = 0; i < NBINS11 / BLOCK_SIZE; ++i) {
        hist[tid + i * BLOCK_SIZE] = 0;
    }
    __syncthreads();

    int local_special = 0;
    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const int ncols4 = ncols_scan >> 2;
        for (int c4 = tid; c4 < ncols4; c4 += BLOCK_SIZE) {
            const float4 v = row_v4[c4];
            const uint32_t b0 = __float_as_uint(v.x);
            const uint32_t b1 = __float_as_uint(v.y);
            const uint32_t b2 = __float_as_uint(v.z);
            const uint32_t b3 = __float_as_uint(v.w);
            if ((b0 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b0) >> 21], 1);
            } else if (b0 != 0xFF800000u) {
                local_special = 1;
            }
            if ((b1 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b1) >> 21], 1);
            } else if (b1 != 0xFF800000u) {
                local_special = 1;
            }
            if ((b2 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b2) >> 21], 1);
            } else if (b2 != 0xFF800000u) {
                local_special = 1;
            }
            if ((b3 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b3) >> 21], 1);
            } else if (b3 != 0xFF800000u) {
                local_special = 1;
            }
        }
    } else {
        for (int col = tid; col < ncols_scan; col += BLOCK_SIZE) {
            const uint32_t b = __float_as_uint(row_src[col]);
            if ((b & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b) >> 21], 1);
            } else if (b != 0xFF800000u) {
                local_special = 1;
            }
        }
    }
    // Rare fallback if +INF or NaN appears in the row: exact 4-pass 8-bit radix
    if (__syncthreads_or(local_special)) {
        if (tid == 0) {
            s_prefix      = 0;
            s_prefix_mask = 0;
            s_rank        = k;
        }
        __syncthreads();
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            __syncthreads();
            const uint32_t prefix      = s_prefix;
            const uint32_t prefix_mask = s_prefix_mask;
            const int      rank        = s_rank;
            for (int col = tid; col < ncols_scan; col += BLOCK_SIZE) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
                }
            }
            __syncthreads();
            const int rbin = NBINS8 - 1 - tid;
            const int v = hist[rbin];
            int scan = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) {
                    scan += n;
                }
            }
            if (lane == 31) {
                warp_sums[warp] = scan;
            }
            __syncthreads();
            int w_off = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    w_off += warp_sums[w];
                }
            }
            const int incl = scan + w_off;
            const int excl = incl - v;
            if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
                s_rank        = rank - excl;
                s_prefix      = prefix | ((uint32_t) rbin << shift);
                s_prefix_mask = prefix_mask | (0xFFu << shift);
            }
            __syncthreads();
        }
        const uint32_t threshold = s_prefix;
        const int gt_target = k - s_rank;
        int gt_pos  = 0;
        int tie_pos = gt_target;
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
            const bool is_gt  = valid && (gt_pos < gt_target) && (key > threshold);
            const bool is_tie = valid && (tie_pos < k) && (key == threshold);
            const uint32_t gt_mask  = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
            if (lane == 0) {
                warp_gt[warp]  = __popc(gt_mask);
                warp_tie[warp] = __popc(tie_mask);
            }
            __syncthreads();
            int gt_base  = gt_pos;
            int tile_gt  = 0;
            int tie_base = tie_pos;
            int tile_tie = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    gt_base  += warp_gt[w];
                    tie_base += warp_tie[w];
                }
                tile_gt  += warp_gt[w];
                tile_tie += warp_tie[w];
            }
            if (is_gt) {
                row_dst[gt_base + __popc(gt_mask & lane_lt_mask)] = col;
            }
            if (is_tie) {
                const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            gt_pos  += tile_gt;
            tie_pos += tile_tie;
            if (gt_pos >= gt_target && tie_pos >= k) {
                return;
            }
            __syncthreads();
        }
        return;
    }

    // Reverse prefix sum of 2048-bin histogram (8 bins per thread, high -> low)
    const int rbase = tid * 8;
    int tsum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        tsum += hist[NBINS11 - 1 - (rbase + j)];
    }
    int w_scan = tsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, w_scan, off);
        if (lane >= off) {
            w_scan += n;
        }
    }
    if (lane == 31) {
        warp_sums[warp] = w_scan;
    }
    __syncthreads();

    int w_off = 0;
    int total_finite = 0;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        if (w < warp) {
            w_off += warp_sums[w];
        }
        total_finite += warp_sums[w];
    }
    if (tid == 0) {
        s_total_finite = total_finite;
    }
    const int t_incl = w_off + w_scan;
    const int t_excl = t_incl - tsum;
    if (t_excl < k && t_incl >= k) {
        int cur = t_excl;
        for (int j = 0; j < 8; ++j) {
            const int bin = NBINS11 - 1 - (rbase + j);
            const int c = hist[bin];
            if (cur < k && cur + c >= k) {
                s_b_piv     = bin;
                s_gt_count  = cur;
                s_piv_count = c;
                break;
            }
            cur += c;
        }
    }
    __syncthreads();

    const int n_finite = s_total_finite;

    // Fast 1-pass emit when n_finite <= k (no +INF/NaN present): all finite + first (k - n_finite) -INF indices
    if (n_finite <= k) {
        int fin_pos = 0;
        int inf_pos = n_finite;
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0x7F800000u;
            const bool is_fin = valid && (fin_pos < n_finite) && ((b & 0x7F800000u) != 0x7F800000u);
            const bool is_inf = valid && (inf_pos < k) && (b == 0xFF800000u);
            const uint32_t fin_mask = __ballot_sync(0xffffffffu, is_fin);
            const uint32_t inf_mask = __ballot_sync(0xffffffffu, is_inf);
            if (lane == 0) {
                warp_gt[warp]  = __popc(fin_mask);
                warp_tie[warp] = __popc(inf_mask);
            }
            __syncthreads();
            int fin_base = fin_pos;
            int tile_fin = 0;
            int inf_base = inf_pos;
            int tile_inf = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    fin_base += warp_gt[w];
                    inf_base += warp_tie[w];
                }
                tile_fin += warp_gt[w];
                tile_inf += warp_tie[w];
            }
            if (is_fin) {
                row_dst[fin_base + __popc(fin_mask & lane_lt_mask)] = col;
            }
            if (is_inf) {
                const int pos = inf_base + __popc(inf_mask & lane_lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            fin_pos += tile_fin;
            inf_pos += tile_inf;
            if (fin_pos >= n_finite && inf_pos >= k) {
                return;
            }
            __syncthreads();
        }
        return;
    }

    const int b_piv     = s_b_piv;
    const int gt_target = s_gt_count;
    const int piv_count = s_piv_count;
    const int need      = k - gt_target;

    if (tid == 0) {
        s_out_gt    = 0;
        s_piv_write = 0;
    }
    __syncthreads();

    // Exact boundary: emit all finite items with bin >= b_piv directly in Pass 2
    if (piv_count == need) {
        if (vec4_ok) {
            const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
            const int ncols4 = ncols_scan >> 2;
            for (int base4 = 0; base4 < ncols4; base4 += BLOCK_SIZE) {
                const int c4 = base4 + tid;
                const bool valid = c4 < ncols4;
                float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                if (valid) {
                    v = row_v4[c4];
                }
                const uint32_t bs[4] = {
                    __float_as_uint(v.x), __float_as_uint(v.y),
                    __float_as_uint(v.z), __float_as_uint(v.w)
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b = bs[j];
                    const bool is_sel = valid && ((b & 0x7F800000u) != 0x7F800000u) &&
                                        ((int) (top_k_float_to_ordered_bits(b) >> 21) >= b_piv);
                    const uint32_t m = __ballot_sync(0xffffffffu, is_sel);
                    if (m) {
                        int base = 0;
                        if (lane == 0) {
                            base = atomicAdd(&s_out_gt, __popc(m));
                        }
                        base = __shfl_sync(0xffffffffu, base, 0);
                        if (is_sel) {
                            row_dst[base + __popc(m & lane_lt_mask)] = (c4 << 2) + j;
                        }
                    }
                }
            }
        } else {
            for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
                const int col = tile + tid;
                const bool valid = col < ncols_scan;
                const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
                const bool is_sel = valid && ((b & 0x7F800000u) != 0x7F800000u) &&
                                    ((int) (top_k_float_to_ordered_bits(b) >> 21) >= b_piv);
                const uint32_t m = __ballot_sync(0xffffffffu, is_sel);
                if (m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_out_gt, __popc(m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_sel) {
                        row_dst[base + __popc(m & lane_lt_mask)] = col;
                    }
                }
            }
        }
        return;
    }

    // Pass 2: emit bin > b_piv directly to dst; compact bin == b_piv into SMEM when piv_count <= PIV_CAP
    const bool compact_piv = (piv_count <= PIV_CAP);
    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const int ncols4 = ncols_scan >> 2;
        for (int base4 = 0; base4 < ncols4; base4 += BLOCK_SIZE) {
            const int c4 = base4 + tid;
            const bool valid = c4 < ncols4;
            float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            if (valid) {
                v = row_v4[c4];
            }
            const uint32_t bs[4] = {
                __float_as_uint(v.x), __float_as_uint(v.y),
                __float_as_uint(v.z), __float_as_uint(v.w)
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b = bs[j];
                const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
                const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
                const int bin = fin ? (int) (key >> 21) : -1;
                const bool is_gt  = fin && (bin > b_piv);
                const bool is_piv = compact_piv && fin && (bin == b_piv);
                const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
                if (gt_m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_out_gt, __popc(gt_m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_gt) {
                        row_dst[base + __popc(gt_m & lane_lt_mask)] = (c4 << 2) + j;
                    }
                }
                if (compact_piv) {
                    const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                    if (pv_m) {
                        int base = 0;
                        if (lane == 0) {
                            base = atomicAdd(&s_piv_write, __popc(pv_m));
                        }
                        base = __shfl_sync(0xffffffffu, base, 0);
                        if (is_piv) {
                            const int idx = base + __popc(pv_m & lane_lt_mask);
                            piv_ord[idx] = key;
                            piv_col[idx] = (c4 << 2) + j;
                        }
                    }
                }
            }
        }
    } else {
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
            const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
            const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
            const int bin = fin ? (int) (key >> 21) : -1;
            const bool is_gt  = fin && (bin > b_piv);
            const bool is_piv = compact_piv && fin && (bin == b_piv);
            const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
            if (gt_m) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_out_gt, __popc(gt_m));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    row_dst[base + __popc(gt_m & lane_lt_mask)] = col;
                }
            }
            if (compact_piv) {
                const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                if (pv_m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_piv_write, __popc(pv_m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_piv) {
                        const int idx = base + __popc(pv_m & lane_lt_mask);
                        piv_ord[idx] = key;
                        piv_col[idx] = col;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_prefix      = (uint32_t) b_piv << 21;
        s_prefix_mask = 0xFFE00000u;
        s_rank        = need;
        s_out_gt      = gt_target;
        s_ties_total  = 0;
    }
    __syncthreads();

    // Finish remaining 21 bits: shift = 13 (8b), 5 (8b), 0 (5b)
    if (compact_piv) {
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 13 : ((pass == 1) ? 5 : 0);
            const uint32_t bmask = (pass == 2) ? 0x1Fu : 0xFFu;
            hist[tid] = 0;
            __syncthreads();

            const uint32_t prefix      = s_prefix;
            const uint32_t prefix_mask = s_prefix_mask;
            const int      rank        = s_rank;
            for (int idx = tid; idx < piv_count; idx += BLOCK_SIZE) {
                const uint32_t key = piv_ord[idx];
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & bmask], 1);
                }
            }
            __syncthreads();

            const int rbin = NBINS8 - 1 - tid;
            const int v = hist[rbin];
            int scan = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) {
                    scan += n;
                }
            }
            if (lane == 31) {
                warp_sums[warp] = scan;
            }
            __syncthreads();
            int w_off = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    w_off += warp_sums[w];
                }
            }
            const int incl = scan + w_off;
            const int excl = incl - v;
            if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
                s_rank        = rank - excl;
                s_prefix      = prefix | ((uint32_t) rbin << shift);
                s_prefix_mask = prefix_mask | (bmask << shift);
            }
            __syncthreads();
        }

        const uint32_t threshold = s_prefix;
        const int ties_need = s_rank;
        const int sub_gt_target = need - ties_need;

        int my_ties = 0;
        for (int idx = tid; idx < piv_count; idx += BLOCK_SIZE) {
            if (piv_ord[idx] == threshold) {
                ++my_ties;
            }
        }
        my_ties = warp_reduce_sum<32>(my_ties);
        if (lane == 0) {
            warp_tie[warp] = my_ties;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                tot += warp_tie[w];
            }
            s_ties_total = tot;
        }
        __syncthreads();

        const bool emit_ties_direct = (s_ties_total == ties_need);
        if (tid == 0) {
            s_out_gt    = gt_target;
            s_piv_write = gt_target + sub_gt_target;
        }
        __syncthreads();

        for (int base_i = 0; base_i < piv_count; base_i += BLOCK_SIZE) {
            const int idx = base_i + tid;
            const bool valid = idx < piv_count;
            const uint32_t key = valid ? piv_ord[idx] : 0u;
            const bool is_gt  = valid && (key > threshold);
            const bool is_tie = emit_ties_direct && valid && (key == threshold);
            const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
            if (gt_m) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_out_gt, __popc(gt_m));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    row_dst[base + __popc(gt_m & lane_lt_mask)] = piv_col[idx];
                }
            }
            if (emit_ties_direct) {
                const uint32_t tie_m = __ballot_sync(0xffffffffu, is_tie);
                if (tie_m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_piv_write, __popc(tie_m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_tie) {
                        row_dst[base + __popc(tie_m & lane_lt_mask)] = piv_col[idx];
                    }
                }
            }
        }
        if (emit_ties_direct) {
            return;
        }

        // Exact lowest-column tie-breaking scan when ties straddle rank k
        int tie_pos = gt_target + sub_gt_target;
        for (int tile = 0; tile < ncols_scan && tie_pos < k; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
            const bool is_tie = valid && ((b & 0x7F800000u) != 0x7F800000u) &&
                                (top_k_float_to_ordered_bits(b) == threshold);
            const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
            if (lane == 0) {
                warp_tie[warp] = __popc(tie_mask);
            }
            __syncthreads();
            int tie_base = tie_pos;
            int tile_tie = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    tie_base += warp_tie[w];
                }
                tile_tie += warp_tie[w];
            }
            if (is_tie) {
                const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            tie_pos += tile_tie;
            __syncthreads();
        }
        return;
    }

    // Degenerate pivot bin (piv_count > PIV_CAP): finish remaining 21 bits in global memory (exact ascending ties)
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = (pass == 0) ? 13 : ((pass == 1) ? 5 : 0);
        const uint32_t bmask = (pass == 2) ? 0x1Fu : 0xFFu;
        hist[tid] = 0;
        __syncthreads();

        const uint32_t prefix      = s_prefix;
        const uint32_t prefix_mask = s_prefix_mask;
        const int      rank        = s_rank;
        for (int col = tid; col < ncols_scan; col += BLOCK_SIZE) {
            const uint32_t b = __float_as_uint(row_src[col]);
            if ((b & 0x7F800000u) != 0x7F800000u) {
                const uint32_t key = top_k_float_to_ordered_bits(b);
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & bmask], 1);
                }
            }
        }
        __syncthreads();

        const int rbin = NBINS8 - 1 - tid;
        const int v = hist[rbin];
        int scan = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) {
                scan += n;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = scan;
        }
        __syncthreads();
        int w_off = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                w_off += warp_sums[w];
            }
        }
        const int incl = scan + w_off;
        const int excl = incl - v;
        if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
            s_rank        = rank - excl;
            s_prefix      = prefix | ((uint32_t) rbin << shift);
            s_prefix_mask = prefix_mask | (bmask << shift);
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int sub_gt_target = need - s_rank;
    const int sub_gt_end = gt_target + sub_gt_target;
    int sub_gt_pos = gt_target;
    int tie_pos    = sub_gt_end;
    for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
        const int col = tile + tid;
        const bool valid = col < ncols_scan;
        const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
        const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
        const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
        const bool is_gt  = fin && (sub_gt_pos < sub_gt_end) && ((int) (key >> 21) == b_piv) && (key > threshold);
        const bool is_tie = fin && (tie_pos < k) && (key == threshold);
        const uint32_t gt_mask  = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
        if (lane == 0) {
            warp_gt[warp]  = __popc(gt_mask);
            warp_tie[warp] = __popc(tie_mask);
        }
        __syncthreads();
        int gt_base  = sub_gt_pos;
        int tile_gt  = 0;
        int tie_base = tie_pos;
        int tile_tie = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                gt_base  += warp_gt[w];
                tie_base += warp_tie[w];
            }
            tile_gt  += warp_gt[w];
            tile_tie += warp_tie[w];
        }
        if (is_gt) {
            row_dst[gt_base + __popc(gt_mask & lane_lt_mask)] = col;
        }
        if (is_tie) {
            const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
            if (pos < k) {
                row_dst[pos] = col;
            }
        }
        sub_gt_pos += tile_gt;
        tie_pos    += tile_tie;
        if (sub_gt_pos >= sub_gt_end && tie_pos >= k) {
            return;
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(src, dst, ncols, ncols_scan, k);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// 12-bit Zero-Free SMEM Prefill & Multi-CTA Decode TOP_K for Pascal sm_60
// ============================================================================

struct alignas(128) top_k_mcta_meta {
    int pos_zero;
    int special;
    int n_finite;
    int b_piv;
    int gt_count;
    int piv_count;
    int out_gt;
    int piv_cnt;
};

static constexpr int TOP_K_SM60_12B_BLOCK   = 256;
static constexpr int TOP_K_SM60_12B_NBINS   = 4096;
static constexpr int TOP_K_SM60_12B_NBINS8  = 256;
static constexpr int TOP_K_SM60_12B_PIV_CAP = 2048;
static constexpr int TOP_K_SM60_12B_NWARPS  = 8;

union top_k_sm60_12b_smem {
    int hist[TOP_K_SM60_12B_NBINS]; // 16 KB (Pass 1)
    struct {
        uint32_t piv_ord[TOP_K_SM60_12B_PIV_CAP]; // 8 KB (Pass 2+)
        int32_t  piv_col[TOP_K_SM60_12B_PIV_CAP]; // 8 KB (Pass 2+)
    } piv;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610

// Zero-bank-conflict descending prefix sum over a 4096-bin SMEM histogram.
// Each warp owns 512 contiguous bins descending from NBINS12 - 1 - warp * 512;
// within each step j = 0..15, lanes 0..31 read 32 distinct banks (1.00 tx/req).
// Writes out_total_finite (from tid == 0) and out_{b_piv,gt_count,piv_count} (from the unique winning lane).
static __device__ __forceinline__ void top_k_radix_12bit_reverse_scan_smem(
        const int * __restrict__ hist,
        int * __restrict__ warp_sums,
        int k,
        int & out_total_finite,
        int & out_b_piv,
        int & out_gt_count,
        int & out_piv_count) {
    constexpr int NBINS12       = TOP_K_SM60_12B_NBINS;
    constexpr int NWARPS        = TOP_K_SM60_12B_NWARPS;
    constexpr int BINS_PER_WARP = NBINS12 / NWARPS; // 512
    constexpr int STEPS         = BINS_PER_WARP / 32; // 16

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int wbase = NBINS12 - 1 - warp * BINS_PER_WARP;

    int wsum = 0;
#pragma unroll
    for (int j = 0; j < STEPS; ++j) {
        wsum += hist[wbase - j * 32 - lane];
    }
    wsum = warp_reduce_sum<32>(wsum);
    if (lane == 0) {
        warp_sums[warp] = wsum;
    }
    __syncthreads();

    int w_excl = 0;
    int w_my   = 0;
    int total_finite = 0;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        const int ws = warp_sums[w];
        if (w < warp) {
            w_excl += ws;
        }
        if (w == warp) {
            w_my = ws;
        }
        total_finite += ws;
    }
    const int w_incl = w_excl + w_my;
    if (tid == 0) {
        out_total_finite = total_finite;
    }

    if (w_excl < k && w_incl >= k) {
        int cur = w_excl;
        for (int j = 0; j < STEPS; ++j) {
            const int bin = wbase - j * 32 - lane;
            const int c   = hist[bin];
            int scan = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) {
                    scan += n;
                }
            }
            const int incl = cur + scan;
            const int excl = incl - c;
            if (excl < k && incl >= k) {
                out_b_piv     = bin;
                out_gt_count  = excl;
                out_piv_count = c;
            }
            cur += __shfl_sync(0xffffffffu, scan, 31);
            if (cur >= k) {
                break;
            }
        }
    }
}

// Finish remaining 20 bits (shift = 12 [8b], 4 [8b], 0 [4b]) over compacted SMEM pivot entries.
// Caller must have filled piv_ord[0..piv_count-1], piv_col[0..piv_count-1], s_prefix, s_prefix_mask, s_rank.
// Uses hist8[256] so piv_ord/piv_col are never clobbered.
static __device__ __forceinline__ void top_k_radix_12bit_finish_piv_smem(
        const float * __restrict__ row_src,
        int * __restrict__ row_dst,
        int ncols_scan,
        int k,
        int gt_target,
        int need,
        int piv_count,
        uint32_t * __restrict__ piv_ord,
        int32_t * __restrict__ piv_col,
        int * __restrict__ hist8,
        int * __restrict__ warp_sums,
        int * __restrict__ warp_tie,
        uint32_t & s_prefix,
        uint32_t & s_prefix_mask,
        int & s_rank,
        int & s_out_gt,
        int & s_piv_write,
        int & s_ties_total) {
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int NBINS8     = TOP_K_SM60_12B_NBINS8;
    constexpr int NWARPS     = TOP_K_SM60_12B_NWARPS;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = (pass == 0) ? 12 : ((pass == 1) ? 4 : 0);
        const uint32_t bmask = (pass == 2) ? 0xFu : 0xFFu;
        hist8[tid] = 0;
        __syncthreads();

        const uint32_t prefix      = s_prefix;
        const uint32_t prefix_mask = s_prefix_mask;
        const int      rank        = s_rank;
        for (int idx = tid; idx < piv_count; idx += BLOCK_SIZE) {
            const uint32_t key = piv_ord[idx];
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&hist8[(key >> shift) & bmask], 1);
            }
        }
        __syncthreads();

        const int rbin = NBINS8 - 1 - tid;
        const int v = hist8[rbin];
        int scan = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) {
                scan += n;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = scan;
        }
        __syncthreads();
        int w_off = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                w_off += warp_sums[w];
            }
        }
        const int incl = scan + w_off;
        const int excl = incl - v;
        if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
            s_rank        = rank - excl;
            s_prefix      = prefix | ((uint32_t) rbin << shift);
            s_prefix_mask = prefix_mask | (bmask << shift);
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int ties_need = s_rank;
    const int sub_gt_target = need - ties_need;

    int my_ties = 0;
    for (int idx = tid; idx < piv_count; idx += BLOCK_SIZE) {
        if (piv_ord[idx] == threshold) {
            ++my_ties;
        }
    }
    my_ties = warp_reduce_sum<32>(my_ties);
    if (lane == 0) {
        warp_tie[warp] = my_ties;
    }
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            tot += warp_tie[w];
        }
        s_ties_total = tot;
    }
    __syncthreads();

    const bool emit_ties_direct = (s_ties_total == ties_need);
    if (tid == 0) {
        s_out_gt    = gt_target;
        s_piv_write = gt_target + sub_gt_target;
    }
    __syncthreads();

    for (int base_i = 0; base_i < piv_count; base_i += BLOCK_SIZE) {
        const int idx = base_i + tid;
        const bool valid = idx < piv_count;
        const uint32_t key = valid ? piv_ord[idx] : 0u;
        const bool is_gt  = valid && (key > threshold);
        const bool is_tie = emit_ties_direct && valid && (key == threshold);
        const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
        if (gt_m) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(&s_out_gt, __popc(gt_m));
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_gt) {
                row_dst[base + __popc(gt_m & lane_lt_mask)] = piv_col[idx];
            }
        }
        if (emit_ties_direct) {
            const uint32_t tie_m = __ballot_sync(0xffffffffu, is_tie);
            if (tie_m) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_piv_write, __popc(tie_m));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_tie) {
                    row_dst[base + __popc(tie_m & lane_lt_mask)] = piv_col[idx];
                }
            }
        }
    }
    if (emit_ties_direct) {
        return;
    }

    // Exact lowest-column tie-breaking scan when ties straddle rank k
    int tie_pos = gt_target + sub_gt_target;
    for (int tile = 0; tile < ncols_scan && tie_pos < k; tile += BLOCK_SIZE) {
        const int col = tile + tid;
        const bool valid = col < ncols_scan;
        const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
        const bool is_tie = valid && ((b & 0x7F800000u) != 0x7F800000u) &&
                            (top_k_float_to_ordered_bits(b) == threshold);
        const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
        if (lane == 0) {
            warp_tie[warp] = __popc(tie_mask);
        }
        __syncthreads();
        int tie_base = tie_pos;
        int tile_tie = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                tie_base += warp_tie[w];
            }
            tile_tie += warp_tie[w];
        }
        if (is_tie) {
            const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
            if (pos < k) {
                row_dst[pos] = col;
            }
        }
        tie_pos += tile_tie;
        __syncthreads();
    }
}

// Warp-coalesced float4 emit for Pass 2: at most 1 atomicAdd for gt and 1 for piv per warp per float4 tile.
static __device__ __forceinline__ void top_k_radix_12bit_warp_emit_f4(
        const float4 v,
        const int c4,
        const bool valid,
        const int b_piv,
        const bool exact_ge,
        const bool compact_piv,
        const int lane,
        int * __restrict__ row_dst,
        int * __restrict__ out_gt_ctr,
        uint32_t * __restrict__ piv_ord,
        int32_t * __restrict__ piv_col,
        int * __restrict__ piv_ctr) {
    uint32_t gt_m4 = 0u;
    uint32_t pv_m4 = 0u;
    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
    if (valid) {
        const uint32_t b0 = __float_as_uint(v.x);
        if ((b0 & 0x7F800000u) != 0x7F800000u) {
            k0 = top_k_float_to_ordered_bits(b0);
            const int bin0 = (int) (k0 >> 20);
            if (exact_ge ? (bin0 >= b_piv) : (bin0 > b_piv)) {
                gt_m4 |= 1u;
            } else if (compact_piv && bin0 == b_piv) {
                pv_m4 |= 1u;
            }
        }
        const uint32_t b1 = __float_as_uint(v.y);
        if ((b1 & 0x7F800000u) != 0x7F800000u) {
            k1 = top_k_float_to_ordered_bits(b1);
            const int bin1 = (int) (k1 >> 20);
            if (exact_ge ? (bin1 >= b_piv) : (bin1 > b_piv)) {
                gt_m4 |= 2u;
            } else if (compact_piv && bin1 == b_piv) {
                pv_m4 |= 2u;
            }
        }
        const uint32_t b2 = __float_as_uint(v.z);
        if ((b2 & 0x7F800000u) != 0x7F800000u) {
            k2 = top_k_float_to_ordered_bits(b2);
            const int bin2 = (int) (k2 >> 20);
            if (exact_ge ? (bin2 >= b_piv) : (bin2 > b_piv)) {
                gt_m4 |= 4u;
            } else if (compact_piv && bin2 == b_piv) {
                pv_m4 |= 4u;
            }
        }
        const uint32_t b3 = __float_as_uint(v.w);
        if ((b3 & 0x7F800000u) != 0x7F800000u) {
            k3 = top_k_float_to_ordered_bits(b3);
            const int bin3 = (int) (k3 >> 20);
            if (exact_ge ? (bin3 >= b_piv) : (bin3 > b_piv)) {
                gt_m4 |= 8u;
            } else if (compact_piv && bin3 == b_piv) {
                pv_m4 |= 8u;
            }
        }
    }

    const int my_gt = __popc(gt_m4);
    int gt_scan = my_gt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, gt_scan, off);
        if (lane >= off) {
            gt_scan += n;
        }
    }
    const int warp_gt_tot = __shfl_sync(0xffffffffu, gt_scan, 31);
    if (warp_gt_tot > 0) {
        int base = 0;
        if (lane == 31) {
            base = atomicAdd(out_gt_ctr, warp_gt_tot);
        }
        base = __shfl_sync(0xffffffffu, base, 31);
        int off = base + gt_scan - my_gt;
        if (gt_m4 & 1u) { row_dst[off++] = (c4 << 2) + 0; }
        if (gt_m4 & 2u) { row_dst[off++] = (c4 << 2) + 1; }
        if (gt_m4 & 4u) { row_dst[off++] = (c4 << 2) + 2; }
        if (gt_m4 & 8u) { row_dst[off++] = (c4 << 2) + 3; }
    }

    if (compact_piv) {
        const int my_pv = __popc(pv_m4);
        int pv_scan = my_pv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, pv_scan, off);
            if (lane >= off) {
                pv_scan += n;
            }
        }
        const int warp_pv_tot = __shfl_sync(0xffffffffu, pv_scan, 31);
        if (warp_pv_tot > 0) {
            int base = 0;
            if (lane == 31) {
                base = atomicAdd(piv_ctr, warp_pv_tot);
            }
            base = __shfl_sync(0xffffffffu, base, 31);
            int idx = base + pv_scan - my_pv;
            if (pv_m4 & 1u) { piv_ord[idx] = k0; piv_col[idx] = (c4 << 2) + 0; ++idx; }
            if (pv_m4 & 2u) { piv_ord[idx] = k1; piv_col[idx] = (c4 << 2) + 1; ++idx; }
            if (pv_m4 & 4u) { piv_ord[idx] = k2; piv_col[idx] = (c4 << 2) + 2; ++idx; }
            if (pv_m4 & 8u) { piv_ord[idx] = k3; piv_col[idx] = (c4 << 2) + 3; ++idx; }
        }
    }
}

// Single-CTA-per-row 12-bit zero-free SMEM radix top-k body (reused by both prefill and decode fallback).
static __device__ __forceinline__ void top_k_radix_12bit_smem_sm60_row(
        const float * __restrict__ row_src,
        int * __restrict__ row_dst,
        int ncols_scan,
        int k,
        top_k_sm60_12b_smem & smem,
        int * __restrict__ hist8,
        int * __restrict__ warp_sums,
        int * __restrict__ warp_gt,
        int * __restrict__ warp_tie,
        int & s_pos_zero_count,
        int & s_total_finite,
        int & s_b_piv,
        int & s_gt_count,
        int & s_piv_count,
        int & s_out_gt,
        int & s_piv_write,
        uint32_t & s_prefix,
        uint32_t & s_prefix_mask,
        int & s_rank,
        int & s_ties_total) {
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int NBINS12    = TOP_K_SM60_12B_NBINS;
    constexpr int NBINS8     = TOP_K_SM60_12B_NBINS8;
    constexpr int PIV_CAP    = TOP_K_SM60_12B_PIV_CAP;
    constexpr int NWARPS     = TOP_K_SM60_12B_NWARPS;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const bool vec4_ok = ((ncols_scan & 3) == 0) && (((uintptr_t) row_src & 15) == 0);

    // Pass 1: zero 12-bit histogram and scan row skipping -INF and counting +0.0f in registers.
#pragma unroll
    for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
        smem.hist[tid + i * BLOCK_SIZE] = 0;
    }
    if (tid == 0) {
        s_pos_zero_count = 0;
    }
    __syncthreads();

    int n_pos_zero    = 0;
    int local_special = 0;
    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const int ncols4 = ncols_scan >> 2;
        for (int c4 = tid; c4 < ncols4; c4 += BLOCK_SIZE) {
            const float4 v = row_v4[c4];
            const uint32_t b0 = __float_as_uint(v.x);
            const uint32_t b1 = __float_as_uint(v.y);
            const uint32_t b2 = __float_as_uint(v.z);
            const uint32_t b3 = __float_as_uint(v.w);
            if (b0 == 0xFF800000u) {
            } else if (b0 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b0 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&smem.hist[top_k_float_to_ordered_bits(b0) >> 20], 1);
            } else {
                local_special = 1;
            }
            if (b1 == 0xFF800000u) {
            } else if (b1 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b1 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&smem.hist[top_k_float_to_ordered_bits(b1) >> 20], 1);
            } else {
                local_special = 1;
            }
            if (b2 == 0xFF800000u) {
            } else if (b2 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b2 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&smem.hist[top_k_float_to_ordered_bits(b2) >> 20], 1);
            } else {
                local_special = 1;
            }
            if (b3 == 0xFF800000u) {
            } else if (b3 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b3 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&smem.hist[top_k_float_to_ordered_bits(b3) >> 20], 1);
            } else {
                local_special = 1;
            }
        }
    } else {
        for (int col = tid; col < ncols_scan; col += BLOCK_SIZE) {
            const uint32_t b = __float_as_uint(row_src[col]);
            if (b == 0xFF800000u) {
            } else if (b == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&smem.hist[top_k_float_to_ordered_bits(b) >> 20], 1);
            } else {
                local_special = 1;
            }
        }
    }
    const int wz = warp_reduce_sum<32>(n_pos_zero);
    if (lane == 0 && wz > 0) {
        atomicAdd(&smem.hist[2048], wz);
        atomicAdd(&s_pos_zero_count, wz);
    }

    // Rare fallback if +INF or NaN appears in the row: exact 4-pass 8-bit radix using hist8[256]
    if (__syncthreads_or(local_special)) {
        if (tid == 0) {
            s_prefix      = 0;
            s_prefix_mask = 0;
            s_rank        = k;
        }
        __syncthreads();
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist8[tid] = 0;
            __syncthreads();
            const uint32_t prefix      = s_prefix;
            const uint32_t prefix_mask = s_prefix_mask;
            const int      rank        = s_rank;
            for (int col = tid; col < ncols_scan; col += BLOCK_SIZE) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&hist8[(key >> shift) & 0xFFu], 1);
                }
            }
            __syncthreads();
            const int rbin = NBINS8 - 1 - tid;
            const int v = hist8[rbin];
            int scan = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) {
                    scan += n;
                }
            }
            if (lane == 31) {
                warp_sums[warp] = scan;
            }
            __syncthreads();
            int w_off = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    w_off += warp_sums[w];
                }
            }
            const int incl = scan + w_off;
            const int excl = incl - v;
            if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
                s_rank        = rank - excl;
                s_prefix      = prefix | ((uint32_t) rbin << shift);
                s_prefix_mask = prefix_mask | (0xFFu << shift);
            }
            __syncthreads();
        }
        const uint32_t threshold = s_prefix;
        const int gt_target = k - s_rank;
        int gt_pos  = 0;
        int tie_pos = gt_target;
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
            const bool is_gt  = valid && (gt_pos < gt_target) && (key > threshold);
            const bool is_tie = valid && (tie_pos < k) && (key == threshold);
            const uint32_t gt_mask  = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
            if (lane == 0) {
                warp_gt[warp]  = __popc(gt_mask);
                warp_tie[warp] = __popc(tie_mask);
            }
            __syncthreads();
            int gt_base  = gt_pos;
            int tile_gt  = 0;
            int tie_base = tie_pos;
            int tile_tie = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    gt_base  += warp_gt[w];
                    tie_base += warp_tie[w];
                }
                tile_gt  += warp_gt[w];
                tile_tie += warp_tie[w];
            }
            if (is_gt) {
                row_dst[gt_base + __popc(gt_mask & lane_lt_mask)] = col;
            }
            if (is_tie) {
                const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            gt_pos  += tile_gt;
            tie_pos += tile_tie;
            if (gt_pos >= gt_target && tie_pos >= k) {
                return;
            }
            __syncthreads();
        }
        return;
    }

    // Reverse prefix sum of 4096-bin histogram (lane-contiguous, zero bank conflicts).
    top_k_radix_12bit_reverse_scan_smem(
            smem.hist, warp_sums, k, s_total_finite, s_b_piv, s_gt_count, s_piv_count);
    // Synchronize all smem.hist reads before Pass 2 writes to aliased smem.piv.
    __syncthreads();

    const int n_finite = s_total_finite;

    // Fast 1-pass emit when n_finite <= k (no +INF/NaN present): all finite + first (k - n_finite) -INF indices
    if (n_finite <= k) {
        int fin_pos = 0;
        int inf_pos = n_finite;
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0x7F800000u;
            const bool is_fin = valid && (fin_pos < n_finite) && ((b & 0x7F800000u) != 0x7F800000u);
            const bool is_inf = valid && (inf_pos < k) && (b == 0xFF800000u);
            const uint32_t fin_mask = __ballot_sync(0xffffffffu, is_fin);
            const uint32_t inf_mask = __ballot_sync(0xffffffffu, is_inf);
            if (lane == 0) {
                warp_gt[warp]  = __popc(fin_mask);
                warp_tie[warp] = __popc(inf_mask);
            }
            __syncthreads();
            int fin_base = fin_pos;
            int tile_fin = 0;
            int inf_base = inf_pos;
            int tile_inf = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    fin_base += warp_gt[w];
                    inf_base += warp_tie[w];
                }
                tile_fin += warp_gt[w];
                tile_inf += warp_tie[w];
            }
            if (is_fin) {
                row_dst[fin_base + __popc(fin_mask & lane_lt_mask)] = col;
            }
            if (is_inf) {
                const int pos = inf_base + __popc(inf_mask & lane_lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            fin_pos += tile_fin;
            inf_pos += tile_inf;
            if (fin_pos >= n_finite && inf_pos >= k) {
                return;
            }
            __syncthreads();
        }
        return;
    }

    const int b_piv     = s_b_piv;
    const int gt_target = s_gt_count;
    const int piv_count = s_piv_count;
    const int need      = k - gt_target;

    if (tid == 0) {
        s_out_gt    = 0;
        s_piv_write = 0;
    }
    __syncthreads();

    // Exact boundary: emit all finite items with bin >= b_piv directly in Pass 2
    if (piv_count == need) {
        if (vec4_ok) {
            const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
            const int ncols4 = ncols_scan >> 2;
            for (int base4 = 0; base4 < ncols4; base4 += BLOCK_SIZE) {
                const int c4 = base4 + tid;
                const bool valid = c4 < ncols4;
                const float4 v = valid ? row_v4[c4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                top_k_radix_12bit_warp_emit_f4(
                        v, c4, valid, b_piv, /*exact_ge=*/ true, /*compact_piv=*/ false,
                        lane, row_dst, &s_out_gt, nullptr, nullptr, nullptr);
            }
        } else {
            for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
                const int col = tile + tid;
                const bool valid = col < ncols_scan;
                const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
                const bool is_sel = valid && ((b & 0x7F800000u) != 0x7F800000u) &&
                                    ((int) (top_k_float_to_ordered_bits(b) >> 20) >= b_piv);
                const uint32_t m = __ballot_sync(0xffffffffu, is_sel);
                if (m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_out_gt, __popc(m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_sel) {
                        row_dst[base + __popc(m & lane_lt_mask)] = col;
                    }
                }
            }
        }
        return;
    }

    // Exact +0.0f pivot shortcut: every entry in bin 2048 is exact +0.0f (no positive subnormals).
    // Skip compacting piv_ord/piv_col and skip the 3-pass sub-radix; emit bin > 2048 and first `need` +0.0f ascending.
    if (b_piv == 2048 && s_pos_zero_count == piv_count) {
        int gt_pos = 0;
        int z_pos  = gt_target;
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
            const bool is_z  = valid && (z_pos < k) && (b == 0x00000000u);
            const bool is_gt = valid && (gt_pos < gt_target) && (b != 0x00000000u) &&
                               ((b & 0x7F800000u) != 0x7F800000u) &&
                               ((int) (top_k_float_to_ordered_bits(b) >> 20) > 2048);
            const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t z_mask  = __ballot_sync(0xffffffffu, is_z);
            if (lane == 0) {
                warp_gt[warp]  = __popc(gt_mask);
                warp_tie[warp] = __popc(z_mask);
            }
            __syncthreads();
            int gt_base = gt_pos;
            int tile_gt = 0;
            int z_base  = z_pos;
            int tile_z  = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    gt_base += warp_gt[w];
                    z_base  += warp_tie[w];
                }
                tile_gt += warp_gt[w];
                tile_z  += warp_tie[w];
            }
            if (is_gt) {
                row_dst[gt_base + __popc(gt_mask & lane_lt_mask)] = col;
            }
            if (is_z) {
                const int pos = z_base + __popc(z_mask & lane_lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            gt_pos += tile_gt;
            z_pos  += tile_z;
            if (gt_pos >= gt_target && z_pos >= k) {
                return;
            }
            __syncthreads();
        }
        return;
    }

    // Pass 2: emit bin > b_piv directly to dst; compact bin == b_piv into aliased smem.piv when piv_count <= 2048
    const bool compact_piv = (piv_count <= PIV_CAP);
    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const int ncols4 = ncols_scan >> 2;
        for (int base4 = 0; base4 < ncols4; base4 += BLOCK_SIZE) {
            const int c4 = base4 + tid;
            const bool valid = c4 < ncols4;
            const float4 v = valid ? row_v4[c4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            top_k_radix_12bit_warp_emit_f4(
                    v, c4, valid, b_piv, /*exact_ge=*/ false, compact_piv,
                    lane, row_dst, &s_out_gt, smem.piv.piv_ord, smem.piv.piv_col, &s_piv_write);
        }
    } else {
        for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
            const int col = tile + tid;
            const bool valid = col < ncols_scan;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
            const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
            const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
            const int bin = fin ? (int) (key >> 20) : -1;
            const bool is_gt  = fin && (bin > b_piv);
            const bool is_piv = compact_piv && fin && (bin == b_piv);
            const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
            if (gt_m) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_out_gt, __popc(gt_m));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    row_dst[base + __popc(gt_m & lane_lt_mask)] = col;
                }
            }
            if (compact_piv) {
                const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                if (pv_m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_piv_write, __popc(pv_m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_piv) {
                        const int idx = base + __popc(pv_m & lane_lt_mask);
                        smem.piv.piv_ord[idx] = key;
                        smem.piv.piv_col[idx] = col;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_prefix      = (uint32_t) b_piv << 20;
        s_prefix_mask = 0xFFF00000u;
        s_rank        = need;
        s_out_gt      = gt_target;
        s_ties_total  = 0;
    }
    __syncthreads();

    if (compact_piv) {
        top_k_radix_12bit_finish_piv_smem(
                row_src, row_dst, ncols_scan, k, gt_target, need, piv_count,
                smem.piv.piv_ord, smem.piv.piv_col, hist8, warp_sums, warp_tie,
                s_prefix, s_prefix_mask, s_rank, s_out_gt, s_piv_write, s_ties_total);
        return;
    }

    // Degenerate pivot bin (piv_count > 2048): finish remaining 20 bits in global memory using hist8[256]
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = (pass == 0) ? 12 : ((pass == 1) ? 4 : 0);
        const uint32_t bmask = (pass == 2) ? 0xFu : 0xFFu;
        hist8[tid] = 0;
        __syncthreads();

        const uint32_t prefix      = s_prefix;
        const uint32_t prefix_mask = s_prefix_mask;
        const int      rank        = s_rank;
        for (int col = tid; col < ncols_scan; col += BLOCK_SIZE) {
            const uint32_t b = __float_as_uint(row_src[col]);
            if ((b & 0x7F800000u) != 0x7F800000u) {
                const uint32_t key = top_k_float_to_ordered_bits(b);
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&hist8[(key >> shift) & bmask], 1);
                }
            }
        }
        __syncthreads();

        const int rbin = NBINS8 - 1 - tid;
        const int v = hist8[rbin];
        int scan = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) {
                scan += n;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = scan;
        }
        __syncthreads();
        int w_off = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                w_off += warp_sums[w];
            }
        }
        const int incl = scan + w_off;
        const int excl = incl - v;
        if ((excl < rank && incl >= rank) || (rbin == 0 && incl < rank)) {
            s_rank        = rank - excl;
            s_prefix      = prefix | ((uint32_t) rbin << shift);
            s_prefix_mask = prefix_mask | (bmask << shift);
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int sub_gt_target = need - s_rank;
    const int sub_gt_end = gt_target + sub_gt_target;
    int sub_gt_pos = gt_target;
    int tie_pos    = sub_gt_end;
    for (int tile = 0; tile < ncols_scan; tile += BLOCK_SIZE) {
        const int col = tile + tid;
        const bool valid = col < ncols_scan;
        const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
        const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
        const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
        const bool is_gt  = fin && (sub_gt_pos < sub_gt_end) && ((int) (key >> 20) == b_piv) && (key > threshold);
        const bool is_tie = fin && (tie_pos < k) && (key == threshold);
        const uint32_t gt_mask  = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
        if (lane == 0) {
            warp_gt[warp]  = __popc(gt_mask);
            warp_tie[warp] = __popc(tie_mask);
        }
        __syncthreads();
        int gt_base  = sub_gt_pos;
        int tile_gt  = 0;
        int tie_base = tie_pos;
        int tile_tie = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                gt_base  += warp_gt[w];
                tie_base += warp_tie[w];
            }
            tile_gt  += warp_gt[w];
            tile_tie += warp_tie[w];
        }
        if (is_gt) {
            row_dst[gt_base + __popc(gt_mask & lane_lt_mask)] = col;
        }
        if (is_tie) {
            const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
            if (pos < k) {
                row_dst[pos] = col;
            }
        }
        sub_gt_pos += tile_gt;
        tie_pos    += tile_tie;
        if (sub_gt_pos >= sub_gt_end && tie_pos >= k) {
            return;
        }
        __syncthreads();
    }
}

#endif // sm_60

static __global__ void __launch_bounds__(256, 3)
top_k_radix_12bit_smem_sm60(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int ncols_scan,
        int k,
        const int32_t * __restrict__ d_kv_valid_hint) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    const int hint = d_kv_valid_hint ? __ldcg(d_kv_valid_hint) : 0;
    const int n_scan = (hint > 0 && hint < ncols_scan) ? hint : ncols_scan;
    const int row = blockIdx.x;
    if (n_scan <= k) {
        int * row_dst = dst + (size_t) row * k;
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            row_dst[i] = i;
        }
        return;
    }

    __shared__ top_k_sm60_12b_smem smem;
    __shared__ int      hist8[TOP_K_SM60_12B_NBINS8];
    __shared__ int      warp_sums[TOP_K_SM60_12B_NWARPS];
    __shared__ int      warp_gt[TOP_K_SM60_12B_NWARPS];
    __shared__ int      warp_tie[TOP_K_SM60_12B_NWARPS];
    __shared__ int      s_pos_zero_count;
    __shared__ int      s_total_finite;
    __shared__ int      s_b_piv;
    __shared__ int      s_gt_count;
    __shared__ int      s_piv_count;
    __shared__ int      s_out_gt;
    __shared__ int      s_piv_write;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;
    __shared__ int      s_ties_total;

    top_k_radix_12bit_smem_sm60_row(
            src + (size_t) row * ncols, dst + (size_t) row * k, n_scan, k,
            smem, hist8, warp_sums, warp_gt, warp_tie,
            s_pos_zero_count, s_total_finite, s_b_piv, s_gt_count, s_piv_count,
            s_out_gt, s_piv_write, s_prefix, s_prefix_mask, s_rank, s_ties_total);
#else
    GGML_UNUSED_VARS(src, dst, ncols, ncols_scan, k, d_kv_valid_hint);
    NO_DEVICE_CODE;
#endif
}

// Multi-CTA decode Kernel 1: zero-free 12-bit SMEM histogram per CTA, flush non-zero bins to global.
static __global__ void __launch_bounds__(256, 3)
top_k_mcta_hist_sm60(
        const float * __restrict__ src,
        int * __restrict__ g_hist,
        top_k_mcta_meta * __restrict__ g_meta,
        int ncols,
        int ncols_scan,
        int cols_per_blk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int NBINS12    = TOP_K_SM60_12B_NBINS;

    __shared__ int hist[NBINS12];

    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    const int col_begin = blk * cols_per_blk;
    const int col_end   = min(col_begin + cols_per_blk, ncols_scan);
    if (col_begin >= col_end) {
        return;
    }

    const float * row_src = src + (size_t) row * ncols;
    int * g_hist_row = g_hist + (size_t) row * NBINS12;

#pragma unroll
    for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
        hist[tid + i * BLOCK_SIZE] = 0;
    }
    __syncthreads();

    int n_pos_zero    = 0;
    int local_special = 0;
    const bool vec4_ok = (((uintptr_t) row_src & 15) == 0);
    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const int c4_begin = col_begin >> 2;
        const int c4_end   = col_end >> 2;
        for (int c4 = c4_begin + tid; c4 < c4_end; c4 += BLOCK_SIZE) {
            const float4 v = row_v4[c4];
            const uint32_t b0 = __float_as_uint(v.x);
            const uint32_t b1 = __float_as_uint(v.y);
            const uint32_t b2 = __float_as_uint(v.z);
            const uint32_t b3 = __float_as_uint(v.w);
            if (b0 == 0xFF800000u) {
            } else if (b0 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b0 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b0) >> 20], 1);
            } else {
                local_special = 1;
            }
            if (b1 == 0xFF800000u) {
            } else if (b1 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b1 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b1) >> 20], 1);
            } else {
                local_special = 1;
            }
            if (b2 == 0xFF800000u) {
            } else if (b2 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b2 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b2) >> 20], 1);
            } else {
                local_special = 1;
            }
            if (b3 == 0xFF800000u) {
            } else if (b3 == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b3 & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b3) >> 20], 1);
            } else {
                local_special = 1;
            }
        }
        const int tail_begin = col_end & ~3;
        const int col = tail_begin + tid;
        if (col < col_end) {
            const uint32_t b = __float_as_uint(row_src[col]);
            if (b == 0xFF800000u) {
            } else if (b == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b) >> 20], 1);
            } else {
                local_special = 1;
            }
        }
    } else {
        for (int col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
            const uint32_t b = __float_as_uint(row_src[col]);
            if (b == 0xFF800000u) {
            } else if (b == 0x00000000u) {
                ++n_pos_zero;
            } else if ((b & 0x7F800000u) != 0x7F800000u) {
                atomicAdd(&hist[top_k_float_to_ordered_bits(b) >> 20], 1);
            } else {
                local_special = 1;
            }
        }
    }

    const int wz = warp_reduce_sum<32>(n_pos_zero);
    if (lane == 0 && wz > 0) {
        atomicAdd(&hist[2048], wz);
        atomicAdd(&g_meta[row].pos_zero, wz);
    }
    if (__syncthreads_or(local_special) && tid == 0) {
        atomicOr(&g_meta[row].special, 1);
    }

#pragma unroll
    for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
        const int b = tid + i * BLOCK_SIZE;
        const int c = hist[b];
        if (c > 0) {
            atomicAdd(&g_hist_row[b], c);
        }
    }
#else
    GGML_UNUSED_VARS(src, g_hist, g_meta, ncols, ncols_scan, cols_per_blk);
    NO_DEVICE_CODE;
#endif
}

// Multi-CTA decode Kernel 2: reverse-scan 4096-bin global histogram per row.
static __global__ void __launch_bounds__(256, 3)
top_k_mcta_select_sm60(
        const int * __restrict__ g_hist,
        top_k_mcta_meta * __restrict__ g_meta,
        int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int NBINS12    = TOP_K_SM60_12B_NBINS;
    constexpr int NWARPS     = TOP_K_SM60_12B_NWARPS;

    __shared__ int hist[NBINS12];
    __shared__ int warp_sums[NWARPS];

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;

    const int * g_hist_row = g_hist + (size_t) row * NBINS12;
#pragma unroll
    for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
        const int b = tid + i * BLOCK_SIZE;
        hist[b] = g_hist_row[b];
    }
    __syncthreads();

    top_k_radix_12bit_reverse_scan_smem(
            hist, warp_sums, k,
            g_meta[row].n_finite, g_meta[row].b_piv, g_meta[row].gt_count, g_meta[row].piv_count);
#else
    GGML_UNUSED_VARS(g_hist, g_meta, k);
    NO_DEVICE_CODE;
#endif
}

// Multi-CTA decode Kernel 3: emit bin > b_piv (or >= if exact) and compact bin == b_piv to global workspace.
static __global__ void __launch_bounds__(256, 3)
top_k_mcta_emit_sm60(
        const float * __restrict__ src,
        int * __restrict__ dst,
        top_k_mcta_meta * __restrict__ g_meta,
        uint32_t * __restrict__ g_piv_ord,
        int32_t * __restrict__ g_piv_col,
        int ncols,
        int ncols_scan,
        int k,
        int cols_per_blk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int PIV_CAP    = TOP_K_SM60_12B_PIV_CAP;

    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const int col_begin = blk * cols_per_blk;
    const int col_end   = min(col_begin + cols_per_blk, ncols_scan);
    if (col_begin >= col_end) {
        return;
    }

    top_k_mcta_meta & meta = g_meta[row];
    if (meta.special != 0 || meta.n_finite <= k) {
        return;
    }
    const int b_piv     = meta.b_piv;
    const int piv_count = meta.piv_count;
    const int need      = k - meta.gt_count;
    const bool exact_ge = (piv_count == need);
    const bool compact_piv = !exact_ge && (piv_count <= PIV_CAP) && !(b_piv == 2048 && meta.pos_zero == piv_count);
    if (!exact_ge && !compact_piv) {
        return; // handled by exact 1-CTA-per-row fallback in Kernel 4
    }

    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;
    uint32_t *    piv_ord = g_piv_ord + (size_t) row * PIV_CAP;
    int32_t *     piv_col = g_piv_col + (size_t) row * PIV_CAP;

    const bool vec4_ok = (((uintptr_t) row_src & 15) == 0);
    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const int c4_begin = col_begin >> 2;
        const int c4_end   = col_end >> 2;
        for (int base4 = c4_begin; base4 < c4_end; base4 += BLOCK_SIZE) {
            const int c4 = base4 + tid;
            const bool valid = c4 < c4_end;
            const float4 v = valid ? row_v4[c4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            top_k_radix_12bit_warp_emit_f4(
                    v, c4, valid, b_piv, exact_ge, compact_piv,
                    lane, row_dst, &meta.out_gt, piv_ord, piv_col, &meta.piv_cnt);
        }
        const int tail_begin = col_end & ~3;
        if (tail_begin < col_end && warp == 0) {
            const int col = tail_begin + lane;
            const bool valid = col < col_end;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
            const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
            const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
            const int bin = fin ? (int) (key >> 20) : -1;
            const bool is_gt  = fin && (exact_ge ? (bin >= b_piv) : (bin > b_piv));
            const bool is_piv = compact_piv && fin && (bin == b_piv);
            const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
            if (gt_m) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&meta.out_gt, __popc(gt_m));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    row_dst[base + __popc(gt_m & lane_lt_mask)] = col;
                }
            }
            if (compact_piv) {
                const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                if (pv_m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&meta.piv_cnt, __popc(pv_m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_piv) {
                        const int idx = base + __popc(pv_m & lane_lt_mask);
                        piv_ord[idx] = key;
                        piv_col[idx] = col;
                    }
                }
            }
        }
    } else {
        for (int base = col_begin; base < col_end; base += BLOCK_SIZE) {
            const int col = base + tid;
            const bool valid = col < col_end;
            const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
            const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
            const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
            const int bin = fin ? (int) (key >> 20) : -1;
            const bool is_gt  = fin && (exact_ge ? (bin >= b_piv) : (bin > b_piv));
            const bool is_piv = compact_piv && fin && (bin == b_piv);
            const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
            if (gt_m) {
                int base_out = 0;
                if (lane == 0) {
                    base_out = atomicAdd(&meta.out_gt, __popc(gt_m));
                }
                base_out = __shfl_sync(0xffffffffu, base_out, 0);
                if (is_gt) {
                    row_dst[base_out + __popc(gt_m & lane_lt_mask)] = col;
                }
            }
            if (compact_piv) {
                const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                if (pv_m) {
                    int base_pv = 0;
                    if (lane == 0) {
                        base_pv = atomicAdd(&meta.piv_cnt, __popc(pv_m));
                    }
                    base_pv = __shfl_sync(0xffffffffu, base_pv, 0);
                    if (is_piv) {
                        const int idx = base_pv + __popc(pv_m & lane_lt_mask);
                        piv_ord[idx] = key;
                        piv_col[idx] = col;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(src, dst, g_meta, g_piv_ord, g_piv_col, ncols, ncols_scan, k, cols_per_blk);
    NO_DEVICE_CODE;
#endif
}

// Multi-CTA decode Kernel 4: finish compacted pivot bin in SMEM, or run exact 1-CTA-per-row fallback.
static __global__ void __launch_bounds__(256, 3)
top_k_mcta_finish_sm60(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const top_k_mcta_meta * __restrict__ g_meta,
        const uint32_t * __restrict__ g_piv_ord,
        const int32_t * __restrict__ g_piv_col,
        int ncols,
        int ncols_scan,
        int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int PIV_CAP    = TOP_K_SM60_12B_PIV_CAP;

    __shared__ top_k_sm60_12b_smem smem;
    __shared__ int      hist8[TOP_K_SM60_12B_NBINS8];
    __shared__ int      warp_sums[TOP_K_SM60_12B_NWARPS];
    __shared__ int      warp_gt[TOP_K_SM60_12B_NWARPS];
    __shared__ int      warp_tie[TOP_K_SM60_12B_NWARPS];
    __shared__ int      s_pos_zero_count;
    __shared__ int      s_total_finite;
    __shared__ int      s_b_piv;
    __shared__ int      s_gt_count;
    __shared__ int      s_piv_count;
    __shared__ int      s_out_gt;
    __shared__ int      s_piv_write;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;
    __shared__ int      s_ties_total;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;

    const top_k_mcta_meta & meta = g_meta[row];
    if (meta.special == 0 && meta.n_finite > k) {
        const int b_piv     = meta.b_piv;
        const int gt_target = meta.gt_count;
        const int piv_count = meta.piv_count;
        const int need      = k - gt_target;
        if (piv_count == need) {
            return;
        }
        if (piv_count <= PIV_CAP && !(b_piv == 2048 && meta.pos_zero == piv_count)) {
            const uint32_t * piv_ord_g = g_piv_ord + (size_t) row * PIV_CAP;
            const int32_t *  piv_col_g = g_piv_col + (size_t) row * PIV_CAP;
            for (int idx = tid; idx < piv_count; idx += BLOCK_SIZE) {
                smem.piv.piv_ord[idx] = piv_ord_g[idx];
                smem.piv.piv_col[idx] = piv_col_g[idx];
            }
            if (tid == 0) {
                s_prefix      = (uint32_t) b_piv << 20;
                s_prefix_mask = 0xFFF00000u;
                s_rank        = need;
                s_out_gt      = gt_target;
                s_ties_total  = 0;
            }
            __syncthreads();
            top_k_radix_12bit_finish_piv_smem(
                    row_src, row_dst, ncols_scan, k, gt_target, need, piv_count,
                    smem.piv.piv_ord, smem.piv.piv_col, hist8, warp_sums, warp_tie,
                    s_prefix, s_prefix_mask, s_rank, s_out_gt, s_piv_write, s_ties_total);
            return;
        }
    }

    // Rare exact 1-CTA-per-row fallback (special, n_finite <= k, exact +0.0f pivot, or piv_count > 2048).
    top_k_radix_12bit_smem_sm60_row(
            row_src, row_dst, ncols_scan, k,
            smem, hist8, warp_sums, warp_gt, warp_tie,
            s_pos_zero_count, s_total_finite, s_b_piv, s_gt_count, s_piv_count,
            s_out_gt, s_piv_write, s_prefix, s_prefix_mask, s_rank, s_ties_total);
#else
    GGML_UNUSED_VARS(src, dst, g_meta, g_piv_ord, g_piv_col, ncols, ncols_scan, k);
    NO_DEVICE_CODE;
#endif
}

static void top_k_sm60_decode_mcta_cuda(
        ggml_cuda_pool & pool,
        const float * src,
        int * dst,
        int ncols,
        int ncols_scan,
        int nrows,
        int k,
        int nsm,
        cudaStream_t stream) {
    const int bpr = std::min(14, std::max(1, nsm / nrows));
    const int cols_per_blk = (((ncols_scan + bpr - 1) / bpr) + 3) & ~3;

    const size_t hist_ints      = (size_t) nrows * TOP_K_SM60_12B_NBINS;
    const size_t meta_off_bytes = ((hist_ints * sizeof(int)) + 127u) & ~((size_t) 127u);
    const size_t meta_bytes     = (size_t) nrows * sizeof(top_k_mcta_meta);
    const size_t zero_bytes     = meta_off_bytes + meta_bytes;
    const size_t piv_ints       = (size_t) nrows * TOP_K_SM60_12B_PIV_CAP;

    ggml_cuda_pool_alloc<uint8_t>  zero_alloc(pool, zero_bytes);
    ggml_cuda_pool_alloc<uint32_t> piv_ord_alloc(pool, piv_ints);
    ggml_cuda_pool_alloc<int32_t>  piv_col_alloc(pool, piv_ints);

    uint8_t *         zero_buf  = zero_alloc.get();
    int *             g_hist    = reinterpret_cast<int *>(zero_buf);
    top_k_mcta_meta * g_meta    = reinterpret_cast<top_k_mcta_meta *>(zero_buf + meta_off_bytes);
    uint32_t *        g_piv_ord = piv_ord_alloc.get();
    int32_t *         g_piv_col = piv_col_alloc.get();

    CUDA_CHECK(cudaMemsetAsync(zero_buf, 0, zero_bytes, stream));

    const dim3 grid_mcta((unsigned int) bpr, (unsigned int) nrows);
    const dim3 grid_rows((unsigned int) nrows);
    top_k_mcta_hist_sm60<<<grid_mcta, TOP_K_SM60_12B_BLOCK, 0, stream>>>(
            src, g_hist, g_meta, ncols, ncols_scan, cols_per_blk);
    top_k_mcta_select_sm60<<<grid_rows, TOP_K_SM60_12B_BLOCK, 0, stream>>>(
            g_hist, g_meta, k);
    top_k_mcta_emit_sm60<<<grid_mcta, TOP_K_SM60_12B_BLOCK, 0, stream>>>(
            src, dst, g_meta, g_piv_ord, g_piv_col, ncols, ncols_scan, k, cols_per_blk);
    top_k_mcta_finish_sm60<<<grid_rows, TOP_K_SM60_12B_BLOCK, 0, stream>>>(
            src, dst, g_meta, g_piv_ord, g_piv_col, ncols, ncols_scan, k);
}

// 2-kernel 56-SM multi-CTA 12-bit decode TOP_K for Pascal sm_60.
// g_state layout per row (8 x int32_t, zeroed):
//   [0]=pos_zero, [1]=special, [2]=done_cnt, [3]=b_piv,
//   [4]=gt_target, [5]=piv_count, [6]=total_finite, [7]=out_gt
// g_emit layout per row (2 x int32_t, zeroed):
//   [0]=piv_write, [1]=emit_done
static __global__ void __launch_bounds__(256, 3)
top_k_radix_12b_mcta_hist_sm60(
        const float * __restrict__ src,
        int32_t * __restrict__ g_hist,
        int32_t * __restrict__ g_state,
        int ncols,
        int ncols_scan,
        int cols_per_blk,
        int ctas_per_row,
        int k,
        const int32_t * __restrict__ d_kv_valid_hint) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int NBINS12    = TOP_K_SM60_12B_NBINS;
    constexpr int NWARPS     = TOP_K_SM60_12B_NWARPS;

    const int hint   = d_kv_valid_hint ? __ldcg(d_kv_valid_hint) : 0;
    const int n_scan = (hint > 0 && hint < ncols_scan) ? hint : ncols_scan;
    if (n_scan <= k) {
        return;
    }
    const int cpb = d_kv_valid_hint ? ((((n_scan + ctas_per_row - 1) / ctas_per_row) + 3) & ~3) : cols_per_blk;

    __shared__ int hist[NBINS12];
    __shared__ int warp_sums[NWARPS];
    __shared__ int s_last;

    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    const int col_begin = blk * cpb;
    const int col_end   = min(col_begin + cpb, n_scan);

    const float * row_src     = src + (size_t) row * ncols;
    int32_t *     g_hist_row  = g_hist + (size_t) row * NBINS12;
    int32_t *     g_state_row = g_state + (size_t) row * 8;

    if (col_begin < col_end) {
#pragma unroll
        for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
            hist[tid + i * BLOCK_SIZE] = 0;
        }
        __syncthreads();

        int n_pos_zero    = 0;
        int local_special = 0;
        const bool vec4_ok = (((uintptr_t) row_src & 15) == 0);
        if (vec4_ok) {
            const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
            const int c4_begin = col_begin >> 2;
            const int c4_end   = col_end >> 2;
            for (int c4 = c4_begin + tid; c4 < c4_end; c4 += BLOCK_SIZE) {
                const float4 v = row_v4[c4];
                const uint32_t b0 = __float_as_uint(v.x);
                const uint32_t b1 = __float_as_uint(v.y);
                const uint32_t b2 = __float_as_uint(v.z);
                const uint32_t b3 = __float_as_uint(v.w);
                if (b0 == 0xFF800000u) {
                } else if (b0 == 0x00000000u) {
                    ++n_pos_zero;
                } else if ((b0 & 0x7F800000u) != 0x7F800000u) {
                    atomicAdd(&hist[top_k_float_to_ordered_bits(b0) >> 20], 1);
                } else {
                    local_special = 1;
                }
                if (b1 == 0xFF800000u) {
                } else if (b1 == 0x00000000u) {
                    ++n_pos_zero;
                } else if ((b1 & 0x7F800000u) != 0x7F800000u) {
                    atomicAdd(&hist[top_k_float_to_ordered_bits(b1) >> 20], 1);
                } else {
                    local_special = 1;
                }
                if (b2 == 0xFF800000u) {
                } else if (b2 == 0x00000000u) {
                    ++n_pos_zero;
                } else if ((b2 & 0x7F800000u) != 0x7F800000u) {
                    atomicAdd(&hist[top_k_float_to_ordered_bits(b2) >> 20], 1);
                } else {
                    local_special = 1;
                }
                if (b3 == 0xFF800000u) {
                } else if (b3 == 0x00000000u) {
                    ++n_pos_zero;
                } else if ((b3 & 0x7F800000u) != 0x7F800000u) {
                    atomicAdd(&hist[top_k_float_to_ordered_bits(b3) >> 20], 1);
                } else {
                    local_special = 1;
                }
            }
            const int tail_begin = col_end & ~3;
            const int col = tail_begin + tid;
            if (col < col_end) {
                const uint32_t b = __float_as_uint(row_src[col]);
                if (b == 0xFF800000u) {
                } else if (b == 0x00000000u) {
                    ++n_pos_zero;
                } else if ((b & 0x7F800000u) != 0x7F800000u) {
                    atomicAdd(&hist[top_k_float_to_ordered_bits(b) >> 20], 1);
                } else {
                    local_special = 1;
                }
            }
        } else {
            for (int col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
                const uint32_t b = __float_as_uint(row_src[col]);
                if (b == 0xFF800000u) {
                } else if (b == 0x00000000u) {
                    ++n_pos_zero;
                } else if ((b & 0x7F800000u) != 0x7F800000u) {
                    atomicAdd(&hist[top_k_float_to_ordered_bits(b) >> 20], 1);
                } else {
                    local_special = 1;
                }
            }
        }

        const int wz = warp_reduce_sum<32>(n_pos_zero);
        if (lane == 0 && wz > 0) {
            atomicAdd(&hist[2048], wz);
            atomicAdd(&g_state_row[0], wz);
        }
        if (__syncthreads_or(local_special) && tid == 0) {
            atomicOr(&g_state_row[1], 1);
        }

#pragma unroll
        for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
            const int b = tid + i * BLOCK_SIZE;
            const int c = hist[b];
            if (c > 0) {
                atomicAdd(&g_hist_row[b], c);
            }
        }
    }

    // Flush every thread's global RED/ATOM writes to L2 before thread 0 signals completion.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = (atomicAdd(&g_state_row[2], 1) == (ctas_per_row - 1));
    }
    __syncthreads();
    if (!s_last) {
        return;
    }

    // Bypass Pascal L1/TEX cache with __ldcg so peer CTAs' L2 atomics are always observed.
#pragma unroll
    for (int i = 0; i < NBINS12 / BLOCK_SIZE; ++i) {
        const int b = tid + i * BLOCK_SIZE;
        hist[b] = __ldcg(&g_hist_row[b]);
    }
    __syncthreads();

    top_k_radix_12bit_reverse_scan_smem(
            hist, warp_sums, k,
            g_state_row[6], g_state_row[3], g_state_row[4], g_state_row[5]);
#else
    GGML_UNUSED_VARS(src, g_hist, g_state, ncols, ncols_scan, cols_per_blk, ctas_per_row, k, d_kv_valid_hint);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256, 3)
top_k_radix_12b_mcta_emit_sm60(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int32_t * __restrict__ g_state,
        int32_t * __restrict__ g_emit,
        uint32_t * __restrict__ g_piv_ord,
        int32_t * __restrict__ g_piv_col,
        int ncols,
        int ncols_scan,
        int cols_per_blk,
        int ctas_per_row,
        int k,
        const int32_t * __restrict__ d_kv_valid_hint) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = TOP_K_SM60_12B_BLOCK;
    constexpr int PIV_CAP    = TOP_K_SM60_12B_PIV_CAP;

    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;

    const int hint   = d_kv_valid_hint ? __ldcg(d_kv_valid_hint) : 0;
    const int n_scan = (hint > 0 && hint < ncols_scan) ? hint : ncols_scan;
    if (n_scan <= k) {
        if (blk == 0) {
            int * row_dst = dst + (size_t) row * k;
            for (int i = tid; i < k; i += BLOCK_SIZE) {
                row_dst[i] = i;
            }
        }
        return;
    }
    const int cpb = d_kv_valid_hint ? ((((n_scan + ctas_per_row - 1) / ctas_per_row) + 3) & ~3) : cols_per_blk;

    __shared__ top_k_sm60_12b_smem smem;
    __shared__ int      hist8[TOP_K_SM60_12B_NBINS8];
    __shared__ int      warp_sums[TOP_K_SM60_12B_NWARPS];
    __shared__ int      warp_gt[TOP_K_SM60_12B_NWARPS];
    __shared__ int      warp_tie[TOP_K_SM60_12B_NWARPS];
    __shared__ int      s_pos_zero_count;
    __shared__ int      s_total_finite;
    __shared__ int      s_b_piv;
    __shared__ int      s_gt_count;
    __shared__ int      s_piv_count;
    __shared__ int      s_out_gt;
    __shared__ int      s_piv_write;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;
    __shared__ int      s_ties_total;
    __shared__ int      s_last;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const float * row_src     = src + (size_t) row * ncols;
    int *         row_dst     = dst + (size_t) row * k;
    int32_t *     g_state_row = g_state + (size_t) row * 8;
    int32_t *     g_emit_row  = g_emit + (size_t) row * 2;

    const int pos_zero     = __ldcg(&g_state_row[0]);
    const int has_special  = __ldcg(&g_state_row[1]);
    const int b_piv        = __ldcg(&g_state_row[3]);
    const int gt_target    = __ldcg(&g_state_row[4]);
    const int piv_count    = __ldcg(&g_state_row[5]);
    const int total_finite = __ldcg(&g_state_row[6]);

    if (has_special != 0 || total_finite <= k) {
        if (blk == 0) {
            top_k_radix_12bit_smem_sm60_row(
                    row_src, row_dst, n_scan, k,
                    smem, hist8, warp_sums, warp_gt, warp_tie,
                    s_pos_zero_count, s_total_finite, s_b_piv, s_gt_count, s_piv_count,
                    s_out_gt, s_piv_write, s_prefix, s_prefix_mask, s_rank, s_ties_total);
        }
        return;
    }

    const int  need        = k - gt_target;
    const bool exact_ge    = (piv_count == need);
    const bool is_zero_piv = (b_piv == 2048 && pos_zero == piv_count);
    if (!exact_ge && (is_zero_piv || piv_count > PIV_CAP)) {
        if (blk == 0) {
            top_k_radix_12bit_smem_sm60_row(
                    row_src, row_dst, n_scan, k,
                    smem, hist8, warp_sums, warp_gt, warp_tie,
                    s_pos_zero_count, s_total_finite, s_b_piv, s_gt_count, s_piv_count,
                    s_out_gt, s_piv_write, s_prefix, s_prefix_mask, s_rank, s_ties_total);
        }
        return;
    }

    const bool compact_piv = !exact_ge;
    const int col_begin = blk * cpb;
    const int col_end   = min(col_begin + cpb, n_scan);

    uint32_t * g_piv_ord_row = g_piv_ord + (size_t) row * PIV_CAP;
    int32_t *  g_piv_col_row = g_piv_col + (size_t) row * PIV_CAP;

    if (col_begin < col_end) {
        uint32_t * piv_ord_dst = compact_piv ? g_piv_ord_row : nullptr;
        int32_t *  piv_col_dst = compact_piv ? g_piv_col_row : nullptr;
        int32_t *  piv_ctr_dst = compact_piv ? &g_emit_row[0] : nullptr;

        const bool vec4_ok = (((uintptr_t) row_src & 15) == 0);
        if (vec4_ok) {
            const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
            const int c4_begin = col_begin >> 2;
            const int c4_end   = col_end >> 2;
            for (int base4 = c4_begin; base4 < c4_end; base4 += BLOCK_SIZE) {
                const int c4 = base4 + tid;
                const bool valid = c4 < c4_end;
                const float4 v = valid ? row_v4[c4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                top_k_radix_12bit_warp_emit_f4(
                        v, c4, valid, b_piv, exact_ge, compact_piv,
                        lane, row_dst, &g_state_row[7], piv_ord_dst, piv_col_dst, piv_ctr_dst);
            }
            const int tail_begin = col_end & ~3;
            if (tail_begin < col_end && warp == 0) {
                const int col = tail_begin + lane;
                const bool valid = col < col_end;
                const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
                const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
                const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
                const int bin = fin ? (int) (key >> 20) : -1;
                const bool is_gt  = fin && (exact_ge ? (bin >= b_piv) : (bin > b_piv));
                const bool is_piv = compact_piv && fin && (bin == b_piv);
                const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
                if (gt_m) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&g_state_row[7], __popc(gt_m));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_gt) {
                        row_dst[base + __popc(gt_m & lane_lt_mask)] = col;
                    }
                }
                if (compact_piv) {
                    const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                    if (pv_m) {
                        int base = 0;
                        if (lane == 0) {
                            base = atomicAdd(&g_emit_row[0], __popc(pv_m));
                        }
                        base = __shfl_sync(0xffffffffu, base, 0);
                        if (is_piv) {
                            const int idx = base + __popc(pv_m & lane_lt_mask);
                            g_piv_ord_row[idx] = key;
                            g_piv_col_row[idx] = col;
                        }
                    }
                }
            }
        } else {
            for (int base = col_begin; base < col_end; base += BLOCK_SIZE) {
                const int col = base + tid;
                const bool valid = col < col_end;
                const uint32_t b = valid ? __float_as_uint(row_src[col]) : 0xFF800000u;
                const bool fin = valid && ((b & 0x7F800000u) != 0x7F800000u);
                const uint32_t key = fin ? top_k_float_to_ordered_bits(b) : 0u;
                const int bin = fin ? (int) (key >> 20) : -1;
                const bool is_gt  = fin && (exact_ge ? (bin >= b_piv) : (bin > b_piv));
                const bool is_piv = compact_piv && fin && (bin == b_piv);
                const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
                if (gt_m) {
                    int base_out = 0;
                    if (lane == 0) {
                        base_out = atomicAdd(&g_state_row[7], __popc(gt_m));
                    }
                    base_out = __shfl_sync(0xffffffffu, base_out, 0);
                    if (is_gt) {
                        row_dst[base_out + __popc(gt_m & lane_lt_mask)] = col;
                    }
                }
                if (compact_piv) {
                    const uint32_t pv_m = __ballot_sync(0xffffffffu, is_piv);
                    if (pv_m) {
                        int base_pv = 0;
                        if (lane == 0) {
                            base_pv = atomicAdd(&g_emit_row[0], __popc(pv_m));
                        }
                        base_pv = __shfl_sync(0xffffffffu, base_pv, 0);
                        if (is_piv) {
                            const int idx = base_pv + __popc(pv_m & lane_lt_mask);
                            g_piv_ord_row[idx] = key;
                            g_piv_col_row[idx] = col;
                        }
                    }
                }
            }
        }
    }

    if (exact_ge) {
        return;
    }

    // Flush every thread's global pivot stores and RED/ATOM ops to L2 before thread 0 signals completion.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = (atomicAdd(&g_emit_row[1], 1) == (ctas_per_row - 1));
    }
    __syncthreads();
    if (!s_last) {
        return;
    }

    for (int idx = tid; idx < piv_count; idx += BLOCK_SIZE) {
        smem.piv.piv_ord[idx] = __ldcg(&g_piv_ord_row[idx]);
        smem.piv.piv_col[idx] = __ldcg(&g_piv_col_row[idx]);
    }
    if (tid == 0) {
        s_prefix      = (uint32_t) b_piv << 20;
        s_prefix_mask = 0xFFF00000u;
        s_rank        = need;
        s_out_gt      = gt_target;
        s_ties_total  = 0;
    }
    __syncthreads();

    top_k_radix_12bit_finish_piv_smem(
            row_src, row_dst, n_scan, k, gt_target, need, piv_count,
            smem.piv.piv_ord, smem.piv.piv_col, hist8, warp_sums, warp_tie,
            s_prefix, s_prefix_mask, s_rank, s_out_gt, s_piv_write, s_ties_total);
#else
    GGML_UNUSED_VARS(src, dst, g_state, g_emit, g_piv_ord, g_piv_col, ncols, ncols_scan, cols_per_blk, ctas_per_row, k, d_kv_valid_hint);
    NO_DEVICE_CODE;
#endif
}

static void top_k_sm60_decode_12b_mcta_cuda(
        ggml_cuda_pool & pool,
        const float * src,
        int * dst,
        int ncols,
        int ncols_scan,
        int nrows,
        int k,
        int nsm,
        const int32_t * d_kv_valid_hint,
        cudaStream_t stream) {
    int ctas_per_row = std::min(14, std::max(2, nsm / nrows));
    const int max_ctas_by_cols = std::max(1, (ncols_scan + 1023) / 1024);
    ctas_per_row = std::min(ctas_per_row, max_ctas_by_cols);
    const int cols_per_blk = (((ncols_scan + ctas_per_row - 1) / ctas_per_row) + 3) & ~3;

    const size_t hist_u32    = (size_t) nrows * TOP_K_SM60_12B_NBINS;
    const size_t state_u32   = (size_t) nrows * 8;
    const size_t emit_u32    = (size_t) nrows * 2;
    const size_t zero_u32    = hist_u32 + state_u32 + emit_u32;
    const size_t piv_off_u32 = (zero_u32 + 3u) & ~((size_t) 3u);
    const size_t piv_u32     = (size_t) nrows * TOP_K_SM60_12B_PIV_CAP;
    const size_t total_u32   = piv_off_u32 + 2u * piv_u32;

    ggml_cuda_pool_alloc<uint32_t> scratch_alloc(pool, total_u32);
    uint32_t * base      = scratch_alloc.get();
    int32_t *  g_hist    = reinterpret_cast<int32_t *>(base);
    int32_t *  g_state   = reinterpret_cast<int32_t *>(base + hist_u32);
    int32_t *  g_emit    = reinterpret_cast<int32_t *>(base + hist_u32 + state_u32);
    uint32_t * g_piv_ord = base + piv_off_u32;
    int32_t *  g_piv_col = reinterpret_cast<int32_t *>(base + piv_off_u32 + piv_u32);

    CUDA_CHECK(cudaMemsetAsync(base, 0, zero_u32 * sizeof(uint32_t), stream));

    const dim3 grid_mcta((unsigned int) ctas_per_row, (unsigned int) nrows);
    top_k_radix_12b_mcta_hist_sm60<<<grid_mcta, TOP_K_SM60_12B_BLOCK, 0, stream>>>(
            src, g_hist, g_state, ncols, ncols_scan, cols_per_blk, ctas_per_row, k, d_kv_valid_hint);
    top_k_radix_12b_mcta_emit_sm60<<<grid_mcta, TOP_K_SM60_12B_BLOCK, 0, stream>>>(
            src, dst, g_state, g_emit, g_piv_ord, g_piv_col, ncols, ncols_scan, cols_per_blk, ctas_per_row, k, d_kv_valid_hint);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Strict total order matching top_k_float_to_ordered + lowest-column tie-breaking.
// Sentinel slots use col == INT_MAX (never valid since ncols <= INT_MAX) so key == 0u (-NaN) remains valid.
static __device__ __forceinline__ bool top_k_pair_better(
        uint32_t ord_a, int32_t col_a,
        uint32_t ord_b, int32_t col_b) {
    const bool va = (col_a != INT_MAX);
    const bool vb = (col_b != INT_MAX);
    if (va != vb) {
        return va;
    }
    if (!va) {
        return false;
    }
    if (ord_a != ord_b) {
        return ord_a > ord_b;
    }
    return col_a < col_b;
}

template<int BLOCK_SIZE>
static __device__ __forceinline__ void top_k_bitonic_sort_desc_smem(
        uint32_t * s_ord,
        int32_t  * s_col,
        int        n_sort) {
    const int tid  = threadIdx.x;
    const int half = n_sort >> 1;
    for (int size = 2; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = tid; pair < half; pair += BLOCK_SIZE) {
                const int i = ((pair & ~(stride - 1)) << 1) | (pair & (stride - 1));
                const int j = i | stride;
                const bool desc = ((i & size) == 0);
                const uint32_t oi = s_ord[i];
                const int32_t  ci = s_col[i];
                const uint32_t oj = s_ord[j];
                const int32_t  cj = s_col[j];
                const bool swap = desc ? top_k_pair_better(oj, cj, oi, ci)
                                       : top_k_pair_better(oi, ci, oj, cj);
                if (swap) {
                    s_ord[i] = oj;
                    s_col[i] = cj;
                    s_ord[j] = oi;
                    s_col[j] = ci;
                }
            }
            // For stride <= 32, each 64-element group is owned exclusively by one warp (pair/32 % 8 == warp).
            // Sync whole block before cross-warp stages (stride >= 64 or transitioning into them) and at completion.
            if (stride >= 64 || (stride == 1 && (size >= 64 || size == n_sort))) {
                __syncthreads();
            } else {
                __syncwarp();
            }
        }
    }
}

template<bool PASS0, bool MATCH_GE>
static __device__ __forceinline__ bool top_k_sm60_smallk_match(
        uint32_t key,
        int      shift,
        uint32_t prefix,
        uint32_t prefix_mask,
        int      b_thr) {
    if (!PASS0 && (key & prefix_mask) != prefix) {
        return false;
    }
    const int byte = (int) ((key >> shift) & 0xFFu);
    return MATCH_GE ? (byte >= b_thr) : (byte > b_thr);
}

template<int BLOCK_SIZE, bool PASS0, bool MATCH_GE>
static __device__ __forceinline__ void top_k_sm60_smallk_collect(
        const float * __restrict__ row_src,
        uint32_t   col_begin,
        uint32_t   col_end,
        bool       vec4_ok,
        int        shift,
        uint32_t   prefix,
        uint32_t   prefix_mask,
        int        b_thr,
        int        dst_offset,
        int *      s_cnt,
        uint32_t * out_ord,
        int32_t  * out_col) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    if (vec4_ok) {
        const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
        const uint32_t c4_begin = col_begin >> 2;
        const uint32_t c4_end   = col_end >> 2;
        for (uint32_t base4 = c4_begin; base4 < c4_end; base4 += BLOCK_SIZE) {
            const uint32_t c4 = base4 + (uint32_t) tid;
            const bool valid = (c4 < c4_end);
            const float4 v = valid ? __ldg(&row_v4[c4]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t col0 = c4 << 2;
            const uint32_t k0 = top_k_float_to_ordered(v.x);
            const uint32_t k1 = top_k_float_to_ordered(v.y);
            const uint32_t k2 = top_k_float_to_ordered(v.z);
            const uint32_t k3 = top_k_float_to_ordered(v.w);
            const bool m0 = valid && top_k_sm60_smallk_match<PASS0, MATCH_GE>(k0, shift, prefix, prefix_mask, b_thr);
            const bool m1 = valid && top_k_sm60_smallk_match<PASS0, MATCH_GE>(k1, shift, prefix, prefix_mask, b_thr);
            const bool m2 = valid && top_k_sm60_smallk_match<PASS0, MATCH_GE>(k2, shift, prefix, prefix_mask, b_thr);
            const bool m3 = valid && top_k_sm60_smallk_match<PASS0, MATCH_GE>(k3, shift, prefix, prefix_mask, b_thr);
            const int cnt = (int) m0 + (int) m1 + (int) m2 + (int) m3;
            int w_exc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, w_exc, off);
                if (lane >= off) {
                    w_exc += n;
                }
            }
            const int w_tot = __shfl_sync(0xffffffffu, w_exc, 31);
            if (w_tot > 0) {
                int w_base = 0;
                if (lane == 0) {
                    w_base = atomicAdd(s_cnt, w_tot);
                }
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                int dst_i = dst_offset + w_base + w_exc - cnt;
                if (m0) { out_ord[dst_i] = k0; out_col[dst_i] = (int32_t) (col0 + 0u); ++dst_i; }
                if (m1) { out_ord[dst_i] = k1; out_col[dst_i] = (int32_t) (col0 + 1u); ++dst_i; }
                if (m2) { out_ord[dst_i] = k2; out_col[dst_i] = (int32_t) (col0 + 2u); ++dst_i; }
                if (m3) { out_ord[dst_i] = k3; out_col[dst_i] = (int32_t) (col0 + 3u); }
            }
        }
        const uint32_t tail_begin = col_end & ~3u;
        if (tail_begin < col_end && warp == 0) {
            const uint32_t col = tail_begin + (uint32_t) lane;
            const bool valid = (col < col_end);
            const uint32_t key = valid ? top_k_float_to_ordered(__ldg(&row_src[col])) : 0u;
            const bool m = valid && top_k_sm60_smallk_match<PASS0, MATCH_GE>(key, shift, prefix, prefix_mask, b_thr);
            const uint32_t mask = __ballot_sync(0xffffffffu, m);
            if (mask) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(s_cnt, __popc(mask));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (m) {
                    const int dst_i = dst_offset + base + __popc(mask & lane_lt_mask);
                    out_ord[dst_i] = key;
                    out_col[dst_i] = (int32_t) col;
                }
            }
        }
    } else {
        for (uint32_t base = col_begin; base < col_end; base += BLOCK_SIZE) {
            const uint32_t col = base + (uint32_t) tid;
            const bool valid = (col < col_end);
            const uint32_t key = valid ? top_k_float_to_ordered(__ldg(&row_src[col])) : 0u;
            const bool m = valid && top_k_sm60_smallk_match<PASS0, MATCH_GE>(key, shift, prefix, prefix_mask, b_thr);
            const uint32_t mask = __ballot_sync(0xffffffffu, m);
            if (mask) {
                int w_base = 0;
                if (lane == 0) {
                    w_base = atomicAdd(s_cnt, __popc(mask));
                }
                w_base = __shfl_sync(0xffffffffu, w_base, 0);
                if (m) {
                    const int dst_i = dst_offset + w_base + __popc(mask & lane_lt_mask);
                    out_ord[dst_i] = key;
                    out_col[dst_i] = (int32_t) col;
                }
            }
        }
    }
}

// 2-stage zero-memset, zero-global-atomic small-k TOP_K for Pascal sm_60 (1 <= k <= 64, ncols >= 4096, nrows <= 8).
// Stage 1: per-CTA 8-bit MSB radix select with SMEM compaction + bitonic sort when cand_tot <= 512.
static __global__ void __launch_bounds__(256)
top_k_sm60_smallk_stage1(
        const float * __restrict__ src,
        uint32_t * __restrict__ g_cand_ord,
        int32_t  * __restrict__ g_cand_col,
        int ncols,
        int ncols_scan,
        int cols_per_blk,
        int n_ctas,
        int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE    = 256;
    constexpr int NBINS         = 256;
    constexpr int NWARPS        = 8;
    constexpr int SMEM_CAND_CAP = 512;

    __shared__ int      hist[NBINS];          // 1 KB
    __shared__ uint32_t s_ord[SMEM_CAND_CAP]; // 2 KB
    __shared__ int32_t  s_col[SMEM_CAND_CAP]; // 2 KB
    __shared__ int      warp_sums[NWARPS];
    __shared__ int      warp_gt[NWARPS];
    __shared__ int      warp_tie[NWARPS];
    __shared__ int      s_b_thr;
    __shared__ int      s_gt_before;
    __shared__ int      s_eq_bin;
    __shared__ int      s_cnt;

    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    uint32_t * row_cand_ord = g_cand_ord + ((size_t) row * (size_t) n_ctas + (size_t) blk) * (size_t) k;
    int32_t  * row_cand_col = g_cand_col + ((size_t) row * (size_t) n_ctas + (size_t) blk) * (size_t) k;

    const int64_t col_begin_64 = (int64_t) blk * cols_per_blk;
    const int64_t col_end_64   = min(col_begin_64 + cols_per_blk, (int64_t) ncols_scan);
    if (col_begin_64 >= col_end_64) {
        if (tid < k) {
            row_cand_ord[tid] = 0u;
            row_cand_col[tid] = INT_MAX;
        }
        return;
    }

    const uint32_t col_begin = (uint32_t) col_begin_64;
    const uint32_t col_end   = (uint32_t) col_end_64;
    const float *  row_src   = src + (size_t) row * (size_t) ncols;
    const bool     vec4_ok   = (((uintptr_t) row_src & 15) == 0);

    uint32_t prefix      = 0u;
    uint32_t prefix_mask = 0u;
    int      need        = k;
    int      out_pos     = 0;

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        if (tid == 0) {
            s_cnt = 0;
        }
        __syncthreads();

        // Build 8-bit histogram over elements matching current prefix.
        if (vec4_ok) {
            const float4 * row_v4 = reinterpret_cast<const float4 *>(row_src);
            const uint32_t c4_begin = col_begin >> 2;
            const uint32_t c4_end   = col_end >> 2;
            if (shift == 24) {
                for (uint32_t c4 = c4_begin + (uint32_t) tid; c4 < c4_end; c4 += BLOCK_SIZE) {
                    const float4 v = __ldg(&row_v4[c4]);
                    atomicAdd(&hist[top_k_float_to_ordered(v.x) >> 24], 1);
                    atomicAdd(&hist[top_k_float_to_ordered(v.y) >> 24], 1);
                    atomicAdd(&hist[top_k_float_to_ordered(v.z) >> 24], 1);
                    atomicAdd(&hist[top_k_float_to_ordered(v.w) >> 24], 1);
                }
                const uint32_t tail_begin = col_end & ~3u;
                const uint32_t col = tail_begin + (uint32_t) tid;
                if (col < col_end) {
                    atomicAdd(&hist[top_k_float_to_ordered(__ldg(&row_src[col])) >> 24], 1);
                }
            } else {
                for (uint32_t c4 = c4_begin + (uint32_t) tid; c4 < c4_end; c4 += BLOCK_SIZE) {
                    const float4 v = __ldg(&row_v4[c4]);
                    const uint32_t k0 = top_k_float_to_ordered(v.x);
                    const uint32_t k1 = top_k_float_to_ordered(v.y);
                    const uint32_t k2 = top_k_float_to_ordered(v.z);
                    const uint32_t k3 = top_k_float_to_ordered(v.w);
                    if ((k0 & prefix_mask) == prefix) { atomicAdd(&hist[(k0 >> shift) & 0xFFu], 1); }
                    if ((k1 & prefix_mask) == prefix) { atomicAdd(&hist[(k1 >> shift) & 0xFFu], 1); }
                    if ((k2 & prefix_mask) == prefix) { atomicAdd(&hist[(k2 >> shift) & 0xFFu], 1); }
                    if ((k3 & prefix_mask) == prefix) { atomicAdd(&hist[(k3 >> shift) & 0xFFu], 1); }
                }
                const uint32_t tail_begin = col_end & ~3u;
                const uint32_t col = tail_begin + (uint32_t) tid;
                if (col < col_end) {
                    const uint32_t key = top_k_float_to_ordered(__ldg(&row_src[col]));
                    if ((key & prefix_mask) == prefix) {
                        atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
                    }
                }
            }
        } else {
            if (shift == 24) {
                for (uint32_t col = col_begin + (uint32_t) tid; col < col_end; col += BLOCK_SIZE) {
                    atomicAdd(&hist[top_k_float_to_ordered(__ldg(&row_src[col])) >> 24], 1);
                }
            } else {
                for (uint32_t col = col_begin + (uint32_t) tid; col < col_end; col += BLOCK_SIZE) {
                    const uint32_t key = top_k_float_to_ordered(__ldg(&row_src[col]));
                    if ((key & prefix_mask) == prefix) {
                        atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
                    }
                }
            }
        }
        __syncthreads();

        // Descending inclusive scan over rbin = 255 - tid to find threshold byte b_thr.
        const int rbin = NBINS - 1 - tid;
        const int v = hist[rbin];
        int scan = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) {
                scan += n;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = scan;
        }
        __syncthreads();

        int w_off = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (w < warp) {
                w_off += warp_sums[w];
            }
        }
        const int incl = scan + w_off;
        const int excl = incl - v;
        if ((excl < need && incl >= need) || (rbin == 0 && incl < need)) {
            s_b_thr     = rbin;
            s_gt_before = excl;
            s_eq_bin    = v;
        }
        __syncthreads();

        const int b_thr     = s_b_thr;
        const int gt_before = s_gt_before;
        const int eq_bin    = s_eq_bin;
        const int cand_tot  = gt_before + eq_bin;

        if (cand_tot <= SMEM_CAND_CAP) {
            // Fast path (typical 1-pass completion): collect all >= b_thr into SMEM and bitonic-sort top need.
            if (shift == 24) {
                top_k_sm60_smallk_collect<BLOCK_SIZE, true, true>(
                        row_src, col_begin, col_end, vec4_ok, shift, prefix, prefix_mask, b_thr,
                        0, &s_cnt, s_ord, s_col);
            } else {
                top_k_sm60_smallk_collect<BLOCK_SIZE, false, true>(
                        row_src, col_begin, col_end, vec4_ok, shift, prefix, prefix_mask, b_thr,
                        0, &s_cnt, s_ord, s_col);
            }
            __syncthreads();

            const int n_found = s_cnt;
            const int n_emit  = (n_found < need) ? n_found : need;
            if (n_found > need) {
                int n_sort = 2;
                while (n_sort < n_found) {
                    n_sort <<= 1;
                }
                for (int idx = n_found + tid; idx < n_sort; idx += BLOCK_SIZE) {
                    s_ord[idx] = 0u;
                    s_col[idx] = INT_MAX;
                }
                __syncthreads();
                top_k_bitonic_sort_desc_smem<BLOCK_SIZE>(s_ord, s_col, n_sort);
            }
            if (tid < n_emit) {
                row_cand_ord[out_pos + tid] = s_ord[tid];
                row_cand_col[out_pos + tid] = s_col[tid];
            }
            out_pos += n_emit;
            break;
        }

        if (shift > 0) {
            // Emit strictly > b_thr items into this CTA's candidate slot and narrow prefix to b_thr.
            if (gt_before > 0) {
                if (shift == 24) {
                    top_k_sm60_smallk_collect<BLOCK_SIZE, true, false>(
                            row_src, col_begin, col_end, vec4_ok, shift, prefix, prefix_mask, b_thr,
                            out_pos, &s_cnt, row_cand_ord, row_cand_col);
                } else {
                    top_k_sm60_smallk_collect<BLOCK_SIZE, false, false>(
                            row_src, col_begin, col_end, vec4_ok, shift, prefix, prefix_mask, b_thr,
                            out_pos, &s_cnt, row_cand_ord, row_cand_col);
                }
                __syncthreads();
            }
            out_pos     += gt_before;
            need        -= gt_before;
            prefix      |= ((uint32_t) b_thr << shift);
            prefix_mask |= (0xFFu << shift);
            continue;
        }

        // shift == 0 with cand_tot > 512 (degenerate heavy ties): emit all > thr and first (need - gt_before) == thr ascending.
        const uint32_t thr     = prefix | (uint32_t) b_thr;
        const int      gt_end  = out_pos + gt_before;
        const int      out_end = out_pos + need;
        int            gt_pos  = out_pos;
        int            tie_pos = gt_end;
        for (uint32_t tile = col_begin; tile < col_end; tile += BLOCK_SIZE) {
            const uint32_t col   = tile + (uint32_t) tid;
            const bool     valid = (col < col_end);
            const uint32_t key   = valid ? top_k_float_to_ordered(__ldg(&row_src[col])) : 0u;
            const bool     is_gt  = valid && (gt_pos < gt_end) && ((key & 0xFFFFFF00u) == prefix) && (key > thr);
            const bool     is_tie = valid && (tie_pos < out_end) && (key == thr);
            const uint32_t gt_mask  = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
            if (lane == 0) {
                warp_gt[warp]  = __popc(gt_mask);
                warp_tie[warp] = __popc(tie_mask);
            }
            __syncthreads();
            int gt_base  = gt_pos;
            int tile_gt  = 0;
            int tie_base = tie_pos;
            int tile_tie = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (w < warp) {
                    gt_base  += warp_gt[w];
                    tie_base += warp_tie[w];
                }
                tile_gt  += warp_gt[w];
                tile_tie += warp_tie[w];
            }
            if (is_gt) {
                const int pos = gt_base + __popc(gt_mask & lane_lt_mask);
                row_cand_ord[pos] = key;
                row_cand_col[pos] = (int32_t) col;
            }
            if (is_tie) {
                const int pos = tie_base + __popc(tie_mask & lane_lt_mask);
                if (pos < out_end) {
                    row_cand_ord[pos] = key;
                    row_cand_col[pos] = (int32_t) col;
                }
            }
            gt_pos  += tile_gt;
            tie_pos += tile_tie;
            if (gt_pos >= gt_end && tie_pos >= out_end) {
                break;
            }
            __syncthreads();
        }
        out_pos = (tie_pos < out_end) ? tie_pos : out_end;
    }

    // Pad unused slots (when CTA slice had < k elements) with sentinel (0u, INT_MAX).
    if (out_pos + tid < k) {
        row_cand_ord[out_pos + tid] = 0u;
        row_cand_col[out_pos + tid] = INT_MAX;
    }
#else
    GGML_UNUSED_VARS(src, g_cand_ord, g_cand_col, ncols, ncols_scan, cols_per_blk, n_ctas, k);
    NO_DEVICE_CODE;
#endif
}

// Stage 2: merge n_cand = n_ctas * k (<= 2048) candidates per row via in-SMEM bitonic sort.
static __global__ void __launch_bounds__(256)
top_k_sm60_smallk_stage2(
        const uint32_t * __restrict__ g_cand_ord,
        const int32_t  * __restrict__ g_cand_col,
        int * __restrict__ dst,
        int n_cand,
        int n_sort,
        int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ != 610
    constexpr int BLOCK_SIZE = 256;
    constexpr int MAX_CAND   = 2048;

    __shared__ uint32_t s_ord[MAX_CAND]; // 8 KB
    __shared__ int32_t  s_col[MAX_CAND]; // 8 KB

    const int row = blockIdx.y;
    const int tid = threadIdx.x;

    const uint32_t * row_cand_ord = g_cand_ord + (size_t) row * (size_t) n_cand;
    const int32_t  * row_cand_col = g_cand_col + (size_t) row * (size_t) n_cand;

    for (int idx = tid; idx < n_sort; idx += BLOCK_SIZE) {
        if (idx < n_cand) {
            s_ord[idx] = row_cand_ord[idx];
            s_col[idx] = row_cand_col[idx];
        } else {
            s_ord[idx] = 0u;
            s_col[idx] = INT_MAX;
        }
    }
    __syncthreads();

    top_k_bitonic_sort_desc_smem<BLOCK_SIZE>(s_ord, s_col, n_sort);

    if (tid < k) {
        dst[(size_t) row * (size_t) k + (size_t) tid] = s_col[tid];
    }
#else
    GGML_UNUSED_VARS(g_cand_ord, g_cand_col, dst, n_cand, n_sort, k);
    NO_DEVICE_CODE;
#endif
}

static void top_k_sm60_smallk_cuda(
        ggml_cuda_pool & pool,
        const float * src,
        int * dst,
        int ncols,
        int ncols_scan,
        int nrows,
        int k,
        cudaStream_t stream) {
    const int n_ctas = (ncols_scan >= 32768) ? 32 : ((ncols_scan >= 16384) ? 16 : 8);
    const int cols_per_blk = (int) ((((int64_t) ncols_scan + n_ctas - 1) / n_ctas + 3) & ~((int64_t) 3));
    const int n_cand = n_ctas * k; // <= 32 * 64 = 2048
    const int n_sort = std::max(2, next_power_of_2(n_cand));

    const size_t cand_u32    = (size_t) nrows * (size_t) n_cand;
    const size_t col_off_u32 = (cand_u32 + 3u) & ~((size_t) 3u);
    const size_t total_u32   = col_off_u32 + cand_u32;

    ggml_cuda_pool_alloc<uint32_t> scratch_alloc(pool, total_u32);
    uint32_t * g_cand_ord = scratch_alloc.get();
    int32_t  * g_cand_col = reinterpret_cast<int32_t *>(g_cand_ord + col_off_u32);

    const dim3 grid1((unsigned int) n_ctas, (unsigned int) nrows);
    const dim3 grid2(1u, (unsigned int) nrows);
    top_k_sm60_smallk_stage1<<<grid1, 256, 0, stream>>>(
            src, g_cand_ord, g_cand_col, ncols, ncols_scan, cols_per_blk, n_ctas, k);
    top_k_sm60_smallk_stage2<<<grid2, 256, 0, stream>>>(
            g_cand_ord, g_cand_col, dst, n_cand, n_sort, k);
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static __global__ void k_top_k_all(int * __restrict__ dst, const int ncols) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
        dst[(size_t) row*ncols + i] = i;
    }
}

static void top_k_launch(
        ggml_backend_cuda_context & ctx,
        const float * src0_d,
        int * dst_d,
        int64_t ncols,
        int64_t nrows,
        int64_t k,
        bool allow_kv_clamp) {
    cudaStream_t     stream = ctx.stream();
    ggml_cuda_pool & pool   = ctx.pool();

    static const bool all_fast = getenv("GGML_CUDA_TOP_K_ALL") == nullptr || atoi(getenv("GGML_CUDA_TOP_K_ALL")) != 0;
    if (all_fast && k == ncols && ncols <= INT_MAX && nrows <= INT_MAX) {
        k_top_k_all<<<dim3((unsigned int) nrows), dim3(256), 0, stream>>>(dst_d, (int) ncols);
        return;
    }
    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    {
        const int cc = ggml_cuda_info().devices[device].cc;
        const bool is_sm60 = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610 &&
                             ggml_cuda_info().devices[device].warp_size == 32;
        const bool match_smallk = top_k_sm60_smallk_enabled() && is_sm60 &&
                                  nrows >= 1 && nrows <= 8 && ncols >= 4096 && ncols <= INT_MAX &&
                                  k >= 1 && k <= 64 && k < ncols;
        const bool match_12b_mcta = top_k_sm60_decode_12b_mcta_enabled() && is_sm60 &&
                                    nrows >= 1 && nrows <= 8 && ncols >= 4096 && ncols <= INT_MAX &&
                                    k >= 1 && k <= 2048 && k < ncols;
        const bool match_legacy_dec = (top_k_sm60_decode_mcta_enabled() || top_k_sm60_decode_fast12_enabled()) && is_sm60 &&
                                      nrows >= 1 && nrows <= 16 && ncols >= 2048 && ncols <= 65536 &&
                                      k >= 256 && k < ncols;
        if (match_smallk || match_12b_mcta || match_legacy_dec) {
            int ncols_scan = (int) ncols;
            const bool kv_clamp = allow_kv_clamp && top_k_sm60_kv_clamp_enabled();
            const int32_t * d_kv_hint = nullptr;
            if (kv_clamp) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) {
                    if (cap_status == cudaStreamCaptureStatusNone) {
                        ctx.sync_kv_valid_hint_async(stream);
                        const int hint = ggml_cuda_get_kv_valid_hint();
                        if (hint > 0 && hint <= (int) k) {
                            top_k_iota_sm60<<<(unsigned int) nrows, 256, 0, stream>>>(dst_d, (int) k, k);
                            return;
                        }
                        if (hint > (int) k && hint < (int) ncols) {
                            ncols_scan = hint;
                        }
                    } else {
                        d_kv_hint = ctx.get_d_kv_valid_hint();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (match_smallk && ncols_scan >= 4096 && k < ncols_scan) {
                top_k_sm60_smallk_cuda(
                        pool, src0_d, dst_d, (int) ncols, ncols_scan, (int) nrows, (int) k, stream);
                return;
            }
            if (match_legacy_dec && top_k_sm60_decode_mcta_enabled() && ncols_scan <= 65536) {
                top_k_sm60_decode_mcta_cuda(
                        pool, src0_d, dst_d, (int) ncols, ncols_scan, (int) nrows, (int) k,
                        ggml_cuda_info().devices[device].nsm, stream);
                return;
            }
            if (match_12b_mcta && ncols_scan >= 4096 && k < ncols_scan) {
                top_k_sm60_decode_12b_mcta_cuda(
                        pool, src0_d, dst_d, (int) ncols, ncols_scan, (int) nrows, (int) k,
                        ggml_cuda_info().devices[device].nsm, d_kv_hint, stream);
                return;
            }
            if (match_legacy_dec && top_k_sm60_decode_fast12_enabled() && ncols_scan <= 65536) {
                top_k_radix_12bit_smem_sm60<<<(unsigned int) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, ncols_scan, (int) k, d_kv_hint);
                return;
            }
        }
    }
#endif

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int cc = ggml_cuda_info().devices[device].cc;
        if ((top_k_sm60_fast12_enabled() || top_k_sm60_fast11_enabled()) &&
                GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA && cc != 610 &&
                nrows >= 128 && ncols >= 2048 && ncols <= 65536 && k >= 256 && k < ncols &&
                ggml_cuda_info().devices[device].warp_size == 32) {
            int ncols_scan = (int) ncols;
            const int32_t * d_kv_hint = nullptr;
            if (allow_kv_clamp && top_k_sm60_kv_clamp_enabled()) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) {
                    if (cap_status == cudaStreamCaptureStatusNone) {
                        ctx.sync_kv_valid_hint_async(stream);
                        const int hint = ggml_cuda_get_kv_valid_hint();
                        // Note: do NOT take the top_k_iota_sm60 shortcut in prefill (nrows >= 128);
                        // it caused a 5-logit shift on greedy32k (pre-existing in 5d2d8017f).
                        if (hint > (int) k && hint < (int) ncols) {
                            ncols_scan = hint;
                        }
                    } else {
                        d_kv_hint = ctx.get_d_kv_valid_hint();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (top_k_sm60_fast12_enabled()) {
                top_k_radix_12bit_smem_sm60<<<(unsigned int) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, ncols_scan, (int) k, d_kv_hint);
            } else {
                top_k_radix_11bit_smem_sm60<<<(unsigned int) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, ncols_scan, (int) k);
            }
            return;
        }
        if (top_k_1blk_enabled() && nrows >= 128 && k > 0 && k < ncols && ggml_cuda_info().devices[device].warp_size == 32) {
            top_k_radix_1blk_per_row<256, 8><<<(unsigned int) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
            return;
        }
#endif
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const int64_t k     = dst->ne[0];
    top_k_launch(ctx, src0_d, dst_d, ncols, nrows, k, src0->op == GGML_OP_LIGHTNING_INDEXER);
}

bool ggml_cuda_op_top_k_slice(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int64_t row_start, int64_t row_count) {
    if (dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(int32_t) || src0->ne[0] > INT_MAX) {
        return false;
    }
    if (row_start < 0 || row_count <= 0 ||
            row_start + row_count > src0->ne[1] ||
            row_start + row_count > dst->ne[1]) {
        return false;
    }
    const float * src0_d = (const float *) ((const char *) src0->data + (size_t) row_start * src0->nb[1]);
    int *         dst_d  = (int         *) ((      char *)  dst->data + (size_t) row_start *  dst->nb[1]);
    top_k_launch(ctx, src0_d, dst_d, src0->ne[0], row_count, dst->ne[0], src0->op == GGML_OP_LIGHTNING_INDEXER);
    return true;
}
