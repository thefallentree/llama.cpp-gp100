#include "common.cuh"
#include <algorithm>
#include "common-reduce.cuh"
#include "common-context.cuh"
#include "common-arch.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_bounds_store {
    uint32_t data;

    __device__ mm_ids_bounds_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_bounds_store) == 4, "unexpected size for mm_ids_bounds_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_bounds_pow2 { static constexpr int value = 2*mm_ids_bounds_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_bounds_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_bounds_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_bounds_experts(
        mm_ids_bounds_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        // Skipped slots (expert_found < 0) are not compacted into expert_bounds[0..n_experts].
        nex_prev += (expert_found >= 0 && expert_found < expert);
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_bounds_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_bounds_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_bounds_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_bounds_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
}

constexpr int bounds_n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to per-expert bounds (pre-#31047 layout for sm_60 kernels)
// and zeroes dst rows for skipped slots (id < 0).
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_bounds_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse,
        const int ne_store, float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    // Blocks after the expert blocks zero the dst rows of skipped slots (id < 0).
    if (int(blockIdx.x) >= n_experts) {
        const int nblocks = gridDim.x - n_experts;
        for (int it = blockIdx.x - n_experts; it < n_tokens; it += nblocks) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if (ids[it*si1 + iex] >= 0) {
                    continue;
                }
                float * dst_row = dst + it*stride_col_dst + iex*stride_channel_dst;
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    dst_row[i] = 0.0f;
                }
            }
        }
        return;
    }

    const int expert = int(blockIdx.x);

    extern __shared__ char data_mm_ids_bounds[];
    mm_ids_bounds_store * store = (mm_ids_bounds_store *) data_mm_ids_bounds;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index in shared store for this chunk.

    if constexpr (n_expert_used_template == 0) {
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;
                check_bounds_experts<true, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        const int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;
                check_bounds_experts<true, false>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_bounds_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;
                check_bounds_experts<false, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_bounds_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_bounds_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        constexpr int neu_padded = mm_ids_bounds_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded;

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + bounds_n_unroll*warp_size <= ne_store; it0 += bounds_n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < bounds_n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;
                check_bounds_experts<true, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        const int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += bounds_n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < bounds_n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;
                check_bounds_experts<true, false>(store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_bounds_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += bounds_n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < bounds_n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;
                check_bounds_experts<false, true>(store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_bounds_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_bounds_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert == n_experts - 1) {
        expert_bounds[n_experts] = nex_prev + n_dumped;
    }
}

template <int n_expert_used_template>
static void launch_mm_ids_bounds_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_bounds_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_bounds_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_bounds_helper<n_expert_used_template>, smpbo);

    const int nblocks_zero = std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
    const dim3 num_blocks(n_experts + nblocks_zero, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : bounds_n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(
        smpbo - ne_shared_pad * sizeof(mm_ids_bounds_store),
        (size_t) n_tokens * std::max(1, n_expert_used_var) * sizeof(mm_ids_bounds_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_bounds_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_bounds_store);
    mm_ids_bounds_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse,
         (int) ne_store, dst, nrows, stride_channel_dst, stride_col_dst);
}

void ggml_cuda_launch_mm_ids_bounds_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_bounds_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  4:
            launch_mm_ids_bounds_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  6:
            launch_mm_ids_bounds_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  8:
            launch_mm_ids_bounds_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 10:
            launch_mm_ids_bounds_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 16:
            launch_mm_ids_bounds_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 32:
            launch_mm_ids_bounds_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            launch_mm_ids_bounds_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
    }
}
