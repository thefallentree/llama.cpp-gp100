#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

static __device__ __forceinline__ uint32_t topk_logits_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

static __device__ __forceinline__ float topk_logits_ordered_to_float(uint32_t key) {
    const uint32_t mask = ((key >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(key ^ mask);
}

static __device__ __forceinline__ bool topk_logits_is_nan(uint32_t bits) {
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

template<int BLOCK_SIZE, int ITEMS, bool VEC4>
static __global__ void topk_small_stage1(
        const float * __restrict__ src,
        int32_t * __restrict__ cand_ids,
        float * __restrict__ cand_vals,
        int32_t * __restrict__ cand_nan,
        int ncols,
        int64_t row_stride,
        int k) {
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ uint32_t s_key[NWARPS];
    __shared__ int      s_id[NWARPS];
    __shared__ int      s_win_id;

    const int     row          = blockIdx.y;
    const int     nblocks      = gridDim.x;
    const int     tid          = threadIdx.x;
    const int     lane         = tid & 31;
    const int     warp         = tid >> 5;
    const int     block_base   = blockIdx.x * (BLOCK_SIZE * ITEMS);
    const float * row_src      = src + (int64_t) row * row_stride;
    const size_t  cand_row_off = (size_t) row * (size_t) nblocks * (size_t) k;
    int32_t *     row_cand_ids  = cand_ids  + cand_row_off;
    float *       row_cand_vals = cand_vals + cand_row_off;
    int32_t *     row_cand_nan  = cand_nan  + (size_t) row * (size_t) nblocks;

    uint32_t keys[ITEMS];
    uint32_t alive     = 0u;
    int      local_nan = 0;

    if (VEC4) {
        const float4 a = *reinterpret_cast<const float4 *>(row_src + block_base + tid * 4);
        const float4 b = *reinterpret_cast<const float4 *>(row_src + block_base + BLOCK_SIZE * 4 + tid * 4);
        const uint32_t bits[ITEMS] = {
            __float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w),
            __float_as_uint(b.x), __float_as_uint(b.y), __float_as_uint(b.z), __float_as_uint(b.w),
        };
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            if (topk_logits_is_nan(bits[i])) {
                local_nan = 1;
            }
            const uint32_t mask = (uint32_t) (-(int32_t) (bits[i] >> 31)) | 0x80000000u;
            keys[i] = bits[i] ^ mask;
        }
        alive = (1u << ITEMS) - 1u;
    } else {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            const int col = block_base + i * BLOCK_SIZE + tid;
            if (col < ncols) {
                const uint32_t bits = __float_as_uint(row_src[col]);
                if (topk_logits_is_nan(bits)) {
                    local_nan = 1;
                }
                const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u;
                keys[i] = bits ^ mask;
                alive |= (1u << i);
            } else {
                keys[i] = 0u;
            }
        }
    }

    const int any_nan = __syncthreads_or(local_nan);
    if (tid == 0) {
        row_cand_nan[blockIdx.x] = any_nan ? 1 : 0;
    }

    for (int it = 0; it < k; ++it) {
        uint32_t best_key  = 0u;
        int      best_id   = INT_MAX;
        int      best_slot = -1;

        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            if (alive & (1u << i)) {
                const int col = VEC4
                    ? (block_base + (i >> 2) * (BLOCK_SIZE * 4) + tid * 4 + (i & 3))
                    : (block_base + i * BLOCK_SIZE + tid);
                const uint32_t ki = keys[i];
                if (best_slot < 0 || ki > best_key || (ki == best_key && col < best_id)) {
                    best_key  = ki;
                    best_id   = col;
                    best_slot = i;
                }
            }
        }

        const int local_best_id   = best_id;
        const int local_best_slot = best_slot;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t o_key = __shfl_down_sync(0xffffffffu, best_key, off);
            const int      o_id  = __shfl_down_sync(0xffffffffu, best_id,  off);
            if (o_id != INT_MAX && (best_id == INT_MAX || o_key > best_key || (o_key == best_key && o_id < best_id))) {
                best_key = o_key;
                best_id  = o_id;
            }
        }
        if (lane == 0) {
            s_key[warp] = best_key;
            s_id[warp]  = best_id;
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t w_key = (lane < NWARPS) ? s_key[lane] : 0u;
            int      w_id  = (lane < NWARPS) ? s_id[lane]  : INT_MAX;
            #pragma unroll
            for (int off = NWARPS / 2; off > 0; off >>= 1) {
                const uint32_t o_key = __shfl_down_sync(0xffffffffu, w_key, off);
                const int      o_id  = __shfl_down_sync(0xffffffffu, w_id,  off);
                if (o_id != INT_MAX && (w_id == INT_MAX || o_key > w_key || (o_key == w_key && o_id < w_id))) {
                    w_key = o_key;
                    w_id  = o_id;
                }
            }
            if (lane == 0) {
                s_win_id = w_id;
                row_cand_ids[blockIdx.x * k + it]  = w_id;
                row_cand_vals[blockIdx.x * k + it] = (w_id != INT_MAX) ? topk_logits_ordered_to_float(w_key) : 0.0f;
            }
        }
        __syncthreads();

        if (local_best_slot >= 0 && local_best_id == s_win_id) {
            alive &= ~(1u << local_best_slot);
        }
    }
}

template<int BLOCK_SIZE, int ITEMS>
static __global__ void topk_small_stage2(
        const int32_t * __restrict__ cand_ids,
        const float * __restrict__ cand_vals,
        const int32_t * __restrict__ cand_nan,
        int32_t * __restrict__ out_ids,
        float * __restrict__ out_vals,
        int32_t * __restrict__ out_nan,
        int nblocks,
        int k,
        int vocab_offset) {
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ uint32_t s_key[NWARPS];
    __shared__ int      s_id[NWARPS];
    __shared__ int      s_win_id;

    const int       row          = blockIdx.y;
    const int       tid          = threadIdx.x;
    const int       lane         = tid & 31;
    const int       warp         = tid >> 5;
    const int       n_cand       = nblocks * k;
    const size_t    cand_row_off = (size_t) row * (size_t) n_cand;
    const int32_t * row_cand_ids  = cand_ids  + cand_row_off;
    const float *   row_cand_vals = cand_vals + cand_row_off;
    const int32_t * row_cand_nan  = cand_nan  + (size_t) row * (size_t) nblocks;
    int32_t *       row_out_ids   = out_ids   + (size_t) row * (size_t) k;
    float *         row_out_vals  = out_vals  + (size_t) row * (size_t) k;

    const int local_nan = (tid < nblocks) ? row_cand_nan[tid] : 0;
    const int any_nan   = __syncthreads_or(local_nan);
    if (tid == 0) {
        out_nan[row] = any_nan ? 1 : 0;
    }

    uint32_t keys[ITEMS];
    int      ids[ITEMS];
    uint32_t alive = 0u;

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = i * BLOCK_SIZE + tid;
        if (idx < n_cand) {
            const int cid = row_cand_ids[idx];
            if (cid != INT_MAX) {
                const uint32_t bits = __float_as_uint(row_cand_vals[idx]);
                const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u;
                keys[i] = bits ^ mask;
                ids[i]  = cid;
                alive |= (1u << i);
                continue;
            }
        }
        keys[i] = 0u;
        ids[i]  = INT_MAX;
    }

    for (int it = 0; it < k; ++it) {
        uint32_t best_key  = 0u;
        int      best_id   = INT_MAX;
        int      best_slot = -1;

        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            if (alive & (1u << i)) {
                const uint32_t ki = keys[i];
                const int      ci = ids[i];
                if (best_slot < 0 || ki > best_key || (ki == best_key && ci < best_id)) {
                    best_key  = ki;
                    best_id   = ci;
                    best_slot = i;
                }
            }
        }

        const int local_best_id   = best_id;
        const int local_best_slot = best_slot;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t o_key = __shfl_down_sync(0xffffffffu, best_key, off);
            const int      o_id  = __shfl_down_sync(0xffffffffu, best_id,  off);
            if (o_id != INT_MAX && (best_id == INT_MAX || o_key > best_key || (o_key == best_key && o_id < best_id))) {
                best_key = o_key;
                best_id  = o_id;
            }
        }
        if (lane == 0) {
            s_key[warp] = best_key;
            s_id[warp]  = best_id;
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t w_key = (lane < NWARPS) ? s_key[lane] : 0u;
            int      w_id  = (lane < NWARPS) ? s_id[lane]  : INT_MAX;
            #pragma unroll
            for (int off = NWARPS / 2; off > 0; off >>= 1) {
                const uint32_t o_key = __shfl_down_sync(0xffffffffu, w_key, off);
                const int      o_id  = __shfl_down_sync(0xffffffffu, w_id,  off);
                if (o_id != INT_MAX && (w_id == INT_MAX || o_key > w_key || (o_key == w_key && o_id < w_id))) {
                    w_key = o_key;
                    w_id  = o_id;
                }
            }
            if (lane == 0) {
                s_win_id = w_id;
                row_out_ids[it]  = w_id + vocab_offset;
                row_out_vals[it] = topk_logits_ordered_to_float(w_key);
            }
        }
        __syncthreads();

        if (local_best_slot >= 0 && local_best_id == s_win_id) {
            alive &= ~(1u << local_best_slot);
        }
    }
}

struct alignas(64) topk_logits_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int      rank;
    int      greater_count;
    int      has_nan;
};

template<int BLOCK_SIZE, int RADIX_BITS, bool PASS0>
static __global__ void topk_logits_hist(
        const float * __restrict__ src,
        topk_logits_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int64_t row_stride,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr int MASK  = NBINS - 1;

    const int row       = blockIdx.y;
    const int row_block = blockIdx.x;
    const int tid       = threadIdx.x;

    __shared__ int histogram[NBINS];
    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        histogram[b] = 0;
    }
    __syncthreads();

    const float * row_src = src + (int64_t) row * row_stride;
    const int col_begin   = row_block * block_cols;
    const int col_end     = min(col_begin + block_cols, ncols);

    uint32_t prefix = 0;
    uint32_t prefix_mask = 0;
    if (!PASS0) {
        const topk_logits_state st = states[row];
        prefix      = st.prefix;
        prefix_mask = st.prefix_mask;
    }

    int local_nan = 0;
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row_src) & 15u) == 0u) && ((col_begin & 3) == 0);
    if (vec4_ok) {
        const int vec_end = col_end & ~3;
        for (int col = col_begin + tid * 4; col < vec_end; col += BLOCK_SIZE * 4) {
            const float4 v = *reinterpret_cast<const float4 *>(row_src + col);
            const float vals[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t bits = __float_as_uint(vals[i]);
                if (PASS0 && topk_logits_is_nan(bits)) {
                    local_nan = 1;
                }
                const uint32_t key = bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
                if (PASS0 || (key & prefix_mask) == prefix) {
                    atomicAdd(&histogram[(key >> shift) & MASK], 1);
                }
            }
        }
        for (int col = vec_end + tid; col < col_end; col += BLOCK_SIZE) {
            const uint32_t bits = __float_as_uint(row_src[col]);
            if (PASS0 && topk_logits_is_nan(bits)) {
                local_nan = 1;
            }
            const uint32_t key = bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
            if (PASS0 || (key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & MASK], 1);
            }
        }
    } else {
        for (int col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
            const uint32_t bits = __float_as_uint(row_src[col]);
            if (PASS0 && topk_logits_is_nan(bits)) {
                local_nan = 1;
            }
            const uint32_t key = bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
            if (PASS0 || (key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & MASK], 1);
            }
        }
    }

    if (PASS0) {
        if (__syncthreads_or(local_nan) && tid == 0) {
            atomicExch(&states[row].has_nan, 1);
        }
    } else {
        __syncthreads();
    }

    const size_t hist_off = ((size_t) row * blocks_per_row + row_block) * NBINS;
    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        block_histograms[hist_off + b] = histogram[b];
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool PASS0>
static __global__ void topk_logits_select(
        const int * __restrict__ block_histograms,
        topk_logits_state * __restrict__ states,
        int blocks_per_row,
        int k_init,
        int shift) {
    constexpr int NBINS           = 1 << RADIX_BITS;
    constexpr int BINS_PER_THREAD = NBINS / BLOCK_SIZE;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ int histogram[NBINS];
    __shared__ int grp_sum[BLOCK_SIZE];

    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        int c = 0;
        for (int rb = 0; rb < blocks_per_row; ++rb) {
            c += block_histograms[((size_t) row * blocks_per_row + rb) * NBINS + b];
        }
        histogram[b] = c;
    }
    __syncthreads();

    int g = 0;
    const int bin_base = tid * BINS_PER_THREAD;
    #pragma unroll
    for (int i = 0; i < BINS_PER_THREAD; ++i) {
        g += histogram[bin_base + i];
    }
    grp_sum[tid] = g;
    __syncthreads();

    if (tid == 0) {
        topk_logits_state st = states[row];
        if (PASS0) {
            st.prefix        = 0;
            st.prefix_mask   = 0;
            st.rank          = k_init;
            st.greater_count = 0;
        }
        int rank = st.rank;
        int gi = BLOCK_SIZE - 1;
        while (gi > 0 && grp_sum[gi] < rank) {
            rank -= grp_sum[gi];
            --gi;
        }
        const int bin_lo = gi * BINS_PER_THREAD;
        int bin = bin_lo + (BINS_PER_THREAD - 1);
        while (bin > bin_lo && histogram[bin] < rank) {
            rank -= histogram[bin];
            --bin;
        }
        st.rank = rank;
        st.prefix |= (uint32_t) bin << shift;
        st.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        if (shift == 0) {
            st.greater_count = 0;
        }
        states[row] = st;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void topk_logits_gather(
        const float * __restrict__ src,
        int32_t * __restrict__ out_ids,
        float * __restrict__ out_vals,
        int32_t * __restrict__ out_nan,
        const int * __restrict__ block_histograms,
        topk_logits_state * __restrict__ states,
        int ncols,
        int64_t row_stride,
        int block_cols,
        int k,
        int blocks_per_row,
        int vocab_offset) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row       = blockIdx.y;
    const int row_block = blockIdx.x;
    const int lane      = threadIdx.x % warp_size;
    const int warp      = threadIdx.x / warp_size;

    topk_logits_state * st = &states[row];
    if (row_block == 0 && threadIdx.x == 0) {
        out_nan[row] = st->has_nan;
    }

    const uint32_t threshold = st->prefix;
    const int      rank      = st->rank;

    const float *   row_src  = src + (int64_t) row * row_stride;
    int32_t *       row_ids  = out_ids  + (size_t) row * k;
    float *         row_vals = out_vals + (size_t) row * k;

    const int warp_cols  = block_cols / nwarps;
    const int warp_begin = row_block * block_cols + warp * warp_cols;
    const int warp_end   = min(warp_begin + warp_cols, ncols);

    int nties = 0;
    for (int col = warp_begin + lane; col < warp_end; col += warp_size) {
        const float    val = row_src[col];
        const uint32_t key = topk_logits_float_to_ordered(val);
        if (key > threshold) {
            const int pos = atomicAdd(&st->greater_count, 1);
            if (pos < k - rank) {
                row_ids[pos]  = col + vocab_offset;
                row_vals[pos] = val;
            }
        } else if (key == threshold) {
            ++nties;
        }
    }

    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return;
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    const int pos_end = min(pos + nties, rank);
    for (int tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int   col    = tile + lane;
        const float val    = col < warp_end ? row_src[col] : 0.0f;
        const bool  is_tie = col < warp_end && topk_logits_float_to_ordered(val) == threshold;

        const ggml_cuda_thread_mask_t ties    = ggml_cuda_ballot(is_tie);
        const int                     tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_ids[k - rank + tie_pos]  = col + vocab_offset;
            row_vals[k - rank + tie_pos] = val;
        }
        pos += ggml_cuda_popc(ties);
    }
}

} // namespace

struct topk_pack_layout {
    size_t n_items;
    size_t ids_off;
    size_t vals_off;
    size_t nan_off;
    size_t total_bytes;
};

static inline topk_pack_layout make_topk_pack_layout(int n_outputs, int k) {
    const size_t n_items    = (size_t) n_outputs * (size_t) k;
    const size_t ids_bytes  = n_items * sizeof(int32_t);
    const size_t vals_bytes = n_items * sizeof(float);
    const size_t nan_bytes  = (size_t) n_outputs * sizeof(int32_t);
    const size_t vals_off   = (ids_bytes + 15u) & ~size_t(15u);
    const size_t nan_off    = (vals_off + vals_bytes + 15u) & ~size_t(15u);
    return { n_items, 0, vals_off, nan_off, nan_off + nan_bytes };
}

struct topk_pinned_buf {
    uint8_t * h_ptr = nullptr;
    size_t    h_cap = 0;
};

static std::mutex      g_topk_pinned_mu;
static topk_pinned_buf g_topk_pinned[GGML_CUDA_MAX_DEVICES];

static uint8_t * get_topk_pinned_host_buf(int device, size_t need_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_topk_pinned_mu);
    topk_pinned_buf & slot = g_topk_pinned[device];
    if (slot.h_ptr != nullptr && slot.h_cap >= need_bytes) {
        return slot.h_ptr;
    }
    static const size_t default_cap = make_topk_pack_layout(16, 64).total_bytes;
    const size_t alloc_bytes = std::max(need_bytes, default_cap);
    ggml_cuda_set_device(device);
    if (slot.h_ptr != nullptr) {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFreeHost(slot.h_ptr));
        slot.h_ptr = nullptr;
        slot.h_cap = 0;
    }
    void * ptr = nullptr;
    if (cudaHostAlloc(&ptr, alloc_bytes, cudaHostAllocDefault) != cudaSuccess || ptr == nullptr) {
        return nullptr;
    }
    slot.h_ptr = static_cast<uint8_t *>(ptr);
    slot.h_cap = alloc_bytes;
    return slot.h_ptr;
}

static bool ggml_backend_cuda_topk_f32_launch_impl(
        ggml_backend_t backend,
        const ggml_tensor * t,
        int n_outputs,
        int k,
        int vocab_offset,
        bool use_pinned,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan) {
    if (backend == nullptr || t == nullptr) {
        return false;
    }
    if (!use_pinned && (out_ids == nullptr || out_vals == nullptr || out_nan == nullptr)) {
        return false;
    }
    if (t->type != GGML_TYPE_F32 || t->data == nullptr || t->ne[2] != 1 || t->ne[3] != 1) {
        return false;
    }
    if (t->nb[0] != sizeof(float) || (t->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    if (n_outputs <= 0 || k <= 0 || k > 64 || t->ne[1] < n_outputs || t->ne[0] < k || t->ne[0] > INT32_MAX) {
        return false;
    }

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    const topk_pack_layout layout = make_topk_pack_layout(n_outputs, k);
    uint8_t * h_pack = nullptr;
    if (use_pinned) {
        h_pack = get_topk_pinned_host_buf(cuda_ctx->device, layout.total_bytes);
        if (h_pack == nullptr) {
            return false;
        }
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    ggml_cuda_pool & pool = cuda_ctx->pool();

    const int     ncols      = (int) t->ne[0];
    const int64_t row_stride = (int64_t) (t->nb[1] / sizeof(float));
    const float * src        = static_cast<const float *>(t->data);

    ggml_cuda_pool_alloc<uint8_t> d_pack_alloc(pool, layout.total_bytes);
    uint8_t * d_pack = d_pack_alloc.get();
    int32_t * d_ids  = reinterpret_cast<int32_t *>(d_pack + layout.ids_off);
    float *   d_vals = reinterpret_cast<float   *>(d_pack + layout.vals_off);
    int32_t * d_nan  = reinterpret_cast<int32_t *>(d_pack + layout.nan_off);

    static const bool use_small_fast = []() {
        const char * e = getenv("GGML_CUDA_TOPK_SMALL_FAST");
        return (e == nullptr) || (atoi(e) != 0);
    }();
    constexpr int SMALL_BLOCK_SIZE = 256;
    constexpr int SMALL_ITEMS1     = 8;
    constexpr int SMALL_MAX_BLOCKS = 64;
    constexpr int SMALL_ELEMS_BLK  = SMALL_BLOCK_SIZE * SMALL_ITEMS1; // 2048
    constexpr int SMALL_MAX_COLS   = SMALL_MAX_BLOCKS * SMALL_ELEMS_BLK; // 131072

    if (use_small_fast && n_outputs <= 8 && k <= 64 && ncols <= SMALL_MAX_COLS) {
        const int    nblocks    = std::min(SMALL_MAX_BLOCKS, std::max(1, (ncols + SMALL_ELEMS_BLK - 1) / SMALL_ELEMS_BLK));
        const int    n_cand_row = nblocks * k;
        const size_t n_cand     = (size_t) n_outputs * (size_t) n_cand_row;
        const size_t n_cand_nan = (size_t) n_outputs * (size_t) nblocks;

        ggml_cuda_pool_alloc<int32_t> cand_ids_alloc(pool, n_cand);
        ggml_cuda_pool_alloc<float>   cand_vals_alloc(pool, n_cand);
        ggml_cuda_pool_alloc<int32_t> cand_nan_alloc(pool, n_cand_nan);

        int32_t * cand_ids  = cand_ids_alloc.get();
        float *   cand_vals = cand_vals_alloc.get();
        int32_t * cand_nan  = cand_nan_alloc.get();

        const bool full_vec4 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                               (n_outputs == 1 || ((row_stride & 3) == 0)) &&
                               ((ncols % SMALL_ELEMS_BLK) == 0);
        const dim3 grid1(nblocks, n_outputs);
        const dim3 grid2(1, n_outputs);
        if (full_vec4) {
            topk_small_stage1<SMALL_BLOCK_SIZE, SMALL_ITEMS1, true><<<grid1, SMALL_BLOCK_SIZE, 0, stream>>>(
                src, cand_ids, cand_vals, cand_nan, ncols, row_stride, k);
        } else {
            topk_small_stage1<SMALL_BLOCK_SIZE, SMALL_ITEMS1, false><<<grid1, SMALL_BLOCK_SIZE, 0, stream>>>(
                src, cand_ids, cand_vals, cand_nan, ncols, row_stride, k);
        }
        if (n_cand_row <= SMALL_BLOCK_SIZE * 4) {
            topk_small_stage2<SMALL_BLOCK_SIZE, 4><<<grid2, SMALL_BLOCK_SIZE, 0, stream>>>(
                cand_ids, cand_vals, cand_nan, d_ids, d_vals, d_nan, nblocks, k, vocab_offset);
        } else if (n_cand_row <= SMALL_BLOCK_SIZE * 8) {
            topk_small_stage2<SMALL_BLOCK_SIZE, 8><<<grid2, SMALL_BLOCK_SIZE, 0, stream>>>(
                cand_ids, cand_vals, cand_nan, d_ids, d_vals, d_nan, nblocks, k, vocab_offset);
        } else {
            topk_small_stage2<SMALL_BLOCK_SIZE, 16><<<grid2, SMALL_BLOCK_SIZE, 0, stream>>>(
                cand_ids, cand_vals, cand_nan, d_ids, d_vals, d_nan, nblocks, k, vocab_offset);
        }
    } else {
        constexpr int BLOCK_SIZE = 256;
        const int blocks_per_row = std::min(32, std::max(1, (ncols + 4095) / 4096));
        const int block_cols     = ((ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE)) * BLOCK_SIZE;

        ggml_cuda_pool_alloc<topk_logits_state> states_alloc(pool, (size_t) n_outputs);
        ggml_cuda_pool_alloc<int>               hist_alloc(pool, (size_t) n_outputs * blocks_per_row * 2048);

        topk_logits_state * states = states_alloc.get();
        int *               hists  = hist_alloc.get();

        CUDA_CHECK(cudaMemsetAsync(states, 0, (size_t) n_outputs * sizeof(topk_logits_state), stream));

        const dim3 grid_hist(blocks_per_row, n_outputs);
        // 3-pass exact ordered-float radix select: 11 / 11 / 10 bits (fits 100% in L2 after pass 0)
        topk_logits_hist<BLOCK_SIZE, 11, true><<<grid_hist, BLOCK_SIZE, 0, stream>>>(
            src, states, hists, ncols, row_stride, block_cols, blocks_per_row, 21);
        topk_logits_select<BLOCK_SIZE, 11, true><<<n_outputs, BLOCK_SIZE, 0, stream>>>(
            hists, states, blocks_per_row, k, 21);

        topk_logits_hist<BLOCK_SIZE, 11, false><<<grid_hist, BLOCK_SIZE, 0, stream>>>(
            src, states, hists, ncols, row_stride, block_cols, blocks_per_row, 10);
        topk_logits_select<BLOCK_SIZE, 11, false><<<n_outputs, BLOCK_SIZE, 0, stream>>>(
            hists, states, blocks_per_row, k, 10);

        topk_logits_hist<BLOCK_SIZE, 10, false><<<grid_hist, BLOCK_SIZE, 0, stream>>>(
            src, states, hists, ncols, row_stride, block_cols, blocks_per_row, 0);
        topk_logits_select<BLOCK_SIZE, 10, false><<<n_outputs, BLOCK_SIZE, 0, stream>>>(
            hists, states, blocks_per_row, k, 0);

        topk_logits_gather<BLOCK_SIZE, 10><<<grid_hist, BLOCK_SIZE, 0, stream>>>(
            src, d_ids, d_vals, d_nan, hists, states, ncols, row_stride, block_cols, k, blocks_per_row, vocab_offset);
    }

    if (use_pinned) {
        CUDA_CHECK(cudaMemcpyAsync(h_pack, d_pack, layout.total_bytes, cudaMemcpyDeviceToHost, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(out_ids,  d_ids,  layout.n_items * sizeof(int32_t),     cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_vals, d_vals, layout.n_items * sizeof(float),       cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_nan,  d_nan,  (size_t) n_outputs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }

    return true;
}

bool ggml_backend_cuda_topk_f32_launch(
        ggml_backend_t backend,
        const ggml_tensor * t,
        int n_outputs,
        int k,
        int vocab_offset,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan) {
    return ggml_backend_cuda_topk_f32_launch_impl(
        backend, t, n_outputs, k, vocab_offset, /*use_pinned =*/ false, out_ids, out_vals, out_nan);
}

bool ggml_backend_cuda_topk_f32_launch_pinned(
        ggml_backend_t backend,
        const ggml_tensor * t,
        int n_outputs,
        int k,
        int vocab_offset) {
    return ggml_backend_cuda_topk_f32_launch_impl(
        backend, t, n_outputs, k, vocab_offset, /*use_pinned =*/ true, nullptr, nullptr, nullptr);
}

bool ggml_backend_cuda_topk_f32_read(
        ggml_backend_t backend,
        int n_outputs,
        int k,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan) {
    if (backend == nullptr || out_ids == nullptr || out_vals == nullptr || out_nan == nullptr) {
        return false;
    }
    if (n_outputs <= 0 || k <= 0 || k > 64) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const topk_pack_layout layout = make_topk_pack_layout(n_outputs, k);
    std::lock_guard<std::mutex> lock(g_topk_pinned_mu);
    const topk_pinned_buf & slot = g_topk_pinned[cuda_ctx->device];
    if (slot.h_ptr == nullptr || slot.h_cap < layout.total_bytes) {
        return false;
    }
    memcpy(out_ids,  slot.h_ptr + layout.ids_off,  layout.n_items * sizeof(int32_t));
    memcpy(out_vals, slot.h_ptr + layout.vals_off, layout.n_items * sizeof(float));
    memcpy(out_nan,  slot.h_ptr + layout.nan_off,  (size_t) n_outputs * sizeof(int32_t));
    return true;
}
