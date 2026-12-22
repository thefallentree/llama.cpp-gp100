#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml.h"
#include "topk-moe.cuh"

#include <cmath>
#include <cstdlib>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

template <int n_experts, int experts_per_thread, bool has_bias>
static __device__ __forceinline__ void topk_moe_row_device(
        float (&wt)[experts_per_thread],
        float *               weights,
        int32_t *             ids,
        const float *         bias,
        const int             n_expert_used,
        const float           clamp_val,
        const float           scale_val,
        const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
            softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    float wt_sum = 0.f;
    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                const int max_slot = max_expert / warp_size;
#pragma unroll
                for (int i = 0; i < experts_per_thread; i++) {
                    if (max_slot == i) {
                        selection_wt[i] = -INFINITY;
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                const int max_slot = max_expert / warp_size;
#pragma unroll
                for (int i = 0; i < experts_per_thread; i++) {
                    if (max_slot == i) {
                        wt[i] = -INFINITY;
                    }
                }
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            const int k_slot = k / warp_size;
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                if (k_slot == i) {
                    output_weights[i] = max_val;
                }
            }
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    topk_moe_row_device<n_experts, experts_per_thread, has_bias>(
        wt, weights, ids, bias, n_expert_used, clamp_val, scale_val, config);
}

// Single-launch fused F32 router GEMV + softmax/sigmoid + TopK + weight norm
// (n_experts in {128, 256} for NT = 1..8, n_experts = 512 for NT = 1..4):
//   - gridDim.x = n_experts / 4 CTAs of dim3(32, 4) = 128 threads compute 4 expert rows/CTA across all NT tokens,
//     write logits_buf [NT, n_experts], fence to L2, and retire via atomicAdd(retire_cnt, 1u);
//   - the single winning last CTA resets *retire_cnt = 0u (CUDA-Graph-safe), reads logits_buf coherently from L2
//     (volatile load on sm_60), and runs topk_moe_row_device.
template <int n_experts, int NT, bool has_bias>
__launch_bounds__(4 * ggml_cuda_get_physical_warp_size(), 2)
__global__ void topk_moe_f32_gemv_cuda(
        const float * __restrict__ w_ptr,
        const float * __restrict__ x_ptr,
        float *                    logits_buf,
        float *                    weights,
        int32_t *                  ids,
        const float *              bias,
        unsigned int *             retire_cnt,
        const int                  ne00,
        const int64_t              s01,
        const int64_t              s11,
        const bool                 vec4,
        const int                  n_expert_used,
        const float                clamp_val,
        const float                scale_val,
        const topk_moe_config      config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(n_experts % 4 == 0 && NT >= 1 && NT <= 8 && (NT <= 4 || n_experts <= 256),
                  "invalid topk_moe_f32_gemv_cuda instantiation");

    const int lane = threadIdx.x;
    const int wy   = threadIdx.y; // 0..3
    const int e    = (int) blockIdx.x * 4 + wy;

    const float * w_row = w_ptr + (size_t) e * s01;
    float acc[NT];
#pragma unroll
    for (int r = 0; r < NT; ++r) {
        acc[r] = 0.0f;
    }

    if (vec4) {
        const int      n4  = ne00 >> 2;
        const float4 * wr4 = (const float4 *) w_row;
        for (int k = lane; k < n4; k += warp_size) {
            const float4 wv = __ldg(wr4 + k);
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                const float4 xv = __ldg(((const float4 *) (x_ptr + (size_t) r * s11)) + k);
                acc[r] = fmaf(wv.x, xv.x, acc[r]);
                acc[r] = fmaf(wv.y, xv.y, acc[r]);
                acc[r] = fmaf(wv.z, xv.z, acc[r]);
                acc[r] = fmaf(wv.w, xv.w, acc[r]);
            }
        }
    } else {
        for (int k = lane; k < ne00; k += warp_size) {
            const float wv = __ldg(w_row + k);
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                acc[r] = fmaf(wv, __ldg(x_ptr + (size_t) r * s11 + k), acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < NT; ++r) {
        acc[r] = warp_reduce_sum<warp_size>(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < NT; ++r) {
            logits_buf[r * n_experts + e] = acc[r];
        }
    }

    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (lane == 0 && wy == 0) {
        const unsigned int n_blocks = gridDim.x;
        const unsigned int old      = atomicAdd(retire_cnt, 1u);
        if (old == n_blocks - 1u) {
            *(volatile unsigned int *) retire_cnt = 0u;
            __threadfence();
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    if constexpr (NT <= 4) {
        float wt[experts_per_thread];
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            wt[i] = -INFINITY;
        }
        if (wy < NT) {
            const volatile float * row_logits = (const volatile float *) (logits_buf + wy * n_experts);
#pragma unroll
            for (int i = 0; i < n_experts; i += warp_size) {
                const int expert  = i + lane;
                wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? row_logits[expert] : -INFINITY;
            }
        }
        __syncthreads();

        if (wy < NT) {
            int32_t * row_ids = ids + wy * n_experts;
            topk_moe_row_device<n_experts, experts_per_thread, has_bias>(
                wt, weights + wy * n_expert_used, row_ids, bias,
                n_expert_used, clamp_val, scale_val, config);
        }
    } else {
        // NT in 5..8 (n_experts <= 256): stage all NT rows into shared memory so weights/ids may safely alias logits_buf.
        __shared__ float s_log[NT * n_experts];
        const int tid = wy * warp_size + lane;
        const volatile float * v_log = (const volatile float *) logits_buf;
        for (int idx = tid; idx < NT * n_experts; idx += 4 * warp_size) {
            s_log[idx] = v_log[idx];
        }
        __syncthreads();

        for (int r = wy; r < NT; r += 4) {
            float wt[experts_per_thread];
#pragma unroll
            for (int i = 0; i < experts_per_thread; ++i) {
                wt[i] = -INFINITY;
            }
            const float * row_logits = s_log + r * n_experts;
#pragma unroll
            for (int i = 0; i < n_experts; i += warp_size) {
                const int expert  = i + lane;
                wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? row_logits[expert] : -INFINITY;
            }
            int32_t * row_ids = ids + r * n_experts;
            topk_moe_row_device<n_experts, experts_per_thread, has_bias>(
                wt, weights + r * n_expert_used, row_ids, bias,
                n_expert_used, clamp_val, scale_val, config);
        }
    }
}

static bool ggml_cuda_topk_moe_sm60_fast_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_MOE_SM60_FAST") == nullptr ||
                                atoi(getenv("GGML_CUDA_TOPK_MOE_SM60_FAST")) != 0;
    return enabled;
}

// 4-warp cooperative topk_moe for sm_60 decode/small batches:
// 1 row per CTA, 4 warps/row -> 4 experts/thread for n_experts=512 (zero stack spills).
template <int n_experts, bool has_bias>
__launch_bounds__(4 * 32, 1)
__global__ void topk_moe_cuda_4w(const float *         logits,
                                 float *               weights,
                                 int32_t *             ids,
                                 float *               bias,
                                 const int             n_rows,
                                 const int             n_expert_used,
                                 const float           clamp_val,
                                 const float           scale_val,
                                 const topk_moe_config config) {
    constexpr int warp_size = 32;
    constexpr int n_warps   = 4;
    static_assert(n_experts % (n_warps * warp_size) == 0, "n_experts must be a multiple of 4 warps");
    constexpr int ept = n_experts / (n_warps * warp_size);

    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const int warp_id   = threadIdx.y;
    const int lane      = threadIdx.x;
    const int warp_base = warp_id * (ept * warp_size);

    logits  += n_experts * row;
    weights += n_expert_used * row;
    ids     += n_experts * row;

    float wt[ept];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < ept; i++) {
        wt[i] = logits[warp_base + i * warp_size + lane];
    }

    __shared__ float s_buf0[n_warps];
    __shared__ float s_buf1[n_warps];
    __shared__ float s_val[2][n_warps];
    [[maybe_unused]] __shared__ float s_val_s[has_bias ? 2 : 1][n_warps];
    __shared__ int   s_exp[2][n_warps];

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<ept, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<ept, false>(wt, n_experts, lane);
        } else {
            float m = -INFINITY;
#pragma unroll
            for (int i = 0; i < ept; i++) {
                m = max(m, wt[i]);
            }
            m = warp_reduce_max<warp_size>(m);
            if (lane == 0) {
                s_buf0[warp_id] = m;
            }
            __syncthreads();
            m = fmaxf(fmaxf(s_buf0[0], s_buf0[1]), fmaxf(s_buf0[2], s_buf0[3]));

            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < ept; i++) {
                const float val = expf(wt[i] - m);
                wt[i]           = val;
                sum += val;
            }
            sum = warp_reduce_sum<warp_size>(sum);
            if (lane == 0) {
                s_buf1[warp_id] = sum;
            }
            __syncthreads();
            const float inv_sum = 1.0f / ((s_buf1[0] + s_buf1[1]) + (s_buf1[2] + s_buf1[3]));
#pragma unroll
            for (int i = 0; i < ept; i++) {
                wt[i] *= inv_sum;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < ept; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    [[maybe_unused]] float selection_wt[has_bias ? ept : 1];
    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < ept; i++) {
            float s = wt[i] + bias[warp_base + i * warp_size + lane];
            if (__isnanf(s)) {
                s = -FLT_MAX;
            }
            selection_wt[i] = s;
        }
    }

    // n_expert_used <= warp_size: warp 0 holds the selected weights in a single register.
    float out_w  = 0.f;
    float wt_sum = 0.f;

    // Double-buffered s_val/s_val_s/s_exp need only one __syncthreads() per round:
    // round k reads buf=(k&1) between Sync(k) and Sync(k+1), round k+2 writes buf=(k&1) after Sync(k+1).
    // Sync(0) also ensures every warp has finished reading logits before ids/weights are written.
    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        const int buf = k & 1;

        float max_val    = wt[0];
        int   max_expert = warp_base + lane;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];
#pragma unroll
            for (int i = 1; i < ept; i++) {
                const int expert = warp_base + i * warp_size + lane;
                if (selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }
            if (lane == 0) {
                s_val[buf][warp_id]   = max_val;
                s_val_s[buf][warp_id] = max_val_s;
                s_exp[buf][warp_id]   = max_expert;
            }
        } else {
#pragma unroll
            for (int i = 1; i < ept; i++) {
                const int expert = warp_base + i * warp_size + lane;
                if (wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }
            if (lane == 0) {
                s_val[buf][warp_id] = max_val;
                s_exp[buf][warp_id] = max_expert;
            }
        }

        __syncthreads();

        float win_val = s_val[buf][0];
        int   win_exp = s_exp[buf][0];
        if constexpr (has_bias) {
            float win_val_s = s_val_s[buf][0];
#pragma unroll
            for (int w = 1; w < n_warps; w++) {
                const float v  = s_val[buf][w];
                const float vs = s_val_s[buf][w];
                const int   e  = s_exp[buf][w];
                if (vs > win_val_s || (vs == win_val_s && e < win_exp)) {
                    win_val   = v;
                    win_val_s = vs;
                    win_exp   = e;
                }
            }
        } else {
#pragma unroll
            for (int w = 1; w < n_warps; w++) {
                const float v = s_val[buf][w];
                const int   e = s_exp[buf][w];
                if (v > win_val || (v == win_val && e < win_exp)) {
                    win_val = v;
                    win_exp = e;
                }
            }
        }

        const int local_idx = win_exp - warp_base;
        if (static_cast<unsigned>(local_idx) < static_cast<unsigned>(ept * warp_size) &&
                (local_idx & (warp_size - 1)) == lane) {
            const int slot = local_idx / warp_size;
#pragma unroll
            for (int i = 0; i < ept; i++) {
                if (i == slot) {
                    if constexpr (has_bias) {
                        selection_wt[i] = -INFINITY;
                    } else {
                        wt[i] = -INFINITY;
                    }
                }
            }
        }

        if (warp_id == 0) {
            if (k == lane) {
                out_w = win_val;
            }
            if ((win_exp & (warp_size - 1)) == lane) {
                ids[k] = win_exp;
                if (config.with_norm) {
                    wt_sum += win_val;
                }
            }
        }
    }

    if (warp_id == 0) {
        if (config.with_norm) {
            wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
            wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
            const float inv_sum = 1.0f / wt_sum;
            out_w *= inv_sum;
        }

        if (config.delayed_softmax) {
            float ow[1] = { out_w };
            softmax_warp_inplace<1, true>(ow, n_expert_used, lane);
            out_w = ow[0];
        }

        if (lane < n_expert_used) {
            weights[lane] = out_w * scale_val;
        }
    }
}

static bool ggml_cuda_topk_moe_sm60_1w_enabled() {
    static const bool enabled = getenv("GGML_CUDA_TOPK_MOE_SM60_1W") != nullptr &&
                                atoi(getenv("GGML_CUDA_TOPK_MOE_SM60_1W")) != 0;
    return enabled;
}

// 1-warp-per-row topk_moe for sm_60 decode/small batches:
// 1 warp per CTA (zero __syncthreads(), zero SMEM); for n_experts=512, ept=16 fits in registers with STACK:0.
template <int n_experts, bool has_bias>
__launch_bounds__(32, 1)
__global__ void topk_moe_cuda_1w(const float *         logits,
                                 float *               weights,
                                 int32_t *             ids,
                                 float *               bias,
                                 const int             n_rows,
                                 const int             n_expert_used,
                                 const float           clamp_val,
                                 const float           scale_val,
                                 const topk_moe_config config) {
    constexpr int warp_size = 32;
    static_assert(n_experts % warp_size == 0, "n_experts must be a multiple of warp_size");
    constexpr int ept = n_experts / warp_size;

    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    const int lane = threadIdx.x;

    logits  += n_experts * row;
    weights += n_expert_used * row;
    ids     += n_experts * row;

    float wt[ept];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < ept; i++) {
        wt[i] = logits[i * warp_size + lane];
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<ept, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<ept, false>(wt, n_experts, lane);
        } else {
            softmax_warp_inplace<ept, false>(wt, n_experts, lane);
        }
    }

#pragma unroll
    for (int i = 0; i < ept; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    [[maybe_unused]] float sel[has_bias ? ept : 1];
    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < ept; i++) {
            float s = wt[i] + bias[i * warp_size + lane];
            if (__isnanf(s)) {
                s = -FLT_MAX;
            }
            sel[i] = s;
        }
    }

    // n_expert_used <= 16 <= warp_size: each lane keeps its selected weight in a single register.
    float out_w  = 0.f;
    float wt_sum = 0.f;

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;

        if constexpr (has_bias) {
            float max_val_s = sel[0];
#pragma unroll
            for (int i = 1; i < ept; i++) {
                const int expert = i * warp_size + lane;
                if (sel[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = sel[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }
        } else {
#pragma unroll
            for (int i = 1; i < ept; i++) {
                const int expert = i * warp_size + lane;
                if (wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }
        }

        if ((max_expert & (warp_size - 1)) == lane) {
            const int slot = max_expert >> 5;
#pragma unroll
            for (int i = 0; i < ept; i++) {
                if (i == slot) {
                    if constexpr (has_bias) {
                        sel[i] = -INFINITY;
                    } else {
                        wt[i] = -INFINITY;
                    }
                }
            }
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }

        if (k == lane) {
            out_w = max_val;
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;
        out_w *= inv_sum;
    }

    if (config.delayed_softmax) {
        float ow[1] = { out_w };
        softmax_warp_inplace<1, true>(ow, n_expert_used, lane);
        out_w = ow[0];
    }

    if (lane < n_expert_used) {
        weights[lane] = out_w * scale_val;
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int    warp_size      = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int    cc             = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    cudaStream_t stream         = ctx.stream();

    if (n_expert == 512 && n_rows > 0 && n_rows <= 16 && n_expert_used > 0 && n_expert_used <= 32 &&
            config.n_groups == 0 && warp_size == 32 &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
            ggml_cuda_topk_moe_sm60_fast_enabled()) {
        if (n_expert_used <= 16 && ggml_cuda_topk_moe_sm60_1w_enabled()) {
            const ggml_cuda_kernel_launch_params launch_params_1w(dim3(n_rows, 1, 1), dim3(32, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(topk_moe_cuda_1w<512, has_bias>, launch_params_1w,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            return;
        }
        const ggml_cuda_kernel_launch_params launch_params_4w(dim3(n_rows, 1, 1), dim3(32, 4, 1), 0, stream);
        ggml_cuda_kernel_launch(topk_moe_cuda_4w<512, has_bias>, launch_params_4w,
            logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
        return;
    }

    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }
    // GGML_CUDA_TOPK_MOE_384=0 keeps the 384-expert router (DeepSeek-V4.1) unfused, as before #31288: the A/B control
    static const bool fuse_384 = getenv("GGML_CUDA_TOPK_MOE_384") == nullptr || atoi(getenv("GGML_CUDA_TOPK_MOE_384")) != 0;
    if (n_expert == 384 && !fuse_384) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}

bool ggml_cuda_should_use_topk_moe_gemv(const ggml_tensor * gating_op,
                                        const ggml_tensor * weights,
                                        const ggml_tensor * logits,
                                        const ggml_tensor * ids) {
    static const bool enabled = getenv("GGML_CUDA_ROUTER_TOPK_FUSED") == nullptr ||
                                atoi(getenv("GGML_CUDA_ROUTER_TOPK_FUSED")) != 0;
    if (!enabled || !logits || logits->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (!ggml_cuda_should_use_topk_moe(gating_op, weights, logits, ids)) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    const ggml_tensor * w = logits->src[0];
    const ggml_tensor * x = logits->src[1];
    if (!w || !x || logits->src[2] != nullptr || logits->src[3] != nullptr) {
        return false;
    }
    if (ggml_get_src_scale(logits, 0) != nullptr || ggml_get_src_scale(logits, 1) != nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_experts = w->ne[1];
    const int64_t n_rows    = x->ne[1];
    const int64_t max_rows  = n_experts <= 256 ? 8 : 4;
    if ((n_experts != 128 && n_experts != 256 && n_experts != 512) || n_rows < 1 || n_rows > max_rows) {
        return false;
    }
    if (w->ne[0] < 1 || w->ne[0] != x->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (logits->ne[0] != n_experts || logits->ne[1] != n_rows || logits->ne[2] != 1 || logits->ne[3] != 1) {
        return false;
    }
    if (w->nb[0] != sizeof(float) || (w->nb[1] % sizeof(float)) != 0 ||
            x->nb[0] != sizeof(float) || (x->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    return true;
}

template <int n_experts, bool has_bias>
static void launch_topk_moe_gemv_nt(
        ggml_backend_cuda_context & ctx,
        const float * w_d, const float * x_d, float * logits_d,
        float * weights_d, int32_t * ids_d, const float * bias_d,
        const int n_rows, const int ne00, const int64_t s01, const int64_t s11, const bool vec4,
        const int n_expert_used, const float clamp_val, const float scale_val, const topk_moe_config & config) {
    const dim3 grid(n_experts / 4, 1, 1);
    const dim3 block(32, 4, 1);
    unsigned int * retire_cnt = ctx.w3_topk_retire();
    cudaStream_t   stream     = ctx.stream();
#define TOPK_GEMV_CASE(NT_VAL) \
        case NT_VAL: \
            topk_moe_f32_gemv_cuda<n_experts, NT_VAL, has_bias><<<grid, block, 0, stream>>>( \
                w_d, x_d, logits_d, weights_d, ids_d, bias_d, retire_cnt, \
                ne00, s01, s11, vec4, n_expert_used, clamp_val, scale_val, config); \
            break;
    switch (n_rows) {
        TOPK_GEMV_CASE(1)
        TOPK_GEMV_CASE(2)
        TOPK_GEMV_CASE(3)
        TOPK_GEMV_CASE(4)
        case 5:
            if constexpr (n_experts <= 256) {
                topk_moe_f32_gemv_cuda<n_experts, 5, has_bias><<<grid, block, 0, stream>>>(
                    w_d, x_d, logits_d, weights_d, ids_d, bias_d, retire_cnt,
                    ne00, s01, s11, vec4, n_expert_used, clamp_val, scale_val, config);
                break;
            }
            GGML_ABORT("fatal error");
        case 6:
            if constexpr (n_experts <= 256) {
                topk_moe_f32_gemv_cuda<n_experts, 6, has_bias><<<grid, block, 0, stream>>>(
                    w_d, x_d, logits_d, weights_d, ids_d, bias_d, retire_cnt,
                    ne00, s01, s11, vec4, n_expert_used, clamp_val, scale_val, config);
                break;
            }
            GGML_ABORT("fatal error");
        case 7:
            if constexpr (n_experts <= 256) {
                topk_moe_f32_gemv_cuda<n_experts, 7, has_bias><<<grid, block, 0, stream>>>(
                    w_d, x_d, logits_d, weights_d, ids_d, bias_d, retire_cnt,
                    ne00, s01, s11, vec4, n_expert_used, clamp_val, scale_val, config);
                break;
            }
            GGML_ABORT("fatal error");
        case 8:
            if constexpr (n_experts <= 256) {
                topk_moe_f32_gemv_cuda<n_experts, 8, has_bias><<<grid, block, 0, stream>>>(
                    w_d, x_d, logits_d, weights_d, ids_d, bias_d, retire_cnt,
                    ne00, s01, s11, vec4, n_expert_used, clamp_val, scale_val, config);
                break;
            }
            GGML_ABORT("fatal error");
        default:
            GGML_ABORT("fatal error");
    }
#undef TOPK_GEMV_CASE
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_topk_moe_gemv(ggml_backend_cuda_context &     ctx,
                                ggml_tensor *                   logits,
                                ggml_tensor *                   weights,
                                ggml_tensor *                   ids,
                                const ggml_tensor *             denom,
                                const ggml_tensor *             scale,
                                const ggml_tensor *             bias,
                                const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(ctx.w3_sync_mem != nullptr);
    const ggml_tensor * w = logits->src[0];
    const ggml_tensor * x = logits->src[1];

    const int     n_experts     = (int) logits->ne[0];
    const int     n_rows        = (int) logits->ne[1];
    const int     ne00          = (int) w->ne[0];
    const int64_t s01           = (int64_t) (w->nb[1] / sizeof(float));
    const int64_t s11           = (int64_t) (x->nb[1] / sizeof(float));
    const int     n_expert_used = (int) weights->ne[1];
    const float   scale_val     = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    const float * w_d       = (const float *) w->data;
    const float * x_d       = (const float *) x->data;
    float *       logits_d  = (float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    const float * bias_d    = bias ? (const float *) bias->data : nullptr;

    const bool vec4 = (ne00 % 4) == 0 && (s01 % 4) == 0 && (s11 % 4) == 0 &&
                      (((uintptr_t) w_d) & 0xF) == 0 && (((uintptr_t) x_d) & 0xF) == 0;

#define TOPK_GEMV_LAUNCH(NE, HB) \
    launch_topk_moe_gemv_nt<NE, HB>(ctx, w_d, x_d, logits_d, weights_d, ids_d, bias_d, \
        n_rows, ne00, s01, s11, vec4, n_expert_used, clamp_val, scale_val, config)

    if (bias) {
        switch (n_experts) {
            case 128: TOPK_GEMV_LAUNCH(128, true); break;
            case 256: TOPK_GEMV_LAUNCH(256, true); break;
            case 512: TOPK_GEMV_LAUNCH(512, true); break;
            default: GGML_ABORT("fatal error");
        }
    } else {
        switch (n_experts) {
            case 128: TOPK_GEMV_LAUNCH(128, false); break;
            case 256: TOPK_GEMV_LAUNCH(256, false); break;
            case 512: TOPK_GEMV_LAUNCH(512, false); break;
            default: GGML_ABORT("fatal error");
        }
    }
#undef TOPK_GEMV_LAUNCH
}
