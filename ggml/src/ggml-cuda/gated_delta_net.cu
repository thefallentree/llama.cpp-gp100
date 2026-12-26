#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/norm.cuh"
#include "fn-nemochonk.cuh"
#include "mmvq-f16-sm60.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

constexpr int gdn_cols_per_warp = 4;

static bool ggml_cuda_gdn_rect_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_RECT") == nullptr || atoi(getenv("GGML_CUDA_GDN_RECT")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_chunk_sm60_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_CHUNK_SM60") != nullptr && atoi(getenv("GGML_CUDA_GDN_CHUNK_SM60")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_r3_enabled() {
    static const bool enabled = getenv("LLAMA_NEMOCHONK_GDN_R3") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_GDN_R3")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_r3_tiled_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_R3_TILED") != nullptr && atoi(getenv("GGML_CUDA_GDN_R3_TILED")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_chunk_tiled_state_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_CHUNK_TILED_STATE") == nullptr || atoi(getenv("GGML_CUDA_GDN_CHUNK_TILED_STATE")) != 0;
    return enabled;
}

static int ggml_cuda_gdn_state_vblk() {
    static const int vblk = []() {
        const char * env = getenv("GGML_CUDA_GDN_STATE_VBLK");
        if (env != nullptr) {
            const int v = atoi(env);
            if (v == 0 || v == 2 || v == 4) {
                return v;
            }
        }
        return 4;
    }();
    return vblk;
}

static int ggml_cuda_gdn_chunk_c() {
    static const int c = []() {
        const char * env = getenv("GGML_CUDA_GDN_CHUNK_C");
        if (env != nullptr) {
            const int v = atoi(env);
            if (v == 64 || v == 32) {
                return v;
            }
        }
        return 64;
    }();
    return c;
}

static bool ggml_cuda_gdn_chunk_fp16_gemm_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_CHUNK_FP16_GEMM") != nullptr && atoi(getenv("GGML_CUDA_GDN_CHUNK_FP16_GEMM")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_chunk_direct_f16_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_CHUNK_DIRECT_F16") != nullptr && atoi(getenv("GGML_CUDA_GDN_CHUNK_DIRECT_F16")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_chunk_fast_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_CHUNK_FAST") == nullptr || atoi(getenv("GGML_CUDA_GDN_CHUNK_FAST")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_state_sm56_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_STATE_SM56") != nullptr && atoi(getenv("GGML_CUDA_GDN_STATE_SM56")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_qk_hfma2_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_QK_HFMA2") != nullptr && atoi(getenv("GGML_CUDA_GDN_QK_HFMA2")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_state_vblk4_reg_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_STATE_VBLK4_REG") == nullptr || atoi(getenv("GGML_CUDA_GDN_STATE_VBLK4_REG")) != 0;
    return enabled;
}

static bool ggml_cuda_gdn_b11_opt_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_B11_OPT") == nullptr || atoi(getenv("GGML_CUDA_GDN_B11_OPT")) != 0;
    return enabled;
}

static bool gdn_b12_opt_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_B12_OPT") == nullptr || atoi(getenv("GGML_CUDA_GDN_B12_OPT")) != 0;
    return enabled;
}

static bool gdn_cpw1_nw4_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GDN_CPW1_NW4") == nullptr || atoi(getenv("GGML_CUDA_GDN_CPW1_NW4")) != 0;
    return enabled;
}

static int gdn_cpw1_num_warps() {
    static const int nw = []() {
        const char * env = getenv("GGML_CUDA_GDN_CPW1_NW");
        if (env != nullptr) {
            const int v = atoi(env);
            if (v == 1 || v == 2 || v == 4) {
                return v;
            }
        }
        return gdn_cpw1_nw4_enabled() ? 4 : 2;
    }();
    return nw;
}

bool ggml_cuda_gdn_post_norm_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_GDN_POST_NORM") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_GDN_POST_NORM")) != 0;
    return enabled;
}

bool ggml_cuda_gdn_mega_r3_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_GDN_MEGA_R3") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_GDN_MEGA_R3")) != 0;
    return enabled;
}

// Per-(seq, head) completion counters for cross-CTA GDN+POST_NORM epilogue,
// plus per-seq counter for cross-head fn_act finalization.
// Zero-initialized at module load and reset to 0 by the last finishing CTA.
static constexpr int GDN_POST_MAX_SLOTS = 1024;
static __device__ unsigned int g_gdn_post_cnt[GDN_POST_MAX_SLOTS];
static __device__ unsigned int g_gdn_fn_cnt[GDN_POST_MAX_SLOTS];

static __device__ __forceinline__ void gdn_post_store_u(
        const ggml_cuda_gdn_post_norm & post,
        const int h_idx,
        const int col,
        const int t_out,
        const float y_v) {
    const float g_v = __ldg(post.wg + (int64_t) t_out * post.wg_s1 + h_idx * 64 + col);
    const float u_v = y_v * (g_v / (1.0f + expf(-g_v)));
    post.dst[(int64_t) t_out * post.dst_s1 + h_idx * 64 + col] = u_v;
}

// Output quantization mode for fused GDN post-norm epilogue (compile-time specialized on hot decode paths):
//   0 = F32 post.dst only (zero A16 / FN_ACT registers, branches, or atomics)
//   1 = F32 post.dst + A16 Q8_0 activation cache (zero FN_ACT overhead)
//   2 = F32 post.dst + FN_ACT FP16 activation cache (zero A16 overhead)
//   3 = runtime dispatch (used only for cold/non-R3 fallback instantiations)
template <int POST_OUT_MODE>
static __device__ __forceinline__ bool gdn_post_finish(
        const ggml_cuda_gdn_post_norm & post,
        const ggml_cuda_a16_dst &       a16_out,
        const ggml_cuda_fn_act_dst &    fn_out,
        const int h_idx,
        const int sequence,
        const int H,
        const int n_tout,
        const int lane_in_col) {
    // Fence each writing lane's post.dst store before signaling completion so peer CTAs observe it via L2.
    if (lane_in_col == 0) {
        __threadfence();
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        if (gridDim.z == 1) {
            s_is_last = 1;
        } else {
            const int slot = sequence * H + h_idx;
            const unsigned int old = atomicAdd(&g_gdn_post_cnt[slot], 1u);
            if (old == gridDim.z - 1u) {
                __threadfence();
                g_gdn_post_cnt[slot] = 0u;
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
    }
    __syncthreads();

    constexpr bool MAY_A16 = (POST_OUT_MODE == 1 || POST_OUT_MODE == 3);
    constexpr bool MAY_FN  = (POST_OUT_MODE == 2 || POST_OUT_MODE == 3);

    if (s_is_last) {
        if (threadIdx.y < (unsigned int) n_tout) {
            const int lane = threadIdx.x;
            const float * n_row = post.ssm_norm + (int64_t) h_idx * post.norm_sh;
            const float n0 = __ldg(n_row + lane);
            const float n1 = __ldg(n_row + lane + 32);
            for (int t_out = threadIdx.y; t_out < n_tout; t_out += blockDim.y) {
                float * y_row = post.dst + (int64_t) t_out * post.dst_s1 + h_idx * 64;
                const float u0 = __ldcg(y_row + lane);
                const float u1 = __ldcg(y_row + lane + 32);
                float sum_sq = u0 * u0 + u1 * u1;
                sum_sq = warp_reduce_sum<32>(sum_sq);
                const float inv_rms = rsqrtf(sum_sq / 64.0f + post.eps);
                const float y0 = u0 * inv_rms * n0;
                const float y1 = u1 * inv_rms * n1;
                y_row[lane]      = y0;
                y_row[lane + 32] = y1;
#if defined(FP16_AVAILABLE)
                if constexpr (MAY_A16) {
                    if (POST_OUT_MODE == 1 || a16_out.aq != nullptr) {
                        const int   l        = lane & 7;
                        const int   src_base = l * 4;
                        float q0 = __shfl_sync(0xffffffffu, y0, src_base + 0);
                        float q1 = __shfl_sync(0xffffffffu, y0, src_base + 1);
                        float q2 = __shfl_sync(0xffffffffu, y0, src_base + 2);
                        float q3 = __shfl_sync(0xffffffffu, y0, src_base + 3);
                        const float z0 = __shfl_sync(0xffffffffu, y1, src_base + 0);
                        const float z1 = __shfl_sync(0xffffffffu, y1, src_base + 1);
                        const float z2 = __shfl_sync(0xffffffffu, y1, src_base + 2);
                        const float z3 = __shfl_sync(0xffffffffu, y1, src_base + 3);
                        if (lane & 8) {
                            q0 = z0; q1 = z1; q2 = z2; q3 = z3;
                        }
                        if (lane < 16) {
                            const unsigned int gmask = 0xFFu << (lane & ~7);
                            ggml_cuda_a16_quantize_reg4(
                                    q0, q1, q2, q3,
                                    a16_out.aq  + (int64_t) t_out * (H * 32),
                                    a16_out.ads + (int64_t) t_out * (H * 2),
                                    h_idx * 2 + (lane >> 3), l, gmask);
                        }
                    }
                }
#endif
            }
#if defined(FP16_AVAILABLE)
            if constexpr (MAY_FN) {
                if (POST_OUT_MODE == 2 || fn_out.X != nullptr) {
                    __threadfence();
                }
            }
#endif
        }
#if defined(FP16_AVAILABLE)
        if constexpr (MAY_FN) {
            if (POST_OUT_MODE == 2 || fn_out.X != nullptr) {
                __syncthreads();
                __shared__ int s_is_fn_last;
                if (threadIdx.x == 0 && threadIdx.y == 0) {
                    if (H == 1) {
                        s_is_fn_last = 1;
                    } else {
                        const unsigned int old = atomicAdd(&g_gdn_fn_cnt[sequence], 1u);
                        if (old == (unsigned int) H - 1u) {
                            __threadfence();
                            g_gdn_fn_cnt[sequence] = 0u;
                            s_is_fn_last = 1;
                        } else {
                            s_is_fn_last = 0;
                        }
                    }
                }
                __syncthreads();
                if (s_is_fn_last && threadIdx.y < (unsigned int) n_tout) {
                    const int   lane   = threadIdx.x;
                    const int   n_cols = H * 64;
                    const float gain   = ggml_cuda_fn_gain(n_cols);
                    auto pack_h4 = [](const float4 v, const float s) -> uint2 {
                        union {
                            uint2 u;
                            half2 h[2];
                        } out;
                        out.h[0] = __float22half2_rn(make_float2(v.x * s, v.y * s));
                        out.h[1] = __float22half2_rn(make_float2(v.z * s, v.w * s));
                        return out.u;
                    };
                    for (int t_out = threadIdx.y; t_out < n_tout; t_out += blockDim.y) {
                        const float * row = post.dst + (int64_t) t_out * post.dst_s1;
                        half *        Xt  = fn_out.X + (int64_t) t_out * n_cols;
                        const bool vec_ok = (((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(Xt)) & 15u) == 0);
                        float amax = 0.0f;
                        if (vec_ok && n_cols == 256) {
                            // Single-pass vectorized path for H=4 (256 cols = 2 float4/lane, zero 2nd L2 read).
                            const float4 * row4 = reinterpret_cast<const float4 *>(row);
                            const float4 v0 = __ldcg(row4 + lane);
                            const float4 v1 = __ldcg(row4 + lane + 32);
                            amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                            amax = warp_reduce_max<32>(amax);
                            const float inv_s = amax > 0.0f ? gain / amax : 0.0f;
                            uint2 * Xt4 = reinterpret_cast<uint2 *>(Xt);
                            Xt4[lane]      = pack_h4(v0, inv_s);
                            Xt4[lane + 32] = pack_h4(v1, inv_s);
                        } else if (vec_ok) {
                            const float4 * row4 = reinterpret_cast<const float4 *>(row);
                            const int n_f4 = n_cols >> 2;
                            for (int c4 = lane; c4 < n_f4; c4 += 32) {
                                const float4 v = __ldcg(row4 + c4);
                                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                            }
                            amax = warp_reduce_max<32>(amax);
                            const float inv_s = amax > 0.0f ? gain / amax : 0.0f;
                            uint2 * Xt4 = reinterpret_cast<uint2 *>(Xt);
                            for (int c4 = lane; c4 < n_f4; c4 += 32) {
                                const float4 v = __ldcg(row4 + c4);
                                Xt4[c4] = pack_h4(v, inv_s);
                            }
                        } else {
                            for (int c = lane; c < n_cols; c += 32) {
                                amax = fmaxf(amax, fabsf(__ldcg(row + c)));
                            }
                            amax = warp_reduce_max<32>(amax);
                            const float inv_s = amax > 0.0f ? gain / amax : 0.0f;
                            for (int c = lane; c < n_cols; c += 32) {
                                Xt[c] = __float2half_rn(__ldcg(row + c) * inv_s);
                            }
                        }
                        if (lane == 0) {
                            fn_out.xs[t_out] = amax > 0.0f ? amax / gain : 0.0f;
                        }
                    }
                }
            }
        }
#endif
    }
    if constexpr (!MAY_A16) {
        GGML_UNUSED(a16_out);
    }
    if constexpr (!MAY_FN) {
        GGML_UNUSED(fn_out);
    }
    return s_is_last != 0;
}

static __global__ void __launch_bounds__(32)
gdn_post_norm_fallback_f32(
        const float * __restrict__ src,
        const ggml_cuda_gdn_post_norm post,
        const int64_t H,
        const int64_t S_v,
        const int64_t n_tout) {
    const int lane  = threadIdx.x;
    const int h_idx = blockIdx.x;
    const int t_out = blockIdx.y;
    if (t_out >= n_tout) {
        return;
    }
    const int64_t t_in  = (int64_t) t_out * post.r + (post.r - 1);
    const float * x_row = src + (t_in * H + h_idx) * S_v;
    const float * g_row = post.wg + (int64_t) t_out * post.wg_s1 + h_idx * S_v;
    const float * n_row = post.ssm_norm + (int64_t) h_idx * post.norm_sh;
    float *       y_row = post.dst + (int64_t) t_out * post.dst_s1 + h_idx * S_v;

    float sum_sq = 0.0f;
    for (int64_t c = lane; c < S_v; c += 32) {
        const float g = g_row[c];
        const float u = x_row[c] * (g / (1.0f + expf(-g)));
        sum_sq += u * u;
    }
    sum_sq = warp_reduce_sum<32>(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / (float) S_v + post.eps);

    for (int64_t c = lane; c < S_v; c += 32) {
        const float g = g_row[c];
        const float u = x_row[c] * (g / (1.0f + expf(-g)));
        y_row[c] = u * inv_rms * n_row[c];
    }
}

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_k, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    int             prefetch_max;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<T, 32, 1, true> for a row of 128 values, with the same order of the sums
template <typename T>
static __device__ __forceinline__ float gdn_rms_norm_scale(const T * row, const int lane, const float eps) {
    const float4 x = rms_norm_load4(row, lane % 32);
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_k, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false, bool R3 = false, bool B11Opt = false, bool HAS_POST = false, int POST_OUT_MODE = 0>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_k ? ggml_cuda_get_physical_warp_size() : S_k) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int             K,
                                     const gdn_replay_args rep,
                                     const ggml_cuda_gdn_post_norm post,
                                     const ggml_cuda_a16_dst a16_out,
                                     const float *   beta_pre,
                                     float *         beta_sig,
                                     const float *   s_base,
                                     const int32_t * s_rows,
                                     int64_t         s_row_stride,
                                     float *         s_gather_dst,
                                     const ggml_cuda_fn_act_dst fn_out) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_k == 128 && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, 128x128 without KDA");
    static_assert(!KDA || S_k == S_v, "KDA requires square state S_k == S_v");
    static_assert(!HAS_POST || (!KDA && !keep_rs_t && !prologue && std::is_same_v<T, float> && S_k == 128 && S_v == 64), "HAS_POST is for F32, 128x64 without KDA/keep_rs/prologue");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_k ? ggml_cuda_get_physical_warp_size() : S_k;
    static_assert(S_k % warp_size == 0, "S_k must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_k / lanes_per_col;
    static_assert(S_k % lanes_per_col == 0, "S_k must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_k, S_v, H, n_seqs] — seq stride is D = H * S_v * S_k.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_k + h_idx * S_v * S_k;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_k;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_k;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
    // With the GET_ROWS folded in, read straight from the cache row and write the same values to
    // the folded GET_ROWS node's dst (node-preserving).  Each element is read once and written
    // once by its owning thread, so input and output may share an address.
    if (s_rows != nullptr) {
        const float * src = s_base + (int64_t) s_rows[sequence] * s_row_stride + h_idx * S_k * S_v + col * S_k;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[r]  = src[i];
        }
        if (s_gather_dst != nullptr) {
            float * gd = s_gather_dst + state_in_offset + col * S_k;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                gd[i]       = s_shard[r];
            }
        }
    } else {


    // Vectorized float4 path for rectangular F32 R3 decode (S_k=128, S_v=64, cols_per_warp=1):
    // replaces 4x strided scalar loads/stores per row with 1x coalesced 128-bit LDG/STG,
    // hoists invariant base pointers, loads v_t[col] once, and skips pk/pv/pgb setup when n_rep==0.
    constexpr bool vec4_r3 = std::is_same_v<T, float> && !KDA && !keep_rs_t && !prologue &&
                             R3 && cols_per_warp == 1 && S_k == 128 && S_v == 64 &&
                             ggml_cuda_get_physical_warp_size() == 32;
    bool ran_vec4_r3 = false;
    if constexpr (vec4_r3) {
        static_assert(lanes_per_col == 32 && rows_per_lane == 4, "vec4_r3 expects 32 lanes x 4 rows");
        bool all_aligned = (((reinterpret_cast<uintptr_t>(curr_state) |
                              reinterpret_cast<uintptr_t>(state) |
                              reinterpret_cast<uintptr_t>(k) |
                              reinterpret_cast<uintptr_t>(q)) & 15u) == 0) &&
                           (((sq1 | sq2 | sq3) & 3) == 0);
        [[maybe_unused]] int n_r = 0;
        if constexpr (replay) {
            n_r = B11Opt ? __ldg(rep.n_rep + sequence) : rep.n_rep[sequence];
            if (n_r > 0) {
                all_aligned = all_aligned &&
                              ((reinterpret_cast<uintptr_t>(rep.pk) & 15u) == 0) &&
                              (((rep.sk1 | rep.sk2 | rep.sk3) & 3) == 0);
            }
            if (rep.st[0] != nullptr) {
                all_aligned = all_aligned &&
                              ((reinterpret_cast<uintptr_t>(rep.st[0]) & 15u) == 0) &&
                              (((rep.st2[0] | rep.st3[0]) & 3) == 0);
            }
        }
        if (all_aligned) {
            const int lane4 = lane * 4;
            float4 s4 = *reinterpret_cast<const float4 *>(curr_state + lane4);

            if constexpr (replay) {
                if (n_r > 0) {
                    const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1 + lane4;
                    const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1 + col;
                    const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;
                    const float * pb  = pgb + (int64_t) rep.n_pend * rep.sg2;
                    if constexpr (B11Opt) {
                        float4 k4_cur = __ldg(reinterpret_cast<const float4 *>(pk));
                        float  v_cur  = __ldg(pv);
                        float  g_cur  = __ldg(pgb);
                        float  b_cur  = __ldg(pb);
                        for (int t = 0; t < n_r; t++) {
                            float4 k4_nxt = {};
                            float  v_nxt = 0.0f, g_nxt = 0.0f, b_nxt = 0.0f;
                            if (t + 1 < n_r) {
                                k4_nxt = __ldg(reinterpret_cast<const float4 *>(pk + (t + 1) * rep.sk2));
                                v_nxt  = __ldg(pv  + (t + 1) * rep.sv2);
                                g_nxt  = __ldg(pgb + (t + 1) * rep.sg2);
                                b_nxt  = __ldg(pb  + (t + 1) * rep.sg2);
                            }
                            const float kv_shard = s4.x * k4_cur.x + s4.y * k4_cur.y + s4.z * k4_cur.z + s4.w * k4_cur.w;
                            const float kv_col   = warp_reduce_sum<32>(kv_shard);
                            if (g_cur == 0.0f) {
                                const float delta = (v_cur - kv_col) * b_cur;
                                s4.x = fmaf(k4_cur.x, delta, s4.x);
                                s4.y = fmaf(k4_cur.y, delta, s4.y);
                                s4.z = fmaf(k4_cur.z, delta, s4.z);
                                s4.w = fmaf(k4_cur.w, delta, s4.w);
                            } else {
                                const float g_val = expf(g_cur);
                                const float delta = (v_cur - g_val * kv_col) * b_cur;
                                s4.x = g_val * s4.x + k4_cur.x * delta;
                                s4.y = g_val * s4.y + k4_cur.y * delta;
                                s4.z = g_val * s4.z + k4_cur.z * delta;
                                s4.w = g_val * s4.w + k4_cur.w * delta;
                            }
                            if (t + 1 < n_r) {
                                k4_cur = k4_nxt;
                                v_cur  = v_nxt;
                                g_cur  = g_nxt;
                                b_cur  = b_nxt;
                            }
                        }
                    } else {
                        for (int t = 0; t < n_r; t++) {
                            const float4 k4       = *reinterpret_cast<const float4 *>(pk + t * rep.sk2);
                            const float  v_col    = pv[t * rep.sv2];
                            const float  g_val    = expf(pgb[t * rep.sg2]);
                            const float  beta_val = pb[t * rep.sg2];
                            const float  kv_shard = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
                            const float  kv_col   = warp_reduce_sum<32>(kv_shard);
                            const float  delta    = (v_col - g_val * kv_col) * beta_val;
                            s4.x = g_val * s4.x + k4.x * delta;
                            s4.y = g_val * s4.y + k4.y * delta;
                            s4.z = g_val * s4.z + k4.z * delta;
                            s4.w = g_val * s4.w + k4.w * delta;
                        }
                    }
                }
                if (rep.keep) {
                    *reinterpret_cast<float4 *>(state + col * S_k + lane4) = s4;
                }
            }

            const float * q_base  = reinterpret_cast<const float *>(q) + iq3 * sq3 + iq1 * sq1 + lane4;
            const float * k_base  = reinterpret_cast<const float *>(k) + iq3 * sq3 + iq1 * sq1 + lane4;
            const float * v_base  = reinterpret_cast<const float *>(v) + sequence * sv3 + h_idx * sv1 + col;
            const float * g_base  = g    + sequence * sb3 + h_idx * sb1;
            const float * b_base  = beta + sequence * sb3 + h_idx * sb1;

            const bool store_rep = replay && (rep.st[0] != nullptr);
            const bool first     = blockIdx.z == 0 && threadIdx.y == 0;
            const bool store_k   = first && h_idx < neqk1_magic.z;
            float * st0_base = nullptr;
            float * st1_base = nullptr;
            float * st2_base = nullptr;
            float * st3_base = nullptr;
            if constexpr (replay) {
                if (store_rep) {
                    st0_base = rep.st[0] + sequence * rep.st3[0] + h_idx * S_k + lane4;
                    st1_base = rep.st[1] + sequence * rep.st3[1] + h_idx * S_v + col;
                    st2_base = rep.st[2] + sequence * rep.st3[2] + h_idx;
                    st3_base = rep.st[3] + sequence * rep.st3[3] + h_idx;
                }
            }

            if constexpr (B11Opt) {
                const float * post_wg_col  = nullptr;
                float *       post_dst_col = nullptr;
                if constexpr (HAS_POST) {
                    post_wg_col  = post.wg  + (int64_t) h_idx * 64 + col;
                    post_dst_col = post.dst + (int64_t) h_idx * 64 + col;
                }
                int t_out = 0;
                for (int t = 0; t < n_tokens; t += 3, ++t_out) {
                    // Issue read-only loads for the 3-substep R3 group up front to hide memory latency;
                    // defer q2 load until after sr == 0 to trim live register pressure during sr == 0 + store_rep.
                    const int64_t gb0    = (t + 0) * sb2;
                    const int64_t gb1    = (t + 1) * sb2;
                    const int64_t gb2    = (t + 2) * sb2;
                    const float4  k0     = __ldg(reinterpret_cast<const float4 *>(k_base + (t + 0) * sq2));
                    const float4  k1     = __ldg(reinterpret_cast<const float4 *>(k_base + (t + 1) * sq2));
                    const float4  k2     = __ldg(reinterpret_cast<const float4 *>(k_base + (t + 2) * sq2));
                    const float   v0     = __ldg(v_base + (t + 0) * sv2);
                    const float   v1     = __ldg(v_base + (t + 1) * sv2);
                    const float   v2     = __ldg(v_base + (t + 2) * sv2);
                    const float   g0_log = __ldg(g_base + gb0);
                    const float   b0     = __ldg(b_base + gb0);
                    const float   b1     = __ldg(b_base + gb1);
                    const float   b2     = __ldg(b_base + gb2);
                    const float   g0_val = (g0_log == 0.0f) ? 1.0f : expf(g0_log);

                    if constexpr (replay) {
                        if (store_rep) {
                            if (store_k) {
                                *reinterpret_cast<float4 *>(st0_base + (t + 0) * rep.st2[0]) = k0;
                                *reinterpret_cast<float4 *>(st0_base + (t + 1) * rep.st2[0]) = k1;
                                *reinterpret_cast<float4 *>(st0_base + (t + 2) * rep.st2[0]) = k2;
                            }
                            if (lane == 0) {
                                st1_base[(t + 0) * rep.st2[1]] = v0;
                                st1_base[(t + 1) * rep.st2[1]] = v1;
                                st1_base[(t + 2) * rep.st2[1]] = v2;
                                if (first) {
                                    st2_base[(t + 0) * rep.st2[2]] = g0_log;
                                    st2_base[(t + 1) * rep.st2[2]] = 0.0f;
                                    st2_base[(t + 2) * rep.st2[2]] = 0.0f;
                                    st3_base[(t + 0) * rep.st2[3]] = b0;
                                    st3_base[(t + 1) * rep.st2[3]] = b1;
                                    st3_base[(t + 2) * rep.st2[3]] = b2;
                                }
                            }
                        }
                    }

                    // sr == 0
                    {
                        const float kv_col    = warp_reduce_sum<32>(s4.x * k0.x + s4.y * k0.y + s4.z * k0.z + s4.w * k0.w);
                        const float delta_col = (v0 - g0_val * kv_col) * b0;
                        s4.x = g0_val * s4.x + k0.x * delta_col;
                        s4.y = g0_val * s4.y + k0.y * delta_col;
                        s4.z = g0_val * s4.z + k0.z * delta_col;
                        s4.w = g0_val * s4.w + k0.w * delta_col;
                    }
                    const float4 q2 = __ldg(reinterpret_cast<const float4 *>(q_base + (t + 2) * sq2));
                    // sr == 1
                    {
                        const float kv_col    = warp_reduce_sum<32>(s4.x * k1.x + s4.y * k1.y + s4.z * k1.z + s4.w * k1.w);
                        const float delta_col = (v1 - kv_col) * b1;
                        s4.x = fmaf(k1.x, delta_col, s4.x);
                        s4.y = fmaf(k1.y, delta_col, s4.y);
                        s4.z = fmaf(k1.z, delta_col, s4.z);
                        s4.w = fmaf(k1.w, delta_col, s4.w);
                    }
                    // sr == 2
                    {
                        const float kv_col    = warp_reduce_sum<32>(s4.x * k2.x + s4.y * k2.y + s4.z * k2.z + s4.w * k2.w);
                        const float delta_col = (v2 - kv_col) * b2;
                        s4.x = fmaf(k2.x, delta_col, s4.x);
                        s4.y = fmaf(k2.y, delta_col, s4.y);
                        s4.z = fmaf(k2.z, delta_col, s4.z);
                        s4.w = fmaf(k2.w, delta_col, s4.w);
                        const float attn_partial = s4.x * q2.x + s4.y * q2.y + s4.z * q2.z + s4.w * q2.w;
                        const float attn_col     = warp_reduce_sum<32, true>(attn_partial);
                        if (lane == 0) {
                            if constexpr (HAS_POST) {
                                const float g_v = __ldg(post_wg_col + (int64_t) t_out * post.wg_s1);
                                post_dst_col[(int64_t) t_out * post.dst_s1] = (attn_col * scale) * (g_v / (1.0f + expf(-g_v)));
                            } else {
                                attn_data[2 * S_v * H + col] = attn_col * scale;
                            }
                        }
                    }
                    if constexpr (!HAS_POST) {
                        attn_data += 3 * S_v * H;
                    }
                }
            } else {
                for (int t = 0; t < n_tokens; t += 3) {
#pragma unroll
                    for (int sr = 0; sr < 3; sr++) {
                        const int     tt       = t + sr;
                        const int64_t gb_off   = tt * sb2;
                        const float4  k4       = *reinterpret_cast<const float4 *>(k_base + tt * sq2);
                        const float   v_col    = v_base[tt * sv2];
                        const float   beta_val = b_base[gb_off];

                        float g_log = 0.0f;
                        float g_val = 1.0f;
                        if (sr == 0) {
                            g_log = g_base[gb_off];
                            g_val = (g_log == 0.0f) ? 1.0f : expf(g_log);
                        }

                        if constexpr (replay) {
                            if (store_rep) {
                                if (store_k) {
                                    *reinterpret_cast<float4 *>(st0_base + tt * rep.st2[0]) = k4;
                                }
                                if (lane == 0) {
                                    st1_base[tt * rep.st2[1]] = v_col;
                                    if (first) {
                                        st2_base[tt * rep.st2[2]] = g_log;
                                        st3_base[tt * rep.st2[3]] = beta_val;
                                    }
                                }
                            }
                        }

                        const float kv_shard = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
                        const float kv_col   = warp_reduce_sum<32>(kv_shard);

                        if (sr == 0) {
                            const float delta_col = (v_col - g_val * kv_col) * beta_val;
                            s4.x = g_val * s4.x + k4.x * delta_col;
                            s4.y = g_val * s4.y + k4.y * delta_col;
                            s4.z = g_val * s4.z + k4.z * delta_col;
                            s4.w = g_val * s4.w + k4.w * delta_col;
                        } else if (sr == 1) {
                            const float delta_col = (v_col - kv_col) * beta_val;
                            s4.x = fmaf(k4.x, delta_col, s4.x);
                            s4.y = fmaf(k4.y, delta_col, s4.y);
                            s4.z = fmaf(k4.z, delta_col, s4.z);
                            s4.w = fmaf(k4.w, delta_col, s4.w);
                        } else {
                            const float4 q4        = *reinterpret_cast<const float4 *>(q_base + tt * sq2);
                            const float  delta_col = (v_col - kv_col) * beta_val;
                            s4.x = fmaf(k4.x, delta_col, s4.x);
                            s4.y = fmaf(k4.y, delta_col, s4.y);
                            s4.z = fmaf(k4.z, delta_col, s4.z);
                            s4.w = fmaf(k4.w, delta_col, s4.w);
                            const float attn_partial = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
                            const float attn_col     = warp_reduce_sum<32, true>(attn_partial);
                            if (lane == 0) {
                                if constexpr (HAS_POST) {
                                    gdn_post_store_u(post, (int) h_idx, col, t / 3, attn_col * scale);
                                } else {
                                    attn_data[2 * S_v * H + col] = attn_col * scale;
                                }
                            }
                        }
                    }
                    attn_data += 3 * S_v * H;
                }
            }

            if constexpr (replay) {
                if (!rep.keep) {
                    *reinterpret_cast<float4 *>(state + col * S_k + lane4) = s4;
                }
            } else {
                *reinterpret_cast<float4 *>(state + col * S_k + lane4) = s4;
            }
            if constexpr (!HAS_POST) {
                return;
            }
            ran_vec4_r3 = true;
        }
    }
    if (!ran_vec4_r3) {
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }
    }
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_k + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    if constexpr (S_v == 128 && !KDA && std::is_same_v<T, float>) {
        if (n_tokens >= 1 && n_tokens <= rep.prefetch_max) {
            __shared__ float s_gdn_k[8][128];
            __shared__ float s_gdn_q[8][128];
            __shared__ float s_gdn_g[8];
            __shared__ float s_gdn_b[8];

            for (int t = (int) threadIdx.y; t < (int) n_tokens; t += (int) blockDim.y) {
                const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
                const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
                const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;

                float beta_val;
                if constexpr (!prologue) {
                    if (beta_sig != nullptr) {
                        beta_val = 1.0f / (1.0f + expf(-beta_pre[gb_offset]));
                        if (lane == 0 && blockIdx.z == 0) {
                            beta_sig[gb_offset] = beta_val;
                        }
                    } else {
                        beta_val = beta[gb_offset];
                    }
                } else {
                    beta_val = 1.0f / (1.0f + expf(-beta[gb_offset]));
                }

                float g_log = g[gb_offset];
                if constexpr (prologue) {
                    const float alpha = g_log + rep.dt[h_idx];
                    g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];

                    float4 kv4 = ((const float4 *) k_t)[lane];
                    float4 qv4 = ((const float4 *) q_t)[lane];
                    float sk = 0.0f;
                    sk += kv4.x*kv4.x + kv4.y*kv4.y + kv4.z*kv4.z + kv4.w*kv4.w;
                    sk = rsqrtf(warp_reduce_sum<32>(sk) / 128 + rep.eps);
                    float sq = 0.0f;
                    sq += qv4.x*qv4.x + qv4.y*qv4.y + qv4.z*qv4.z + qv4.w*qv4.w;
                    sq = rsqrtf(warp_reduce_sum<32>(sq) / 128 + rep.eps);

                    kv4.x = (sk * kv4.x) * rep.qk_scale;
                    kv4.y = (sk * kv4.y) * rep.qk_scale;
                    kv4.z = (sk * kv4.z) * rep.qk_scale;
                    kv4.w = (sk * kv4.w) * rep.qk_scale;
                    qv4.x = (sq * qv4.x) * rep.qk_scale;
                    qv4.y = (sq * qv4.y) * rep.qk_scale;
                    qv4.z = (sq * qv4.z) * rep.qk_scale;
                    qv4.w = (sq * qv4.w) * rep.qk_scale;

                    ((float4 *) s_gdn_k[t])[lane] = kv4;
                    ((float4 *) s_gdn_q[t])[lane] = qv4;
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = 4 * lane + j;
                        s_gdn_k[t][idx] = k_t[idx];
                        s_gdn_q[t][idx] = q_t[idx];
                    }
                }

                if constexpr (replay) {
                    if (rep.st[0] != nullptr && blockIdx.z == 0) {
                        if (h_idx < neqk1_magic.z) {
                            float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int idx = 4 * lane + j;
                                dk[idx] = s_gdn_k[t][idx];
                            }
                        }
                        if (lane == 0) {
                            rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                            rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }

                if (lane == 0) {
                    s_gdn_g[t] = expf(g_log);
                    s_gdn_b[t] = beta_val;
                }
            }
            __syncthreads();

            for (int t = 0; t < n_tokens; t++) {
                const float v_col    = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col];
                const float g_val    = s_gdn_g[t];
                const float beta_val = s_gdn_b[t];

                if constexpr (replay) {
                    if (rep.st[0] != nullptr && lane_in_col == 0) {
                        rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_col;
                    }
                }

                float k_reg[rows_per_lane];
                float q_reg[rows_per_lane];
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    k_reg[r]  = s_gdn_k[t][i];
                    q_reg[r]  = s_gdn_q[t][i];
                    kv_shard += s_shard[r] * k_reg[r];
                }
                const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                const float delta_col = (v_col - g_val * kv_col) * beta_val;

                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r]    = g_val * s_shard[r] + k_reg[r] * delta_col;
                    attn_partial += s_shard[r] * q_reg[r];
                }
                const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
                if (lane_in_col == 0) {
                    attn_data[col] = attn_col * scale;
                }
                attn_data += H * S_v;

                if constexpr (keep_rs_t) {
                    // same snapshot slot mapping as the main loop: slot 0 = most recent state
                    const int target_slot = (int) n_tokens - 1 - t;
                    if (target_slot >= 0 && target_slot < K) {
                        float * state_t = state + target_slot * state_slot_stride;
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            state_t[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
                        }
                    }
                }
            }
            if constexpr (!keep_rs_t) {
                if (!replay || !rep.keep) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
                    }
                }
            }
            return;
        }
    }

    if constexpr (R3 && !KDA && !keep_rs_t && !prologue) {
        for (int t = 0; t < n_tokens; t += 3) {
#pragma unroll
            for (int sr = 0; sr < 3; sr++) {
                const int tt = t + sr;
                const T * k_t = k + iq3 * sq3 + tt * sq2 + iq1 * sq1;
                const T * v_t = v + sequence * sv3 + tt * sv2 + h_idx * sv1;

                const int64_t gb_offset = sequence * sb3 + tt * sb2 + h_idx * sb1;
                const float beta_val = beta[gb_offset];

                float k_reg[rows_per_lane];
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    k_reg[r] = ggml_cuda_cast<float>(k_t[r * lanes_per_col + lane_in_col]);
                }

                float g_log = 0.0f;
                float g_val = 1.0f;
                if (sr == 0) {
                    g_log = g[gb_offset];
                    g_val = (g_log == 0.0f) ? 1.0f : expf(g_log);
                }

                if constexpr (replay) {
                    if (rep.st[0] != nullptr) {
                        const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                        if (first && h_idx < neqk1_magic.z) {
                            float * dk = rep.st[0] + sequence * rep.st3[0] + tt * rep.st2[0] + h_idx * S_k;
#pragma unroll
                            for (int r = 0; r < rows_per_lane; r++) {
                                dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                            }
                        }
                        if (lane_in_col == 0) {
                            rep.st[1][sequence * rep.st3[1] + tt * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                        }
                        if (first && lane_in_col == 0) {
                            rep.st[2][sequence * rep.st3[2] + tt * rep.st2[2] + h_idx] = g_log;
                            rep.st[3][sequence * rep.st3[3] + tt * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }

                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[r] * k_reg[r];
                }
                const float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

                if (sr == 0) {
                    const float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
                    }
                } else if (sr == 1) {
                    const float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = fmaf(k_reg[r], delta_col, s_shard[r]);
                    }
                } else {
                    const T * q_t = q + iq3 * sq3 + tt * sq2 + iq1 * sq1;
                    const float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;
                    float attn_partial = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = fmaf(k_reg[r], delta_col, s_shard[r]);
                        attn_partial += s_shard[r] * ggml_cuda_cast<float>(q_t[r * lanes_per_col + lane_in_col]);
                    }
                    const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
                    if (lane_in_col == 0) {
                        if constexpr (HAS_POST) {
                            gdn_post_store_u(post, (int) h_idx, col, t / 3, attn_col * scale);
                        } else {
                            attn_data[2 * S_v * H + col] = attn_col * scale;
                        }
                    }
                }
            }
            attn_data += 3 * S_v * H;
        }
    } else for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        // Apply beta's sigmoid here when beta_sig != nullptr.  The expression must stay identical
        // to op_sigmoid in unary.cu -- that is what makes the result bit-identical.
        float beta_val;
        if constexpr (!prologue) {
            if (beta_sig != nullptr) {
                beta_val = 1.0f / (1.0f + expf(-beta_pre[gb_offset]));
                // Also write the folded SIGMOID node's dst; exactly one thread writes each element.
                if (lane == 0 && threadIdx.y == 0 && blockIdx.z == 0) {
                    beta_sig[gb_offset] = beta_val;
                }
            } else {
                beta_val = *beta_t;
            }
        } else {
            beta_val = *beta_t;
        }

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for, to T
            const auto round_t = [](const float x) { return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x)); };
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = round_t(scale_k * k_reg[r]);
                k_reg[r] = round_t(k_reg[r] * rep.qk_scale);
                q_reg[r] = round_t(scale_q * q_reg[r]);
                q_reg[r] = round_t(q_reg[r] * rep.qk_scale);
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_k;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = (g_log == 0.0f) ? 1.0f : expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                if constexpr (HAS_POST) {
                    if (t % post.r == post.r - 1) {
                        gdn_post_store_u(post, (int) h_idx, col, t / post.r, attn_col * scale);
                    }
                } else {
                    attn_data[col] = attn_col * scale;
                }
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_k + i] = s_shard[r];
                }
            }
        }
    }

        if constexpr (!keep_rs_t) {
            if (!(replay && rep.keep)) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i          = r * lanes_per_col + lane_in_col;
                    state[col * S_k + i] = s_shard[r];
                }
            }
        }

    if constexpr (HAS_POST && S_k == 128 && S_v == 64 && ggml_cuda_get_physical_warp_size() == 32) {
        gdn_post_finish<POST_OUT_MODE>(post, a16_out, fn_out, (int) h_idx, (int) sequence, (int) H, (int) (n_tokens / post.r), lane_in_col);
    } else {
        GGML_UNUSED_VARS(a16_out, fn_out);
    }
}

// Forward declaration (defined below) for tail fallback when n_tokens % C != 0.
template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_k,   int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep,
        const float * beta_pre_d, float * beta_sig_d,
        const float * s_base_d, const int32_t * s_rows_d, int64_t s_row_stride, float * s_gather_dst_d,
        cudaStream_t stream,
        bool prologue = false, bool r3 = false, const ggml_cuda_gdn_post_norm * post = nullptr,
        ggml_backend_cuda_context * ctx_a16 = nullptr);


// ============================================================================
// Exact FP32 C in {32, 64} chunked parallel WY prefill for Pascal sm_60
// Supports S_k = 128, S_v in {64, 128}, !KDA, !keep_rs, !replay, !prologue.
// ============================================================================

static constexpr int GDN_CHUNK_SK = 128;

template <int C>
static __host__ __device__ constexpr int gdn_r3_q_rows() {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    return (C + 2) / 3; // max valid (t % 3 == 2) rows in a chunk: C=32 -> 11, C=64 -> 22
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __global__ void __launch_bounds__(256)
gdn_f32_to_f16_vec(const float * src, half * dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n4  = n >> 2;
    if (idx < n4) {
        const float4 v = *reinterpret_cast<const float4 *>(src + (idx << 2));
#ifdef FP16_AVAILABLE
        static_assert(sizeof(half2) == 4, "expected 4-byte half2");
        union {
            uint2 u;
            half2 h[2];
        } out;
        out.h[0] = __float22half2_rn(make_float2(v.x, v.y));
        out.h[1] = __float22half2_rn(make_float2(v.z, v.w));
        *reinterpret_cast<uint2 *>(dst + (idx << 2)) = out.u;
#else
        dst[(idx << 2) + 0] = __float2half_rn(v.x);
        dst[(idx << 2) + 1] = __float2half_rn(v.y);
        dst[(idx << 2) + 2] = __float2half_rn(v.z);
        dst[(idx << 2) + 3] = __float2half_rn(v.w);
#endif
    } else if (idx == n4 && (n & 3)) {
        for (int64_t i = n4 << 2; i < n; ++i) {
            dst[i] = __float2half_rn(src[i]);
        }
    }
}

static __global__ void __launch_bounds__(256)
gdn_f16_to_f32_vec(const half * src, float * dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n4  = n >> 2;
    if (idx < n4) {
        float4 out;
#ifdef FP16_AVAILABLE
        static_assert(sizeof(half2) == 4, "expected 4-byte half2");
        union {
            uint2 u;
            half2 h[2];
        } in;
        in.u = *reinterpret_cast<const uint2 *>(src + (idx << 2));
        const float2 f0 = __half22float2(in.h[0]);
        const float2 f1 = __half22float2(in.h[1]);
        out = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
        out = make_float4(
                __half2float(src[(idx << 2) + 0]),
                __half2float(src[(idx << 2) + 1]),
                __half2float(src[(idx << 2) + 2]),
                __half2float(src[(idx << 2) + 3]));
#endif
        *reinterpret_cast<float4 *>(dst + (idx << 2)) = out;
    } else if (idx == n4 && (n & 3)) {
        for (int64_t i = n4 << 2; i < n; ++i) {
            dst[i] = __half2float(src[i]);
        }
    }
}

static inline void launch_gdn_f32_to_f16(const float * src, half * dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    const int64_t n_threads = (n + 3) >> 2;
    const int     blocks    = (int) ((n_threads + 255) / 256);
    const ggml_cuda_kernel_launch_params params(dim3((unsigned int) blocks, 1, 1), dim3(256, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(gdn_f32_to_f16_vec, params, src, dst, n);
}

static inline void launch_gdn_f16_to_f32(const half * src, float * dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    const int64_t n_threads = (n + 3) >> 2;
    const int     blocks    = (int) ((n_threads + 255) / 256);
    const ggml_cuda_kernel_launch_params params(dim3((unsigned int) blocks, 1, 1), dim3(256, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(gdn_f16_to_f32_vec, params, src, dst, n);
}
#endif

static __global__ void __launch_bounds__(128)
gdn_store_pend_inputs_f32(
        const float * k_d, const float * v_d, const float * g_d, const float * b_d,
        float * dk_d, float * dv_d, float * dg_d, float * db_d,
        int64_t S_k, int64_t S_v, int64_t neqk1,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t st2_0, int64_t st3_0,
        int64_t st2_1, int64_t st3_1,
        int64_t st2_2, int64_t st3_2,
        int64_t st2_3, int64_t st3_3,
        const uint3 rq3_magic) {
    const int64_t  t   = blockIdx.x;
    const int64_t  h   = blockIdx.y;
    const int64_t  seq = blockIdx.z;
    const uint32_t iq3 = fastdiv((uint32_t) seq, rq3_magic);

    if (h < neqk1) {
        const float * k_src = k_d  + iq3 * sq3   + t * sq2   + h * sq1;
        float *       k_dst = dk_d + seq * st3_0 + t * st2_0 + h * S_k;
        for (int64_t i = threadIdx.x; i < S_k; i += blockDim.x) {
            k_dst[i] = k_src[i];
        }
    }

    const float * v_src = v_d  + seq * sv3   + t * sv2   + h * sv1;
    float *       v_dst = dv_d + seq * st3_1 + t * st2_1 + h * S_v;
    for (int64_t i = threadIdx.x; i < S_v; i += blockDim.x) {
        v_dst[i] = v_src[i];
    }

    if (threadIdx.x == 0) {
        const int64_t gb_off = seq * sb3 + t * sb2 + h * sb1;
        dg_d[seq * st3_2 + t * st2_2 + h] = g_d[gb_off];
        db_d[seq * st3_3 + t * st2_3 + h] = b_d[gb_off];
    }
}

static void launch_gdn_store_pend_inputs_f32(
        const float * k_d, const float * v_d, const float * g_d, const float * b_d,
        int64_t S_k, int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        const gdn_replay_args & rep,
        cudaStream_t stream) {
    const int64_t n_st = std::min<int64_t>(n_tokens, rep.n_pend);
    if (n_st <= 0 || rep.st[0] == nullptr || rep.st[1] == nullptr || rep.st[2] == nullptr || rep.st[3] == nullptr) {
        return;
    }
    const uint3 rq3_magic = init_fastdiv_values(rq3);
    const ggml_cuda_kernel_launch_params launch_params(
            dim3((unsigned int) n_st, (unsigned int) H, (unsigned int) n_seqs), dim3(128, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(gdn_store_pend_inputs_f32, launch_params,
            k_d, v_d, g_d, b_d,
            rep.st[0], rep.st[1], rep.st[2], rep.st[3],
            S_k, S_v, neqk1,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            rep.st2[0], rep.st3[0], rep.st2[1], rep.st3[1],
            rep.st2[2], rep.st3[2], rep.st2[3], rep.st3[3],
            rq3_magic);
}

static __device__ __forceinline__ float4 gdn_chunk_load_f4(const float * p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

static __device__ __forceinline__ void gdn_chunk_store_f4(float * p, float4 v) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) {
        *reinterpret_cast<float4 *>(p) = v;
    } else {
        p[0] = v.x;
        p[1] = v.y;
        p[2] = v.z;
        p[3] = v.w;
    }
}

static __device__ __forceinline__ float2 gdn_chunk_load_f2(const float * p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
        return *reinterpret_cast<const float2 *>(p);
    }
    return make_float2(p[0], p[1]);
}

static __device__ __forceinline__ void gdn_chunk_store_f2(float * p, float2 v) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
        *reinterpret_cast<float2 *>(p) = v;
    } else {
        p[0] = v.x;
        p[1] = v.y;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ float4 gdn_chunk_load_h4_as_f4(const half * p) {
#ifdef FP16_AVAILABLE
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
        static_assert(sizeof(half2) == 4, "expected 4-byte half2");
        union {
            uint2 u;
            half2 h[2];
        } in;
        in.u = *reinterpret_cast<const uint2 *>(p);
        const float2 f0 = __half22float2(in.h[0]);
        const float2 f1 = __half22float2(in.h[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
#endif
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

static __device__ __forceinline__ void gdn_chunk_store_f4_as_h4(half * p, float4 v) {
#ifdef FP16_AVAILABLE
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
        static_assert(sizeof(half2) == 4, "expected 4-byte half2");
        union {
            uint2 u;
            half2 h[2];
        } out;
        out.h[0] = __float22half2_rn(make_float2(v.x, v.y));
        out.h[1] = __float22half2_rn(make_float2(v.z, v.w));
        *reinterpret_cast<uint2 *>(p) = out.u;
        return;
    }
#endif
    p[0] = __float2half_rn(v.x);
    p[1] = __float2half_rn(v.y);
    p[2] = __float2half_rn(v.z);
    p[3] = __float2half_rn(v.w);
}
#endif

// Exact FP32 SMEM-tiled R3 prefill kernel for sm_60 (S_k=128, S_v=64, 4 cols/CTA, T_TILE=8 tokens / 24 substeps).
template <bool replay>
static __global__ void __launch_bounds__(128, 3)
gated_delta_net_r3_tiled_f32(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * curr_state,
        float *       dst,
        float *       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       n_seqs,
        int64_t       sq1, int64_t sq2, int64_t sq3,
        int64_t       sv1, int64_t sv2, int64_t sv3,
        int64_t       sb1, int64_t sb2, int64_t sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep) {
    constexpr int S_k    = 128;
    constexpr int S_v    = 64;
    constexpr int T_TILE = 8;
    constexpr int SUB    = T_TILE * 3; // 24

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      warp     = threadIdx.y; // 0..3 -> col within 4-col CTA
    const int      lane     = threadIdx.x; // 0..31 -> rows 4*lane..4*lane+3
    const int      col0     = (int) blockIdx.z * 4;
    const int      col      = col0 + warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_base  = q    + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_base  = k    + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * v_base  = v    + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;
    const float * gb_base = g    + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
    const float * b_base  = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;

    float * attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v;
    state            += ((int64_t) sequence * H + h_idx) * S_v * S_k;
    curr_state       += ((int64_t) sequence * H + h_idx) * S_v * S_k + col * S_k;

    float4 s_shard = gdn_chunk_load_f4(curr_state + 4 * lane);

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;
        for (int t = 0; t < n_r; ++t) {
            const float4 k_reg    = gdn_chunk_load_f4(pk + t * rep.sk2 + 4 * lane);
            const float  v_col    = pv[t * rep.sv2 + col];
            const float  g_val    = expf(pgb[t * rep.sg2]);
            const float  beta_val = pgb[(rep.n_pend + t) * rep.sg2];
            const float  kv_shard = s_shard.x * k_reg.x + s_shard.y * k_reg.y + s_shard.z * k_reg.z + s_shard.w * k_reg.w;
            const float  kv_col   = warp_reduce_sum<32>(kv_shard);
            const float  delta    = (v_col - g_val * kv_col) * beta_val;
            s_shard.x = g_val * s_shard.x + k_reg.x * delta;
            s_shard.y = g_val * s_shard.y + k_reg.y * delta;
            s_shard.z = g_val * s_shard.z + k_reg.z * delta;
            s_shard.w = g_val * s_shard.w + k_reg.w * delta;
        }
        if (rep.keep) {
            gdn_chunk_store_f4(state + col * S_k + 4 * lane, s_shard);
        }
    }

    __shared__ __align__(16) float s_k[SUB][S_k];
    __shared__ __align__(16) float s_q[T_TILE][S_k];
    __shared__ float s_v[SUB][4];
    __shared__ float s_g[T_TILE];
    __shared__ float s_g_log[T_TILE];
    __shared__ float s_b[SUB];

    GGML_UNUSED(n_seqs);
    for (int64_t t_base = 0; t_base < n_tokens; t_base += SUB) {
        const int n_sub = (n_tokens - t_base) < (int64_t) SUB ? (int) (n_tokens - t_base) : SUB;
        const int n_tk  = n_sub / 3;

        for (int s = warp; s < n_sub; s += 4) {
            const int64_t tt = t_base + s;
            const float4 kv = gdn_chunk_load_f4(k_base + tt * sq2 + 4 * lane);
            reinterpret_cast<float4 *>(s_k[s])[lane] = kv;

            float g_log = 0.0f;
            float b_val = 0.0f;
            if (lane == 0) {
                b_val = b_base[tt * sb2];
                s_b[s] = b_val;
                if (s % 3 == 0) {
                    g_log = gb_base[tt * sb2];
                    s_g_log[s / 3] = g_log;
                    s_g[s / 3] = (g_log == 0.0f) ? 1.0f : expf(g_log);
                }
            }
            if (lane < 4) {
                s_v[s][lane] = v_base[tt * sv2 + col0 + lane];
            }
            if (s % 3 == 2) {
                const float4 qv = gdn_chunk_load_f4(q_base + tt * sq2 + 4 * lane);
                reinterpret_cast<float4 *>(s_q[s / 3])[lane] = qv;
            }
            if constexpr (replay) {
                if (rep.st[0] != nullptr && tt < rep.n_pend) {
                    if (blockIdx.z == 0 && h_idx < neqk1_magic.z) {
                        gdn_chunk_store_f4(rep.st[0] + sequence * rep.st3[0] + tt * rep.st2[0] + h_idx * S_k + 4 * lane, kv);
                    }
                    if (lane < 4) {
                        rep.st[1][sequence * rep.st3[1] + tt * rep.st2[1] + h_idx * S_v + col0 + lane] = s_v[s][lane];
                    }
                    if (blockIdx.z == 0 && lane == 0) {
                        rep.st[2][sequence * rep.st3[2] + tt * rep.st2[2] + h_idx] = g_log;
                        rep.st[3][sequence * rep.st3[3] + tt * rep.st2[3] + h_idx] = b_val;
                    }
                }
            }
        }
        __syncthreads();

        for (int tk = 0; tk < n_tk; ++tk) {
            const int s0 = tk * 3;
            const float g_val = s_g[tk];

            const float4 k0 = reinterpret_cast<const float4 *>(s_k[s0 + 0])[lane];
            const float kv0 = warp_reduce_sum<32>(s_shard.x * k0.x + s_shard.y * k0.y + s_shard.z * k0.z + s_shard.w * k0.w);
            const float d0  = (s_v[s0 + 0][warp] - g_val * kv0) * s_b[s0 + 0];
            s_shard.x = g_val * s_shard.x + k0.x * d0;
            s_shard.y = g_val * s_shard.y + k0.y * d0;
            s_shard.z = g_val * s_shard.z + k0.z * d0;
            s_shard.w = g_val * s_shard.w + k0.w * d0;

            const float4 k1 = reinterpret_cast<const float4 *>(s_k[s0 + 1])[lane];
            const float kv1 = warp_reduce_sum<32>(s_shard.x * k1.x + s_shard.y * k1.y + s_shard.z * k1.z + s_shard.w * k1.w);
            const float d1  = (s_v[s0 + 1][warp] - kv1) * s_b[s0 + 1];
            s_shard.x = fmaf(k1.x, d1, s_shard.x);
            s_shard.y = fmaf(k1.y, d1, s_shard.y);
            s_shard.z = fmaf(k1.z, d1, s_shard.z);
            s_shard.w = fmaf(k1.w, d1, s_shard.w);

            const float4 k2 = reinterpret_cast<const float4 *>(s_k[s0 + 2])[lane];
            const float4 q2 = reinterpret_cast<const float4 *>(s_q[tk])[lane];
            const float kv2 = warp_reduce_sum<32>(s_shard.x * k2.x + s_shard.y * k2.y + s_shard.z * k2.z + s_shard.w * k2.w);
            const float d2  = (s_v[s0 + 2][warp] - kv2) * s_b[s0 + 2];
            s_shard.x = fmaf(k2.x, d2, s_shard.x);
            s_shard.y = fmaf(k2.y, d2, s_shard.y);
            s_shard.z = fmaf(k2.z, d2, s_shard.z);
            s_shard.w = fmaf(k2.w, d2, s_shard.w);

            const float ap = s_shard.x * q2.x + s_shard.y * q2.y + s_shard.z * q2.z + s_shard.w * q2.w;
            const float attn_col = warp_reduce_sum<32, true>(ap);
            if (lane == 0) {
                attn_data[(t_base + s0 + 2) * S_v * H + col] = attn_col * scale;
            }
        }
        __syncthreads();
    }

    if constexpr (replay) {
        if (rep.keep) {
            return;
        }
    }
    gdn_chunk_store_f4(state + col * S_k + 4 * lane, s_shard);
}

// B12Opt=true (caller-verified 16B-aligned Q/K/V/P/U/W/Kd/Qd buffers and 4-elem-aligned Q/K/V strides):
// uses __ldg for Q/K/V/g/beta and branchless float4 loads/stores; FP64 (I+A)^{-1} solve is untouched.
template <int C, int S_v, bool R3 = false, bool DIRECT_F16 = false, bool CHUNK_FAST = false, bool QK_HFMA2 = false, bool B12Opt = false>
static __global__ void __launch_bounds__(256)
gdn_chunk_prep_and_solve_f32(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        void *        M_buf,
        void *        P_buf,
        void *        B_v_buf,
        void *        B_k_buf,
        void *        U_buf,
        void *        W_buf,
        float *       K_decay_buf,
        float *       Q_decay_buf,
        float *       exp_G_end_buf,
        int64_t       H,
        int64_t       c0,
        int64_t       n_chunks_grp,
        int64_t       sq1, int64_t sq2, int64_t sq3,
        int64_t       sv1, int64_t sv2, int64_t sv3,
        int64_t       sb1, int64_t sb2, int64_t sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    constexpr int Q_ROWS        = R3 ? gdn_r3_q_rows<C>() : C;
    constexpr int TILES_PER_ROW = C / 4;                               // 8 (C=32) or 16 (C=64)
    constexpr int N_TILES       = TILES_PER_ROW * TILES_PER_ROW;       // 64 (C=32) or 256 (C=64)
    constexpr int R3_Q_TILES    = ((Q_ROWS + 3) / 4) * TILES_PER_ROW;  // 24 (C=32) or 96 (C=64)
    constexpr int BW_TILE_W     = (C == 64) ? 32 : 64;                 // C * BW_TILE_W == 2048 floats (8 KB)

    const int     tid     = threadIdx.x;
    const int64_t c_local = blockIdx.x;
    const int64_t c       = c0 + c_local;
    const int64_t h       = blockIdx.y;
    const int64_t s       = blockIdx.z;
    const int64_t b       = (s * H + h) * n_chunks_grp + c_local;

    const uint32_t iq1 = fastmodulo((uint32_t) h, neqk1_magic);
    const uint32_t iq3 = fastdiv((uint32_t) s, rq3_magic);

    const int r_phase = R3 ? (int) ((2 - (c * C) % 3 + 3) % 3) : 0;
    const int n_q     = R3 ? ((C - 1 - r_phase) / 3 + 1) : C;

    __shared__ double g_prefix_d[C];
    __shared__ float  g_s[C];
    __shared__ float  beta_s[C];
    __shared__ float  exp_g_s[C];
    __shared__ float  exp_gm_s[C];
    __shared__ float  m_sh[C][C + 1];
    // Reuse k_tile/q_tile SMEM (8.7 KB FP32 / 4.6 KB half2 for C=64 !R3) as 8 KB bw tile for fused U/W matmul.
    __shared__ __align__(16) union {
        struct {
            float k[C][17];
            float q[Q_ROWS][17];
        } qk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        struct {
            half2 k[C][9];
            half2 q[Q_ROWS][9];
        } qkh;
#endif
        float bw[C][BW_TILE_W];
    } sm_work;
#define k_tile sm_work.qk.k
#define q_tile sm_work.qk.q
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define k_tile_h2 sm_work.qkh.k
#define q_tile_h2 sm_work.qkh.q
#endif

    auto load_ro_f4 = [](const float * p) -> float4 {
        if constexpr (B12Opt) {
            return __ldg(reinterpret_cast<const float4 *>(p));
        } else {
            return gdn_chunk_load_f4(p);
        }
    };
    auto store_f4 = [](float * p, float4 val) {
        if constexpr (B12Opt) {
            *reinterpret_cast<float4 *>(p) = val;
        } else {
            gdn_chunk_store_f4(p, val);
        }
    };

    // 1. Load g and beta, compute FP64 prefix sum to prevent cancellation across mixed decay scales.
    if (tid < C) {
        const int64_t gb_off = s * sb3 + (c * C + tid) * sb2 + h * sb1;
        g_s[tid]    = B12Opt ? __ldg(g + gb_off) : g[gb_off];
        beta_s[tid] = B12Opt ? __ldg(beta + gb_off) : beta[gb_off];
    }
    __syncthreads();

    if (tid == 0) {
        double acc = 0.0;
        for (int t = 0; t < C; ++t) {
            const float gv = g_s[t];
            if (gv != 0.0f) {
                acc += (double) gv;
            }
            g_prefix_d[t] = acc;
        }
        exp_G_end_buf[b] = (acc == 0.0) ? 1.0f : (CHUNK_FAST ? expf((float) acc) : (float) exp(acc));
    }
    __syncthreads();

    if (tid < C) {
        const double gp = g_prefix_d[tid];
        const double gm = g_prefix_d[C - 1] - gp;
        exp_g_s[tid]  = (gp == 0.0) ? 1.0f : (CHUNK_FAST ? expf((float) gp) : (float) exp(gp));
        exp_gm_s[tid] = (gm == 0.0) ? 1.0f : (CHUNK_FAST ? expf((float) gm) : (float) exp(gm));
    }
    __syncthreads();

    // 2. Write B_v[t, :] = beta_t * v_t^T (coalesced float4 / half4); skipped when U = M @ B_v is fused in-SMEM.
    if constexpr (!CHUNK_FAST) {
        constexpr int sv_f4 = S_v / 4;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        half *  Bv_bh = DIRECT_F16 ? (reinterpret_cast<half *>(B_v_buf) + b * (C * S_v)) : nullptr;
#endif
        float * Bv_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<float *>(B_v_buf) + b * (C * S_v));
        for (int idx = tid; idx < C * sv_f4; idx += 256) {
            const int     r   = idx / sv_f4;
            const int     c4  = (idx % sv_f4) * 4;
            const float   b_r = beta_s[r];
            const float * vr  = v + s * sv3 + (c * C + r) * sv2 + h * sv1 + c4;
            const float4  vv  = load_ro_f4(vr);
            const float4  out = make_float4(b_r * vv.x, b_r * vv.y, b_r * vv.z, b_r * vv.w);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if constexpr (DIRECT_F16) {
                gdn_chunk_store_f4_as_h4(Bv_bh + r * S_v + c4, out);
            } else
#endif
            {
                store_f4(Bv_bf + r * S_v + c4, out);
            }
        }
    }

    // 3. Tiled d-loop: emit B_k (when !CHUNK_FAST), K_decay, Q_decay and accumulate 4x4 tiles of K@K^T and Q@K^T.
    const int row  = tid >> 2;          // 0..63 (valid for row < C)
    const int col4 = (tid & 3) * 4;     // 0, 4, 8, 12
    const int col2 = (tid & 3) * 2;     // 0, 2, 4, 6 (half2 pairs)
    const float exp_g_row  = (row < C) ? exp_g_s[row]  : 0.0f;
    const float exp_gm_row = (row < C) ? exp_gm_s[row] : 0.0f;
    const float bk_scale   = (row < C) ? (beta_s[row] * exp_g_row) : 0.0f;

    const int64_t qk_base    = (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_row_base = k + qk_base + (c * C + row) * sq2;
    const float * q_row_base = R3 ? nullptr : (q + qk_base + (c * C + row) * sq2);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    half *  Bk_bh = (!CHUNK_FAST && DIRECT_F16) ? (reinterpret_cast<half *>(B_k_buf) + b * (C * GDN_CHUNK_SK)) : nullptr;
#endif
    float * Bk_bf = (!CHUNK_FAST && !DIRECT_F16) ? (reinterpret_cast<float *>(B_k_buf) + b * (C * GDN_CHUNK_SK)) : nullptr;
    float * Kd_b  = K_decay_buf + b * (C * GDN_CHUNK_SK);
    float * Qd_b  = Q_decay_buf + b * (Q_ROWS * GDN_CHUNK_SK);

    const int tr = (tid / TILES_PER_ROW) * 4;
    const int jc = (tid % TILES_PER_ROW) * 4;
    const bool active_tile = (tid < N_TILES) && (tr + 3 >= jc);

    float acc_kk[4][4];
    float acc_qk[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            acc_kk[a][bi] = 0.0f;
            acc_qk[a][bi] = 0.0f;
        }
    }

    for (int d0 = 0; d0 < GDN_CHUNK_SK; d0 += 16) {
        const int d = d0 + col4;
        if (row < C) {
            const float4 kv = load_ro_f4(k_row_base + d);
            if constexpr (!CHUNK_FAST) {
                const float4 bk_out = make_float4(bk_scale * kv.x, bk_scale * kv.y, bk_scale * kv.z, bk_scale * kv.w);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    gdn_chunk_store_f4_as_h4(Bk_bh + row * GDN_CHUNK_SK + d, bk_out);
                } else
#endif
                {
                    store_f4(Bk_bf + row * GDN_CHUNK_SK + d, bk_out);
                }
            }
            store_f4(Kd_b + row * GDN_CHUNK_SK + d,
                     make_float4(exp_gm_row * kv.x, exp_gm_row * kv.y, exp_gm_row * kv.z, exp_gm_row * kv.w));

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
            if constexpr (QK_HFMA2) {
                k_tile_h2[row][col2 + 0] = __float22half2_rn(make_float2(kv.x, kv.y));
                k_tile_h2[row][col2 + 1] = __float22half2_rn(make_float2(kv.z, kv.w));
            } else
#endif
            {
                k_tile[row][col4 + 0] = kv.x;
                k_tile[row][col4 + 1] = kv.y;
                k_tile[row][col4 + 2] = kv.z;
                k_tile[row][col4 + 3] = kv.w;
            }

            if constexpr (R3) {
                if (row < n_q) {
                    const int    t_q = r_phase + 3 * row;
                    const float4 qv  = load_ro_f4(q + qk_base + (c * C + t_q) * sq2 + d);
                    const float  eq  = exp_g_s[t_q];
                    store_f4(Qd_b + row * GDN_CHUNK_SK + d,
                             make_float4(eq * qv.x, eq * qv.y, eq * qv.z, eq * qv.w));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
                    if constexpr (QK_HFMA2) {
                        q_tile_h2[row][col2 + 0] = __float22half2_rn(make_float2(qv.x, qv.y));
                        q_tile_h2[row][col2 + 1] = __float22half2_rn(make_float2(qv.z, qv.w));
                    } else
#endif
                    {
                        q_tile[row][col4 + 0] = qv.x;
                        q_tile[row][col4 + 1] = qv.y;
                        q_tile[row][col4 + 2] = qv.z;
                        q_tile[row][col4 + 3] = qv.w;
                    }
                } else if (row < Q_ROWS) {
                    store_f4(Qd_b + row * GDN_CHUNK_SK + d, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
                    if constexpr (QK_HFMA2) {
                        q_tile_h2[row][col2 + 0] = __float2half2_rn(0.0f);
                        q_tile_h2[row][col2 + 1] = __float2half2_rn(0.0f);
                    } else
#endif
                    {
                        q_tile[row][col4 + 0] = 0.0f;
                        q_tile[row][col4 + 1] = 0.0f;
                        q_tile[row][col4 + 2] = 0.0f;
                        q_tile[row][col4 + 3] = 0.0f;
                    }
                }
            } else {
                const float4 qv = load_ro_f4(q_row_base + d);
                store_f4(Qd_b + row * GDN_CHUNK_SK + d,
                         make_float4(exp_g_row * qv.x, exp_g_row * qv.y, exp_g_row * qv.z, exp_g_row * qv.w));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
                if constexpr (QK_HFMA2) {
                    q_tile_h2[row][col2 + 0] = __float22half2_rn(make_float2(qv.x, qv.y));
                    q_tile_h2[row][col2 + 1] = __float22half2_rn(make_float2(qv.z, qv.w));
                } else
#endif
                {
                    q_tile[row][col4 + 0] = qv.x;
                    q_tile[row][col4 + 1] = qv.y;
                    q_tile[row][col4 + 2] = qv.z;
                    q_tile[row][col4 + 3] = qv.w;
                }
            }
        }
        __syncthreads();

        if (active_tile) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
            if constexpr (QK_HFMA2) {
                half2 hkk[4][4];
                [[maybe_unused]] half2 hqk[4][4];
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        hkk[a][bi] = __float2half2_rn(0.0f);
                        if constexpr (!R3) {
                            hqk[a][bi] = __float2half2_rn(0.0f);
                        }
                    }
                }
                #pragma unroll
                for (int dd = 0; dd < 8; ++dd) {
                    half2 kt[4], kj[4];
                    #pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        kt[a] = k_tile_h2[tr + a][dd];
                        kj[a] = k_tile_h2[jc + a][dd];
                    }
                    if constexpr (!R3) {
                        half2 qt[4];
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            qt[a] = q_tile_h2[tr + a][dd];
                        }
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            #pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                hkk[a][bi] = __hfma2(kt[a], kj[bi], hkk[a][bi]);
                                hqk[a][bi] = __hfma2(qt[a], kj[bi], hqk[a][bi]);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            #pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                hkk[a][bi] = __hfma2(kt[a], kj[bi], hkk[a][bi]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const float2 fk = __half22float2(hkk[a][bi]);
                        acc_kk[a][bi] += fk.x + fk.y;
                        if constexpr (!R3) {
                            const float2 fq = __half22float2(hqk[a][bi]);
                            acc_qk[a][bi] += fq.x + fq.y;
                        }
                    }
                }
            } else
#endif
            {
                #pragma unroll
                for (int dd = 0; dd < 16; ++dd) {
                    float kt[4], kj[4];
                    #pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        kt[a] = k_tile[tr + a][dd];
                        kj[a] = k_tile[jc + a][dd];
                    }
                    if constexpr (!R3) {
                        float qt[4];
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            qt[a] = q_tile[tr + a][dd];
                        }
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            #pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                acc_kk[a][bi] = fmaf(kt[a], kj[bi], acc_kk[a][bi]);
                                acc_qk[a][bi] = fmaf(qt[a], kj[bi], acc_qk[a][bi]);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            #pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                acc_kk[a][bi] = fmaf(kt[a], kj[bi], acc_kk[a][bi]);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (R3) {
            // Only ceil(Q_ROWS/4) * (C/4) tiles cover all valid r=2 Q rows against K[0..C-1] (24 for C=32, 96 for C=64).
            if (tid < R3_Q_TILES && tr < n_q) {
                const int last_q = min(tr + 3, n_q - 1);
                if (r_phase + 3 * last_q >= jc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
                    if constexpr (QK_HFMA2) {
                        half2 hqk[4][4];
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            #pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                hqk[a][bi] = __float2half2_rn(0.0f);
                            }
                        }
                        #pragma unroll
                        for (int dd = 0; dd < 8; ++dd) {
                            half2 qt[4], kj[4];
                            #pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                const int qi = tr + a;
                                qt[a] = (qi < n_q) ? q_tile_h2[qi][dd] : __float2half2_rn(0.0f);
                                kj[a] = k_tile_h2[jc + a][dd];
                            }
                            #pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                #pragma unroll
                                for (int bi = 0; bi < 4; ++bi) {
                                    hqk[a][bi] = __hfma2(qt[a], kj[bi], hqk[a][bi]);
                                }
                            }
                        }
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            #pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                const float2 fq = __half22float2(hqk[a][bi]);
                                acc_qk[a][bi] += fq.x + fq.y;
                            }
                        }
                    } else
#endif
                    {
                        #pragma unroll
                        for (int dd = 0; dd < 16; ++dd) {
                            float qt[4], kj[4];
                            #pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                const int qi = tr + a;
                                qt[a] = (qi < n_q) ? q_tile[qi][dd] : 0.0f;
                                kj[a] = k_tile[jc + a][dd];
                            }
                            #pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                #pragma unroll
                                for (int bi = 0; bi < 4; ++bi) {
                                    acc_qk[a][bi] = fmaf(qt[a], kj[bi], acc_qk[a][bi]);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    GGML_UNUSED(col2);
#undef k_tile
#undef q_tile
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#undef k_tile_h2
#undef q_tile_h2
#endif

    // 4. Populate causal P in global memory and unit lower-triangular (I + A) in m_sh.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    half *  P_bh = DIRECT_F16 ? (reinterpret_cast<half *>(P_buf) + b * (Q_ROWS * C)) : nullptr;
#endif
    float * P_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<float *>(P_buf) + b * (Q_ROWS * C));
    if constexpr (R3) {
        if (tid < R3_Q_TILES) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int q_i = tr + a;
                if (q_i >= Q_ROWS) {
                    continue;
                }
                const bool   valid_q = (q_i < n_q);
                const int    t_q     = r_phase + 3 * q_i;
                const double gt      = valid_q ? g_prefix_d[t_q] : 0.0;
                float p4[4];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int j = jc + bi;
                    float p_val = 0.0f;
                    if (valid_q && t_q >= j) {
                        const double diff  = gt - g_prefix_d[j];
                        const float  decay = (diff == 0.0) ? 1.0f : (CHUNK_FAST ? expf((float) diff) : (float) exp(diff));
                        p_val = decay * acc_qk[a][bi];
                    }
                    p4[bi] = p_val;
                }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    gdn_chunk_store_f4_as_h4(P_bh + q_i * C + jc, make_float4(p4[0], p4[1], p4[2], p4[3]));
                } else
#endif
                {
                    store_f4(P_bf + q_i * C + jc, make_float4(p4[0], p4[1], p4[2], p4[3]));
                }
            }
        }
        if (tid < N_TILES) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int    t  = tr + a;
                const float  bt = beta_s[t];
                const double gt = g_prefix_d[t];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int j = jc + bi;
                    float m_val = 0.0f;
                    if (t >= j) {
                        const double diff  = gt - g_prefix_d[j];
                        const float  decay = (diff == 0.0) ? 1.0f : (CHUNK_FAST ? expf((float) diff) : (float) exp(diff));
                        m_val = (t == j) ? 1.0f : (bt * decay * acc_kk[a][bi]);
                    }
                    m_sh[t][j] = m_val;
                }
            }
        }
    } else {
        if (tid < N_TILES) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int    t  = tr + a;
                const float  bt = beta_s[t];
                const double gt = g_prefix_d[t];
                float p4[4];
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int j = jc + bi;
                    float p_val = 0.0f;
                    float m_val = 0.0f;
                    if (t >= j) {
                        const double diff  = gt - g_prefix_d[j];
                        const float  decay = (diff == 0.0) ? 1.0f : (CHUNK_FAST ? expf((float) diff) : (float) exp(diff));
                        p_val = decay * acc_qk[a][bi];
                        m_val = (t == j) ? 1.0f : (bt * decay * acc_kk[a][bi]);
                    }
                    p4[bi] = p_val;
                    m_sh[t][j] = m_val;
                }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    gdn_chunk_store_f4_as_h4(P_bh + t * C + jc, make_float4(p4[0], p4[1], p4[2], p4[3]));
                } else
#endif
                {
                    store_f4(P_bf + t * C + jc, make_float4(p4[0], p4[1], p4[2], p4[3]));
                }
            }
        }
    }
    __syncthreads();

    // 5. Invert unit lower-triangular (I + A) in-place:
    //    CHUNK_FAST: 8x(8x8) warp-parallel (0 CTA barriers) + 4x(8x8->16x16) across all 8 warps + 2x(16x16 merge) + 32x32 merge.
    //    Legacy:     4x(16x16) + 2x(16x16 merge) + 32x32 merge.
    if constexpr (CHUNK_FAST) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int w    = tid >> 5;   // 0..7
        const int lane = tid & 31;   // 0..31
        if (w < C / 8) {
            const int b8 = w * 8;
            const int q4 = lane >> 3; // 0..3
            const int j8 = lane & 7;  // 0..7
            for (int t = 1; t < 8; ++t) {
                double acc = 0.0;
                if (j8 < t) {
                    for (int l = j8 + q4; l < t; l += 4) {
                        acc = fma((double) m_sh[b8 + t][b8 + l], (double) m_sh[b8 + l][b8 + j8], acc);
                    }
                }
                acc += ggml_cuda_shfl_xor(acc, 16, 32);
                acc += ggml_cuda_shfl_xor(acc, 8, 32);
                __syncwarp();
                if (q4 == 0 && j8 < t) {
                    m_sh[b8 + t][b8 + j8] = (float) (-acc);
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Merge pairs of 8x8 -> 16x16 blocks: M_21 = -M_22 * A_21 * M_11 (all 256 threads active for C=64).
        {
            const int p   = tid >> 6;        // 0..3
            const int r8  = (tid >> 3) & 7;  // 0..7
            const int c8  = tid & 7;         // 0..7
            const int off = p * 16;
            double t0 = 0.0;
            if (tid < 4 * C) {
                for (int kk = c8; kk < 8; ++kk) {
                    t0 = fma((double) m_sh[off + 8 + r8][off + kk], (double) m_sh[off + kk][off + c8], t0);
                }
            }
            __syncthreads();
            if (tid < 4 * C) {
                m_sh[off + 8 + r8][off + c8] = (float) t0;
            }
            __syncthreads();

            double v0 = 0.0;
            if (tid < 4 * C) {
                for (int kk = 0; kk <= r8; ++kk) {
                    v0 = fma((double) m_sh[off + 8 + r8][off + 8 + kk], (double) m_sh[off + 8 + kk][off + c8], v0);
                }
            }
            __syncthreads();
            if (tid < 4 * C) {
                m_sh[off + 8 + r8][off + c8] = (float) (-v0);
            }
            __syncthreads();
        }
#else
        const int d_blk = tid >> 4;
        const int d_j   = tid & 15;
        const int d_off = d_blk * 16;
        for (int t = 1; t < 16; ++t) {
            float val = 0.0f;
            if (tid < C && d_j < t) {
                double acc = 0.0;
                for (int l = d_j; l < t; ++l) {
                    acc = fma((double) m_sh[d_off + t][d_off + l], (double) m_sh[d_off + l][d_off + d_j], acc);
                }
                val = (float) (-acc);
            }
            __syncthreads();
            if (tid < C && d_j < t) {
                m_sh[d_off + t][d_off + d_j] = val;
            }
            __syncthreads();
        }
#endif
    } else {
        const int d_blk = tid >> 4;
        const int d_j   = tid & 15;
        const int d_off = d_blk * 16;
        for (int t = 1; t < 16; ++t) {
            float val = 0.0f;
            if (tid < C && d_j < t) {
                double acc = 0.0;
                for (int l = d_j; l < t; ++l) {
                    acc = fma((double) m_sh[d_off + t][d_off + l], (double) m_sh[d_off + l][d_off + d_j], acc);
                }
                val = (float) (-acc);
            }
            __syncthreads();
            if (tid < C && d_j < t) {
                m_sh[d_off + t][d_off + d_j] = val;
            }
            __syncthreads();
        }
    }

    // Merge pair (0,1) (and (2,3) when C == 64): M_21 = -M_22 * A_21 * M_11.
    {
        const int r16 = tid >> 4;
        const int c16 = tid & 15;
        double t0 = 0.0;
        double t1 = 0.0;
        for (int kk = c16; kk < 16; ++kk) {
            t0 = fma((double) m_sh[16 + r16][kk], (double) m_sh[kk][c16], t0);
            if constexpr (C == 64) {
                t1 = fma((double) m_sh[48 + r16][32 + kk], (double) m_sh[32 + kk][32 + c16], t1);
            }
        }
        __syncthreads();
        m_sh[16 + r16][c16] = (float) t0;
        if constexpr (C == 64) {
            m_sh[48 + r16][32 + c16] = (float) t1;
        }
        __syncthreads();

        double v0 = 0.0;
        double v1 = 0.0;
        for (int kk = 0; kk <= r16; ++kk) {
            v0 = fma((double) m_sh[16 + r16][16 + kk], (double) m_sh[16 + kk][c16], v0);
            if constexpr (C == 64) {
                v1 = fma((double) m_sh[48 + r16][48 + kk], (double) m_sh[48 + kk][32 + c16], v1);
            }
        }
        __syncthreads();
        m_sh[16 + r16][c16] = (float) (-v0);
        if constexpr (C == 64) {
            m_sh[48 + r16][32 + c16] = (float) (-v1);
        }
        __syncthreads();
    }

    // Merge (01, 23): M_21 = -M_22 * A_21 * M_11 (32x32, 4 rows per thread).
    if constexpr (C == 64) {
        const int r0 = tid >> 5;
        const int c0_32 = tid & 31;
        double tq[4];
        #pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int r = r0 + q_i * 8;
            double acc = 0.0;
            for (int kk = c0_32; kk < 32; ++kk) {
                acc = fma((double) m_sh[32 + r][kk], (double) m_sh[kk][c0_32], acc);
            }
            tq[q_i] = acc;
        }
        __syncthreads();
        #pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            m_sh[32 + r0 + q_i * 8][c0_32] = (float) tq[q_i];
        }
        __syncthreads();

        double vq[4];
        #pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int r = r0 + q_i * 8;
            double acc = 0.0;
            for (int kk = 0; kk <= r; ++kk) {
                acc = fma((double) m_sh[32 + r][32 + kk], (double) m_sh[32 + kk][c0_32], acc);
            }
            vq[q_i] = -acc;
        }
        __syncthreads();
        #pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            m_sh[32 + r0 + q_i * 8][c0_32] = (float) vq[q_i];
        }
        __syncthreads();
    }

    // 6. When CHUNK_FAST, fuse U = M @ B_v and W = M @ B_k directly in-SMEM (skips global M, B_v, B_k and 2 cuBLAS GEMMs).
    //    Otherwise store M to global memory (coalesced float4 / half4: 256 stores for C=32, 1024 for C=64).
    if constexpr (CHUNK_FAST) {
        GGML_UNUSED_VARS(M_buf, B_v_buf, B_k_buf, bk_scale);
        constexpr int BW_F4_PER_ROW  = BW_TILE_W / 4;       // 8 (C=64) or 16 (C=32)
        constexpr int PAIRS_PER_WARP = 32 / BW_F4_PER_ROW;  // 4 (C=64) or 2 (C=32)
        const int pair     = tid / BW_F4_PER_ROW;           // 0..C/2-1
        const int c4_loc   = (tid % BW_F4_PER_ROW) * 4;
        const int r_lo     = pair;
        const int r_hi     = C - 1 - pair;
        const int r_hi_max = C - 1 - (pair & ~(PAIRS_PER_WARP - 1));

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        half *  U_bh = DIRECT_F16 ? (reinterpret_cast<half *>(U_buf) + b * (C * S_v)) : nullptr;
        half *  W_bh = DIRECT_F16 ? (reinterpret_cast<half *>(W_buf) + b * (C * GDN_CHUNK_SK)) : nullptr;
#endif
        float * U_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<float *>(U_buf) + b * (C * S_v));
        float * W_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<float *>(W_buf) + b * (C * GDN_CHUNK_SK));

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const bool is_u = (pass == 0);
            const int n_cols = is_u ? S_v : GDN_CHUNK_SK;
            for (int col0 = 0; col0 < n_cols; col0 += BW_TILE_W) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int idx = tid + i * 256;
                    const int r   = idx / BW_F4_PER_ROW;
                    const int c4  = (idx % BW_F4_PER_ROW) * 4;
                    const float sc = is_u ? beta_s[r] : (beta_s[r] * exp_g_s[r]);
                    const float * src_p = is_u
                        ? (v + s * sv3 + (c * C + r) * sv2 + h * sv1 + col0 + c4)
                        : (k + qk_base + (c * C + r) * sq2 + col0 + c4);
                    const float4 vv = load_ro_f4(src_p);
                    *reinterpret_cast<float4 *>(&sm_work.bw[r][c4]) =
                        make_float4(sc * vv.x, sc * vv.y, sc * vv.z, sc * vv.w);
                }
                __syncthreads();

                float4 acc_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 acc_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int kk = 0; kk <= r_hi_max; ++kk) {
                    const float4 bv = *reinterpret_cast<const float4 *>(&sm_work.bw[kk][c4_loc]);
                    if (kk <= r_lo) {
                        const float m0 = m_sh[r_lo][kk];
                        acc_lo.x = fmaf(m0, bv.x, acc_lo.x);
                        acc_lo.y = fmaf(m0, bv.y, acc_lo.y);
                        acc_lo.z = fmaf(m0, bv.z, acc_lo.z);
                        acc_lo.w = fmaf(m0, bv.w, acc_lo.w);
                    }
                    if (kk <= r_hi) {
                        const float m1 = m_sh[r_hi][kk];
                        acc_hi.x = fmaf(m1, bv.x, acc_hi.x);
                        acc_hi.y = fmaf(m1, bv.y, acc_hi.y);
                        acc_hi.z = fmaf(m1, bv.z, acc_hi.z);
                        acc_hi.w = fmaf(m1, bv.w, acc_hi.w);
                    }
                }
                const int col_out = col0 + c4_loc;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    half * dst_h = is_u ? U_bh : W_bh;
                    gdn_chunk_store_f4_as_h4(dst_h + r_lo * n_cols + col_out, acc_lo);
                    gdn_chunk_store_f4_as_h4(dst_h + r_hi * n_cols + col_out, acc_hi);
                } else
#endif
                {
                    float * dst_f = is_u ? U_bf : W_bf;
                    store_f4(dst_f + r_lo * n_cols + col_out, acc_lo);
                    store_f4(dst_f + r_hi * n_cols + col_out, acc_hi);
                }
                __syncthreads();
            }
        }
    } else {
        GGML_UNUSED_VARS(U_buf, W_buf);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        half *  M_bh = DIRECT_F16 ? (reinterpret_cast<half *>(M_buf) + b * (C * C)) : nullptr;
#endif
        float * M_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<float *>(M_buf) + b * (C * C));
        constexpr int m_f4_per_row = C / 4;
        for (int idx = tid; idx < C * m_f4_per_row; idx += 256) {
            const int r  = idx / m_f4_per_row;
            const int c4 = (idx % m_f4_per_row) * 4;
            const float4 out = make_float4(m_sh[r][c4 + 0], m_sh[r][c4 + 1], m_sh[r][c4 + 2], m_sh[r][c4 + 3]);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if constexpr (DIRECT_F16) {
                gdn_chunk_store_f4_as_h4(M_bh + r * C + c4, out);
            } else
#endif
            {
                store_f4(M_bf + r * C + c4, out);
            }
        }
    }
}

template <int C, int S_v, bool R3 = false>
static __global__ void __launch_bounds__(128)
gdn_chunk_state_loop_f32(
        const float * W_buf,
        const float * Q_decay_buf,
        const float * K_decay_buf,
        const float * exp_G_end_buf,
        float *       U_buf,
        float *       O_inter_buf,
        const float * curr_state,
        float *       state_out,
        int64_t       H,
        int64_t       c0,
        int64_t       n_chunks_grp) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    constexpr int Q_ROWS = R3 ? gdn_r3_q_rows<C>() : C;

    const int     lane    = threadIdx.x;
    const int     warp_id = threadIdx.y;
    const int     v_col   = blockIdx.x * 4 + warp_id;
    const int64_t h       = blockIdx.y;
    const int64_t s       = blockIdx.z;
    const int64_t hs      = s * H + h;

    __shared__ float u_sh[C][4];

    const int64_t state_col_off = hs * S_v * GDN_CHUNK_SK + (int64_t) v_col * GDN_CHUNK_SK + lane * 4;
    float4 s_reg = gdn_chunk_load_f4(curr_state + state_col_off);

    for (int64_t cg = 0; cg < n_chunks_grp; ++cg) {
        const int64_t c = c0 + cg;
        const int64_t b = hs * n_chunks_grp + cg;
        const float4 * W_b = reinterpret_cast<const float4 *>(W_buf       + b * (C * GDN_CHUNK_SK));
        const float4 * Q_b = reinterpret_cast<const float4 *>(Q_decay_buf + b * (Q_ROWS * GDN_CHUNK_SK));
        const float4 * K_b = reinterpret_cast<const float4 *>(K_decay_buf + b * (C * GDN_CHUNK_SK));
        float * U_b = U_buf       + b * (C * S_v);
        float * O_b = O_inter_buf + b * (Q_ROWS * S_v);
        const float g_end = exp_G_end_buf[b];

        int q_idx    = 0;
        int next_q_t = R3 ? (int) ((2 - (c * C) % 3 + 3) % 3) : 0;
        for (int t = 0; t < C; ++t) {
            const float4 wv = __ldg(&W_b[t * 32 + lane]);
            float ws = wv.x * s_reg.x + wv.y * s_reg.y + wv.z * s_reg.z + wv.w * s_reg.w;
            ws = warp_reduce_sum<32, true>(ws);
            if (lane == 0) {
                const float u_new = U_b[t * S_v + v_col] - ws;
                U_b[t * S_v + v_col] = u_new;
                u_sh[t][warp_id] = u_new;
            }
            if (!R3 || t == next_q_t) {
                const int    qi = R3 ? q_idx : t;
                const float4 qv = __ldg(&Q_b[qi * 32 + lane]);
                float qs = qv.x * s_reg.x + qv.y * s_reg.y + qv.z * s_reg.z + qv.w * s_reg.w;
                qs = warp_reduce_sum<32, true>(qs);
                if (lane == 0) {
                    O_b[qi * S_v + v_col] = qs;
                }
                if constexpr (R3) {
                    ++q_idx;
                    next_q_t += 3;
                }
            }
        }
        __syncwarp();

        s_reg.x *= g_end;
        s_reg.y *= g_end;
        s_reg.z *= g_end;
        s_reg.w *= g_end;

        for (int t = 0; t < C; ++t) {
            const float4 kv = __ldg(&K_b[t * 32 + lane]);
            const float  un = u_sh[t][warp_id];
            s_reg.x = fmaf(kv.x, un, s_reg.x);
            s_reg.y = fmaf(kv.y, un, s_reg.y);
            s_reg.z = fmaf(kv.z, un, s_reg.z);
            s_reg.w = fmaf(kv.w, un, s_reg.w);
        }
        __syncwarp();
    }

    gdn_chunk_store_f4(state_out + state_col_off, s_reg);
}

// Tiled state loop (V_BLK = 4 -> 64 CTAs, V_BLK = 2 -> 128 CTAs for S_v=64, H=4, n_seqs=1).
// K-tile = 32, T-tile = 32 -> SMEM <= 20,224 B (V_BLK=4) / <= 18,688 B (V_BLK=2) -> 3 CTAs/SM on sm_60.
template <int C, int S_v, bool R3 = false, bool DIRECT_F16 = false, int V_BLK = 4>
static __global__ void __launch_bounds__(128, 3)
gdn_chunk_state_loop_tiled_f32(
        const void *  W_buf,
        const float * Q_decay_buf,
        const float * K_decay_buf,
        const float * exp_G_end_buf,
        void *        U_buf,
        float *       O_inter_buf,
        const float * curr_state,
        float *       state_out,
        int64_t       H,
        int64_t       c0,
        int64_t       n_chunks_grp) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    static_assert(V_BLK == 4 || V_BLK == 2, "GDN state loop V_BLK must be 2 or 4");
    static_assert(!DIRECT_F16 || V_BLK == 4, "DIRECT_F16 requires V_BLK == 4");
    static_assert(S_v % V_BLK == 0, "S_v must be divisible by V_BLK");
    constexpr int Q_ROWS   = R3 ? gdn_r3_q_rows<C>() : C;
    constexpr int W_ROWS   = C / 32; // 1 for C=32, 2 for C=64
    constexpr int W_ROWS_T = (V_BLK == 4) ? W_ROWS : 1; // V_BLK=2 has tm in 0..63, so 1 row/thread suffices
    (void) c0;

    const int     tid = threadIdx.x;
    const int     v0  = blockIdx.x * V_BLK;
    const int64_t h   = blockIdx.y;
    const int64_t s   = blockIdx.z;
    const int64_t hs  = s * H + h;

    __shared__ float s_S[GDN_CHUNK_SK][V_BLK + 1];
    __shared__ float s_U[C][V_BLK + 1];
    __shared__ __align__(16) union {
        float wq[C][33];
        float k[32][GDN_CHUNK_SK];
    } s_tile;

    // Load initial state S[128, V_BLK] (col-major in global: [k, v]) via coalesced float4 loads.
    if (V_BLK == 4 || tid < 32 * V_BLK) {
        const int v_loc = tid >> 5;       // 0..V_BLK-1
        const int k4    = (tid & 31) * 4; // 0, 4, ..., 124
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + v_loc) * GDN_CHUNK_SK;
        const float4 s0 = gdn_chunk_load_f4(curr_state + base + k4);
        s_S[k4 + 0][v_loc] = s0.x;
        s_S[k4 + 1][v_loc] = s0.y;
        s_S[k4 + 2][v_loc] = s0.z;
        s_S[k4 + 3][v_loc] = s0.w;
    }
    __syncthreads();

    const int tm = (V_BLK == 4) ? (tid >> 2) : (tid >> 1);  // 0..31 (V_BLK=4) or 0..63 (V_BLK=2)
    const int vn = (V_BLK == 4) ? (tid & 3)  : (tid & 1);   // 0..3  (V_BLK=4) or 0..1  (V_BLK=2)

    for (int64_t cg = 0; cg < n_chunks_grp; ++cg) {
        const int64_t b = hs * n_chunks_grp + cg;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const half *  W_bh = DIRECT_F16 ? (reinterpret_cast<const half *>(W_buf) + b * (C * GDN_CHUNK_SK)) : nullptr;
        half *        U_bh = DIRECT_F16 ? (reinterpret_cast<half *>(U_buf) + b * (C * S_v)) : nullptr;
#endif
        const float * W_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<const float *>(W_buf) + b * (C * GDN_CHUNK_SK));
        const float * Q_b  = Q_decay_buf + b * (Q_ROWS * GDN_CHUNK_SK);
        const float * K_b  = K_decay_buf + b * (C * GDN_CHUNK_SK);
        float *       U_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<float *>(U_buf) + b * (C * S_v));
        float *       O_b  = O_inter_buf + b * (Q_ROWS * S_v);
        const float g_end = exp_G_end_buf[b];

        // GEMM 1: U_new = U - W @ S  ([C, 128] @ [128, V_BLK]), K-tile = 32 (4 iters).
        float acc[W_ROWS_T];
        #pragma unroll
        for (int a = 0; a < W_ROWS_T; ++a) {
            acc[a] = 0.0f;
        }
        for (int k0 = 0; k0 < GDN_CHUNK_SK; k0 += 32) {
            #pragma unroll
            for (int i = 0; i < 2 * W_ROWS; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 3;
                const int c4  = (idx & 7) * 4;
                float4 wv;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    wv = gdn_chunk_load_h4_as_f4(W_bh + r * GDN_CHUNK_SK + k0 + c4);
                } else
#endif
                {
                    wv = gdn_chunk_load_f4(W_bf + r * GDN_CHUNK_SK + k0 + c4);
                }
                s_tile.wq[r][c4 + 0] = wv.x;
                s_tile.wq[r][c4 + 1] = wv.y;
                s_tile.wq[r][c4 + 2] = wv.z;
                s_tile.wq[r][c4 + 3] = wv.w;
            }
            __syncthreads();
            if (V_BLK == 4 || tm < C) {
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float sv = s_S[k0 + kk][vn];
                    #pragma unroll
                    for (int a = 0; a < W_ROWS_T; ++a) {
                        acc[a] = fmaf(s_tile.wq[tm * W_ROWS_T + a][kk], sv, acc[a]);
                    }
                }
            }
            __syncthreads();
        }
        if (V_BLK == 4 || tm < C) {
            #pragma unroll
            for (int a = 0; a < W_ROWS_T; ++a) {
                const int row = tm * W_ROWS_T + a;
                float u_val;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    const int grp_base = (tid & 31) & ~3;
                    float4 u_old4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (vn == 0) {
                        u_old4 = gdn_chunk_load_h4_as_f4(U_bh + row * S_v + v0);
                    }
                    const float u0 = __shfl_sync(0xffffffffu, u_old4.x, grp_base + 0);
                    const float u1 = __shfl_sync(0xffffffffu, u_old4.y, grp_base + 0);
                    const float u2 = __shfl_sync(0xffffffffu, u_old4.z, grp_base + 0);
                    const float u3 = __shfl_sync(0xffffffffu, u_old4.w, grp_base + 0);
                    const float u_old = (vn == 0) ? u0 : (vn == 1) ? u1 : (vn == 2) ? u2 : u3;
                    u_val = u_old - acc[a];
                    const float w0 = __shfl_sync(0xffffffffu, u_val, grp_base + 0);
                    const float w1 = __shfl_sync(0xffffffffu, u_val, grp_base + 1);
                    const float w2 = __shfl_sync(0xffffffffu, u_val, grp_base + 2);
                    const float w3 = __shfl_sync(0xffffffffu, u_val, grp_base + 3);
                    if (vn == 0) {
                        gdn_chunk_store_f4_as_h4(U_bh + row * S_v + v0, make_float4(w0, w1, w2, w3));
                    }
                } else
#endif
                {
                    u_val = U_bf[row * S_v + v0 + vn] - acc[a];
                    U_bf[row * S_v + v0 + vn] = u_val;
                }
                s_U[row][vn] = u_val;
            }
        }

        // GEMM 2: O_inter = Q @ S  ([Q_ROWS, 128] @ [128, V_BLK]), K-tile = 32 (4 iters).
        if constexpr (R3) {
            // Q_ROWS is 11 (C=32 -> 88 float4s) or 22 (C=64 -> 176 float4s), both <= 32 rows.
            constexpr int Q_F4   = Q_ROWS * 8;
            constexpr int Q_LOAD = (Q_F4 + 127) / 128; // 1 for C=32, 2 for C=64
            float qacc0 = 0.0f;
            for (int k0 = 0; k0 < GDN_CHUNK_SK; k0 += 32) {
                #pragma unroll
                for (int i = 0; i < Q_LOAD; ++i) {
                    const int idx = tid + i * 128;
                    if (idx < Q_F4) {
                        const int r  = idx >> 3;
                        const int c4 = (idx & 7) * 4;
                        const float4 qv = gdn_chunk_load_f4(Q_b + r * GDN_CHUNK_SK + k0 + c4);
                        s_tile.wq[r][c4 + 0] = qv.x;
                        s_tile.wq[r][c4 + 1] = qv.y;
                        s_tile.wq[r][c4 + 2] = qv.z;
                        s_tile.wq[r][c4 + 3] = qv.w;
                    }
                }
                __syncthreads();
                if (tm < Q_ROWS) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; ++kk) {
                        qacc0 = fmaf(s_tile.wq[tm][kk], s_S[k0 + kk][vn], qacc0);
                    }
                }
                __syncthreads();
            }
            if (tm < Q_ROWS) {
                O_b[tm * S_v + v0 + vn] = qacc0;
            }
        } else {
            float qacc[W_ROWS_T];
            #pragma unroll
            for (int a = 0; a < W_ROWS_T; ++a) {
                qacc[a] = 0.0f;
            }
            for (int k0 = 0; k0 < GDN_CHUNK_SK; k0 += 32) {
                #pragma unroll
                for (int i = 0; i < 2 * W_ROWS; ++i) {
                    const int idx = tid + i * 128;
                    const int r   = idx >> 3;
                    const int c4  = (idx & 7) * 4;
                    const float4 qv = gdn_chunk_load_f4(Q_b + r * GDN_CHUNK_SK + k0 + c4);
                    s_tile.wq[r][c4 + 0] = qv.x;
                    s_tile.wq[r][c4 + 1] = qv.y;
                    s_tile.wq[r][c4 + 2] = qv.z;
                    s_tile.wq[r][c4 + 3] = qv.w;
                }
                __syncthreads();
                if (V_BLK == 4 || tm < C) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; ++kk) {
                        const float sv = s_S[k0 + kk][vn];
                        #pragma unroll
                        for (int a = 0; a < W_ROWS_T; ++a) {
                            qacc[a] = fmaf(s_tile.wq[tm * W_ROWS_T + a][kk], sv, qacc[a]);
                        }
                    }
                }
                __syncthreads();
            }
            if (V_BLK == 4 || tm < C) {
                #pragma unroll
                for (int a = 0; a < W_ROWS_T; ++a) {
                    O_b[(tm * W_ROWS_T + a) * S_v + v0 + vn] = qacc[a];
                }
            }
        }

        // GEMM 3: S = g_end * S + K^T @ U_new  ([128, C] @ [C, V_BLK]), T-tile = 32 (1 iter for C=32, 2 for C=64).
        float s_reg[V_BLK];
        #pragma unroll
        for (int a = 0; a < V_BLK; ++a) {
            s_reg[a] = g_end * s_S[tm * V_BLK + a][vn];
        }
        for (int t0 = 0; t0 < C; t0 += 32) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 5;
                const int c4  = (idx & 31) * 4;
                const float4 kv = gdn_chunk_load_f4(K_b + (t0 + r) * GDN_CHUNK_SK + c4);
                reinterpret_cast<float4 *>(s_tile.k[r])[idx & 31] = kv;
            }
            __syncthreads();
            #pragma unroll
            for (int tt = 0; tt < 32; ++tt) {
                const float u = s_U[t0 + tt][vn];
                #pragma unroll
                for (int a = 0; a < V_BLK; ++a) {
                    s_reg[a] = fmaf(s_tile.k[tt][tm * V_BLK + a], u, s_reg[a]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int a = 0; a < V_BLK; ++a) {
            s_S[tm * V_BLK + a][vn] = s_reg[a];
        }
        __syncthreads();
    }

    // Store final state S[128, V_BLK] back to global memory via coalesced float4 stores.
    if (V_BLK == 4 || tid < 32 * V_BLK) {
        const int v_loc = tid >> 5;
        const int k4    = (tid & 31) * 4;
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + v_loc) * GDN_CHUNK_SK;
        gdn_chunk_store_f4(state_out + base + k4,
                           make_float4(s_S[k4 + 0][v_loc], s_S[k4 + 1][v_loc], s_S[k4 + 2][v_loc], s_S[k4 + 3][v_loc]));
    }
}

// Exact 56-SM tiled state loop for S_v=64, H*n_seqs=4 (dim3(14, H, n_seqs) = 56 CTAs = 1 CTA/SM on GP100).
// bx < 8 handles v_cnt=5 at v0 = bx * 5; bx >= 8 handles v_cnt=4 at v0 = 40 + (bx - 8) * 4 (8*5 + 6*4 = 64 exact).
// SMEM: s_S[128][6] (3,072 B) + s_U[C][6] (<= 1,536 B) + s_tile (16,384 B) <= 20,992 B -> 3 CTAs/SM on sm_60.
// Bit-exact FP32 accumulation order matching gdn_chunk_state_loop_tiled_f32; STACK:0.
template <int C, int S_v, bool R3 = false>
static __global__ void __launch_bounds__(128, 3)
gdn_chunk_state_loop_tiled_sm56_f32(
        const float * W_buf,
        const float * Q_decay_buf,
        const float * K_decay_buf,
        const float * exp_G_end_buf,
        float *       U_buf,
        float *       O_inter_buf,
        const float * curr_state,
        float *       state_out,
        int64_t       H,
        int64_t       c0,
        int64_t       n_chunks_grp) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    static_assert(S_v == 64, "gdn_chunk_state_loop_tiled_sm56_f32 requires S_v == 64");
    constexpr int Q_ROWS = R3 ? gdn_r3_q_rows<C>() : C;
    constexpr int W_ROWS = C / 32; // 1 for C=32, 2 for C=64
    (void) c0;

    const int     tid   = threadIdx.x;
    const int     bx    = (int) blockIdx.x;
    const int     v0    = (bx < 8) ? (bx * 5) : (40 + (bx - 8) * 4);
    const int     v_cnt = (bx < 8) ? 5 : 4;
    const int64_t h     = blockIdx.y;
    const int64_t s     = blockIdx.z;
    const int64_t hs    = s * H + h;

    __shared__ float s_S[GDN_CHUNK_SK][6];
    __shared__ float s_U[C][6];
    __shared__ __align__(16) union {
        float wq[C][33];
        float k[32][GDN_CHUNK_SK];
    } s_tile;

    // Load initial state S[128, v_cnt] via coalesced float4 loads.
    {
        const int v_loc = tid >> 5;       // 0..3
        const int k4    = (tid & 31) * 4; // 0, 4, ..., 124
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + v_loc) * GDN_CHUNK_SK;
        const float4 s0 = gdn_chunk_load_f4(curr_state + base + k4);
        s_S[k4 + 0][v_loc] = s0.x;
        s_S[k4 + 1][v_loc] = s0.y;
        s_S[k4 + 2][v_loc] = s0.z;
        s_S[k4 + 3][v_loc] = s0.w;
    }
    if (v_cnt == 5 && tid < 32) {
        const int k4 = tid * 4;
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + 4) * GDN_CHUNK_SK;
        const float4 s0 = gdn_chunk_load_f4(curr_state + base + k4);
        s_S[k4 + 0][4] = s0.x;
        s_S[k4 + 1][4] = s0.y;
        s_S[k4 + 2][4] = s0.z;
        s_S[k4 + 3][4] = s0.w;
    }
    __syncthreads();

    const int tm = tid >> 2; // 0..31
    const int vn = tid & 3;  // 0..3
    const bool has_c4 = (v_cnt == 5) && (vn < W_ROWS);
    const int  row_c4 = tm * W_ROWS + vn; // C=64: 0..63 across vn in {0,1}; C=32: 0..31 on vn==0

    for (int64_t cg = 0; cg < n_chunks_grp; ++cg) {
        const int64_t b     = hs * n_chunks_grp + cg;
        const float * W_bf  = W_buf       + b * (C * GDN_CHUNK_SK);
        const float * Q_b   = Q_decay_buf + b * (Q_ROWS * GDN_CHUNK_SK);
        const float * K_b   = K_decay_buf + b * (C * GDN_CHUNK_SK);
        float *       U_bf  = U_buf       + b * (C * S_v);
        float *       O_b   = O_inter_buf + b * (Q_ROWS * S_v);
        const float   g_end = exp_G_end_buf[b];

        // GEMM 1: U_new = U - W @ S  ([C, 128] @ [128, v_cnt]), K-tile = 32 (4 iters).
        float acc[W_ROWS];
        #pragma unroll
        for (int a = 0; a < W_ROWS; ++a) {
            acc[a] = 0.0f;
        }
        float acc4 = 0.0f;
        for (int k0 = 0; k0 < GDN_CHUNK_SK; k0 += 32) {
            #pragma unroll
            for (int i = 0; i < 2 * W_ROWS; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 3;
                const int c4  = (idx & 7) * 4;
                const float4 wv = gdn_chunk_load_f4(W_bf + r * GDN_CHUNK_SK + k0 + c4);
                s_tile.wq[r][c4 + 0] = wv.x;
                s_tile.wq[r][c4 + 1] = wv.y;
                s_tile.wq[r][c4 + 2] = wv.z;
                s_tile.wq[r][c4 + 3] = wv.w;
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 32; ++kk) {
                const float sv = s_S[k0 + kk][vn];
                #pragma unroll
                for (int a = 0; a < W_ROWS; ++a) {
                    acc[a] = fmaf(s_tile.wq[tm * W_ROWS + a][kk], sv, acc[a]);
                }
                if (has_c4) {
                    acc4 = fmaf(s_tile.wq[row_c4][kk], s_S[k0 + kk][4], acc4);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int a = 0; a < W_ROWS; ++a) {
            const int row   = tm * W_ROWS + a;
            const float u_v = U_bf[row * S_v + v0 + vn] - acc[a];
            U_bf[row * S_v + v0 + vn] = u_v;
            s_U[row][vn] = u_v;
        }
        if (has_c4) {
            const float u_v4 = U_bf[row_c4 * S_v + v0 + 4] - acc4;
            U_bf[row_c4 * S_v + v0 + 4] = u_v4;
            s_U[row_c4][4] = u_v4;
        }

        // GEMM 2: O_inter = Q @ S  ([Q_ROWS, 128] @ [128, v_cnt]), K-tile = 32 (4 iters).
        if constexpr (R3) {
            constexpr int Q_F4   = Q_ROWS * 8;
            constexpr int Q_LOAD = (Q_F4 + 127) / 128;
            const bool q_main  = (tm < Q_ROWS);
            const int  q_extra_idx = (tm - Q_ROWS) * 4 + vn;
            const bool q_extra = (v_cnt == 5) && !q_main && (q_extra_idx < Q_ROWS);
            const int  q_row   = q_main ? tm : q_extra_idx;
            const int  q_col   = q_main ? vn : 4;
            float qacc0 = 0.0f;
            for (int k0 = 0; k0 < GDN_CHUNK_SK; k0 += 32) {
                #pragma unroll
                for (int i = 0; i < Q_LOAD; ++i) {
                    const int idx = tid + i * 128;
                    if (idx < Q_F4) {
                        const int r  = idx >> 3;
                        const int c4 = (idx & 7) * 4;
                        const float4 qv = gdn_chunk_load_f4(Q_b + r * GDN_CHUNK_SK + k0 + c4);
                        s_tile.wq[r][c4 + 0] = qv.x;
                        s_tile.wq[r][c4 + 1] = qv.y;
                        s_tile.wq[r][c4 + 2] = qv.z;
                        s_tile.wq[r][c4 + 3] = qv.w;
                    }
                }
                __syncthreads();
                if (q_main || q_extra) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; ++kk) {
                        qacc0 = fmaf(s_tile.wq[q_row][kk], s_S[k0 + kk][q_col], qacc0);
                    }
                }
                __syncthreads();
            }
            if (q_main || q_extra) {
                O_b[q_row * S_v + v0 + q_col] = qacc0;
            }
        } else {
            float qacc[W_ROWS];
            #pragma unroll
            for (int a = 0; a < W_ROWS; ++a) {
                qacc[a] = 0.0f;
            }
            float qacc4 = 0.0f;
            for (int k0 = 0; k0 < GDN_CHUNK_SK; k0 += 32) {
                #pragma unroll
                for (int i = 0; i < 2 * W_ROWS; ++i) {
                    const int idx = tid + i * 128;
                    const int r   = idx >> 3;
                    const int c4  = (idx & 7) * 4;
                    const float4 qv = gdn_chunk_load_f4(Q_b + r * GDN_CHUNK_SK + k0 + c4);
                    s_tile.wq[r][c4 + 0] = qv.x;
                    s_tile.wq[r][c4 + 1] = qv.y;
                    s_tile.wq[r][c4 + 2] = qv.z;
                    s_tile.wq[r][c4 + 3] = qv.w;
                }
                __syncthreads();
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float sv = s_S[k0 + kk][vn];
                    #pragma unroll
                    for (int a = 0; a < W_ROWS; ++a) {
                        qacc[a] = fmaf(s_tile.wq[tm * W_ROWS + a][kk], sv, qacc[a]);
                    }
                    if (has_c4) {
                        qacc4 = fmaf(s_tile.wq[row_c4][kk], s_S[k0 + kk][4], qacc4);
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for (int a = 0; a < W_ROWS; ++a) {
                O_b[(tm * W_ROWS + a) * S_v + v0 + vn] = qacc[a];
            }
            if (has_c4) {
                O_b[row_c4 * S_v + v0 + 4] = qacc4;
            }
        }

        // GEMM 3: S = g_end * S + K^T @ U_new  ([128, C] @ [C, v_cnt]), T-tile = 32.
        float s_reg[4];
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            s_reg[a] = g_end * s_S[tm * 4 + a][vn];
        }
        float s_reg4 = (v_cnt == 5) ? (g_end * s_S[tid][4]) : 0.0f;
        for (int t0 = 0; t0 < C; t0 += 32) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 5;
                const int c4  = (idx & 31) * 4;
                const float4 kv = gdn_chunk_load_f4(K_b + (t0 + r) * GDN_CHUNK_SK + c4);
                reinterpret_cast<float4 *>(s_tile.k[r])[idx & 31] = kv;
            }
            __syncthreads();
            #pragma unroll
            for (int tt = 0; tt < 32; ++tt) {
                const float u = s_U[t0 + tt][vn];
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    s_reg[a] = fmaf(s_tile.k[tt][tm * 4 + a], u, s_reg[a]);
                }
                if (v_cnt == 5) {
                    s_reg4 = fmaf(s_tile.k[tt][tid], s_U[t0 + tt][4], s_reg4);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            s_S[tm * 4 + a][vn] = s_reg[a];
        }
        if (v_cnt == 5) {
            s_S[tid][4] = s_reg4;
        }
        __syncthreads();
    }

    // Store final state S[128, v_cnt] back to global memory via coalesced float4 stores.
    {
        const int v_loc = tid >> 5;
        const int k4    = (tid & 31) * 4;
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + v_loc) * GDN_CHUNK_SK;
        gdn_chunk_store_f4(state_out + base + k4,
                           make_float4(s_S[k4 + 0][v_loc], s_S[k4 + 1][v_loc], s_S[k4 + 2][v_loc], s_S[k4 + 3][v_loc]));
    }
    if (v_cnt == 5 && tid < 32) {
        const int k4 = tid * 4;
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + 4) * GDN_CHUNK_SK;
        gdn_chunk_store_f4(state_out + base + k4,
                           make_float4(s_S[k4 + 0][4], s_S[k4 + 1][4], s_S[k4 + 2][4], s_S[k4 + 3][4]));
    }
}

// Register-tiled V_BLK=4 state loop (tm = tid>>1 in 0..63, vn_pair = tid&1 in 0..1; 128 threads, 3 CTAs/SM on sm_60).
// - GEMM 1 & 2: 1x2 register tile with float2 U_bf/O_b/s_S I/O and double-buffered s_tile.wq[2][C][33].
// - GEMM 3:     2x2 register tile (2 K-rows x 2 V-cols) with float2 s_tile.k/s_U/s_S I/O.
// - SMEM: s_tile (16,896 B for C=64, 16,384 B for C=32) + s_S[128][4] (2,048 B) + s_U[C][4] (1,024 B / 512 B)
//         = 19,968 B (C=64) / 18,944 B (C=32) <= 20,480 B -> 3 CTAs/SM on sm_60 (3 * 19,968 = 59,904 <= 65,536 B).
// - B11Opt=true (caller-verified 16B-aligned buffers): branchless __ldg float4 for W/Q/K and
//   register-pipelined GEMM 3 K_b prefetch for C==64 (zero extra __syncthreads()).
// - Bit-exact FP32 accumulation order matching gdn_chunk_state_loop_tiled_f32; STACK:0.
template <int C, int S_v, bool R3 = false, bool B11Opt = false>
static __global__ void __launch_bounds__(128, 3)
gdn_chunk_state_loop_tiled_v4_reg_f32(
        const float * W_buf,
        const float * Q_decay_buf,
        const float * K_decay_buf,
        const float * exp_G_end_buf,
        float *       U_buf,
        float *       O_inter_buf,
        const float * curr_state,
        float *       state_out,
        int64_t       H,
        int64_t       c0,
        int64_t       n_chunks_grp) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    static_assert(S_v % 4 == 0, "S_v must be divisible by 4");
    constexpr int Q_ROWS = R3 ? gdn_r3_q_rows<C>() : C;
    constexpr int W_ROWS = C / 32; // 1 for C=32, 2 for C=64
    (void) c0;

    auto load_ro_f4 = [](const float * p) -> float4 {
        if constexpr (B11Opt) {
            return __ldg(reinterpret_cast<const float4 *>(p));
        } else {
            return gdn_chunk_load_f4(p);
        }
    };
    auto load_state_f4 = [](const float * p) -> float4 {
        if constexpr (B11Opt) {
            return *reinterpret_cast<const float4 *>(p);
        } else {
            return gdn_chunk_load_f4(p);
        }
    };
    auto store_state_f4 = [](float * p, float4 v) {
        if constexpr (B11Opt) {
            *reinterpret_cast<float4 *>(p) = v;
        } else {
            gdn_chunk_store_f4(p, v);
        }
    };

    const int     tid = threadIdx.x;
    const int     v0  = blockIdx.x * 4;
    const int64_t h   = blockIdx.y;
    const int64_t s   = blockIdx.z;
    const int64_t hs  = s * H + h;

    __shared__ __align__(16) union {
        float wq[2][C][33];
        float k[32][GDN_CHUNK_SK];
    } s_tile;
    __shared__ __align__(16) float s_S[GDN_CHUNK_SK][4];
    __shared__ __align__(16) float s_U[C][4];

    // Load initial state S[128, 4] (col-major in global: [k, v]) via coalesced float4 loads.
    {
        const int v_loc = tid >> 5;       // 0..3
        const int k4    = (tid & 31) * 4; // 0, 4, ..., 124
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + v_loc) * GDN_CHUNK_SK;
        const float4 s0 = load_state_f4(curr_state + base + k4);
        s_S[k4 + 0][v_loc] = s0.x;
        s_S[k4 + 1][v_loc] = s0.y;
        s_S[k4 + 2][v_loc] = s0.z;
        s_S[k4 + 3][v_loc] = s0.w;
    }
    __syncthreads();

    const int tm      = tid >> 1; // 0..63
    const int vn_pair = tid & 1;  // 0..1 -> cols 2*vn_pair .. 2*vn_pair+1
    const int vn0     = vn_pair * 2;

    for (int64_t cg = 0; cg < n_chunks_grp; ++cg) {
        const int64_t b     = hs * n_chunks_grp + cg;
        const float * W_bf  = W_buf       + b * (C * GDN_CHUNK_SK);
        const float * Q_b   = Q_decay_buf + b * (Q_ROWS * GDN_CHUNK_SK);
        const float * K_b   = K_decay_buf + b * (C * GDN_CHUNK_SK);
        float *       U_bf  = U_buf       + b * (C * S_v);
        float *       O_b   = O_inter_buf + b * (Q_ROWS * S_v);
        const float   g_end = B11Opt ? __ldg(exp_G_end_buf + b) : exp_G_end_buf[b];

        // GEMM 1: U_new = U - W @ S  ([C, 128] @ [128, 4]), double-buffered K-tile = 32 (4 steps).
        #pragma unroll
        for (int i = 0; i < 2 * W_ROWS; ++i) {
            const int idx = tid + i * 128;
            const int r   = idx >> 3;
            const int c4  = (idx & 7) * 4;
            const float4 wv = load_ro_f4(W_bf + r * GDN_CHUNK_SK + c4);
            s_tile.wq[0][r][c4 + 0] = wv.x;
            s_tile.wq[0][r][c4 + 1] = wv.y;
            s_tile.wq[0][r][c4 + 2] = wv.z;
            s_tile.wq[0][r][c4 + 3] = wv.w;
        }
        __syncthreads();

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int step = 0; step < 3; ++step) {
            const int k0     = step * 32;
            const int k_next = k0 + 32;
            const int cur    = step & 1;
            const int nxt    = cur ^ 1;
            float4 w_next[2 * W_ROWS];
            #pragma unroll
            for (int i = 0; i < 2 * W_ROWS; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 3;
                const int c4  = (idx & 7) * 4;
                w_next[i] = load_ro_f4(W_bf + r * GDN_CHUNK_SK + k_next + c4);
            }
            if (C == 64 || tm < C) {
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float  wv = s_tile.wq[cur][tm][kk];
                    const float2 sv = reinterpret_cast<const float2 *>(s_S[k0 + kk])[vn_pair];
                    acc0 = fmaf(wv, sv.x, acc0);
                    acc1 = fmaf(wv, sv.y, acc1);
                }
            }
            #pragma unroll
            for (int i = 0; i < 2 * W_ROWS; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 3;
                const int c4  = (idx & 7) * 4;
                s_tile.wq[nxt][r][c4 + 0] = w_next[i].x;
                s_tile.wq[nxt][r][c4 + 1] = w_next[i].y;
                s_tile.wq[nxt][r][c4 + 2] = w_next[i].z;
                s_tile.wq[nxt][r][c4 + 3] = w_next[i].w;
            }
            __syncthreads();
        }
        // Final GEMM 1 step (step == 3, k0 == 96, cur == 1): overlap U_bf float2 read with FMA loop.
        {
            float2 u_old = make_float2(0.0f, 0.0f);
            if (C == 64 || tm < C) {
                u_old = gdn_chunk_load_f2(U_bf + tm * S_v + v0 + vn0);
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float  wv = s_tile.wq[1][tm][kk];
                    const float2 sv = reinterpret_cast<const float2 *>(s_S[96 + kk])[vn_pair];
                    acc0 = fmaf(wv, sv.x, acc0);
                    acc1 = fmaf(wv, sv.y, acc1);
                }
                const float2 u_new = make_float2(u_old.x - acc0, u_old.y - acc1);
                gdn_chunk_store_f2(U_bf + tm * S_v + v0 + vn0, u_new);
                reinterpret_cast<float2 *>(s_U[tm])[vn_pair] = u_new;
            }
            __syncthreads();
        }

        // GEMM 2: O_inter = Q @ S  ([Q_ROWS, 128] @ [128, 4]), double-buffered K-tile = 32 (4 steps).
        if constexpr (R3) {
            constexpr int Q_F4   = Q_ROWS * 8;
            constexpr int Q_LOAD = (Q_F4 + 127) / 128; // 1 for C=32, 2 for C=64
            #pragma unroll
            for (int i = 0; i < Q_LOAD; ++i) {
                const int idx = tid + i * 128;
                if (idx < Q_F4) {
                    const int r  = idx >> 3;
                    const int c4 = (idx & 7) * 4;
                    const float4 qv = load_ro_f4(Q_b + r * GDN_CHUNK_SK + c4);
                    s_tile.wq[0][r][c4 + 0] = qv.x;
                    s_tile.wq[0][r][c4 + 1] = qv.y;
                    s_tile.wq[0][r][c4 + 2] = qv.z;
                    s_tile.wq[0][r][c4 + 3] = qv.w;
                }
            }
            __syncthreads();

            float qacc0 = 0.0f;
            float qacc1 = 0.0f;
            for (int step = 0; step < 3; ++step) {
                const int k0     = step * 32;
                const int k_next = k0 + 32;
                const int cur    = step & 1;
                const int nxt    = cur ^ 1;
                float4 q_next[Q_LOAD];
                #pragma unroll
                for (int i = 0; i < Q_LOAD; ++i) {
                    const int idx = tid + i * 128;
                    if (idx < Q_F4) {
                        const int r  = idx >> 3;
                        const int c4 = (idx & 7) * 4;
                        q_next[i] = load_ro_f4(Q_b + r * GDN_CHUNK_SK + k_next + c4);
                    } else {
                        q_next[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                if (tm < Q_ROWS) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; ++kk) {
                        const float  qv = s_tile.wq[cur][tm][kk];
                        const float2 sv = reinterpret_cast<const float2 *>(s_S[k0 + kk])[vn_pair];
                        qacc0 = fmaf(qv, sv.x, qacc0);
                        qacc1 = fmaf(qv, sv.y, qacc1);
                    }
                }
                #pragma unroll
                for (int i = 0; i < Q_LOAD; ++i) {
                    const int idx = tid + i * 128;
                    if (idx < Q_F4) {
                        const int r  = idx >> 3;
                        const int c4 = (idx & 7) * 4;
                        s_tile.wq[nxt][r][c4 + 0] = q_next[i].x;
                        s_tile.wq[nxt][r][c4 + 1] = q_next[i].y;
                        s_tile.wq[nxt][r][c4 + 2] = q_next[i].z;
                        s_tile.wq[nxt][r][c4 + 3] = q_next[i].w;
                    }
                }
                __syncthreads();
            }
            if (tm < Q_ROWS) {
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float  qv = s_tile.wq[1][tm][kk];
                    const float2 sv = reinterpret_cast<const float2 *>(s_S[96 + kk])[vn_pair];
                    qacc0 = fmaf(qv, sv.x, qacc0);
                    qacc1 = fmaf(qv, sv.y, qacc1);
                }
                gdn_chunk_store_f2(O_b + tm * S_v + v0 + vn0, make_float2(qacc0, qacc1));
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int i = 0; i < 2 * W_ROWS; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 3;
                const int c4  = (idx & 7) * 4;
                const float4 qv = load_ro_f4(Q_b + r * GDN_CHUNK_SK + c4);
                s_tile.wq[0][r][c4 + 0] = qv.x;
                s_tile.wq[0][r][c4 + 1] = qv.y;
                s_tile.wq[0][r][c4 + 2] = qv.z;
                s_tile.wq[0][r][c4 + 3] = qv.w;
            }
            __syncthreads();

            float qacc0 = 0.0f;
            float qacc1 = 0.0f;
            for (int step = 0; step < 3; ++step) {
                const int k0     = step * 32;
                const int k_next = k0 + 32;
                const int cur    = step & 1;
                const int nxt    = cur ^ 1;
                float4 q_next[2 * W_ROWS];
                #pragma unroll
                for (int i = 0; i < 2 * W_ROWS; ++i) {
                    const int idx = tid + i * 128;
                    const int r   = idx >> 3;
                    const int c4  = (idx & 7) * 4;
                    q_next[i] = load_ro_f4(Q_b + r * GDN_CHUNK_SK + k_next + c4);
                }
                if (C == 64 || tm < C) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; ++kk) {
                        const float  qv = s_tile.wq[cur][tm][kk];
                        const float2 sv = reinterpret_cast<const float2 *>(s_S[k0 + kk])[vn_pair];
                        qacc0 = fmaf(qv, sv.x, qacc0);
                        qacc1 = fmaf(qv, sv.y, qacc1);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 2 * W_ROWS; ++i) {
                    const int idx = tid + i * 128;
                    const int r   = idx >> 3;
                    const int c4  = (idx & 7) * 4;
                    s_tile.wq[nxt][r][c4 + 0] = q_next[i].x;
                    s_tile.wq[nxt][r][c4 + 1] = q_next[i].y;
                    s_tile.wq[nxt][r][c4 + 2] = q_next[i].z;
                    s_tile.wq[nxt][r][c4 + 3] = q_next[i].w;
                }
                __syncthreads();
            }
            if (C == 64 || tm < C) {
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float  qv = s_tile.wq[1][tm][kk];
                    const float2 sv = reinterpret_cast<const float2 *>(s_S[96 + kk])[vn_pair];
                    qacc0 = fmaf(qv, sv.x, qacc0);
                    qacc1 = fmaf(qv, sv.y, qacc1);
                }
                gdn_chunk_store_f2(O_b + tm * S_v + v0 + vn0, make_float2(qacc0, qacc1));
            }
            __syncthreads();
        }

        // GEMM 3: S = g_end * S + K^T @ U_new  ([128, C] @ [C, 4]), 2x2 register tile per thread, T-tile = 32.
        const float2 s0_init = reinterpret_cast<const float2 *>(s_S[tm * 2 + 0])[vn_pair];
        const float2 s1_init = reinterpret_cast<const float2 *>(s_S[tm * 2 + 1])[vn_pair];
        float s00 = g_end * s0_init.x;
        float s01 = g_end * s0_init.y;
        float s10 = g_end * s1_init.x;
        float s11 = g_end * s1_init.y;
        if constexpr (B11Opt && C == 64) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 5;
                const int c4  = (idx & 31) * 4;
                reinterpret_cast<float4 *>(s_tile.k[r])[idx & 31] = load_ro_f4(K_b + r * GDN_CHUNK_SK + c4);
            }
            __syncthreads();
            // Prefetch t0=32 K_b tile into registers while computing t0=0 FMAs.
            float4 k_next[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 5;
                const int c4  = (idx & 31) * 4;
                k_next[i] = load_ro_f4(K_b + (32 + r) * GDN_CHUNK_SK + c4);
            }
            #pragma unroll
            for (int tt = 0; tt < 32; ++tt) {
                const float2 kv = reinterpret_cast<const float2 *>(s_tile.k[tt])[tm];
                const float2 uv = reinterpret_cast<const float2 *>(s_U[tt])[vn_pair];
                s00 = fmaf(kv.x, uv.x, s00);
                s01 = fmaf(kv.x, uv.y, s01);
                s10 = fmaf(kv.y, uv.x, s10);
                s11 = fmaf(kv.y, uv.y, s11);
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 128;
                const int r   = idx >> 5;
                reinterpret_cast<float4 *>(s_tile.k[r])[idx & 31] = k_next[i];
            }
            __syncthreads();
            #pragma unroll
            for (int tt = 0; tt < 32; ++tt) {
                const float2 kv = reinterpret_cast<const float2 *>(s_tile.k[tt])[tm];
                const float2 uv = reinterpret_cast<const float2 *>(s_U[32 + tt])[vn_pair];
                s00 = fmaf(kv.x, uv.x, s00);
                s01 = fmaf(kv.x, uv.y, s01);
                s10 = fmaf(kv.y, uv.x, s10);
                s11 = fmaf(kv.y, uv.y, s11);
            }
            __syncthreads();
        } else {
            for (int t0 = 0; t0 < C; t0 += 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int idx = tid + i * 128;
                    const int r   = idx >> 5;
                    const int c4  = (idx & 31) * 4;
                    const float4 kv = load_ro_f4(K_b + (t0 + r) * GDN_CHUNK_SK + c4);
                    reinterpret_cast<float4 *>(s_tile.k[r])[idx & 31] = kv;
                }
                __syncthreads();
                #pragma unroll
                for (int tt = 0; tt < 32; ++tt) {
                    const float2 kv = reinterpret_cast<const float2 *>(s_tile.k[tt])[tm];
                    const float2 uv = reinterpret_cast<const float2 *>(s_U[t0 + tt])[vn_pair];
                    s00 = fmaf(kv.x, uv.x, s00);
                    s01 = fmaf(kv.x, uv.y, s01);
                    s10 = fmaf(kv.y, uv.x, s10);
                    s11 = fmaf(kv.y, uv.y, s11);
                }
                __syncthreads();
            }
        }
        reinterpret_cast<float2 *>(s_S[tm * 2 + 0])[vn_pair] = make_float2(s00, s01);
        reinterpret_cast<float2 *>(s_S[tm * 2 + 1])[vn_pair] = make_float2(s10, s11);
        __syncthreads();
    }

    // Store final state S[128, 4] back to global memory via coalesced float4 stores.
    {
        const int v_loc = tid >> 5;
        const int k4    = (tid & 31) * 4;
        const int64_t base = hs * S_v * GDN_CHUNK_SK + (int64_t) (v0 + v_loc) * GDN_CHUNK_SK;
        store_state_f4(state_out + base + k4,
                       make_float4(s_S[k4 + 0][v_loc], s_S[k4 + 1][v_loc], s_S[k4 + 2][v_loc], s_S[k4 + 3][v_loc]));
    }
}

template <int C, int S_v, bool R3 = false, bool AddF16Intra = false>
static __global__ void __launch_bounds__(256)
gdn_chunk_store_out_f32(
        const float * O_buf,
        const void *  O_intra_f16,
        float *       dst,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       c0,
        int64_t       n_chunks_grp,
        float         scale) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    constexpr int Q_ROWS = R3 ? gdn_r3_q_rows<C>() : C;
    constexpr int sv_f4  = S_v / 4;

    const int     tid     = threadIdx.x;
    const int64_t c_local = blockIdx.x;
    const int64_t c       = c0 + c_local;
    const int64_t h       = blockIdx.y;
    const int64_t s       = blockIdx.z;
    const int64_t b       = (s * H + h) * n_chunks_grp + c_local;

    const int r_phase = R3 ? (int) ((2 - (c * C) % 3 + 3) % 3) : 0;
    const int n_q     = R3 ? ((C - 1 - r_phase) / 3 + 1) : C;

    const float * O_b = O_buf + b * (Q_ROWS * S_v);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const half * Oi_b = AddF16Intra ? (reinterpret_cast<const half *>(O_intra_f16) + b * (Q_ROWS * S_v)) : nullptr;
#else
    (void) O_intra_f16;
#endif
    for (int idx = tid; idx < n_q * sv_f4; idx += 256) {
        const int    q_i = idx / sv_f4;
        const int    t   = R3 ? (r_phase + 3 * q_i) : q_i;
        const int    c4  = (idx % sv_f4) * 4;
        float4       ov  = gdn_chunk_load_f4(O_b + idx * 4);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (AddF16Intra) {
#ifdef FP16_AVAILABLE
            static_assert(sizeof(half2) == 4, "expected 4-byte half2");
            union {
                uint2 u;
                half2 h[2];
            } in;
            in.u = *reinterpret_cast<const uint2 *>(Oi_b + idx * 4);
            const float2 f0 = __half22float2(in.h[0]);
            const float2 f1 = __half22float2(in.h[1]);
            ov.x += f0.x;
            ov.y += f0.y;
            ov.z += f1.x;
            ov.w += f1.y;
#else
            ov.x += __half2float(Oi_b[idx * 4 + 0]);
            ov.y += __half2float(Oi_b[idx * 4 + 1]);
            ov.z += __half2float(Oi_b[idx * 4 + 2]);
            ov.w += __half2float(Oi_b[idx * 4 + 3]);
#endif
        }
#endif
        float * dp = dst + ((s * n_tokens + c * C + t) * H + h) * S_v + c4;
        gdn_chunk_store_f4(dp, make_float4(ov.x * scale, ov.y * scale, ov.z * scale, ov.w * scale));
    }
}

// Fused O = (O_inter + P @ U_new) * scale for R3 chunks (Q_ROWS <= 22): eliminates cuBLAS GEMM + O_intra HBM round-trip.
// SMEM: P_sh[Q_ROWS][32] (<= 2.8 KB) + U_sh[32][64] (8 KB) <= 11 KB -> 5+ CTAs/SM on sm_60.
template <int C, int S_v, bool R3, bool DIRECT_F16>
static __global__ void __launch_bounds__(256)
gdn_chunk_store_out_fused_f32(
        const float * O_buf,
        const void *  P_buf,
        const void *  U_buf,
        float *       dst,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       c0,
        int64_t       n_chunks_grp,
        float         scale) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    static_assert(R3, "gdn_chunk_store_out_fused_f32 is specialized for R3 chunks");
    static_assert(S_v % 64 == 0, "S_v must be a multiple of 64");
    constexpr int Q_ROWS = gdn_r3_q_rows<C>();

    const int     tid     = threadIdx.x;
    const int64_t c_local = blockIdx.x;
    const int64_t c       = c0 + c_local;
    const int64_t h       = blockIdx.y;
    const int64_t s       = blockIdx.z;
    const int64_t b       = (s * H + h) * n_chunks_grp + c_local;

    const int r_phase = (int) ((2 - (c * C) % 3 + 3) % 3);
    const int n_q     = (C - 1 - r_phase) / 3 + 1;

    const float * O_b = O_buf + b * (Q_ROWS * S_v);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const half *  P_bh = DIRECT_F16 ? (reinterpret_cast<const half *>(P_buf) + b * (Q_ROWS * C)) : nullptr;
    const half *  U_bh = DIRECT_F16 ? (reinterpret_cast<const half *>(U_buf) + b * (C * S_v))    : nullptr;
#endif
    const float * P_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<const float *>(P_buf) + b * (Q_ROWS * C));
    const float * U_bf = DIRECT_F16 ? nullptr : (reinterpret_cast<const float *>(U_buf) + b * (C * S_v));

    __shared__ __align__(16) float P_sh[Q_ROWS][32];
    __shared__ __align__(16) float U_sh[32][64];

    const int r0 = tid >> 4;        // 0..15
    const int r1 = r0 + 16;         // 16..31 (only < n_q for C=64)
    const int c4 = (tid & 15) * 4;  // 0, 4, ..., 60
    const int t0 = r_phase + 3 * r0;
    const int t1 = r_phase + 3 * r1;

    for (int v0 = 0; v0 < S_v; v0 += 64) {
        float4 acc0 = (r0 < n_q) ? gdn_chunk_load_f4(O_b + r0 * S_v + v0 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = (r1 < n_q) ? gdn_chunk_load_f4(O_b + r1 * S_v + v0 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int k0 = 0; k0 < C; k0 += 32) {
            if (tid < n_q * 8) {
                const int pr  = tid >> 3;
                const int pc4 = (tid & 7) * 4;
                float4 pv;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    pv = gdn_chunk_load_h4_as_f4(P_bh + pr * C + k0 + pc4);
                } else
#endif
                {
                    pv = gdn_chunk_load_f4(P_bf + pr * C + k0 + pc4);
                }
                *reinterpret_cast<float4 *>(&P_sh[pr][pc4]) = pv;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 256;
                const int ur  = idx >> 4;
                const int uc4 = (idx & 15) * 4;
                float4 uv;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (DIRECT_F16) {
                    uv = gdn_chunk_load_h4_as_f4(U_bh + (k0 + ur) * S_v + v0 + uc4);
                } else
#endif
                {
                    uv = gdn_chunk_load_f4(U_bf + (k0 + ur) * S_v + v0 + uc4);
                }
                *reinterpret_cast<float4 *>(&U_sh[ur][uc4]) = uv;
            }
            __syncthreads();

            const bool v0_ok = (r0 < n_q) && (k0 <= t0);
            const bool v1_ok = (C == 64) && (r1 < n_q) && (k0 <= t1);
            if (v0_ok || v1_ok) {
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) {
                    const float4 uv = *reinterpret_cast<const float4 *>(&U_sh[kk][c4]);
                    if (v0_ok && k0 + kk <= t0) {
                        const float p0 = P_sh[r0][kk];
                        acc0.x = fmaf(p0, uv.x, acc0.x);
                        acc0.y = fmaf(p0, uv.y, acc0.y);
                        acc0.z = fmaf(p0, uv.z, acc0.z);
                        acc0.w = fmaf(p0, uv.w, acc0.w);
                    }
                    if (v1_ok && k0 + kk <= t1) {
                        const float p1 = P_sh[r1][kk];
                        acc1.x = fmaf(p1, uv.x, acc1.x);
                        acc1.y = fmaf(p1, uv.y, acc1.y);
                        acc1.z = fmaf(p1, uv.z, acc1.z);
                        acc1.w = fmaf(p1, uv.w, acc1.w);
                    }
                }
            }
            __syncthreads();
        }

        if (r0 < n_q) {
            float * dp0 = dst + ((s * n_tokens + c * C + t0) * H + h) * S_v + v0 + c4;
            gdn_chunk_store_f4(dp0, make_float4(acc0.x * scale, acc0.y * scale, acc0.z * scale, acc0.w * scale));
        }
        if constexpr (C == 64) {
            if (r1 < n_q) {
                float * dp1 = dst + ((s * n_tokens + c * C + t1) * H + h) * S_v + v0 + c4;
                gdn_chunk_store_f4(dp1, make_float4(acc1.x * scale, acc1.y * scale, acc1.z * scale, acc1.w * scale));
            }
        }
    }
}

template <int C, int S_v, bool R3 = false>
static void launch_gated_delta_net_chunk_sm60_t(
        ggml_backend_cuda_context & ctx,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep,
        cudaStream_t stream) {
    static_assert(C == 32 || C == 64, "GDN chunk size C must be 32 or 64");
    constexpr int Q_ROWS = R3 ? gdn_r3_q_rows<C>() : C;

    const int64_t n_chunks = n_tokens / C;
    const int64_t n_full   = n_chunks * C;
    const int64_t tail     = n_tokens - n_full;

    constexpr int64_t b_scale = (C == 32) ? 2 : 1;
    const int64_t max_b_group = ((S_v == 128) ? 384 : 576) * b_scale;
    const int64_t chunks_per_group = std::max<int64_t>(1, max_b_group / (H * n_seqs));
    const size_t  alloc_b = (size_t) (std::min(n_chunks, chunks_per_group) * H * n_seqs);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool use_direct_f16 = ggml_cuda_gdn_chunk_direct_f16_enabled();
    const bool use_fp16_gemm  = use_direct_f16 || ggml_cuda_gdn_chunk_fp16_gemm_enabled();
    const bool use_chunk_fast = ggml_cuda_gdn_chunk_fast_enabled();
    const bool use_qk_hfma2   = ggml_cuda_gdn_qk_hfma2_enabled();
#else
    const bool use_direct_f16 = false;
    const bool use_fp16_gemm  = false;
    const bool use_chunk_fast = false;
    const bool use_qk_hfma2   = false;
#endif
    const bool use_fuse_o_intra = use_chunk_fast && R3;

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> M_alloc(pool);
    ggml_cuda_pool_alloc<float> P_alloc(pool);
    ggml_cuda_pool_alloc<float> Bv_alloc(pool, alloc_b * ((use_direct_f16 || use_chunk_fast) ? Q_ROWS : C) * S_v); // reused as O_inter (Q_ROWS <= C)
    ggml_cuda_pool_alloc<float> U_alloc(pool);
    ggml_cuda_pool_alloc<float> Bk_alloc(pool);
    ggml_cuda_pool_alloc<float> W_alloc(pool);
    if (!use_direct_f16) {
        if (!use_chunk_fast) {
            M_alloc.alloc(alloc_b * C * C);
            Bk_alloc.alloc(alloc_b * C * GDN_CHUNK_SK);
        }
        P_alloc.alloc(alloc_b * Q_ROWS * C);
        U_alloc.alloc(alloc_b * C * S_v);           // reused in-place as U_new
        W_alloc.alloc(alloc_b * C * GDN_CHUNK_SK);
    }
    ggml_cuda_pool_alloc<float> Kd_alloc(pool, alloc_b * C * GDN_CHUNK_SK);
    ggml_cuda_pool_alloc<float> Qd_alloc(pool, alloc_b * Q_ROWS * GDN_CHUNK_SK);
    ggml_cuda_pool_alloc<float> g_end_alloc(pool, alloc_b);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_pool_alloc<half> M_h_alloc(pool);
    ggml_cuda_pool_alloc<half> P_h_alloc(pool);
    ggml_cuda_pool_alloc<half> Bv_h_alloc(pool);
    ggml_cuda_pool_alloc<half> Bk_h_alloc(pool);
    ggml_cuda_pool_alloc<half> U_h_alloc(pool);
    ggml_cuda_pool_alloc<half> W_h_alloc(pool);
    if (use_fp16_gemm) {
        if (use_direct_f16) {
            if (!use_chunk_fast) {
                M_h_alloc.alloc(alloc_b * C * C);
                Bk_h_alloc.alloc(alloc_b * C * GDN_CHUNK_SK);
            }
            if (!use_fuse_o_intra) {
                Bv_h_alloc.alloc(alloc_b * C * S_v);  // reused for O_intra_h (Q_ROWS <= C)
            }
            P_h_alloc.alloc(alloc_b * Q_ROWS * C);
            U_h_alloc.alloc(alloc_b * C * S_v);       // reused in-place as U_new_h
            W_h_alloc.alloc(alloc_b * C * GDN_CHUNK_SK);
        } else if (!use_fuse_o_intra) {
            M_h_alloc.alloc(alloc_b * C * C);         // reused for P_h (Q_ROWS <= C)
            U_h_alloc.alloc(alloc_b * C * S_v);
            Bv_h_alloc.alloc(alloc_b * C * S_v);      // reused for O_intra_h (Q_ROWS <= C)
            if (!use_chunk_fast) {
                Bk_h_alloc.alloc(alloc_b * C * GDN_CHUNK_SK);
                W_h_alloc.alloc(alloc_b * C * GDN_CHUNK_SK);
            }
        }
    }
    half * M_h  = M_h_alloc.get();
    half * P_h  = use_direct_f16 ? P_h_alloc.get() : M_h;
    half * Bv_h = Bv_h_alloc.get();
    half * Bk_h = Bk_h_alloc.get();
    half * U_h  = U_h_alloc.get();
    half * W_h  = W_h_alloc.get();
#endif

    float * M_buf     = M_alloc.get();
    float * P_buf     = P_alloc.get();
    float * Bv_buf    = Bv_alloc.get();
    float * U_buf     = U_alloc.get();
    float * Bk_buf    = Bk_alloc.get();
    float * W_buf     = W_alloc.get();
    float * Kd_buf    = Kd_alloc.get();
    float * Qd_buf    = Qd_alloc.get();
    float * g_end_buf = g_end_alloc.get();

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    cublasHandle_t handle = (!use_chunk_fast || !use_fuse_o_intra) ? ctx.cublas_handle() : nullptr;
    if (handle != nullptr) {
        CUBLAS_CHECK(cublasSetStream(handle, stream));
    }

    const float alpha_one = 1.0f;
    const float beta_zero = 0.0f;
    const float beta_one  = 1.0f;

    for (int64_t c0 = 0; c0 < n_chunks; c0 += chunks_per_group) {
        const int64_t nc    = std::min(chunks_per_group, n_chunks - c0);
        const int     b_grp = (int) (nc * H * n_seqs);
        const float * s_in  = (c0 == 0) ? s_d : state_d;

        const ggml_cuda_kernel_launch_params prep_params(
                dim3((unsigned int) nc, (unsigned int) H, (unsigned int) n_seqs), dim3(256, 1, 1), 0, stream);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (use_chunk_fast) {
            if (use_direct_f16) {
                if (use_qk_hfma2) {
                    ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, true, true, true>, prep_params,
                            q_d, k_d, v_d, g_d, b_d,
                            nullptr, P_h, nullptr, nullptr, U_h, W_h, Kd_buf, Qd_buf, g_end_buf,
                            H, c0, nc,
                            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                            neqk1_magic, rq3_magic);
                } else {
                    ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, true, true, false>, prep_params,
                            q_d, k_d, v_d, g_d, b_d,
                            nullptr, P_h, nullptr, nullptr, U_h, W_h, Kd_buf, Qd_buf, g_end_buf,
                            H, c0, nc,
                            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                            neqk1_magic, rq3_magic);
                }
            } else {
                if (use_qk_hfma2) {
                    ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, false, true, true>, prep_params,
                            q_d, k_d, v_d, g_d, b_d,
                            nullptr, P_buf, nullptr, nullptr, U_buf, W_buf, Kd_buf, Qd_buf, g_end_buf,
                            H, c0, nc,
                            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                            neqk1_magic, rq3_magic);
                } else {
                    const bool b12_aligned = (((reinterpret_cast<uintptr_t>(q_d) |
                                                reinterpret_cast<uintptr_t>(k_d) |
                                                reinterpret_cast<uintptr_t>(v_d) |
                                                reinterpret_cast<uintptr_t>(P_buf) |
                                                reinterpret_cast<uintptr_t>(U_buf) |
                                                reinterpret_cast<uintptr_t>(W_buf) |
                                                reinterpret_cast<uintptr_t>(Kd_buf) |
                                                reinterpret_cast<uintptr_t>(Qd_buf)) & 15u) == 0u) &&
                                             (((sq1 | sq2 | sq3 | sv1 | sv2 | sv3) & 3) == 0);
                    if (gdn_b12_opt_enabled() && b12_aligned) {
                        ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, false, true, false, true>, prep_params,
                                q_d, k_d, v_d, g_d, b_d,
                                nullptr, P_buf, nullptr, nullptr, U_buf, W_buf, Kd_buf, Qd_buf, g_end_buf,
                                H, c0, nc,
                                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                                neqk1_magic, rq3_magic);
                    } else {
                        ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, false, true, false, false>, prep_params,
                                q_d, k_d, v_d, g_d, b_d,
                                nullptr, P_buf, nullptr, nullptr, U_buf, W_buf, Kd_buf, Qd_buf, g_end_buf,
                                H, c0, nc,
                                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                                neqk1_magic, rq3_magic);
                    }
                }
            }
        } else if (use_direct_f16) {
            if (use_qk_hfma2) {
                ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, true, false, true>, prep_params,
                        q_d, k_d, v_d, g_d, b_d,
                        M_h, P_h, Bv_h, Bk_h, nullptr, nullptr, Kd_buf, Qd_buf, g_end_buf,
                        H, c0, nc,
                        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic);
            } else {
                ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, true, false, false>, prep_params,
                        q_d, k_d, v_d, g_d, b_d,
                        M_h, P_h, Bv_h, Bk_h, nullptr, nullptr, Kd_buf, Qd_buf, g_end_buf,
                        H, c0, nc,
                        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic);
            }
        } else if (use_qk_hfma2) {
            ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, false, false, true>, prep_params,
                    q_d, k_d, v_d, g_d, b_d,
                    M_buf, P_buf, Bv_buf, Bk_buf, nullptr, nullptr, Kd_buf, Qd_buf, g_end_buf,
                    H, c0, nc,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic);
        } else
#else
        GGML_UNUSED(use_qk_hfma2);
#endif
        {
            ggml_cuda_kernel_launch(gdn_chunk_prep_and_solve_f32<C, S_v, R3, false, false, false>, prep_params,
                    q_d, k_d, v_d, g_d, b_d,
                    M_buf, P_buf, Bv_buf, Bk_buf, nullptr, nullptr, Kd_buf, Qd_buf, g_end_buf,
                    H, c0, nc,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic);
        }

        if (!use_chunk_fast) {
            if (!use_fp16_gemm) {
                // U = M @ B_v  (col-major: U^T = B_v^T @ M^T)
                CUBLAS_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        S_v, C, C,
                        &alpha_one,
                        Bv_buf, S_v, (long long) C * S_v,
                        M_buf,  C,   (long long) C * C,
                        &beta_zero,
                        U_buf,  S_v, (long long) C * S_v,
                        b_grp));

                // W = M @ B_k  (col-major: W^T = B_k^T @ M^T)
                CUBLAS_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        GDN_CHUNK_SK, C, C,
                        &alpha_one,
                        Bk_buf, GDN_CHUNK_SK, (long long) C * GDN_CHUNK_SK,
                        M_buf,  C,            (long long) C * C,
                        &beta_zero,
                        W_buf,  GDN_CHUNK_SK, (long long) C * GDN_CHUNK_SK,
                        b_grp));
            }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            else {
                const half alpha_one_h = __float2half(1.0f);
                const half beta_zero_h = __float2half(0.0f);
                if (!use_direct_f16) {
                    launch_gdn_f32_to_f16(Bv_buf, Bv_h, (int64_t) b_grp * C * S_v,          stream);
                    launch_gdn_f32_to_f16(Bk_buf, Bk_h, (int64_t) b_grp * C * GDN_CHUNK_SK, stream);
                    launch_gdn_f32_to_f16(M_buf,  M_h,  (int64_t) b_grp * C * C,            stream);
                }

                // U = M @ B_v  (col-major: U^T = B_v^T @ M^T)
                CUBLAS_CHECK(cublasHgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        S_v, C, C,
                        &alpha_one_h,
                        Bv_h, S_v, (long long) C * S_v,
                        M_h,  C,   (long long) C * C,
                        &beta_zero_h,
                        U_h,  S_v, (long long) C * S_v,
                        b_grp));

                // W = M @ B_k  (col-major: W^T = B_k^T @ M^T)
                CUBLAS_CHECK(cublasHgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        GDN_CHUNK_SK, C, C,
                        &alpha_one_h,
                        Bk_h, GDN_CHUNK_SK, (long long) C * GDN_CHUNK_SK,
                        M_h,  C,            (long long) C * C,
                        &beta_zero_h,
                        W_h,  GDN_CHUNK_SK, (long long) C * GDN_CHUNK_SK,
                        b_grp));

                if (!use_direct_f16) {
                    launch_gdn_f16_to_f32(U_h, U_buf, (int64_t) b_grp * C * S_v,          stream);
                    launch_gdn_f16_to_f32(W_h, W_buf, (int64_t) b_grp * C * GDN_CHUNK_SK, stream);
                }
            }
#endif
        }

        // Inter-chunk state loop (FP32 state/Q/K; half W_h/U_h when DIRECT_F16): U -> U_new in-place, Bv_buf reused as O_inter, s_in -> state_d.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (use_direct_f16) {
            const ggml_cuda_kernel_launch_params state_params(
                    dim3((unsigned int) (S_v / 4), (unsigned int) H, (unsigned int) n_seqs), dim3(128, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(gdn_chunk_state_loop_tiled_f32<C, S_v, R3, true>, state_params,
                    W_h, Qd_buf, Kd_buf, g_end_buf, U_h, Bv_buf, s_in, state_d, H, c0, nc);
        } else
#endif
        if (ggml_cuda_gdn_chunk_tiled_state_enabled()) {
            bool launched_sm56 = false;
            if constexpr (S_v == 64) {
                if (ggml_cuda_gdn_state_sm56_enabled() && (H * n_seqs == 4)) {
                    const ggml_cuda_kernel_launch_params state_params(
                            dim3(14, (unsigned int) H, (unsigned int) n_seqs), dim3(128, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(gdn_chunk_state_loop_tiled_sm56_f32<C, S_v, R3>, state_params,
                            W_buf, Qd_buf, Kd_buf, g_end_buf, U_buf, Bv_buf, s_in, state_d, H, c0, nc);
                    launched_sm56 = true;
                }
            }
            if (!launched_sm56) {
                const int vblk_env = ggml_cuda_gdn_state_vblk();
                const bool use_vblk2 = (S_v % 2 == 0) && (vblk_env == 2 || (vblk_env == 0 && (H * n_seqs * (S_v / 4) < 112)));
                if (use_vblk2) {
                    const ggml_cuda_kernel_launch_params state_params(
                            dim3((unsigned int) (S_v / 2), (unsigned int) H, (unsigned int) n_seqs), dim3(128, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(gdn_chunk_state_loop_tiled_f32<C, S_v, R3, false, 2>, state_params,
                            W_buf, Qd_buf, Kd_buf, g_end_buf, U_buf, Bv_buf, s_in, state_d, H, c0, nc);
                } else if (ggml_cuda_gdn_state_vblk4_reg_enabled() && (S_v % 4 == 0)) {
                    const ggml_cuda_kernel_launch_params state_params(
                            dim3((unsigned int) (S_v / 4), (unsigned int) H, (unsigned int) n_seqs), dim3(128, 1, 1), 0, stream);
                    const bool b11_aligned = (((reinterpret_cast<uintptr_t>(W_buf) |
                                                reinterpret_cast<uintptr_t>(Qd_buf) |
                                                reinterpret_cast<uintptr_t>(Kd_buf) |
                                                reinterpret_cast<uintptr_t>(s_in) |
                                                reinterpret_cast<uintptr_t>(state_d)) & 15u) == 0u);
                    if (ggml_cuda_gdn_b11_opt_enabled() && b11_aligned) {
                        ggml_cuda_kernel_launch(gdn_chunk_state_loop_tiled_v4_reg_f32<C, S_v, R3, true>, state_params,
                                W_buf, Qd_buf, Kd_buf, g_end_buf, U_buf, Bv_buf, s_in, state_d, H, c0, nc);
                    } else {
                        ggml_cuda_kernel_launch(gdn_chunk_state_loop_tiled_v4_reg_f32<C, S_v, R3, false>, state_params,
                                W_buf, Qd_buf, Kd_buf, g_end_buf, U_buf, Bv_buf, s_in, state_d, H, c0, nc);
                    }
                } else {
                    const ggml_cuda_kernel_launch_params state_params(
                            dim3((unsigned int) (S_v / 4), (unsigned int) H, (unsigned int) n_seqs), dim3(128, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(gdn_chunk_state_loop_tiled_f32<C, S_v, R3, false, 4>, state_params,
                            W_buf, Qd_buf, Kd_buf, g_end_buf, U_buf, Bv_buf, s_in, state_d, H, c0, nc);
                }
            }
        } else {
            const ggml_cuda_kernel_launch_params state_params(
                    dim3((unsigned int) (S_v / 4), (unsigned int) H, (unsigned int) n_seqs), dim3(32, 4, 1), 0, stream);
            ggml_cuda_kernel_launch(gdn_chunk_state_loop_f32<C, S_v, R3>, state_params,
                    W_buf, Qd_buf, Kd_buf, g_end_buf, U_buf, Bv_buf, s_in, state_d, H, c0, nc);
        }

        const ggml_cuda_kernel_launch_params store_params(
                dim3((unsigned int) nc, (unsigned int) H, (unsigned int) n_seqs), dim3(256, 1, 1), 0, stream);
        if constexpr (R3) {
            if (use_fuse_o_intra) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if (use_direct_f16) {
                    ggml_cuda_kernel_launch(gdn_chunk_store_out_fused_f32<C, S_v, R3, true>, store_params,
                            Bv_buf, P_h, U_h, dst_d, H, n_tokens, c0, nc, scale);
                } else
#endif
                {
                    ggml_cuda_kernel_launch(gdn_chunk_store_out_fused_f32<C, S_v, R3, false>, store_params,
                            Bv_buf, P_buf, U_buf, dst_d, H, n_tokens, c0, nc, scale);
                }
                continue;
            }
        }
        if (!use_fp16_gemm) {
            // O = O_inter + P @ U_new  (col-major: O^T += U_new^T @ P^T)
            CUBLAS_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    S_v, Q_ROWS, C,
                    &alpha_one,
                    U_buf,  S_v, (long long) C * S_v,
                    P_buf,  C,   (long long) Q_ROWS * C,
                    &beta_one,
                    Bv_buf, S_v, (long long) Q_ROWS * S_v,
                    b_grp));

            ggml_cuda_kernel_launch(gdn_chunk_store_out_f32<C, S_v, R3, false>, store_params,
                    Bv_buf, nullptr, dst_d, H, n_tokens, c0, nc, scale);
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        else {
            const half alpha_one_h = __float2half(1.0f);
            const half beta_zero_h = __float2half(0.0f);
            // Reuse Bv_h for O_intra_h (Q_ROWS <= C); reuse M_h for P_h when !use_direct_f16.
            if (!use_direct_f16) {
                launch_gdn_f32_to_f16(U_buf, U_h, (int64_t) b_grp * C * S_v,    stream);
                launch_gdn_f32_to_f16(P_buf, P_h, (int64_t) b_grp * Q_ROWS * C, stream);
            }

            // O_intra = P @ U_new  (col-major: O_intra^T = U_new^T @ P^T), beta=0; add FP32 O_inter in store kernel.
            CUBLAS_CHECK(cublasHgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    S_v, Q_ROWS, C,
                    &alpha_one_h,
                    U_h,  S_v, (long long) C * S_v,
                    P_h,  C,   (long long) Q_ROWS * C,
                    &beta_zero_h,
                    Bv_h, S_v, (long long) Q_ROWS * S_v,
                    b_grp));

            ggml_cuda_kernel_launch(gdn_chunk_store_out_f32<C, S_v, R3, true>, store_params,
                    Bv_buf, Bv_h, dst_d, H, n_tokens, c0, nc, scale);
        }
#endif
    }

    if (tail > 0) {
        GGML_ASSERT(n_seqs == 1);
        launch_gated_delta_net<float, false, false, false>(
                q_d + n_full * sq2,
                k_d + n_full * sq2,
                v_d + n_full * sv2,
                g_d + n_full * sb2,
                b_d + n_full * sb2,
                state_d,
                dst_d + n_full * H * S_v,
                state_d,
                GDN_CHUNK_SK, S_v, H, tail, 1,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, state_slot_stride, K, rep,
                nullptr, nullptr, nullptr, nullptr, 0, nullptr, stream);
    }
}

template <int S_v, bool R3 = false>
static void launch_gated_delta_net_chunk_sm60(
        ggml_backend_cuda_context & ctx,
        int chunk_c,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep,
        cudaStream_t stream) {
    if (chunk_c == 64) {
        launch_gated_delta_net_chunk_sm60_t<64, S_v, R3>(ctx, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, state_slot_stride, K, rep, stream);
    } else {
        launch_gated_delta_net_chunk_sm60_t<32, S_v, R3>(ctx, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, state_slot_stride, K, rep, stream);
    }
}

template <typename T, bool KDA, bool keep_rs_t, bool replay>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_k,   int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep,
        const float * beta_pre_d, float * beta_sig_d,
        const float * s_base_d, const int32_t * s_rows_d, int64_t s_row_stride, float * s_gather_dst_d,
        cudaStream_t stream,
        bool prologue, bool r3, const ggml_cuda_gdn_post_norm * post,
        ggml_backend_cuda_context * ctx_a16) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    static const int cols_env = getenv("GGML_CUDA_GDN_COLS") != nullptr ? atoi(getenv("GGML_CUDA_GDN_COLS")) : 0;
    const int cc  = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool use_cpw1 = !KDA && !keep_rs_t && S_k == 128 && S_v == 64 && H <= 6 &&
                          GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A;
    int cols_per_warp = use_cpw1 ? 1 : gdn_cols_per_warp;
    if (!use_cpw1 && !KDA && !keep_rs_t && std::is_same_v<T, float> && S_v == 128) {
        if (cols_env == 1 || cols_env == 2 || cols_env == 4) {
            cols_per_warp = cols_env;
        } else if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA && n_tokens <= 8) {
            cols_per_warp = 2;
        }
    }
    int num_warps = use_cpw1 ? gdn_cpw1_num_warps() : 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_k ? warp_size : S_k, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);
    const ggml_cuda_gdn_post_norm post_val = post ? *post : ggml_cuda_gdn_post_norm{};
    const bool has_post = post != nullptr && post->dst != nullptr;
    ggml_cuda_a16_dst    a16_out = {};
    ggml_cuda_fn_act_dst fn_out  = {};

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_k == 128 && S_v == 128);
            if (cols_per_warp == 1) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, false, false, replay, 1, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
            } else if (cols_per_warp == 2) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, false, false, replay, 2, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
            }
            return;
        }
    }
    GGML_ASSERT(!prologue);
    if (S_k == S_v) {
        GGML_ASSERT(!has_post);
        switch (S_v) {
            case 16:
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, 16, KDA, keep_rs_t, replay>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                break;
            case 32:
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, 32, KDA, keep_rs_t, replay>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                break;
            case 64:
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, 64, KDA, keep_rs_t, replay>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                break;
            case 128:
                if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
                    if (cols_per_warp == 1) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, false, false, replay, 1>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                            beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                    } else if (cols_per_warp == 2) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, false, false, replay, 2>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                            beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, false, false, replay, gdn_cols_per_warp>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                            beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                    }
                } else {
                    ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 128, KDA, keep_rs_t, replay>, launch_params,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out,
                        beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                }
                break;
            default:
                GGML_ABORT("unsupported square gated_delta_net S_v=%lld", (long long) S_v);
        }
        return;
    }
    if constexpr (!KDA) {
        if (S_k == 128 && S_v == 64) {
            if constexpr (!keep_rs_t && std::is_same_v<T, float>) {
                auto launch_rect_post = [&](auto post_tag) {
                    constexpr bool HAS_POST = decltype(post_tag)::value;
                    if constexpr (HAS_POST) {
                        if (ctx_a16 != nullptr && n_seqs == 1 && post_val.r > 0 &&
                                (n_tokens % post_val.r == 0) && warp_size == 32 &&
                                post_val.dst_s1 >= H * S_v) {
                            const int64_t n_tout = n_tokens / post_val.r;
                            if (n_tout >= 1 && n_tout <= 8) {
                                if (ggml_cuda_fn_act_producer_fuse_enabled()) {
                                    ggml_cuda_fn_act_try_reserve(
                                            *ctx_a16, nullptr, post_val.dst, H * S_v, n_tout,
                                            post_val.dst_s1, fn_out.X, fn_out.xs);
                                } else {
                                    ggml_cuda_a16_cache_try_reserve(
                                            *ctx_a16, nullptr, post_val.dst, H * S_v, n_tout,
                                            post_val.dst_s1, a16_out.aq, a16_out.ads);
                                }
                            }
                        }
                    }
                    if (r3) {
                        if constexpr (!HAS_POST) {
                            if (!prologue && n_tokens >= 96 && (n_tokens % 3 == 0) && ggml_cuda_gdn_r3_tiled_enabled() &&
                                    GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A) {
                                const ggml_cuda_kernel_launch_params tiled_params(
                                        dim3((unsigned int) H, (unsigned int) n_seqs, (unsigned int) (S_v / 4)),
                                        dim3(32, 4, 1), 0, stream);
                                ggml_cuda_kernel_launch(gated_delta_net_r3_tiled_f32<replay>, tiled_params,
                                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep);
                                return;
                            }
                        }
                        if (use_cpw1) {
                            if (ggml_cuda_gdn_b11_opt_enabled()) {
                                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, false, replay, 1, false, true, true, HAS_POST>, launch_params,
                                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                            } else {
                                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, false, replay, 1, false, true, false, HAS_POST, HAS_POST ? 3 : 0>, launch_params,
                                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                            }
                            return;
                        }
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, false, replay, gdn_cols_per_warp, false, true, false, HAS_POST, HAS_POST ? 3 : 0>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                        return;
                    }
                    if (use_cpw1) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, false, replay, 1, false, false, false, HAS_POST, HAS_POST ? 3 : 0>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                        return;
                    }
                    ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, false, replay, gdn_cols_per_warp, false, false, false, HAS_POST, HAS_POST ? 3 : 0>, launch_params,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                };
                if (has_post) {
                    launch_rect_post(std::true_type{});
                } else {
                    launch_rect_post(std::false_type{});
                }
                return;
            }
            GGML_ASSERT(!has_post);
            if constexpr (!keep_rs_t) {
                if (use_cpw1) {
                    ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, false, replay, 1>, launch_params,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
                    return;
                }
            }
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, 64, false, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, post_val, a16_out, beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, fn_out);
            return;
        }
    }
    GGML_ABORT("unsupported rectangular gated_delta_net S_k=%lld S_v=%lld", (long long) S_k, (long long) S_v);
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) q->ne[0]),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[0]->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    const int chunk_c = ggml_cuda_gdn_chunk_c();
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
            dst->src[0]->type == GGML_TYPE_F32 &&
            ggml_cuda_gdn_chunk_sm60_enabled() &&
            v->ne[2] >= chunk_c && (v->ne[3] == 1 || v->ne[2] % chunk_c == 0) &&
            (dst->src[6] == nullptr || ggml_get_op_params_i32(dst, 2) == 0)) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    const auto mma_runs = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = cache.data;
        return ggml_cuda_gdn_mma_supported(device, args);
    };
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  return !mma_runs(float{});
        case GGML_TYPE_BF16: return !mma_runs(nv_bfloat16{});
        default:             return false;
    }
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr,
        bool fuse_beta_sigmoid = false, const ggml_cuda_gated_delta_net_fused_gather * gather = nullptr,
        const ggml_cuda_gdn_post_norm * post = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_k      = neq0;
    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(nek0 == S_k);
    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;
    GGML_ASSERT(!kda || S_k == S_v);
    if (S_k != S_v) {
        GGML_ASSERT(ggml_cuda_gdn_rect_enabled() && "rectangular GDN disabled via GGML_CUDA_GDN_RECT=0");
    }
    GGML_ASSERT(src_state->ne[0] == S_k && src_state->ne[1] == S_v && src_state->ne[2] == H && src_state->ne[3] == n_seqs);

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const ggml_tensor * q_rows = pro ? pro->q : src_q;
    const ggml_tensor * k_rows = pro ? pro->k : src_k;
    GGML_ASSERT(q_rows->type == src_q->type && k_rows->type == src_q->type);
    const T *     q_d = (const T *) q_rows->data;
    const T *     k_d = (const T *) k_rows->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(q_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(k_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(q_rows, k_rows));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = q_rows->nb[1] / sizeof(T);
    const int64_t sq2 = q_rows->nb[2] / sizeof(T);
    const int64_t sq3 = q_rows->nb[3] / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_k);

    // When beta's sigmoid is folded in, src_beta (the SIGMOID node's dst) has not been written
    // yet, so read from its input and write the result to src_beta as well.
    const float * beta_pre_d = nullptr;
    float *       beta_sig_d = nullptr;
    if (fuse_beta_sigmoid) {
        GGML_ASSERT(src_beta->src[0] != nullptr);
        GGML_ASSERT(ggml_are_same_shape(src_beta, src_beta->src[0]));
        GGML_ASSERT(ggml_are_same_stride(src_beta, src_beta->src[0]));
        GGML_ASSERT(ggml_is_contiguous(src_beta->src[0]));
        beta_pre_d = (const float *) src_beta->src[0]->data;
        beta_sig_d = (float *) src_beta->data;
        GGML_ASSERT(beta_pre_d != nullptr && beta_sig_d != nullptr);
    }

    const float *   s_base_d       = nullptr;
    const int32_t * s_rows_d        = nullptr;
    int64_t         s_row_stride    = 0;
    float *         s_gather_dst_d  = nullptr;
    if (gather != nullptr) {
        GGML_ASSERT(gather->base != nullptr && gather->rows != nullptr && gather->row_stride > 0);
        s_base_d      = gather->base;
        s_rows_d      = gather->rows;
        s_row_stride  = gather->row_stride;
        s_gather_dst_d = gather->gather_dst;
    }

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_k, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_k * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    static const bool gdn_prefetch_en = getenv("GGML_CUDA_GDN_PREFETCH") == nullptr || atoi(getenv("GGML_CUDA_GDN_PREFETCH")) != 0;
    gdn_replay_args rep = {};
    rep.prefetch_max = gdn_prefetch_en ? 8 : 0;
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_k, S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, \
        beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(!fuse_beta_sigmoid);
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream, /*prologue =*/ true);
        }
        return;
    }

    const bool has_post_req = post != nullptr && post->dst != nullptr;
    const bool use_fused_post = std::is_same_v<T, float> && has_post_req &&
                                S_k == 128 && S_v == 64 &&
                                n_seqs == 1 && n_tokens >= 1 && n_tokens <= 32 &&
                                !kda && !keep_rs && !pro &&
                                post->r > 0 && (n_tokens % post->r == 0) &&
                                post->wg != nullptr && post->ssm_norm != nullptr &&
                                H * n_seqs <= GDN_POST_MAX_SLOTS &&
                                ggml_cuda_info().devices[ctx.device].warp_size == 32;
    auto launch_post_fallback = [&]() {
        if (has_post_req && !use_fused_post) {
            GGML_ASSERT(n_seqs == 1 && post->r > 0 && (n_tokens % post->r == 0));
            GGML_ASSERT(post->wg != nullptr && post->ssm_norm != nullptr);
            const int64_t n_tout = n_tokens / post->r;
            const ggml_cuda_kernel_launch_params fb_params(
                    dim3((unsigned int) H, (unsigned int) n_tout, 1), dim3(32, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(gdn_post_norm_fallback_f32, fb_params, dst_d, *post, H, S_v, n_tout);
        }
    };

    if constexpr (std::is_same_v<T, float>) {
        const int chunk_c = ggml_cuda_gdn_chunk_c();
        if (!kda && !keep_rs && !pro && !use_fused_post && !fuse_beta_sigmoid && gather == nullptr &&
                S_k == GDN_CHUNK_SK && (S_v == 64 || S_v == 128) &&
                n_tokens >= chunk_c && (n_seqs == 1 || n_tokens % chunk_c == 0) &&
                (!src_pend || !rep.keep) &&
                ggml_cuda_gdn_chunk_sm60_enabled()) {
            const int cc = ggml_cuda_info().devices[ctx.device].cc;
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A) {
                const float * s_in = s_d;
                if (src_pend) {
                    gdn_replay_args rep_only = rep;
                    rep_only.keep = true;
                    for (int i = 0; i < 4; ++i) {
                        rep_only.st[i] = nullptr;
                    }
                    GDN_LAUNCH_N(false, false, true, 0, rep_only);
                    s_in = state_d;
                    if (rep.st[0] != nullptr) {
                        launch_gdn_store_pend_inputs_f32(
                                k_d, v_d, g_d, b_d,
                                S_k, S_v, H, n_tokens, n_seqs,
                                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                                neqk1, rq3, rep, stream);
                    }
                }
                if (S_v == 64) {
                    const bool use_r3 = (ggml_get_op_params_i32(dst, 3) == 3) && (n_tokens % 3 == 0) && ggml_cuda_gdn_r3_enabled();
                    if (use_r3) {
                        launch_gated_delta_net_chunk_sm60<64, true>(ctx, chunk_c, q_d, k_d, v_d, g_d, b_d, s_in, dst_d, state_d,
                            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream);
                    } else {
                        launch_gated_delta_net_chunk_sm60<64, false>(ctx, chunk_c, q_d, k_d, v_d, g_d, b_d, s_in, dst_d, state_d,
                            H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream);
                    }
                } else {
                    launch_gated_delta_net_chunk_sm60<128, false>(ctx, chunk_c, q_d, k_d, v_d, g_d, b_d, s_in, dst_d, state_d,
                        H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream);
                }
                launch_post_fallback();
                return;
            }
        }
    }

    if (!fuse_beta_sigmoid && gather == nullptr && !src_pend && !use_fused_post) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            launch_post_fallback();
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr && !use_fused_post) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            launch_post_fallback();
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            const bool use_r3 = std::is_same_v<T, float> && S_k == 128 && S_v == 64 &&
                                (ggml_get_op_params_i32(dst, 3) == 3) && (n_tokens % 3 == 0) &&
                                (!use_fused_post || post->r == 3) && ggml_cuda_gdn_r3_enabled();
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream, false, use_r3,
                use_fused_post ? post : nullptr, use_fused_post ? &ctx : nullptr);
        } else {
            const bool use_r3 = std::is_same_v<T, float> && S_k == 128 && S_v == 64 &&
                                (ggml_get_op_params_i32(dst, 3) == 3) && (n_tokens % 3 == 0) &&
                                (!use_fused_post || post->r == 3) && ggml_cuda_gdn_r3_enabled();
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream, false, use_r3,
                use_fused_post ? post : nullptr, use_fused_post ? &ctx : nullptr);
        }
    }
    launch_post_fallback();

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr,
        bool fuse_beta_sigmoid = false, const ggml_cuda_gated_delta_net_fused_gather * gather = nullptr,
        const ggml_cuda_gdn_post_norm * post = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro, fuse_beta_sigmoid, gather, post);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro, fuse_beta_sigmoid, gather, post);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_fused_cache_post(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gdn_post_norm post) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, nullptr, false, nullptr, &post);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro, const ggml_cuda_gated_delta_net_fused_gather * gather) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro, false, gather);
}

void ggml_cuda_op_gated_delta_net_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache *  cache,
                                        bool                                           fuse_beta_sigmoid,
                                        const ggml_cuda_gated_delta_net_fused_gather * gather) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, nullptr, fuse_beta_sigmoid, gather);
}

// ============================================================================
// FUSED_GDN_MEGA_R3: single-launch NemoChonk decode mega-kernel (S_k=128, S_v=64, r=3, d_conv=4, 1<=T<=8)
// Fuses: [concat3] + ssm_conv_state/hist (SiLU) + gdp_prep_r3 (L2 norm q/k, g, beta) +
//        gated_delta_net_ext (optional rs_replay + direct spk/spv/spgb read + pending stores) +
//        state cache write + post-norm (silu(wg)*y -> RMSNorm(64)*ssm_norm + optional A16/FN_ACT).
// Grid: (H, 1, 16), Block: (32, 4, 1) = 128 threads (4 warps/CTA, 1 col/warp, 4 cols/CTA, 64 CTAs for H=4).
// ============================================================================

static __device__ __forceinline__ float gdn_mega_eval_conv4_silu(
        const float a, const float b, const float cv, const float d, const float4 & w) {
    float sumf = 0.0f;
    sumf += a  * w.x;
    sumf += b  * w.y;
    sumf += cv * w.z;
    sumf += d  * w.w;
    return sumf / (1.0f + expf(-sumf));
}

template <bool REPLAY, int POST_OUT_MODE>
static __global__ void __launch_bounds__(128, 3)
gated_delta_net_mega_r3_cuda(
        const ggml_cuda_gdn_mega_r3_args args,
        const ggml_cuda_a16_dst          a16_out,
        const ggml_cuda_fn_act_dst       fn_out) {
    constexpr int MAX_T = 8;
    constexpr int S_k   = 128;
    constexpr int S_v   = 64;

    const int h_idx = (int) blockIdx.x;
    const int warp  = (int) threadIdx.y; // 0..3
    const int lane  = (int) threadIdx.x; // 0..31
    const int lane4 = lane * 4;
    const int col0  = (int) blockIdx.z * 4;
    const int col   = col0 + warp;
    const int T     = (int) args.n_tokens;

    __shared__ __align__(16) float s_q[MAX_T][S_k];
    __shared__ __align__(16) float s_k[MAX_T][3][S_k];
    __shared__ float               s_v[MAX_T][3][4];
    __shared__ float               s_g[MAX_T];
    __shared__ float               s_g_log[MAX_T];
    __shared__ float               s_b[MAX_T][3];
    __shared__ int64_t             s_jc[3];

    if (warp == 0 && lane < 3) {
        s_jc[lane] = (args.conv_cols != nullptr) ? (int64_t) __ldg(args.conv_cols + lane) : (int64_t) lane;
    }
    __syncthreads();

    const int64_t jc0 = s_jc[0];
    const int64_t jc1 = s_jc[1];
    const int64_t jc2 = s_jc[2];

    // ------------------------------------------------------------------------
    // Phase 1: Conv1d + SiLU + L2-norm(q, k) + v[col0..col0+3] + alpha/beta
    // Warp 0 -> q (128 ch), Warp 1..3 -> k[0..2] (128 ch each), 4 ch/lane.
    // ------------------------------------------------------------------------
    {
        const int64_t seg_off   = (warp == 0) ? args.q_off : args.k_off[warp - 1];
        const float * x_base    = (warp == 0) ? args.x_q   : args.x_k[warp - 1];
        const int64_t x_st      = (warp == 0) ? args.x_q_st : args.x_k_st[warp - 1];
        const float   eps       = (warp == 0) ? args.eps_q   : args.eps_k;
        const float   norm_sc   = (warp == 0) ? args.q_scale : args.k_scale;
        const int64_t ch0       = seg_off + (int64_t) h_idx * S_k + lane4;

        auto load_w4 = [&](const int64_t c) -> float4 {
            const float * wp = args.conv_w + c * args.conv_w_sc;
            if (args.conv_w_sc == 4 && (reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) {
                return __ldg(reinterpret_cast<const float4 *>(wp));
            }
            return make_float4(__ldg(wp + 0), __ldg(wp + 1), __ldg(wp + 2), __ldg(wp + 3));
        };
        const float4 w0 = load_w4(ch0 + 0);
        const float4 w1 = load_w4(ch0 + 1);
        const float4 w2 = load_w4(ch0 + 2);
        const float4 w3 = load_w4(ch0 + 3);

        const bool state_f4_ok = (args.state_sc == 1) &&
                                 ((reinterpret_cast<uintptr_t>(args.conv_state) & 15u) == 0u) &&
                                 ((args.state_sj & 3) == 0) && ((ch0 & 3) == 0);
        float4 a, b, cv;
        if (state_f4_ok) {
            a  = *reinterpret_cast<const float4 *>(args.conv_state + jc0 * args.state_sj + ch0);
            b  = *reinterpret_cast<const float4 *>(args.conv_state + jc1 * args.state_sj + ch0);
            cv = *reinterpret_cast<const float4 *>(args.conv_state + jc2 * args.state_sj + ch0);
        } else {
            auto load_win = [&](const int64_t jc) -> float4 {
                const float * sp = args.conv_state + jc * args.state_sj + ch0 * args.state_sc;
                return make_float4(sp[0 * args.state_sc], sp[1 * args.state_sc],
                                   sp[2 * args.state_sc], sp[3 * args.state_sc]);
            };
            a  = load_win(jc0);
            b  = load_win(jc1);
            cv = load_win(jc2);
        }

        const float * x_h = x_base + (int64_t) h_idx * S_k + lane4;
        const bool    x_f4_ok = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u) && ((x_st & 3) == 0);

        for (int t = 0; t < T; ++t) {
            const float * xt = x_h + (int64_t) t * x_st;
            const float4  d  = x_f4_ok
                ? __ldg(reinterpret_cast<const float4 *>(xt))
                : make_float4(__ldg(xt + 0), __ldg(xt + 1), __ldg(xt + 2), __ldg(xt + 3));

            const float f0 = gdn_mega_eval_conv4_silu(a.x, b.x, cv.x, d.x, w0);
            const float f1 = gdn_mega_eval_conv4_silu(a.y, b.y, cv.y, d.y, w1);
            const float f2 = gdn_mega_eval_conv4_silu(a.z, b.z, cv.z, d.z, w2);
            const float f3 = gdn_mega_eval_conv4_silu(a.w, b.w, cv.w, d.w, w3);
            a  = b;
            b  = cv;
            cv = d;

            float sq = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
            sq = warp_reduce_sum<32>(sq);
            const float  rms = rsqrtf(sq / 128.0f + eps);
            const float4 out = make_float4((rms * f0) * norm_sc, (rms * f1) * norm_sc,
                                           (rms * f2) * norm_sc, (rms * f3) * norm_sc);
            if (warp == 0) {
                reinterpret_cast<float4 *>(s_q[t])[lane] = out;
            } else {
                reinterpret_cast<float4 *>(s_k[t][warp - 1])[lane] = out;
            }
        }
    }

    // V channels for THIS CTA's 4 columns (warp = col - col0, lane 0..2 = ri 0..2)
    // plus alpha/g (warp 0, lanes 3..3+T-1) and beta (warp 1, lanes 3..3+3*T-1).
    if (lane < 3) {
        const int     ri  = lane;
        const int64_t vc  = args.v_off[ri] + (int64_t) h_idx * S_v + col;
        const float * wp  = args.conv_w + vc * args.conv_w_sc;
        const float4  wv  = (args.conv_w_sc == 4 && (reinterpret_cast<uintptr_t>(wp) & 15u) == 0u)
            ? __ldg(reinterpret_cast<const float4 *>(wp))
            : make_float4(__ldg(wp + 0), __ldg(wp + 1), __ldg(wp + 2), __ldg(wp + 3));
        const float * vs  = args.conv_state + vc * args.state_sc;
        float         va  = vs[jc0 * args.state_sj];
        float         vb  = vs[jc1 * args.state_sj];
        float         vcv = vs[jc2 * args.state_sj];
        const float * vx  = args.x_v[ri] + (int64_t) h_idx * S_v + col;
        const int64_t vst = args.x_v_st[ri];
        for (int t = 0; t < T; ++t) {
            const float vd = __ldg(vx + (int64_t) t * vst);
            s_v[t][ri][warp] = gdn_mega_eval_conv4_silu(va, vb, vcv, vd, wv);
            va  = vb;
            vb  = vcv;
            vcv = vd;
        }
    } else if (warp == 0 && lane < 3 + T) {
        const int   t  = lane - 3;
        const float av = __ldg(args.alpha_mm + (int64_t) t * args.alpha_s1 + h_idx) + __ldg(args.dt_b + h_idx);
        const float sp = (av > 20.0f) ? av : log1pf(expf(av));
        float       gv = sp * __ldg(args.ssm_a + h_idx);
        if (args.has_clamp) {
            gv = fminf(fmaxf(gv, args.clamp_min), args.clamp_max);
        }
        s_g_log[t] = gv;
        s_g[t]     = (gv == 0.0f) ? 1.0f : expf(gv);
    } else if (warp == 1 && lane < 3 + 3 * T) {
        const int   idx = lane - 3;
        const int   t   = idx / 3;
        const int   ri  = idx - t * 3;
        const float bv  = __ldg(args.beta_mm + (int64_t) t * args.beta_s1 + args.b_off[ri] + h_idx);
        s_b[t][ri] = 1.0f / (1.0f + expf(-bv));
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 2: GDN State Load + Optional Replay + R3 Recurrence + State Store
    // ------------------------------------------------------------------------
    const int64_t state_col_off = ((int64_t) h_idx * S_v + col) * S_k + lane4;
    float4 s4 = *reinterpret_cast<const float4 *>(args.gdn_state_in + state_col_off);

    if constexpr (REPLAY) {
        const int n_r = __ldg(args.n_rep);
        if (n_r > 0) {
            const float * pk_base = (args.rep_rows[0] != nullptr)
                ? (args.rep_src[0] + (int64_t) __ldg(args.rep_rows[0]) * args.rep_src_s1[0])
                : args.rep_pk;
            const float * pv_base = (args.rep_rows[1] != nullptr)
                ? (args.rep_src[1] + (int64_t) __ldg(args.rep_rows[1]) * args.rep_src_s1[1])
                : args.rep_pv;
            const float * pg_base = (args.rep_rows[2] != nullptr)
                ? (args.rep_src[2] + (int64_t) __ldg(args.rep_rows[2]) * args.rep_src_s1[2])
                : args.rep_pgb;

            const float * pk  = pk_base + (int64_t) h_idx * args.rep_sk1 + lane4;
            const float * pv  = pv_base + (int64_t) h_idx * args.rep_sv1 + col;
            const float * pgb = pg_base + (int64_t) h_idx * args.rep_sg1;
            const float * pb  = pgb + (int64_t) args.n_pend * args.rep_sg2;

            // Plain global loads (L2-cached) keep direct spk/spv/spgb reads strictly PTX-compliant.
            float4 k4_cur = *reinterpret_cast<const float4 *>(pk);
            float  v_cur  = *pv;
            float  g_cur  = *pgb;
            float  b_cur  = *pb;
            for (int t = 0; t < n_r; ++t) {
                float4 k4_nxt = {};
                float  v_nxt = 0.0f, g_nxt = 0.0f, b_nxt = 0.0f;
                if (t + 1 < n_r) {
                    k4_nxt = *reinterpret_cast<const float4 *>(pk + (int64_t) (t + 1) * args.rep_sk2);
                    v_nxt  = pv[(int64_t) (t + 1) * args.rep_sv2];
                    g_nxt  = pgb[(int64_t) (t + 1) * args.rep_sg2];
                    b_nxt  = pb[(int64_t) (t + 1) * args.rep_sg2];
                }
                const float kv_shard = s4.x * k4_cur.x + s4.y * k4_cur.y + s4.z * k4_cur.z + s4.w * k4_cur.w;
                const float kv_col   = warp_reduce_sum<32>(kv_shard);
                if (g_cur == 0.0f) {
                    const float delta = (v_cur - kv_col) * b_cur;
                    s4.x = fmaf(k4_cur.x, delta, s4.x);
                    s4.y = fmaf(k4_cur.y, delta, s4.y);
                    s4.z = fmaf(k4_cur.z, delta, s4.z);
                    s4.w = fmaf(k4_cur.w, delta, s4.w);
                } else {
                    const float g_val = expf(g_cur);
                    const float delta = (v_cur - g_val * kv_col) * b_cur;
                    s4.x = g_val * s4.x + k4_cur.x * delta;
                    s4.y = g_val * s4.y + k4_cur.y * delta;
                    s4.z = g_val * s4.z + k4_cur.z * delta;
                    s4.w = g_val * s4.w + k4_cur.w * delta;
                }
                if (t + 1 < n_r) {
                    k4_cur = k4_nxt;
                    v_cur  = v_nxt;
                    g_cur  = g_nxt;
                    b_cur  = b_nxt;
                }
            }
        }
        if (args.keep) {
            *reinterpret_cast<float4 *>(args.gdn_state_out + state_col_off) = s4;
        }
    }

    const float * post_wg_col  = args.post.wg  + (int64_t) h_idx * S_v + col;
    float *       post_dst_col = args.post.dst + (int64_t) h_idx * S_v + col;

    for (int t = 0; t < T; ++t) {
        const float g0_val = s_g[t];
        // sr == 0
        {
            const float4 k0        = reinterpret_cast<const float4 *>(s_k[t][0])[lane];
            const float  v0        = s_v[t][0][warp];
            const float  b0        = s_b[t][0];
            const float  kv_col    = warp_reduce_sum<32>(s4.x * k0.x + s4.y * k0.y + s4.z * k0.z + s4.w * k0.w);
            const float  delta_col = (v0 - g0_val * kv_col) * b0;
            s4.x = g0_val * s4.x + k0.x * delta_col;
            s4.y = g0_val * s4.y + k0.y * delta_col;
            s4.z = g0_val * s4.z + k0.z * delta_col;
            s4.w = g0_val * s4.w + k0.w * delta_col;
        }
        // sr == 1
        {
            const float4 k1        = reinterpret_cast<const float4 *>(s_k[t][1])[lane];
            const float  v1        = s_v[t][1][warp];
            const float  b1        = s_b[t][1];
            const float  kv_col    = warp_reduce_sum<32>(s4.x * k1.x + s4.y * k1.y + s4.z * k1.z + s4.w * k1.w);
            const float  delta_col = (v1 - kv_col) * b1;
            s4.x = fmaf(k1.x, delta_col, s4.x);
            s4.y = fmaf(k1.y, delta_col, s4.y);
            s4.z = fmaf(k1.z, delta_col, s4.z);
            s4.w = fmaf(k1.w, delta_col, s4.w);
        }
        // sr == 2
        {
            const float4 k2        = reinterpret_cast<const float4 *>(s_k[t][2])[lane];
            const float4 q2        = reinterpret_cast<const float4 *>(s_q[t])[lane];
            const float  v2        = s_v[t][2][warp];
            const float  b2        = s_b[t][2];
            const float  kv_col    = warp_reduce_sum<32>(s4.x * k2.x + s4.y * k2.y + s4.z * k2.z + s4.w * k2.w);
            const float  delta_col = (v2 - kv_col) * b2;
            s4.x = fmaf(k2.x, delta_col, s4.x);
            s4.y = fmaf(k2.y, delta_col, s4.y);
            s4.z = fmaf(k2.z, delta_col, s4.z);
            s4.w = fmaf(k2.w, delta_col, s4.w);
            const float attn_partial = s4.x * q2.x + s4.y * q2.y + s4.z * q2.z + s4.w * q2.w;
            const float attn_col     = warp_reduce_sum<32, true>(attn_partial);
            if (lane == 0) {
                const float g_v = __ldg(post_wg_col + (int64_t) t * args.post.wg_s1);
                post_dst_col[(int64_t) t * args.post.dst_s1] = (attn_col * args.gdn_scale) * (g_v / (1.0f + expf(-g_v)));
            }
        }
        // Disjoint per-(h_idx, col) v pending store: safe immediately after this warp's replay loop.
        if constexpr (REPLAY) {
            if (args.rep_st[1] != nullptr && lane == 0) {
                float * st1_base = args.rep_st[1] + (int64_t) h_idx * S_v + col;
                st1_base[(int64_t) (t * 3 + 0) * args.rep_st2[1]] = s_v[t][0][warp];
                st1_base[(int64_t) (t * 3 + 1) * args.rep_st2[1]] = s_v[t][1][warp];
                st1_base[(int64_t) (t * 3 + 2) * args.rep_st2[1]] = s_v[t][2][warp];
            }
        }
    }

    if constexpr (REPLAY) {
        if (!args.keep) {
            *reinterpret_cast<float4 *>(args.gdn_state_out + state_col_off) = s4;
        }
    } else {
        *reinterpret_cast<float4 *>(args.gdn_state_out + state_col_off) = s4;
    }

    // ------------------------------------------------------------------------
    // Phase 3: Cross-CTA fence + post_norm + A16/FN_ACT + (last CTA only)
    //          pending k/g/b stores & full 704-channel conv_state store.
    // ------------------------------------------------------------------------
    const bool is_last = gdn_post_finish<POST_OUT_MODE>(
            args.post, a16_out, fn_out, h_idx, 0, (int) args.H, T, lane);
    if (!is_last) {
        return;
    }

    // Job 3B: pending replay stores st[0] (k), st[2] (g), st[3] (beta) from SMEM.
    // All 16 CTAs for head h_idx have completed replay reads before g_gdn_post_cnt reached gridDim.z - 1.
    if constexpr (REPLAY) {
        if (args.rep_st[0] != nullptr) {
            const int n_steps = T * 3;
            float * st0_h = args.rep_st[0] + (int64_t) h_idx * S_k + lane4;
            float * st2_h = args.rep_st[2] + (int64_t) h_idx;
            float * st3_h = args.rep_st[3] + (int64_t) h_idx;
            for (int idx = warp; idx < n_steps; idx += 4) {
                const int t  = idx / 3;
                const int ri = idx - t * 3;
                *reinterpret_cast<float4 *>(st0_h + (int64_t) idx * args.rep_st2[0]) =
                    reinterpret_cast<const float4 *>(s_k[t][ri])[lane];
                if (lane == 0) {
                    st2_h[(int64_t) idx * args.rep_st2[2]] = (ri == 0) ? s_g_log[t] : 0.0f;
                    st3_h[(int64_t) idx * args.rep_st2[3]] = s_b[t][ri];
                }
            }
        }
    }

    // Job 3C: update conv_store for all 704 channels of head h_idx (in-place safe: load win before store).
    const int64_t n_dst = args.conv_n_dst;
    const int64_t first = 3 + (int64_t) T - n_dst;

    // Pass 1: 512 Q+K channels (4 warps x 32 lanes x 4 channels = 512 channels)
    {
        const int64_t seg_off = (warp == 0) ? args.q_off : args.k_off[warp - 1];
        const float * x_base  = (warp == 0) ? args.x_q   : args.x_k[warp - 1];
        const int64_t x_st    = (warp == 0) ? args.x_q_st : args.x_k_st[warp - 1];
        const int64_t ch0     = seg_off + (int64_t) h_idx * S_k + lane4;
        const float * x_h     = x_base + (int64_t) h_idx * S_k + lane4;

        const bool st_rd_f4 = (args.state_sc == 1) &&
                              ((reinterpret_cast<uintptr_t>(args.conv_state) & 15u) == 0u) &&
                              ((args.state_sj & 3) == 0) && ((ch0 & 3) == 0);
        const bool st_wr_f4 = (args.store_sc == 1) &&
                              ((reinterpret_cast<uintptr_t>(args.conv_store) & 15u) == 0u) &&
                              ((args.store_sj & 3) == 0) && ((ch0 & 3) == 0);
        const bool x_f4_ok  = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u) && ((x_st & 3) == 0);

        float4 win0 = {}, win1 = {}, win2 = {};
        if (first < 3) {
            auto load_w = [&](const int64_t jc) -> float4 {
                if (st_rd_f4) {
                    return *reinterpret_cast<const float4 *>(args.conv_state + jc * args.state_sj + ch0);
                }
                const float * sp = args.conv_state + jc * args.state_sj + ch0 * args.state_sc;
                return make_float4(sp[0 * args.state_sc], sp[1 * args.state_sc],
                                   sp[2 * args.state_sc], sp[3 * args.state_sc]);
            };
            if (first <= 0) win0 = load_w(jc0);
            if (first <= 1) win1 = load_w(jc1);
            win2 = load_w(jc2);
        }

        for (int64_t k = 0; k < n_dst; ++k) {
            const int64_t idx = first + k;
            float4 val;
            if (idx < 3) {
                val = (idx == 0) ? win0 : (idx == 1 ? win1 : win2);
            } else {
                const float * xp = x_h + (idx - 3) * x_st;
                val = x_f4_ok
                    ? __ldg(reinterpret_cast<const float4 *>(xp))
                    : make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
            }
            if (st_wr_f4) {
                *reinterpret_cast<float4 *>(args.conv_store + k * args.store_sj + ch0) = val;
            } else {
                float * dp = args.conv_store + k * args.store_sj + ch0 * args.store_sc;
                dp[0 * args.store_sc] = val.x;
                dp[1 * args.store_sc] = val.y;
                dp[2 * args.store_sc] = val.z;
                dp[3 * args.store_sc] = val.w;
            }
        }
    }

    // Pass 2: 192 V channels (warps 0..2 x 32 lanes x 2 channels = 192 channels)
    if (warp < 3) {
        const int     ri   = warp;
        const int64_t ch0  = args.v_off[ri] + (int64_t) h_idx * S_v + lane * 2;
        const float * x_h  = args.x_v[ri]   + (int64_t) h_idx * S_v + lane * 2;
        const int64_t x_st = args.x_v_st[ri];

        const bool st_rd_f2 = (args.state_sc == 1) &&
                              ((reinterpret_cast<uintptr_t>(args.conv_state) & 7u) == 0u) &&
                              ((args.state_sj & 1) == 0) && ((ch0 & 1) == 0);
        const bool st_wr_f2 = (args.store_sc == 1) &&
                              ((reinterpret_cast<uintptr_t>(args.conv_store) & 7u) == 0u) &&
                              ((args.store_sj & 1) == 0) && ((ch0 & 1) == 0);
        const bool x_f2_ok  = ((reinterpret_cast<uintptr_t>(x_h) & 7u) == 0u) && ((x_st & 1) == 0);

        float2 win0 = {}, win1 = {}, win2 = {};
        if (first < 3) {
            auto load_w2 = [&](const int64_t jc) -> float2 {
                if (st_rd_f2) {
                    return *reinterpret_cast<const float2 *>(args.conv_state + jc * args.state_sj + ch0);
                }
                const float * sp = args.conv_state + jc * args.state_sj + ch0 * args.state_sc;
                return make_float2(sp[0 * args.state_sc], sp[1 * args.state_sc]);
            };
            if (first <= 0) win0 = load_w2(jc0);
            if (first <= 1) win1 = load_w2(jc1);
            win2 = load_w2(jc2);
        }

        for (int64_t k = 0; k < n_dst; ++k) {
            const int64_t idx = first + k;
            float2 val;
            if (idx < 3) {
                val = (idx == 0) ? win0 : (idx == 1 ? win1 : win2);
            } else {
                const float * xp = x_h + (idx - 3) * x_st;
                val = x_f2_ok
                    ? __ldg(reinterpret_cast<const float2 *>(xp))
                    : make_float2(__ldg(xp + 0), __ldg(xp + 1));
            }
            if (st_wr_f2) {
                *reinterpret_cast<float2 *>(args.conv_store + k * args.store_sj + ch0) = val;
            } else {
                float * dp = args.conv_store + k * args.store_sj + ch0 * args.store_sc;
                dp[0 * args.store_sc] = val.x;
                dp[1 * args.store_sc] = val.y;
            }
        }
    }
}

void ggml_cuda_op_gdn_mega_r3(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_gdn_mega_r3_args & args) {
    GGML_ASSERT(args.H >= 1 && args.H <= GDN_POST_MAX_SLOTS);
    GGML_ASSERT(args.n_tokens >= 1 && args.n_tokens <= 8);
    GGML_ASSERT(args.conv_n_dst >= 1 && args.conv_n_dst <= 3 + args.n_tokens);
    GGML_ASSERT(args.post.dst != nullptr && args.post.wg != nullptr && args.post.ssm_norm != nullptr);
    GGML_ASSERT(((reinterpret_cast<uintptr_t>(args.gdn_state_in) |
                  reinterpret_cast<uintptr_t>(args.gdn_state_out)) & 15u) == 0u);
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].warp_size == 32);

    ggml_cuda_a16_dst    a16_out = {};
    ggml_cuda_fn_act_dst fn_out  = {};
    if (args.post.dst_s1 >= args.H * 64) {
        if (ggml_cuda_fn_act_producer_fuse_enabled()) {
            ggml_cuda_fn_act_try_reserve(
                    ctx, nullptr, args.post.dst, args.H * 64, args.n_tokens,
                    args.post.dst_s1, fn_out.X, fn_out.xs);
        } else {
            ggml_cuda_a16_cache_try_reserve(
                    ctx, nullptr, args.post.dst, args.H * 64, args.n_tokens,
                    args.post.dst_s1, a16_out.aq, a16_out.ads);
        }
    }

    const dim3 grid_dims((unsigned int) args.H, 1u, 16u);
    const dim3 block_dims(32u, 4u, 1u);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto launch_mode = [&](auto replay_tag) {
        constexpr bool REPLAY = decltype(replay_tag)::value;
        if (fn_out.X != nullptr) {
            ggml_cuda_kernel_launch(gated_delta_net_mega_r3_cuda<REPLAY, 2>, launch_params, args, a16_out, fn_out);
        } else if (a16_out.aq != nullptr) {
            ggml_cuda_kernel_launch(gated_delta_net_mega_r3_cuda<REPLAY, 1>, launch_params, args, a16_out, fn_out);
        } else {
            ggml_cuda_kernel_launch(gated_delta_net_mega_r3_cuda<REPLAY, 0>, launch_params, args, a16_out, fn_out);
        }
    };

    if (args.has_replay) {
        launch_mode(std::true_type{});
    } else {
        launch_mode(std::false_type{});
    }
}
