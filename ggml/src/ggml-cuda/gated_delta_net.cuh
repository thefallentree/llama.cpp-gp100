#include "common-context.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Description of a folded-in SSM state GET_ROWS: read row rows[seq] straight out of base, and write
// the same values to gather_dst so the folded GET_ROWS node is preserved.
struct ggml_cuda_gated_delta_net_fused_gather {
    const float *   base       = nullptr; // the GET_ROWS input (the state cache)
    const int32_t * rows       = nullptr; // row indices (n_seqs of them)
    int64_t         row_stride = 0;       // floats per cache row
    float *         gather_dst = nullptr; // dst of the folded GET_ROWS node
};

// Variant with beta = sigmoid(x) folded into the prologue.  cache behaves as before (nullptr
// disables it).  With fuse_beta_sigmoid the kernel reads dst->src[4]->src[0], applies sigmoid,
// and also writes the result to dst->src[4]->data, so the folded node is preserved.
void ggml_cuda_op_gated_delta_net_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache *  cache,
                                        bool                                           fuse_beta_sigmoid,
                                        const ggml_cuda_gated_delta_net_fused_gather * gather = nullptr);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const ggml_tensor * q;        // the raw rows, of the type of the q of the gdn
    const ggml_tensor * k;
    float               eps;      // of the rms_norm
    float               qk_scale; // of the scale after it
    const float *       beta;
    int64_t             sb1, sb2, sb3;
    const float *       alpha;
    const float *       dt;       // [H]
    const float *       a;        // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// fused-kernel NemoChonk post-norm epilogue: u = y * silu(wg), rms_norm(u, eps) * ssm_norm -> dst
struct ggml_cuda_gdn_post_norm {
    const float * wg       = nullptr; // [H*S_v, T]
    int64_t       wg_s1    = 0;       // token stride in elements
    const float * ssm_norm = nullptr; // [H*S_v] or [S_v]
    int64_t       norm_sh  = 0;       // head stride in elements (S_v if ne0 == H*S_v else 0)
    float *       dst      = nullptr; // [H*S_v, T] output
    int64_t       dst_s1   = 0;       // token stride in elements
    float         eps      = 1e-6f;
    int           r        = 3;       // takes step t % r == r - 1
};

bool ggml_cuda_gdn_post_norm_enabled();

void ggml_cuda_op_gated_delta_net_fused_cache_post(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gdn_post_norm post);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro,
                                           const ggml_cuda_gated_delta_net_fused_gather * gather = nullptr);

// Fused NemoChonk decode mega-kernel (FUSED_GDN_MEGA_R3):
//   [concat3] + ssm_conv_state/hist (d_conv=4, SiLU) + gdp_prep_r3 (L2 norm q/k, g, beta) +
//   gated_delta_net_ext (S_k=128, S_v=64, r=3, optional rs_replay + direct spk/spv/spgb read + pending stores) +
//   state cache write + post-norm (silu(wg) * y -> RMSNorm(64) * ssm_norm -> dst + optional A16/FN_ACT)
// Supports n_seqs == 1, 1 <= n_tokens <= 8 (n_tokens_gdn == 3 * n_tokens), d_conv == 4, S_k == 128, S_v == 64, r == 3.
struct ggml_cuda_gdn_mega_r3_args {
    // 1) Conv1d + history state (d_conv = 4, n_conv = 3)
    const float *   conv_state;    // [C, n_hist] (state_sc=1, state_sj=C) or [3, C] (state_sc=3, state_sj=1)
    int64_t         state_sc;      // channel stride in floats
    int64_t         state_sj;      // column stride in floats
    const int32_t * conv_cols;     // [3] window column indices (rs_replay), or nullptr (cols 0,1,2)
    float *         conv_store;    // destination for updated conv_state (may alias conv_state)
    int64_t         store_sc;      // channel stride in floats
    int64_t         store_sj;      // column stride in floats
    int64_t         conv_n_dst;    // number of trailing columns to store (1 .. 3 + n_tokens)
    const float *   conv_w;        // [4, C] conv1d weights
    int64_t         conv_w_sc;     // channel stride in floats (typically 4)

    // Pre-resolved per-segment pointers for [q, k0, k1, k2, v0, v1, v2] (from concat3 segs or flat x):
    //   q     channels for head h: x_q     + t * x_q_st     + h * 128 + [0..127], conv channel base = q_off     + h * 128
    //   k[ri] channels for head h: x_k[ri] + t * x_k_st[ri] + h * 128 + [0..127], conv channel base = k_off[ri] + h * 128
    //   v[ri] channels for head h: x_v[ri] + t * x_v_st[ri] + h * 64  + [0..63],  conv channel base = v_off[ri] + h * 64
    const float *   x_q;
    int64_t         x_q_st;
    const float *   x_k[3];
    int64_t         x_k_st[3];
    const float *   x_v[3];
    int64_t         x_v_st[3];
    int64_t         q_off;
    int64_t         k_off[3];
    int64_t         v_off[3];

    // 2) GDP prep r=3 (L2 norm q/k, alpha/dt/a gate, beta sigmoid)
    const float *   beta_mm;       // [3*H, T]
    int64_t         beta_s1;
    int64_t         b_off[3];      // element offsets in beta_mm for ri=0,1,2
    const float *   alpha_mm;      // [H, T]
    int64_t         alpha_s1;
    const float *   dt_b;          // [H]
    const float *   ssm_a;         // [H]
    float           eps_q;
    float           q_scale;
    float           eps_k;
    float           k_scale;
    int             has_clamp;
    float           clamp_min;
    float           clamp_max;

    // 3) GDN state & optional rs_replay
    const float *   gdn_state_in;  // [128, 64, H] (16B aligned)
    float *         gdn_state_out; // [128, 64, H] (16B aligned, may alias gdn_state_in)
    float           gdn_scale;     // 1.0f / sqrtf(128.0f)
    int             has_replay;
    int             n_pend;        // pending capacity in steps ((n_rs_seq + 1) * 3)
    int             keep;          // 1 -> write post-replay state, 0 -> write final state
    const int32_t * n_rep;         // [1] device scalar: pending steps to replay

    // Replay source buffers:
    // If rep_rows[k] != nullptr, reads directly from rep_src[k] + rep_rows[k][0] * rep_src_s1[k]
    // (eliminating the 3 deferred rs_replay GET_ROWS copies). Otherwise reads rep_pk/pv/pgb.
    const float *   rep_pk;
    const float *   rep_pv;
    const float *   rep_pgb;
    int64_t         rep_sk1, rep_sk2;
    int64_t         rep_sv1, rep_sv2;
    int64_t         rep_sg1, rep_sg2;
    const float *   rep_src[3];    // [0]=spk, [1]=spv, [2]=spgb (direct-read)
    const int32_t * rep_rows[3];   // device row index pointer (nullptr -> use rep_pk/pv/pgb)
    int64_t         rep_src_s1[3]; // row stride in floats of spk/spv/spgb

    // Optional pending-input stores (k, v, g, beta):
    float *         rep_st[4];     // [0]=ck (16B aligned), [1]=cv, [2]=cgb_g, [3]=cgb_b
    int64_t         rep_st2[4];    // step stride in floats

    // 4) Dimensions
    int64_t         H;             // local head count (1..32, e.g. 4 on TP=6)
    int64_t         n_tokens;      // logical decode tokens T (1..8; GDN steps = 3*T)

    // 5) Post-norm epilogue
    ggml_cuda_gdn_post_norm post;
};

bool ggml_cuda_gdn_mega_r3_enabled();

void ggml_cuda_op_gdn_mega_r3(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_gdn_mega_r3_args & args);
