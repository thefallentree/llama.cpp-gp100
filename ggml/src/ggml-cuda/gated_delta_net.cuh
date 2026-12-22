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
