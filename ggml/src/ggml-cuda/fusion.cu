#include "common-arch.cuh"
#include "common-context.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "concat.cuh"
#include "cpy.cuh"
#include "dsv4-hc.cuh"
#include "fn-engine.cuh"
#include "fn-moe-kq.cuh"
#include "fn-nemochonk.cuh"

static inline bool ggml_cuda_any_fn_planar(const ggml_tensor * t) {
    return ggml_cuda_fn_planar(t) || ggml_cuda_fn_nm_planar(t);
}
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "getrows.cuh"
#include "hc-mix.cuh"
#include "inkling2.cuh"
#include "mm.cuh"
#include "mmid-f16-sm60.cuh"
#include "mmid-mxfp4-sm60.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-host.cuh"
#include "mmvq-f16-sm60.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "shexp-fuse.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <unordered_map>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    // the generic fused kernels cannot address cold experts
    if (ggml_cuda_mmid_cold(ffn_up) || ggml_cuda_mmid_cold(ffn_gate)) {
        return false;
    }

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    if (ggml_cuda_mmid_cold(tensor)) {
        return false;
    }
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    if (ggml_cuda_mmid_cold(tensor)) {
        return false;
    }
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_any_fn_planar(src0) || ggml_cuda_pmx4_is_planar(src0)) {
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal, except sm_60 batched Q4_K/Q5_K MUL_MAT_ID (mul_mat_vec_q_moe<*, 2, true>,
    // REG 60/63 STACK 0 SHARED 0), which eliminates duplicate quantize_row_q8_1 + 2nd MMVQ + SwiGLU launches on n >= 2
    if (cc < GGML_CUDA_CC_VOLTA) {
        const bool sm60_kq_moe_ok =
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
            ggml_cuda_fn_moe_kq_enabled() &&
            tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] >= 2 && src0->ne[0] > 256 &&
            (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K);
        if (!sm60_kq_moe_ok) {
            return false;
        }
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (ggml_cuda_any_fn_planar(up->src[0]) || ggml_cuda_any_fn_planar(gate->src[0]) ||
        ggml_cuda_pmx4_is_planar(up->src[0]) || ggml_cuda_pmx4_is_planar(gate->src[0])) {
        return false;
    }
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = gdn->src[0]->ne[0] * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias,
                                          const bool          check_inputs) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || (src->op == GGML_OP_NONE && (!check_inputs || !src->buffer)) || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    std::initializer_list<enum ggml_op> add_rms_norm_mul_ops = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };

    // residual add folded into the prologue of the following norm: ADD -> RMS_NORM -> MUL.
    // The ADD result is the residual stream and is used again later, so it stays an output.
    if (is_equal(add_rms_norm_mul_ops, ops)) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx, node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * add      = cgraph->nodes[node_idx];
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 2];

        if (rms_norm->src[0] != add || (mul->src[0] != rms_norm && mul->src[1] != rms_norm)) {
            return false;
        }

        if (add->type         != GGML_TYPE_F32 || add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 ||
            rms_norm->type    != GGML_TYPE_F32 ||
            mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }

        // the kernel indexes the ADD operands like the norm input: same shape, no broadcast, contiguous
        if (!ggml_are_same_shape(add, add->src[0]) || !ggml_are_same_shape(add, add->src[1]) ||
            !ggml_is_contiguous(add) || !ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous(add->src[1])) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        // The fused kernel handles one row per block and, per element, reads both ADD operands before it writes
        // the sum and the scaled result. Exact aliasing of an output with an input (same data pointer and
        // layout, the allocator's in-place reuse) is therefore fine; any other overlap is not.
        const ggml_tensor * mul_w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        const ggml_tensor * outs[2] = { add, mul };
        const ggml_tensor * ins[3]  = { add->src[0], add->src[1], mul_w };
        for (const ggml_tensor * out : outs) {
            for (const ggml_tensor * in : ins) {
                if (in->data == out->data) {
                    if (ggml_are_same_shape(in, out) && in->type == out->type && ggml_is_contiguous(in) && ggml_is_contiguous(out)) {
                        continue;
                    }
                    return false;
                }
                const int64_t o0 = (int64_t) out->data, o1 = o0 + (int64_t) ggml_nbytes(out);
                const int64_t i0 = (int64_t) in->data,  i1 = i0 + (int64_t) ggml_nbytes(in);
                if (o0 < i1 && i0 < o1) {
                    return false;
                }
            }
        }
        // the ADD output is live after the fusion, so the MUL output must not touch it
        if (mul->data == add->data) {
            return false;
        }
        {
            const int64_t o0 = (int64_t) mul->data, o1 = o0 + (int64_t) ggml_nbytes(mul);
            const int64_t a0 = (int64_t) add->data, a1 = a0 + (int64_t) ggml_nbytes(add);
            if (o0 < a1 && a0 < o1) {
                return false;
            }
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * scale = cgraph->nodes[node_idx];
        const ggml_tensor * silu  = cgraph->nodes[node_idx+1];

        return ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && scale->src[0]->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32;
    }

    return false;
}

// ggml_cast: a CPY that is its own src[1]
static bool ggml_cuda_is_cast(const ggml_tensor * t) {
    return t->op == GGML_OP_CPY && t->src[1] == t;
}


static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

static const ggml_tensor * ggml_cuda_view_root_contig(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        if (t->view_offs != 0 || !ggml_is_contiguous(t)) {
            return nullptr;
        }
        t = t->view_src;
    }
    return t;
}

static bool ggml_cuda_node_reads(const ggml_tensor * n, const ggml_tensor * t) {
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        for (const ggml_tensor * s = n->src[k]; s != nullptr; s = s->view_src) {
            if (s == t) {
                return true;
            }
        }
    }
    return false;
}

static bool ggml_cuda_node_writes_into(const ggml_tensor * n, const ggml_tensor * t) {
    if (n == nullptr || t == nullptr) {
        return false;
    }
    const ggml_tensor * b = ggml_cuda_view_root(t);
    if (ggml_cuda_view_root(n) == b) {
        return true;
    }
    if (n->op == GGML_OP_CPY && n->src[1] != nullptr && ggml_cuda_view_root(n->src[1]) == b) {
        return true;
    }
    if (n->op == GGML_OP_SET_ROWS && n->src[2] != nullptr && ggml_cuda_view_root(n->src[2]) == b) {
        return true;
    }
    return false;
}

static bool ggml_cuda_is_meta_barrier_op(const ggml_tensor * t) {
    return t != nullptr && (
        t->op == GGML_OP_MUL_MAT ||
        t->op == GGML_OP_MUL_MAT_ID ||
        t->op == GGML_OP_GATED_DELTA_NET ||
        t->op == GGML_OP_FLASH_ATTN_EXT);
}

static void ggml_cuda_invalidate_caches_tensor(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    const size_t nb = ggml_nbytes(t);
    ctx.a16_cache_invalidate_overlap(t->data, nb);
    ctx.f16_src1_cache_invalidate_overlap(t->data, nb);
    ctx.q8_cache_invalidate_overlap(t->data, nb);
}

void ggml_cuda_flush_gdn_rep_gather(ggml_backend_cuda_context & ctx) {
    if (ctx.gdn_rep_gather_n == 0) {
        return;
    }
    const int n = ctx.gdn_rep_gather_n;
    ggml_tensor * nodes[3] = { ctx.gdn_rep_gather[0], ctx.gdn_rep_gather[1], ctx.gdn_rep_gather[2] };
    ctx.gdn_rep_gather_clear();
    for (int k = 0; k < n; ++k) {
        if (nodes[k] != nullptr) {
            ggml_cuda_op_get_rows(ctx, nodes[k]);
            ggml_cuda_invalidate_caches_tensor(ctx, nodes[k]);
        }
    }
}

// Attach deferred rs_replay GET_ROWS (spk, spv, spgb) to ssm_conv_state args when safe; otherwise flush them.
static void ggml_cuda_attach_gdn_rep_gather(
        ggml_backend_cuda_context & ctx, ggml_cuda_ssm_conv_state<float> & args, const int64_t S,
        std::initializer_list<const ggml_tensor *> conv_tensors) {
    if (ctx.gdn_rep_gather_n == 0) {
        return;
    }
    bool ok = true;
    for (int k = 0; k < ctx.gdn_rep_gather_n && ok; ++k) {
        const ggml_tensor * g = ctx.gdn_rep_gather[k];
        if (!g || g->ne[1] != S || !g->buffer || !g->src[0] || !g->src[0]->buffer || !g->src[1] || !g->src[1]->buffer) {
            ok = false;
            break;
        }
        for (const ggml_tensor * t : conv_tensors) {
            if (t != nullptr && (!t->buffer || ggml_cuda_tensors_overlap(g, t) || ggml_cuda_tensors_overlap(g->src[0], t) ||
                    ggml_cuda_tensors_overlap(g->src[1], t))) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        ggml_cuda_flush_gdn_rep_gather(ctx);
        return;
    }
    int cta_cur = 0;
    args.n_rep = ctx.gdn_rep_gather_n;
    for (int k = 0; k < ctx.gdn_rep_gather_n; ++k) {
        const ggml_tensor * g = ctx.gdn_rep_gather[k];
        ggml_cuda_ssm_conv_rep_gather & rg = args.rep[k];
        rg.src       = (const float *) g->src[0]->data;
        rg.rows      = (const int32_t *) g->src[1]->data;
        rg.dst       = (float *) g->data;
        rg.ne00      = g->ne[0];
        rg.src_s1    = g->src[0]->nb[1] / sizeof(float);
        rg.dst_s1    = g->nb[1] / sizeof(float);
        rg.cta_begin = cta_cur;
        rg.cta_count = g->ne[0] > 2048 ? 2 : 1;
        cta_cur     += rg.cta_count;
        ggml_cuda_invalidate_caches_tensor(ctx, g);
    }
    args.rep_ctas = cta_cur;
    ctx.gdn_rep_gather_clear();
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns; past 64 tokens tile 0 writes the store, so n_dst must not need window columns
    if (n_dst < 1 || n_dst > n_conv + n_t || (n_t > 64 && n_dst > n_t) || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_attach_gdn_rep_gather(*cuda_ctx, args, S, { hist, cols, x, w, store, silu });
    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// 3-way concat directly feeding conv history (NemoChonk build_gdp with rs_replay):
// c1 = CONCAT(q, k, 0) -> c2 = CONCAT(c1, v, 0) -> [RESHAPE/VIEW qkv] ->
// GET_ROWS(hist, cols) -> CONCAT(win, qkv, 1) -> VIEW -> RESHAPE -> VIEW -> CPY -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_concat3_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_ssm_conv_concat3_enabled()) {
        return 0;
    }
    const ggml_tensor * c1 = cgraph->nodes[i];
    if (c1->op != GGML_OP_CONCAT || c1->type != GGML_TYPE_F32 || ggml_get_op_params_i32(c1, 0) != 0) {
        return 0;
    }

    int c2_idx = i + 1;
    while (c2_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[c2_idx])) {
        ++c2_idx;
    }
    if (c2_idx >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * c2 = cgraph->nodes[c2_idx];
    if (c2->op != GGML_OP_CONCAT || c2->type != GGML_TYPE_F32 ||
            c2->src[0] != c1 || c2->src[1] == c1 || ggml_get_op_params_i32(c2, 0) != 0) {
        return 0;
    }

    int win_idx = c2_idx + 1;
    while (win_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[win_idx])) {
        ++win_idx;
    }

    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);
    if (win_idx + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[win_idx + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + win_idx;
    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    // Unwrap optional RESHAPE/VIEW chain between c2 and cat->src[1] (e.g. reshape_3d(c2, C, t, s)).
    int v_idxs[4];
    int n_v = 0;
    const ggml_tensor * cur = x;
    while (cur != c2) {
        if (cur == nullptr || n_v >= 4 ||
                (cur->op != GGML_OP_RESHAPE && !(cur->op == GGML_OP_VIEW && cur->view_offs == 0)) ||
                cur->view_src == nullptr || cur->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(cur) || ggml_nelements(cur) != ggml_nelements(c2)) {
            return 0;
        }
        int found_idx = -1;
        for (int k = c2_idx + 1; k < win_idx; ++k) {
            if (cgraph->nodes[k] == cur) {
                found_idx = k;
                break;
            }
        }
        if (found_idx < 0) {
            return 0;
        }
        v_idxs[n_v++] = found_idx;
        cur = cur->view_src;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    const ggml_tensor * seg[3] = { c1->src[0], c1->src[1], c2->src[1] };
    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu, c1, c2 }) {
        if (t == nullptr || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        !ggml_is_contiguous(c2) || c2->ne[0] != C ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    int64_t c_sum = 0;
    for (int k = 0; k < 3; ++k) {
        if (seg[k] == nullptr || seg[k]->type != GGML_TYPE_F32 || seg[k]->nb[0] != sizeof(float) ||
                seg[k]->ne[0] <= 0 || seg[k]->ne[1] != n_t || seg[k]->ne[2] != S || seg[k]->ne[3] != 1 ||
                (seg[k]->nb[1] % sizeof(float)) != 0 || (seg[k]->nb[2] % sizeof(float)) != 0) {
            return 0;
        }
        c_sum += seg[k]->ne[0];
    }
    if (seg[0]->ne[0] + seg[1]->ne[0] != c1->ne[0] || c_sum != C) {
        return 0;
    }

    // Build sorted subgraph index list: c1, c2, [qkv view chain], win..tail, cpy..silu.
    int     idxs[14];
    ggml_op ops_ext[14];
    int     n_sub = 0;
    idxs[n_sub++] = i;
    idxs[n_sub++] = c2_idx;
    for (int k = 0; k < n_v; ++k) {
        idxs[n_sub++] = v_idxs[k];
    }
    for (int k : { 0, 1, 2, 5, 6, 7, 8, 9 }) {
        idxs[n_sub++] = win_idx + k;
    }
    std::sort(idxs, idxs + n_sub);
    n_sub = (int) (std::unique(idxs, idxs + n_sub) - idxs);
    for (int k = 0; k < n_sub; ++k) {
        ops_ext[k] = cgraph->nodes[idxs[k]]->op;
    }
    const int outs[] = { win_idx + 5, win_idx + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    if (hist->buffer == nullptr || cols->buffer == nullptr || w->buffer == nullptr ||
            store->buffer == nullptr || silu->buffer == nullptr ||
            seg[0]->buffer == nullptr || seg[1]->buffer == nullptr || seg[2]->buffer == nullptr) {
        return 0;
    }
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, seg[0], seg[1], seg[2], w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = nullptr;
    for (int k = 0; k < 3; ++k) {
        args.x_seg[k]    = (const float *) seg[k]->data;
        args.x_seg_c[k]  = seg[k]->ne[0];
        args.x_seg_st[k] = seg[k]->nb[1]/sizeof(float);
        args.x_seg_ss[k] = seg[k]->nb[2]/sizeof(float);
    }
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_attach_gdn_rep_gather(*cuda_ctx, args, S, { hist, cols, seg[0], seg[1], seg[2], w, store, silu });
    ggml_cuda_op_ssm_conv_state<float>(*cuda_ctx, args, w, silu);
    return win_idx + n - 1 - i;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
// if x is not F32, a cast of the state to the type of x comes first
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const int n_cast = ggml_cuda_is_cast(cgraph->nodes[i]) ? 1 : 0;
    const int j      = i + n_cast; // the CONCAT
    if (j + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[j + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + j;

    const ggml_tensor * cat   = nd[0];
    // Keep deferred conv-state gather intact rather than skipping CONCAT via ssm_conv_state.
    if (cuda_ctx->gdn_gather_owner == cat) {
        return 0;
    }
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state_x = cat->src[0]; // the state as the type of x
    const ggml_tensor * state   = n_cast ? state_x->src[0] : state_x;
    const ggml_tensor * xt      = cat->src[1];
    const ggml_tensor * w       = conv->src[1];

    if ((n_cast && state_x != cgraph->nodes[i]) || ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE ||
        tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    // the state and the store are F32, x and the conv F32 or BF16
    const ggml_type type_x = x->type;
    if (type_x != GGML_TYPE_F32 && type_x != GGML_TYPE_BF16) {
        return 0;
    }
    for (const ggml_tensor * t : { state, store, w }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { state_x, x, cat, tail, conv, (const ggml_tensor *) silu }) {
        if (t->type != type_x || t->nb[0] != ggml_type_size(type_x)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*ggml_type_size(type_x) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the group: the cast if there is one, and the nodes above except the cell, a view of the state outside the group
    int     idxs[n];
    ggml_op ops_ext[n];
    int     n_sub = 0;
    if (n_cast) {
        idxs[n_sub]      = i;
        ops_ext[n_sub++] = GGML_OP_CPY;
    }
    for (const int k : { 0, 1, 3, 4, 5 }) {
        idxs[n_sub]      = j + k;
        ops_ext[n_sub++] = ops[k];
    }
    const int outs[] = { j + 3, j + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    const auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_ssm_conv_state<T> args = {};
        args.state    = (const float *) state->data;
        args.state_sc = n_conv;
        args.state_sj = 1;
        args.state_ss = state->nb[2]/sizeof(float);
        args.x        = (const T *) x->data;
        args.x_st     = x->nb[1]/sizeof(T);
        args.x_ss     = x->nb[2]/sizeof(T);
        args.store    = (float *) store->data;
        args.store_sc = n_conv;
        args.store_sj = 1;
        args.store_ss = store->nb[1]/sizeof(float);
        args.n_dst    = n_conv;
        if constexpr (std::is_same_v<T, float>) {
            ggml_cuda_attach_gdn_rep_gather(*cuda_ctx, args, S, { state, x, w, store, silu });
        }
        ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    };
    switch (type_x) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type_x));
    }
    return n_cast + n - 1;
}

struct ggml_cuda_ssm_conv_prefill_match {
    int                 node_count;
    bool                has_store;
    const ggml_tensor * prefix;
    const ggml_tensor * x;
    const ggml_tensor * cat;
    const ggml_tensor * tail;
    const ggml_tensor * store;
    ggml_tensor *       cpy;
    const ggml_tensor * conv;
    const ggml_tensor * w;
    ggml_tensor *       silu;
};

// Match Nemochonk prefill ssm_conv + silu without concat/transpose/cont (batch-size independent):
// Pattern A (5 nodes, Slice A): CONCAT(prefix, x, dim=1) -> TRANSPOSE -> CONT -> SSM_CONV -> UNARY(SILU)
// Pattern B (9 nodes, Slice B): CONCAT(prefix, x, dim=1) -> VIEW(tail) -> RESHAPE -> VIEW(store) -> CPY -> TRANSPOSE -> CONT -> SSM_CONV -> UNARY(SILU)
static bool ggml_cuda_match_ssm_conv_prefill(const ggml_cgraph * cgraph, int i, ggml_cuda_ssm_conv_prefill_match & m) {
    static constexpr ggml_op opsA[5] = {
        GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    static constexpr ggml_op opsB[9] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };

    if (i < 0 || i + 5 > cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return false;
    }

    ggml_tensor ** nd = cgraph->nodes + i;
    m = {};

    if (nd[1]->op == GGML_OP_TRANSPOSE) {
        for (int k = 0; k < 5; ++k) {
            if (nd[k]->op != opsA[k]) {
                return false;
            }
        }
        const ggml_tensor * cat   = nd[0];
        const ggml_tensor * trans = nd[1];
        const ggml_tensor * cont  = nd[2];
        const ggml_tensor * conv  = nd[3];
        ggml_tensor *       silu  = nd[4];
        const ggml_tensor * prefix = cat->src[0];
        const ggml_tensor * x      = cat->src[1];
        const ggml_tensor * w      = conv->src[1];
        if (!prefix || !x || !w || ggml_get_op_params_i32(cat, 0) != 1 ||
            trans->src[0] != cat || cont->src[0] != trans || conv->src[0] != cont ||
            silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
            return false;
        }
        if (prefix->ne[1] != 3 || w->ne[0] != 4 || cat->ne[0] % 64 != 0 || cat->ne[3] != 1) {
            return false;
        }
        m.node_count = 5;
        m.has_store  = false;
        m.prefix     = prefix;
        m.x          = x;
        m.cat        = cat;
        m.conv       = conv;
        m.w          = w;
        m.silu       = silu;
        return true;
    }

    if (nd[1]->op == GGML_OP_VIEW && i + 9 <= cgraph->n_nodes) {
        for (int k = 0; k < 9; ++k) {
            if (nd[k]->op != opsB[k]) {
                return false;
            }
        }
        const ggml_tensor * cat      = nd[0];
        const ggml_tensor * tail     = nd[1];
        const ggml_tensor * hist_all = nd[2];
        const ggml_tensor * store    = nd[3];
        ggml_tensor *       cpy      = nd[4];
        const ggml_tensor * trans    = nd[5];
        const ggml_tensor * cont     = nd[6];
        const ggml_tensor * conv     = nd[7];
        ggml_tensor *       silu     = nd[8];
        const ggml_tensor * prefix   = cat->src[0];
        const ggml_tensor * x        = cat->src[1];
        const ggml_tensor * w        = conv->src[1];
        if (!prefix || !x || !w || ggml_get_op_params_i32(cat, 0) != 1 ||
            tail->src[0] != cat || tail->view_src != cat || store->src[0] != hist_all ||
            cpy->src[0] != tail || cpy->src[1] != store ||
            trans->src[0] != cat || cont->src[0] != trans || conv->src[0] != cont ||
            silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
            return false;
        }
        if (prefix->ne[1] != 3 || w->ne[0] != 4 || cat->ne[0] % 64 != 0 || cat->ne[3] != 1) {
            return false;
        }
        m.node_count = 9;
        m.has_store  = true;
        m.prefix     = prefix;
        m.x          = x;
        m.cat        = cat;
        m.tail       = tail;
        m.store      = store;
        m.cpy        = cpy;
        m.conv       = conv;
        m.w          = w;
        m.silu       = silu;
        return true;
    }

    return false;
}

static void ggml_cuda_add_ssm_conv_prefill_alloc_deps(ggml_cgraph * cgraph, int & i, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_ssm_conv_prefill_enabled()) {
        return;
    }
    ggml_cuda_ssm_conv_prefill_match m;
    if (!ggml_cuda_match_ssm_conv_prefill(cgraph, i, m)) {
        return;
    }
    auto add_dep_with_root = [&](const ggml_tensor * t, ggml_tensor * until) {
        if (t == nullptr) {
            return;
        }
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until);
        const ggml_tensor * root = ggml_cuda_view_root(t);
        if (root != nullptr && root != t) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root), until);
        }
    };
    // Keep prefix and x (and their backing view roots) alive until silu (and cpy in Slice B)
    // so ggml_gallocr never aliases outputs onto the inputs read by ssm_conv_prefill_f32.
    add_dep_with_root(m.prefix, m.silu);
    add_dep_with_root(m.x, m.silu);
    if (m.has_store) {
        add_dep_with_root(m.prefix, m.cpy);
        add_dep_with_root(m.x, m.cpy);
    }
    i += m.node_count - 1;
}

static int ggml_cuda_try_fuse_ssm_conv_prefill(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_ssm_conv_prefill_enabled()) {
        return 0;
    }
    ggml_cuda_ssm_conv_prefill_match m;
    if (!ggml_cuda_match_ssm_conv_prefill(cgraph, i, m)) {
        return 0;
    }

    const int64_t C   = m.cat->ne[0];
    const int64_t n_t = m.x->ne[1];
    const int64_t S   = m.cat->ne[2];
    if (n_t <= 32 || S < 1) {
        return 0;
    }

    auto f32_unit_ok = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) &&
               t->nb[1] % sizeof(float) == 0 && t->nb[2] % sizeof(float) == 0;
    };
    if (!f32_unit_ok(m.prefix) || !f32_unit_ok(m.x) || !f32_unit_ok(m.cat) ||
        !f32_unit_ok(m.w) || !f32_unit_ok(m.conv) || !f32_unit_ok(m.silu)) {
        return 0;
    }
    if (m.prefix->ne[0] != C || m.prefix->ne[1] != 3 || m.prefix->ne[2] != S || m.prefix->ne[3] != 1 ||
        m.x->ne[0] != C || m.x->ne[2] != S || m.x->ne[3] != 1 ||
        m.cat->ne[1] != 3 + n_t || m.cat->ne[3] != 1 ||
        m.w->ne[0] != 4 || m.w->ne[1] != C || m.w->ne[2] != 1 || m.w->ne[3] != 1 ||
        !ggml_is_contiguous(m.silu) ||
        m.silu->ne[0] != C || m.silu->ne[1] != n_t || m.silu->ne[2] != S || m.silu->ne[3] != 1) {
        return 0;
    }

    if (!m.has_store) {
        static constexpr ggml_op opsA[5] = {
            GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        };
        const int outsA[1] = { i + 4 };
        if (!ggml_can_fuse_subgraph(cgraph, i, 5, opsA, outsA, 1)) {
            return 0;
        }
    } else {
        if (!f32_unit_ok(m.tail) || !f32_unit_ok(m.store) || !ggml_is_contiguous(m.cat)) {
            return 0;
        }
        const int64_t n_dst = m.tail->ne[1];
        if (n_dst < 1 || n_dst > 3 ||
            m.tail->ne[0] != C || m.tail->ne[2] != S || m.tail->ne[3] != 1 ||
            m.tail->nb[1] != m.cat->nb[1] || m.tail->nb[2] != m.cat->nb[2] ||
            m.tail->view_offs != (size_t) (3 + n_t - n_dst) * m.cat->nb[1] ||
            !ggml_are_same_shape(m.tail, m.store)) {
            return 0;
        }
        const int     idxsB[7] = { i, i + 1, i + 4, i + 5, i + 6, i + 7, i + 8 };
        const ggml_op opsB[7]  = {
            GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY,
            GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        };
        const int     outsB[2] = { i + 4, i + 8 };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxsB, 7, opsB, outsB, 2)) {
            return 0;
        }
        if (ggml_cuda_tensors_overlap(m.silu, m.store)) {
            return 0;
        }
    }

    for (const ggml_tensor * src : { m.prefix, m.x, m.w }) {
        if (ggml_cuda_tensors_overlap(m.silu, src) || (m.has_store && ggml_cuda_tensors_overlap(m.store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_prefill args = {};
    args.prefix = (const float *) m.prefix->data;
    args.p_st   = (int64_t) (m.prefix->nb[1] / sizeof(float));
    args.p_ss   = (int64_t) (m.prefix->nb[2] / sizeof(float));
    args.x      = (const float *) m.x->data;
    args.x_st   = (int64_t) (m.x->nb[1] / sizeof(float));
    args.x_ss   = (int64_t) (m.x->nb[2] / sizeof(float));
    if (m.has_store) {
        args.store    = (float *) m.store->data;
        args.store_st = (int64_t) (m.store->nb[1] / sizeof(float));
        args.store_ss = (int64_t) (m.store->nb[2] / sizeof(float));
        args.n_dst    = m.tail->ne[1];
    }

    ggml_cuda_invalidate_caches_tensor(*cuda_ctx, m.silu);
    if (m.has_store) {
        ggml_cuda_invalidate_caches_tensor(*cuda_ctx, m.store);
    }
    ggml_cuda_op_ssm_conv_prefill(*cuda_ctx, args, m.w, m.silu);
    return m.node_count - 1;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(
        const ggml_cgraph * cgraph,
        const ggml_tensor * t,
        int lo,
        int hi,
        const std::unordered_map<const ggml_tensor *, int> * node_to_idx = nullptr) {
    lo = std::max(lo, 0);
    hi = std::min(hi, cgraph->n_nodes);
    if (node_to_idx != nullptr) {
        auto it = node_to_idx->find(t);
        if (it == node_to_idx->end()) {
            return -1;
        }
        return (it->second >= lo && it->second < hi) ? it->second : -1;
    }
    for (int j = lo; j < hi; ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(
        ggml_cgraph * cgraph,
        const std::vector<int> & moved,
        int end,
        const ggml_tensor * state,
        std::unordered_map<const ggml_tensor *, int> * node_to_idx = nullptr) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    if (node_to_idx != nullptr) {
        for (int j = start; j < end; ++j) {
            (*node_to_idx)[cgraph->nodes[j]] = j;
        }
    }
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params, bool for_meta = false) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    // without rollback, an x that is not F32 has a cast of the state in front of the concat
    const ggml_tensor * cast = !hist && ggml_cuda_is_cast(win) ? win : nullptr;
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the gather checks only the state against the nodes in between, so the cast must read the state
    const ggml_tensor * state = ggml_cuda_view_root(cpy->src[1]);
    if (cast && ggml_cuda_view_root(cast->src[0]) != state) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (cast) {
        run.insert(run.begin(), cast);
    }
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (for_meta) {
        for (int j = moved.front() + 1; j < end; ++j) {
            if (!std::binary_search(moved.begin(), moved.end(), j) && ggml_cuda_is_meta_barrier_op(cgraph->nodes[j])) {
                return;
            }
        }
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, state)) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

static bool ggml_cuda_take_deferred_gather(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * gdn,
                                           ggml_cuda_gated_delta_net_fused_gather & out);

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // q, k and their norms are F32 or BF16, the rest is F32
    const ggml_type type_qk = q->type;
    if (type_qk != GGML_TYPE_F32 && type_qk != GGML_TYPE_BF16) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != (j < 4 ? type_qk : GGML_TYPE_F32)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->type != type_qk || t->nb[0] != ggml_type_size(type_qk)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = q;
    pro.k        = k;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
    ggml_cuda_gated_delta_net_fused_gather gather;
    const bool has_gather = ggml_cuda_take_deferred_gather(cuda_ctx, gdn, gather);
    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro, has_gather ? &gather : nullptr);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// The nodes of an open host triple (moe-host.cuh) on the fused engine: at its first node gate, up and the SwiGLU, at
// its down projection the projection and the weighted sum of the pairs. Returns the number of nodes to skip, 0 if
// the node is computed as usual.
int ggml_cuda_fn_moe(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_cuda_moe_host_triple & t = cuda_ctx->moe_host;
    if (node == t.down) {
        if (cuda_ctx->fn_moe_down != node) {
            return 0;
        }
        ggml_cuda_fn_moe_down(*cuda_ctx, node, cuda_ctx->fn_moe_dst);
        const int n_skip = cuda_ctx->fn_moe_skip;
        ggml_cuda_moe_host_end_weighted(*cuda_ctx, node, cuda_ctx->fn_moe_dst);
        cuda_ctx->fn_moe_down = nullptr;
        return n_skip;
    }
    // gate and up, then their SwiGLU
    if (i + 2 >= cgraph->n_nodes || cuda_ctx->fn_moe_down != nullptr) {
        return 0;
    }
    const ggml_tensor * second = cgraph->nodes[i + 1];
    const ggml_tensor * glu    = cgraph->nodes[i + 2];
    if (!((node == t.gate && second == t.up) || (node == t.up && second == t.gate)) || glu->op != GGML_OP_GLU ||
        glu->src[0] != t.gate || glu->src[1] != t.up || t.down->src[1] != glu) {
        return 0;
    }
    int j = -1;
    for (int k = i + 3; k < std::min(cgraph->n_nodes, i + 40) && j < 0; ++k) {
        if (cgraph->nodes[k] == t.down) {
            j = k;
        }
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (j < 0 || j + 1 >= cgraph->n_nodes || !ggml_cuda_match_moe_weighted_reduction(cgraph, j + 1, match) ||
        match.experts != t.down || match.expert_scale != nullptr || ggml_is_empty(match.dst) ||
        !ggml_cuda_fn_moe_supported(t.gate, t.up, t.down, match.weights, match.dst)) {
        return 0;
    }
    // nothing else reads what is not computed
    for (const ggml_tensor * x : { t.gate, t.up, glu, t.down }) {
        if (x->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        ggml_node_get_use_count(cgraph, i + 2) != 1 || ggml_node_get_use_count(cgraph, j) != 1) {
        return 0;
    }
    ggml_cuda_fn_moe_up(*cuda_ctx, t.gate, t.up, match.weights);
    cuda_ctx->fn_moe_down = t.down;
    cuda_ctx->fn_moe_dst  = match.dst;
    cuda_ctx->fn_moe_skip = match.node_count;
    return 2;
}

// The same for a MoE layer whose experts are all in VRAM (the MTP block): gate, up, SwiGLU, down and the weighted
// sum of the pairs on the fused engine, without a host triple. The weighted sum is what the down kernel writes.
int ggml_cuda_fn_moe_hot(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node == cuda_ctx->fn_moe_down) {
        ggml_cuda_fn_moe_down(*cuda_ctx, node, cuda_ctx->fn_moe_dst);
        const int n_skip = cuda_ctx->fn_moe_skip;
        cuda_ctx->fn_moe_down = nullptr;
        return n_skip;
    }
    if (node->op != GGML_OP_MUL_MAT_ID || cuda_ctx->fn_moe_down != nullptr || i + 2 >= cgraph->n_nodes || ggml_cuda_mmid_cold(node)) {
        return 0;
    }
    const ggml_tensor * second = cgraph->nodes[i + 1];
    const ggml_tensor * glu    = cgraph->nodes[i + 2];
    if (second->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((node == gate && second == up) || (node == up && second == gate)) || gate->src[1] != up->src[1] || gate->src[2] != up->src[2]) {
        return 0;
    }
    int j = -1;
    for (int k = i + 3; k < std::min(cgraph->n_nodes, i + 40) && j < 0; ++k) {
        const ggml_tensor * d = cgraph->nodes[k];
        if (d->op == GGML_OP_MUL_MAT_ID && d->src[1] == glu) {
            j = k;
        }
    }
    if (j < 0 || j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * down = cgraph->nodes[j];
    ggml_cuda_moe_weighted_reduction_match match;
    if (ggml_cuda_mmid_cold(down) || down->src[2] != gate->src[2] || !ggml_cuda_match_moe_weighted_reduction(cgraph, j + 1, match) ||
        match.experts != down || match.expert_scale != nullptr || ggml_is_empty(match.dst) ||
        !ggml_cuda_fn_moe_supported(gate, up, down, match.weights, match.dst)) {
        return 0;
    }
    for (const ggml_tensor * x : { gate, up, glu, down }) {
        if (x->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        ggml_node_get_use_count(cgraph, i + 2) != 1 || ggml_node_get_use_count(cgraph, j) != 1) {
        return 0;
    }
    ggml_cuda_fn_moe_up(*cuda_ctx, gate, up, match.weights);
    cuda_ctx->fn_moe_down = down;
    cuda_ctx->fn_moe_dst  = match.dst;
    cuda_ctx->fn_moe_skip = match.node_count;
    return 2;
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// NVIDIA Volta+ only and not cc 12.1, as device or device code (no decode gain there); the group kernel is a stub for the excluded device code and HIP/MUSA don't build it
static bool ggml_cuda_mul_mat_vec_q_group_supported(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc != GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10 &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA;
}

// a MUL_MAT that an MMVQ group may take, by checks that do not depend on the batch size or GGML_TENSOR_FLAG_COMPUTE
static bool ggml_cuda_mul_mat_vec_q_group_candidate(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            return false;
        }
    }
    const ggml_tensor * src0 = node->src[0];
    // a view gets its buffer at allocation, so take the buffer of the tensor it views
    const ggml_backend_buffer_t buf = (src0->view_src ? src0->view_src : src0)->buffer;
    return ggml_cuda_mul_mat_vec_q_group_supports_type(src0->type) && ggml_is_matrix(src0) && buf &&
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// whether an ADD or GLU in the next two nodes reads node i, a superset of the bias and gate/up fusions of ggml_cuda_try_fuse
static bool ggml_cuda_mul_mat_fused_with_next(const ggml_cgraph * cgraph, int i) {
    for (int k = i + 1; k < std::min(i + 3, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == cgraph->nodes[i]) {
                return true;
            }
        }
    }
    return false;
}

// whether node j can run before nodes [first, j): it reads none of them and none of them may write memory that it reads
static bool ggml_cuda_can_move_before(const ggml_cgraph * cgraph, int first, int j) {
    const ggml_tensor * node = cgraph->nodes[j];
    for (int k = first; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        // these ops can write srcs that their result does not view (e.g. ggml_internal_cache_fill writes src[1], OPT_STEP_ADAMW writes m and v)
        if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_OPT_STEP_ADAMW) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src && (t == src || (!ggml_op_is_empty(t->op) && t->view_src && t->view_src == (src->view_src ? src->view_src : src)))) {
                return false;
            }
        }
    }
    return true;
}

// whether node is a MUL_MAT on src1 that ggml_cuda_mul_mat runs with MMVQ, in the form the group takes (the caller checks that src1 is contiguous and 2D)
static bool ggml_cuda_mul_mat_vec_q_groupable(const ggml_tensor * node, const ggml_tensor * src1, const int cc) {
    if (node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) ||
            !ggml_cuda_mul_mat_vec_q_group_candidate(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    // the shape checks matter for graphs not built by ggml_mul_mat (ggml-rpc); the row bound keeps a launch's summed row blocks and the kernel's int row indices within INT32_MAX
    if (!ggml_is_contiguous(node) || src0->nb[0] != ggml_type_size(src0->type) || src0->ne[0] != src1->ne[0] ||
            node->ne[0] != src0->ne[1] || node->ne[1] != src1->ne[1] || node->ne[0] > INT32_MAX / MMVQ_MAX_GROUP_SIZE) {
        return false;
    }
    // the order of ggml_cuda_mul_mat for a quantized weight: few-row MMQ, then MMVQ
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

// consecutive MUL_MATs on one src1 in the MMVQ path: src1 is quantized once, the MUL_MATs of each weight type run in one launch
static int ggml_cuda_try_fuse_mul_mat_vec_q_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * const * nodes = cgraph->nodes + i;
    const ggml_tensor *   src1  = nodes[0]->src[1];
    // no group with concurrent events: their nodes run on other streams
    if (!ggml_cuda_mul_mat_vec_q_group_supported(cc) || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_is_contiguous(src1) || src1->ne[1] > MMVQ_MAX_GROUP_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }

    int n = 0;
    while (n < MMVQ_MAX_GROUP_SIZE && i + n < cgraph->n_nodes && ggml_cuda_mul_mat_vec_q_groupable(nodes[n], src1, cc)) {
        ++n;
    }
    // the last members stay out when a bias or gate/up + GLU fusion after the group reads them
    while (n > 0 && ggml_cuda_mul_mat_fused_with_next(cgraph, i + n - 1)) {
        --n;
    }
    if (n < 2) {
        return 0;
    }

    int out_nodes[MMVQ_MAX_GROUP_SIZE];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src0 can share memory with a member's output on an RPC server (no buffer is marked COMPUTE there); src1 is read only as q8_1 rows
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs =*/ true)) {
        return 0;
    }

    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, nodes, n);
    return n - 1;
}


// Defined in dsv4-hc.cu (fused NemoChonk HC read + RMS norm + weight mul, single and dual).
bool ggml_cuda_nemochonk_hc_read_norm_supported(const ggml_tensor * mm_node, const ggml_tensor * rmsn_node, const ggml_tensor * mul_node);
void ggml_cuda_op_nemochonk_hc_read_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_node, const ggml_tensor * rmsn_node, ggml_tensor * mul_node);
bool ggml_cuda_nemochonk_hc_read_norm_dual_supported(
        const ggml_tensor * mm_a, const ggml_tensor * rmsn_a, const ggml_tensor * mul_a,
        const ggml_tensor * mm_b, const ggml_tensor * rmsn_b, const ggml_tensor * mul_b);
void ggml_cuda_op_nemochonk_hc_read_norm_dual(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * rmsn_a, ggml_tensor * mul_a,
        const ggml_tensor * mm_b, const ggml_tensor * rmsn_b, ggml_tensor * mul_b);

// Defined in mmvq.cu (fused dual small-output Q8_0 matmul sharing input x).
bool ggml_cuda_dual_mm_q8_0_supported(const ggml_tensor * mm_a, const ggml_tensor * mm_b);
void ggml_cuda_op_dual_mm_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * mm_b, ggml_tensor * dst_a, ggml_tensor * dst_b);

// Defined in mm.cu (fused dual small-output Q8_0 F16 prefill matmul on sm_60).
bool ggml_cuda_dual_mm_q8_0_f16_prefill_sm60_supported(
        const ggml_tensor * mm_a, const ggml_tensor * mm_b, int cc);
void ggml_cuda_op_dual_mm_q8_0_f16_prefill_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * mm_b,
        ggml_tensor * dst_a, ggml_tensor * dst_b);

// Defined in mm.cu (small Q8_0 -> F16 weight cache toggle and fused 2..6 same-input prefill/decode matmul on sm_60).
bool ggml_cuda_q8_0_small_f16_cache_enabled();
bool ggml_cuda_multi_mul_mat_prefill_supported(
        const ggml_tensor * const * mms, int k, int cc);
void ggml_cuda_op_multi_mul_mat_prefill(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * mms, int k);
bool ggml_cuda_multi_mul_mat_decode_sm60_supported(
        const ggml_tensor * const * mms, int k, int cc);
void ggml_cuda_op_multi_mul_mat_decode_sm60(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * mms, int k);

// Defined in mmvq-f16-sm60.cu (A3: fused RMS_NORM(768)+MUL+Q5_0 MM; A4: fused router+latent multi-MM+topk_moe).
bool ggml_cuda_rms_norm_mul_mm_q5_0_a16_supported(
        const ggml_tensor * x, const ggml_tensor * w_norm,
        const ggml_tensor * w_mm, const ggml_tensor * dst, int cc, bool check_ptrs);
void ggml_cuda_rms_norm_mul_mm_q5_0_a16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x, const ggml_tensor * w_norm,
        float eps, const ggml_tensor * w_mm, ggml_tensor * dst);
void ggml_cuda_router_topk_ensure_counter(int device, cudaStream_t stream);
bool ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk_supported(
        const ggml_tensor * router_mm, const ggml_tensor * latent_mm,
        const ggml_tensor * weights, const ggml_tensor * ids, const ggml_tensor * bias,
        const ggml_cuda_topk_moe_args & topk_args, int cc);
void ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * router_mm, ggml_tensor * latent_mm,
        ggml_tensor * weights, ggml_tensor * ids,
        const ggml_tensor * denom, const ggml_tensor * scale, const ggml_tensor * bias,
        const ggml_cuda_topk_moe_args & topk_args);

// NemoChonk HC write immediately followed by HC read(+norm) (single or dual) reading the new streams tensor.
// Stores add_dst (streams') once so subsequent HC writes keep reading it, while computing read+norm from registers.
static int ggml_cuda_try_fuse_nemochonk_hc_write_read_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC_WRITE_READ");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return 0;
    }

    auto collect_ops = [&](int start, const ggml_op * ops, int n, int * out_idxs) -> bool {
        int j = start;
        for (int k = 0; k < n; ++k, ++j) {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
                return false;
            }
            out_idxs[k] = j;
        }
        return true;
    };

    const ggml_op wr_ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD,
        GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    int idxs[9];
    if (!collect_ops(i, wr_ops, 6, idxs)) {
        return 0;
    }

    const ggml_tensor * mm0     = cgraph->nodes[idxs[0]];
    const ggml_tensor * mm1     = cgraph->nodes[idxs[1]];
    ggml_tensor *       add_dst = cgraph->nodes[idxs[2]];
    const ggml_tensor * mm_a    = cgraph->nodes[idxs[3]];
    const ggml_tensor * rmsn_a  = cgraph->nodes[idxs[4]];
    ggml_tensor *       mul_a   = cgraph->nodes[idxs[5]];

    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_w   = nullptr;
    if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm0, mm1, add_dst, mm_a, rmsn_a, mul_a)) {
        mm_mix = mm0;
        mm_w   = mm1;
    } else if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm1, mm0, add_dst, mm_a, rmsn_a, mul_a)) {
        mm_mix = mm1;
        mm_w   = mm0;
    } else {
        return 0;
    }

    const ggml_tensor * streams = mm_mix->src[1];
    const bool streams_in_place = streams->data == add_dst->data &&
                                  streams->type == add_dst->type &&
                                  ggml_nbytes(streams) == ggml_nbytes(add_dst) &&
                                  ggml_is_contiguous(streams) &&
                                  ggml_is_contiguous(add_dst);
    const ggml_tensor * may_alias = streams_in_place ? streams : nullptr;

    auto push_read_chain = [&](int idx_mm, int idx_rmsn, int idx_mul, int * sub_idxs, ggml_op * sub_ops, int & n_sub) -> bool {
        const ggml_tensor * mm_node   = cgraph->nodes[idx_mm];
        const ggml_tensor * rmsn_node = cgraph->nodes[idx_rmsn];
        const ggml_tensor * rms_in    = rmsn_node->src[0];
        sub_idxs[n_sub]  = idx_mm;
        sub_ops[n_sub++] = GGML_OP_MUL_MAT;
        if (rms_in != mm_node) {
            int rms_in_idx = -1;
            for (int k = idx_mm + 1; k < idx_rmsn; ++k) {
                if (cgraph->nodes[k] == rms_in) {
                    rms_in_idx = k;
                    break;
                }
            }
            if (rms_in_idx < 0) {
                return false;
            }
            sub_idxs[n_sub]  = rms_in_idx;
            sub_ops[n_sub++] = rms_in->op;
        }
        sub_idxs[n_sub]  = idx_rmsn;
        sub_ops[n_sub++] = GGML_OP_RMS_NORM;
        sub_idxs[n_sub]  = idx_mul;
        sub_ops[n_sub++] = GGML_OP_MUL;
        return true;
    };

    static const bool dbg_hc_wr = [] {
        const char * env = getenv("GGML_CUDA_DEBUG_HC_WR");
        return env != nullptr && atoi(env) != 0;
    }();

    // Try dual (write + read_a + read_b) first.
    const ggml_op rd_ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
    if (collect_ops(idxs[5] + 1, rd_ops, 3, idxs + 6)) {
        const ggml_tensor * mm_b   = cgraph->nodes[idxs[6]];
        const ggml_tensor * rmsn_b = cgraph->nodes[idxs[7]];
        ggml_tensor *       mul_b  = cgraph->nodes[idxs[8]];
        if (ggml_cuda_nemochonk_hc_write_read_norm_dual_supported(mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b)) {
            int     sub_idxs[11];
            ggml_op sub_ops[11];
            int     n_sub = 0;
            for (int k = 0; k < 3; ++k) {
                sub_idxs[n_sub]  = idxs[k];
                sub_ops[n_sub++] = wr_ops[k];
            }
            if (push_read_chain(idxs[3], idxs[4], idxs[5], sub_idxs, sub_ops, n_sub) &&
                    push_read_chain(idxs[6], idxs[7], idxs[8], sub_idxs, sub_ops, n_sub)) {
                const int outs[3]      = { idxs[2], idxs[5], idxs[8] };
                const int read_outs[2] = { idxs[5], idxs[8] };
                const int span         = idxs[8] - idxs[0] + 1;
                const bool ok_sub = ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, 3);
                const bool ok_wr  = ok_sub && ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], span, &idxs[2], 1, may_alias, true);
                const bool ok_rd  = ok_wr  && ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], span, read_outs, 2, nullptr, true);
                const bool ok_oa  = ok_rd  && !ggml_cuda_tensors_overlap(add_dst, mul_a);
                const bool ok_ob  = ok_oa  && !ggml_cuda_tensors_overlap(add_dst, mul_b);
                const bool ok_ab  = ok_ob  && !ggml_cuda_tensors_overlap(mul_a, mul_b);
                if (ok_ab) {
                    ggml_cuda_op_nemochonk_hc_write_read_norm_dual(
                            *cuda_ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b);
                    return idxs[8] - i;
                }
                if (dbg_hc_wr) {
                    fprintf(stderr, "[HC_WR_DBG] dual miss add=%s mul_a=%s mul_b=%s sub=%d wr=%d rd=%d oa=%d ob=%d ab=%d in_place=%d\n",
                            add_dst->name, mul_a->name, mul_b->name,
                            (int) ok_sub, (int) ok_wr, (int) ok_rd, (int) ok_oa, (int) ok_ob, (int) ok_ab, (int) streams_in_place);
                }
            } else if (dbg_hc_wr) {
                fprintf(stderr, "[HC_WR_DBG] dual push_read_chain miss add=%s mul_a=%s mul_b=%s\n",
                        add_dst->name, mul_a->name, mul_b->name);
            }
        } else if (dbg_hc_wr) {
            fprintf(stderr, "[HC_WR_DBG] dual unsupported add=%s mul_a=%s mul_b=%s\n",
                    add_dst->name, mul_a->name, mul_b->name);
        }
    }

    // Fall back to single (write + read_a).
    int     sub_idxs[7];
    ggml_op sub_ops[7];
    int     n_sub = 0;
    for (int k = 0; k < 3; ++k) {
        sub_idxs[n_sub]  = idxs[k];
        sub_ops[n_sub++] = wr_ops[k];
    }
    if (!push_read_chain(idxs[3], idxs[4], idxs[5], sub_idxs, sub_ops, n_sub)) {
        return 0;
    }

    const int outs[2] = { idxs[2], idxs[5] };
    const int span    = idxs[5] - idxs[0] + 1;
    const bool ok_sub = ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, 2);
    const bool ok_wr  = ok_sub && ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], span, &idxs[2], 1, may_alias, true);
    const bool ok_rd  = ok_wr  && ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], span, &idxs[5], 1, nullptr, true);
    const bool ok_oa  = ok_rd  && !ggml_cuda_tensors_overlap(add_dst, mul_a);
    if (!ok_oa) {
        if (dbg_hc_wr) {
            fprintf(stderr, "[HC_WR_DBG] single miss add=%s mul_a=%s sub=%d wr=%d rd=%d oa=%d in_place=%d\n",
                    add_dst->name, mul_a->name,
                    (int) ok_sub, (int) ok_wr, (int) ok_rd, (int) ok_oa, (int) streams_in_place);
        }
        return 0;
    }

    ggml_cuda_op_nemochonk_hc_write_read_norm(*cuda_ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a);
    return idxs[5] - i;
}

// NemoChonk ADD(shared_m, latent_up) immediately followed by HC write + read(+norm) (single or dual).
// Computes u = u_add->src[0] + u_add->src[1] on the fly inside the HC write+read kernel.
static int ggml_cuda_try_fuse_nemochonk_hc_add_write_read_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_nemochonk_hc_add_fuse_enabled()) {
        return 0;
    }

    const ggml_tensor * u_add = cgraph->nodes[i];
    if (u_add->op != GGML_OP_ADD || u_add->type != GGML_TYPE_F32 ||
            (u_add->flags & GGML_TENSOR_FLAG_OUTPUT) || !(u_add->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            u_add->src[0] == nullptr || u_add->src[1] == nullptr ||
            u_add->src[0]->buffer == nullptr || u_add->src[1]->buffer == nullptr) {
        return 0;
    }

    auto collect_ops = [&](int start, const ggml_op * ops, int n, int * out_idxs) -> bool {
        int j = start;
        for (int k = 0; k < n; ++k, ++j) {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
                return false;
            }
            out_idxs[k] = j;
        }
        return true;
    };

    const ggml_op wr_ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD,
        GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    int idxs[9];
    if (!collect_ops(i + 1, wr_ops, 6, idxs)) {
        return 0;
    }

    const ggml_tensor * mm0     = cgraph->nodes[idxs[0]];
    const ggml_tensor * mm1     = cgraph->nodes[idxs[1]];
    ggml_tensor *       add_dst = cgraph->nodes[idxs[2]];
    const ggml_tensor * mm_a    = cgraph->nodes[idxs[3]];
    const ggml_tensor * rmsn_a  = cgraph->nodes[idxs[4]];
    ggml_tensor *       mul_a   = cgraph->nodes[idxs[5]];

    auto unwrap_u_to_add = [&](const ggml_tensor * mm_w_cand, int mm_w_idx, int * u_view_idxs, int & n_uv) -> bool {
        n_uv = 0;
        const ggml_tensor * t = mm_w_cand->src[1];
        while (t != nullptr && t != u_add) {
            if (n_uv >= 4 || (t->op != GGML_OP_RESHAPE && !(t->op == GGML_OP_VIEW && t->view_offs == 0)) ||
                    t->view_src == nullptr) {
                return false;
            }
            int found_idx = -1;
            for (int k = i + 1; k < mm_w_idx; ++k) {
                if (cgraph->nodes[k] == t) {
                    found_idx = k;
                    break;
                }
            }
            if (found_idx < 0) {
                return false;
            }
            u_view_idxs[n_uv++] = found_idx;
            t = t->view_src;
        }
        return t == u_add;
    };

    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_w   = nullptr;
    int u_view_idxs[4];
    int n_uv = 0;
    if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm0, mm1, add_dst, mm_a, rmsn_a, mul_a, u_add) &&
            unwrap_u_to_add(mm1, idxs[1], u_view_idxs, n_uv)) {
        mm_mix = mm0;
        mm_w   = mm1;
    } else if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm1, mm0, add_dst, mm_a, rmsn_a, mul_a, u_add) &&
            unwrap_u_to_add(mm0, idxs[0], u_view_idxs, n_uv)) {
        mm_mix = mm1;
        mm_w   = mm0;
    } else {
        return 0;
    }

    const ggml_tensor * streams = mm_mix->src[1];
    const bool streams_in_place = streams->data == add_dst->data &&
                                  streams->type == add_dst->type &&
                                  ggml_nbytes(streams) == ggml_nbytes(add_dst) &&
                                  ggml_is_contiguous(streams) &&
                                  ggml_is_contiguous(add_dst);
    const ggml_tensor * may_alias = streams_in_place ? streams : nullptr;
    if (u_add->src[0] == streams || u_add->src[1] == streams) {
        return 0;
    }

    auto push_read_chain = [&](int idx_mm, int idx_rmsn, int idx_mul, int * sub_idxs, int & n_sub) -> bool {
        const ggml_tensor * mm_node   = cgraph->nodes[idx_mm];
        const ggml_tensor * rmsn_node = cgraph->nodes[idx_rmsn];
        const ggml_tensor * rms_in    = rmsn_node->src[0];
        sub_idxs[n_sub++] = idx_mm;
        if (rms_in != mm_node) {
            int rms_in_idx = -1;
            for (int k = idx_mm + 1; k < idx_rmsn; ++k) {
                if (cgraph->nodes[k] == rms_in) {
                    rms_in_idx = k;
                    break;
                }
            }
            if (rms_in_idx < 0) {
                return false;
            }
            sub_idxs[n_sub++] = rms_in_idx;
        }
        sub_idxs[n_sub++] = idx_rmsn;
        sub_idxs[n_sub++] = idx_mul;
        return true;
    };

    auto finalize_sub_ops = [&](int * sub_idxs, ggml_op * sub_ops, int & n_sub) {
        std::sort(sub_idxs, sub_idxs + n_sub);
        n_sub = (int) (std::unique(sub_idxs, sub_idxs + n_sub) - sub_idxs);
        for (int k = 0; k < n_sub; ++k) {
            sub_ops[k] = cgraph->nodes[sub_idxs[k]]->op;
        }
    };

    // Try dual (u_add + write + read_a + read_b) first.
    const ggml_op rd_ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
    if (collect_ops(idxs[5] + 1, rd_ops, 3, idxs + 6)) {
        const ggml_tensor * mm_b   = cgraph->nodes[idxs[6]];
        const ggml_tensor * rmsn_b = cgraph->nodes[idxs[7]];
        ggml_tensor *       mul_b  = cgraph->nodes[idxs[8]];
        if (ggml_cuda_nemochonk_hc_write_read_norm_dual_supported(mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add)) {
            int     sub_idxs[16];
            ggml_op sub_ops[16];
            int     n_sub = 0;
            sub_idxs[n_sub++] = i;
            for (int k = 0; k < n_uv; ++k) {
                sub_idxs[n_sub++] = u_view_idxs[k];
            }
            for (int k = 0; k < 3; ++k) {
                sub_idxs[n_sub++] = idxs[k];
            }
            if (push_read_chain(idxs[3], idxs[4], idxs[5], sub_idxs, n_sub) &&
                    push_read_chain(idxs[6], idxs[7], idxs[8], sub_idxs, n_sub)) {
                finalize_sub_ops(sub_idxs, sub_ops, n_sub);
                const int outs[3]      = { idxs[2], idxs[5], idxs[8] };
                const int read_outs[2] = { idxs[5], idxs[8] };
                const int span         = idxs[8] - i + 1;
                const bool ok_sub = ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, 3);
                const bool ok_wr  = ok_sub && ggml_cuda_check_fusion_memory_ranges(cgraph, i, span, &idxs[2], 1, may_alias, true);
                const bool ok_rd  = ok_wr  && ggml_cuda_check_fusion_memory_ranges(cgraph, i, span, read_outs, 2, nullptr, true);
                const bool ok_u   = ok_rd  &&
                                    !ggml_cuda_tensors_overlap(u_add->src[0], add_dst) &&
                                    !ggml_cuda_tensors_overlap(u_add->src[1], add_dst) &&
                                    !ggml_cuda_tensors_overlap(u_add->src[0], mul_a) &&
                                    !ggml_cuda_tensors_overlap(u_add->src[1], mul_a) &&
                                    !ggml_cuda_tensors_overlap(u_add->src[0], mul_b) &&
                                    !ggml_cuda_tensors_overlap(u_add->src[1], mul_b);
                const bool ok_out = ok_u   &&
                                    !ggml_cuda_tensors_overlap(add_dst, mul_a) &&
                                    !ggml_cuda_tensors_overlap(add_dst, mul_b) &&
                                    !ggml_cuda_tensors_overlap(mul_a, mul_b);
                if (ok_out) {
                    ggml_cuda_op_nemochonk_hc_write_read_norm_dual(
                            *cuda_ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add);
                    return idxs[8] - i;
                }
            }
        }
    }

    // Fall back to single (u_add + write + read_a).
    int     sub_idxs[12];
    ggml_op sub_ops[12];
    int     n_sub = 0;
    sub_idxs[n_sub++] = i;
    for (int k = 0; k < n_uv; ++k) {
        sub_idxs[n_sub++] = u_view_idxs[k];
    }
    for (int k = 0; k < 3; ++k) {
        sub_idxs[n_sub++] = idxs[k];
    }
    if (!push_read_chain(idxs[3], idxs[4], idxs[5], sub_idxs, n_sub)) {
        return 0;
    }
    finalize_sub_ops(sub_idxs, sub_ops, n_sub);

    const int outs[2] = { idxs[2], idxs[5] };
    const int span    = idxs[5] - i + 1;
    const bool ok_sub = ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, 2);
    const bool ok_wr  = ok_sub && ggml_cuda_check_fusion_memory_ranges(cgraph, i, span, &idxs[2], 1, may_alias, true);
    const bool ok_rd  = ok_wr  && ggml_cuda_check_fusion_memory_ranges(cgraph, i, span, &idxs[5], 1, nullptr, true);
    const bool ok_u   = ok_rd  &&
                        !ggml_cuda_tensors_overlap(u_add->src[0], add_dst) &&
                        !ggml_cuda_tensors_overlap(u_add->src[1], add_dst) &&
                        !ggml_cuda_tensors_overlap(u_add->src[0], mul_a) &&
                        !ggml_cuda_tensors_overlap(u_add->src[1], mul_a);
    const bool ok_oa  = ok_u   && !ggml_cuda_tensors_overlap(add_dst, mul_a);
    if (!ok_oa) {
        return 0;
    }

    ggml_cuda_op_nemochonk_hc_write_read_norm(*cuda_ctx, mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, u_add);
    return idxs[5] - i;
}

// NemoChonk streams = mix @ streams + w @ u (skip RESHAPE/view/no-op nodes between the MUL_MATs and ADD)
static int ggml_cuda_try_fuse_nemochonk_hc_write_mix_add(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[3] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD };
    int idxs[3];

    int j = i;
    for (int k = 0; k < 3; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }

    const ggml_tensor * mm0     = cgraph->nodes[idxs[0]];
    const ggml_tensor * mm1     = cgraph->nodes[idxs[1]];
    ggml_tensor *       add_dst = cgraph->nodes[idxs[2]];

    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_w   = nullptr;
    if (ggml_cuda_nemochonk_hc_write_mix_add_supported(mm0, mm1, add_dst)) {
        mm_mix = mm0;
        mm_w   = mm1;
    } else if (ggml_cuda_nemochonk_hc_write_mix_add_supported(mm1, mm0, add_dst)) {
        mm_mix = mm1;
        mm_w   = mm0;
    } else {
        return 0;
    }

    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, &idxs[2], 1)) {
        return 0;
    }

    // Allow exact in-place add_dst == streams; disallow aliasing u, mix, w, or partial overlap with streams.
    const ggml_tensor * streams = mm_mix->src[1];
    const bool streams_in_place = streams->data == add_dst->data &&
                                  streams->type == add_dst->type &&
                                  ggml_nbytes(streams) == ggml_nbytes(add_dst) &&
                                  ggml_is_contiguous(streams) &&
                                  ggml_is_contiguous(add_dst);
    const ggml_tensor * may_alias = streams_in_place ? streams : nullptr;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], idxs[2] - idxs[0] + 1, &idxs[2], 1, may_alias, true)) {
        return 0;
    }

    ggml_cuda_op_nemochonk_hc_write_mix_add(*cuda_ctx, mm_mix, mm_w, add_dst);
    return idxs[2] - i;
}

// NemoChonk cur = rms_norm(reshape(weights @ streams)) * norm (skip RESHAPE/view/no-op nodes)
static int ggml_cuda_try_fuse_nemochonk_hc_read_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
    int idxs[3];

    int j = i;
    for (int k = 0; k < 3; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }

    const ggml_tensor * mm_node   = cgraph->nodes[idxs[0]];
    const ggml_tensor * rmsn_node = cgraph->nodes[idxs[1]];
    ggml_tensor *       mul_node  = cgraph->nodes[idxs[2]];

    if (!ggml_cuda_nemochonk_hc_read_norm_supported(mm_node, rmsn_node, mul_node)) {
        return 0;
    }

    // Include the optional RESHAPE (mm_node -> rms_in) in the subgraph check because
    // ggml_node_has_n_uses rejects views (view_src != nullptr) and ggml_can_fuse_subgraph_ext
    // requires intermediate src edges (mm_node -> rms_in -> rmsn_node) to be inside node_idxs.
    const ggml_tensor * rms_in = rmsn_node->src[0];
    int     sub_idxs[4];
    ggml_op sub_ops[4];
    int     n_sub = 0;
    sub_idxs[n_sub]  = idxs[0];
    sub_ops[n_sub++] = GGML_OP_MUL_MAT;
    if (rms_in != mm_node) {
        int rms_in_idx = -1;
        for (int k = idxs[0] + 1; k < idxs[1]; ++k) {
            if (cgraph->nodes[k] == rms_in) {
                rms_in_idx = k;
                break;
            }
        }
        if (rms_in_idx < 0) {
            return 0;
        }
        sub_idxs[n_sub]  = rms_in_idx;
        sub_ops[n_sub++] = rms_in->op;
    }
    sub_idxs[n_sub]  = idxs[1];
    sub_ops[n_sub++] = GGML_OP_RMS_NORM;
    sub_idxs[n_sub]  = idxs[2];
    sub_ops[n_sub++] = GGML_OP_MUL;

    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, &idxs[2], 1)) {
        return 0;
    }

    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], idxs[2] - idxs[0] + 1, &idxs[2], 1, nullptr, true)) {
        return 0;
    }

    ggml_cuda_op_nemochonk_hc_read_norm(*cuda_ctx, mm_node, rmsn_node, mul_node);
    return idxs[2] - i;
}

// NemoChonk dual HC read: cur = hc_read(hc_attn_read, attn_norm) and shortcut = hc_read(hc_moe_read, ffn_pre_exp_norm)
// reading the exact same `streams` tensor.
static int ggml_cuda_try_fuse_nemochonk_hc_read_norm_dual(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
        GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    int idxs[6];

    int j = i;
    for (int k = 0; k < 6; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }

    const ggml_tensor * mm_a   = cgraph->nodes[idxs[0]];
    const ggml_tensor * rmsn_a = cgraph->nodes[idxs[1]];
    ggml_tensor *       mul_a  = cgraph->nodes[idxs[2]];
    const ggml_tensor * mm_b   = cgraph->nodes[idxs[3]];
    const ggml_tensor * rmsn_b = cgraph->nodes[idxs[4]];
    ggml_tensor *       mul_b  = cgraph->nodes[idxs[5]];

    if (!ggml_cuda_nemochonk_hc_read_norm_dual_supported(mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b)) {
        return 0;
    }

    int     sub_idxs[8];
    ggml_op sub_ops[8];
    int     n_sub = 0;

    auto push_chain = [&](int idx_mm, int idx_rmsn, int idx_mul) -> bool {
        const ggml_tensor * mm_node   = cgraph->nodes[idx_mm];
        const ggml_tensor * rmsn_node = cgraph->nodes[idx_rmsn];
        const ggml_tensor * rms_in    = rmsn_node->src[0];
        sub_idxs[n_sub]  = idx_mm;
        sub_ops[n_sub++] = GGML_OP_MUL_MAT;
        if (rms_in != mm_node) {
            int rms_in_idx = -1;
            for (int k = idx_mm + 1; k < idx_rmsn; ++k) {
                if (cgraph->nodes[k] == rms_in) {
                    rms_in_idx = k;
                    break;
                }
            }
            if (rms_in_idx < 0) {
                return false;
            }
            sub_idxs[n_sub]  = rms_in_idx;
            sub_ops[n_sub++] = rms_in->op;
        }
        sub_idxs[n_sub]  = idx_rmsn;
        sub_ops[n_sub++] = GGML_OP_RMS_NORM;
        sub_idxs[n_sub]  = idx_mul;
        sub_ops[n_sub++] = GGML_OP_MUL;
        return true;
    };

    if (!push_chain(idxs[0], idxs[1], idxs[2]) || !push_chain(idxs[3], idxs[4], idxs[5])) {
        return 0;
    }

    const int outs[2] = { idxs[2], idxs[5] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, 2)) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], idxs[5] - idxs[0] + 1, outs, 2, nullptr, true)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mul_a, mul_b)) {
        return 0;
    }

    ggml_cuda_op_nemochonk_hc_read_norm_dual(*cuda_ctx, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b);
    return idxs[5] - i;
}

// Gather NemoChonk's second HC read (hc_moe_read -> [reshape] -> rms_norm -> mul) immediately after
// hc_attn_read's mul when both read the exact same unmodified `streams` tensor, and add alloc deps.
static void ggml_cuda_gather_nemochonk_hc_read_dual(
        ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params, bool for_meta = false) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC_READ_DUAL");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return;
    }

    const ggml_tensor * mm_a = cgraph->nodes[i];
    if (mm_a->op != GGML_OP_MUL_MAT || mm_a->src[0] == nullptr || mm_a->src[1] == nullptr || mm_a->src[1]->ne[0] != 3) {
        return;
    }

    auto parse_hc_read = [&](int start, int & idx_mm, int & idx_rms_in, int & idx_rmsn, int & idx_mul) -> bool {
        int j = start;
        idx_mm = j++;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_RMS_NORM) {
            return false;
        }
        idx_rmsn = j++;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL) {
            return false;
        }
        idx_mul = j;

        const ggml_tensor * mm_n   = cgraph->nodes[idx_mm];
        const ggml_tensor * rmsn_n = cgraph->nodes[idx_rmsn];
        const ggml_tensor * mul_n  = cgraph->nodes[idx_mul];
        if (!ggml_cuda_nemochonk_hc_read_norm_supported(mm_n, rmsn_n, mul_n)) {
            return false;
        }
        const ggml_tensor * rms_in = rmsn_n->src[0];
        idx_rms_in = -1;
        if (rms_in != mm_n) {
            for (int k = idx_mm + 1; k < idx_rmsn; ++k) {
                if (cgraph->nodes[k] == rms_in) {
                    idx_rms_in = k;
                    break;
                }
            }
            if (idx_rms_in < 0) {
                return false;
            }
        }
        if ((mm_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                (rmsn_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                !(mm_n->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !(rmsn_n->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !(mul_n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (idx_rms_in >= 0) {
            const ggml_tensor * ri = cgraph->nodes[idx_rms_in];
            if ((ri->flags & GGML_TENSOR_FLAG_OUTPUT) || ri->view_src != mm_n || ggml_node_get_use_count(cgraph, idx_rms_in) != 1) {
                return false;
            }
        }
        if (!ggml_node_has_n_uses(cgraph, idx_mm, 1) || !ggml_node_has_n_uses(cgraph, idx_rmsn, 1)) {
            return false;
        }
        return true;
    };

    int idx_mm_a = -1, idx_ri_a = -1, idx_rmsn_a = -1, idx_mul_a = -1;
    if (!parse_hc_read(i, idx_mm_a, idx_ri_a, idx_rmsn_a, idx_mul_a)) {
        return;
    }

    const ggml_tensor * rmsn_a  = cgraph->nodes[idx_rmsn_a];
    ggml_tensor *       mul_a   = cgraph->nodes[idx_mul_a];
    const ggml_tensor * w_a     = mm_a->src[0];
    const ggml_tensor * streams = mm_a->src[1];
    const ggml_tensor * norm_a  = (mul_a->src[0] == rmsn_a) ? mul_a->src[1] : mul_a->src[0];

    for (int s = idx_mul_a + 1; s < cgraph->n_nodes; ++s) {
        const ggml_tensor * cand = cgraph->nodes[s];
        if (cand->op == GGML_OP_MUL_MAT && cand->src[1] == streams) {
            int idx_mm_b = -1, idx_ri_b = -1, idx_rmsn_b = -1, idx_mul_b = -1;
            if (!parse_hc_read(s, idx_mm_b, idx_ri_b, idx_rmsn_b, idx_mul_b)) {
                continue;
            }
            const ggml_tensor * mm_b   = cgraph->nodes[idx_mm_b];
            const ggml_tensor * rmsn_b = cgraph->nodes[idx_rmsn_b];
            ggml_tensor *       mul_b  = cgraph->nodes[idx_mul_b];
            if (!ggml_cuda_nemochonk_hc_read_norm_dual_supported(mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b)) {
                continue;
            }
            const ggml_tensor * w_b    = mm_b->src[0];
            const ggml_tensor * norm_b = (mul_b->src[0] == rmsn_b) ? mul_b->src[1] : mul_b->src[0];

            std::vector<int> moved;
            moved.reserve(4);
            moved.push_back(idx_mm_b);
            if (idx_ri_b >= 0) {
                moved.push_back(idx_ri_b);
            }
            moved.push_back(idx_rmsn_b);
            moved.push_back(idx_mul_b);

            auto is_moved_idx = [&](int k) {
                return std::find(moved.begin(), moved.end(), k) != moved.end();
            };

            bool need_gather = false;
            for (int k = idx_mul_a + 1; k < idx_mul_b; ++k) {
                if (!is_moved_idx(k) && !ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    need_gather = true;
                    break;
                }
            }

            if (need_gather) {
                std::vector<ggml_tensor *> run;
                std::vector<ggml_tensor *> kept;
                run.reserve(moved.size());
                kept.reserve((size_t) (idx_mul_b - idx_mul_a));
                for (int k = idx_mul_a + 1; k <= idx_mul_b; ++k) {
                    if (is_moved_idx(k)) {
                        run.push_back(cgraph->nodes[k]);
                    } else {
                        kept.push_back(cgraph->nodes[k]);
                    }
                }
                auto is_in_run = [&](const ggml_tensor * t) {
                    return t != nullptr && std::find(run.begin(), run.end(), t) != run.end();
                };
                for (const ggml_tensor * t : kept) {
                    if ((for_meta && ggml_cuda_is_meta_barrier_op(t)) ||
                            t == streams || t == w_b || t == norm_b ||
                            ggml_cuda_node_writes_into(t, streams) ||
                            ggml_cuda_node_writes_into(t, w_b) ||
                            ggml_cuda_node_writes_into(t, norm_b) ||
                            is_in_run(t->view_src)) {
                        return;
                    }
                    for (int src_i = 0; src_i < GGML_MAX_SRC; ++src_i) {
                        if (is_in_run(t->src[src_i])) {
                            return;
                        }
                    }
                }
                // Move chain B immediately after mul_a while preserving relative order of run and kept.
                int pos = idx_mul_a + 1;
                for (ggml_tensor * t : run) {
                    cgraph->nodes[pos++] = t;
                }
                for (ggml_tensor * t : kept) {
                    cgraph->nodes[pos++] = t;
                }
            }

            auto add_alloc_dep_with_root = [&](const ggml_tensor * t, ggml_tensor * until) {
                if (t == nullptr) {
                    return;
                }
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until);
                const ggml_tensor * root = ggml_cuda_view_root(t);
                if (root != nullptr && root != t) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root), until);
                }
            };
            for (const ggml_tensor * t : { streams, w_a, norm_a, w_b, norm_b, (const ggml_tensor *) mul_a }) {
                add_alloc_dep_with_root(t, mul_b);
            }
            for (const ggml_tensor * t : { streams, w_b, norm_b }) {
                add_alloc_dep_with_root(t, mul_a);
            }
            return;
        }
        if (cand == streams || ggml_cuda_node_writes_into(cand, streams)) {
            return;
        }
    }
}

// Fused dual small-output Q8_0 matmul sharing input x (e.g. NemoChonk ssm_beta + ssm_alpha).
static int ggml_cuda_try_fuse_dual_mm_q8_0(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[2] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
    int idxs[2];

    int j = i;
    for (int k = 0; k < 2; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }

    ggml_tensor * mm_a = cgraph->nodes[idxs[0]];
    ggml_tensor * mm_b = cgraph->nodes[idxs[1]];
    const bool any_planar = ggml_cuda_any_fn_planar(mm_a->src[0]) || ggml_cuda_any_fn_planar(mm_b->src[0]);
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool use_f16_prefill     = ggml_cuda_dual_mm_q8_0_f16_prefill_sm60_supported(mm_a, mm_b, cc);
    const bool use_small_m_prefill = !any_planar && !use_f16_prefill && ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60_supported(mm_a, mm_b, cc);
    const bool use_sm60_decode     = !any_planar && !use_f16_prefill && !use_small_m_prefill &&
                                     ggml_cuda_dual_mm_q8_0_decode_sm60_supported(mm_a, mm_b, cc);
    if (!use_f16_prefill && !use_small_m_prefill && !use_sm60_decode && (any_planar || !ggml_cuda_dual_mm_q8_0_supported(mm_a, mm_b))) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, idxs, 2)) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], idxs[1] - idxs[0] + 1, idxs, 2, nullptr, true)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mm_a, mm_b)) {
        return 0;
    }

    if (use_f16_prefill) {
        ggml_cuda_op_dual_mm_q8_0_f16_prefill_sm60(*cuda_ctx, mm_a, mm_b, mm_a, mm_b);
    } else if (use_small_m_prefill) {
        ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60(*cuda_ctx, mm_a, mm_b, mm_a, mm_b);
    } else if (use_sm60_decode) {
        ggml_cuda_op_dual_mm_q8_0_decode_sm60(*cuda_ctx, mm_a, mm_b, mm_a, mm_b);
    } else {
        ggml_cuda_op_dual_mm_q8_0(*cuda_ctx, mm_a, mm_b, mm_a, mm_b);
    }
    return idxs[1] - i;
}

// Collect 2..6 consecutive MUL_MAT nodes sharing contiguous F32 src1 with Q4_0/Q5_0/F16 or Q8_0 weights (K >= 32),
// skipping pure views/no-ops. Small-output Q8_0 (ne1 >= 1) joins when GGML_CUDA_Q8_0_SMALL_F16_CACHE=1 so GDN
// wq/wk/wv/wg/beta/alpha (6-way) and MQA indexer_attn_k/indexer_proj fuse into one FUSED_MULTI_MM decode launch.
static int ggml_cuda_collect_multi_mul_mat(const ggml_cgraph * cgraph, int i, int idxs[6], ggml_tensor * mms[6]) {
    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_MUL_MAT || first->type != GGML_TYPE_F32 ||
            first->src[0] == nullptr || first->src[1] == nullptr) {
        return 0;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1->ne[0] < 32 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
        return 0;
    }
    const bool q8_small_f16 = ggml_cuda_q8_0_small_f16_cache_enabled();
    const auto weight_ok = [q8_small_f16](const ggml_tensor * mm) {
        const ggml_tensor * w = mm->src[0];
        return w != nullptr &&
               (w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q5_0 || w->type == GGML_TYPE_F16 ||
                (w->type == GGML_TYPE_Q8_0 && (w->ne[1] >= 64 || (q8_small_f16 && w->ne[1] >= 1)))) &&
               w->buffer != nullptr &&
               ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               w->ne[0] >= 32 && w->ne[2] == 1 && w->ne[3] == 1 &&
               mm->ne[2] == 1 && mm->ne[3] == 1 && mm->type == GGML_TYPE_F32 &&
               ggml_get_src_scale(mm, 0) == nullptr && ggml_get_src_scale(mm, 1) == nullptr;
    };
    if (!weight_ok(first)) {
        return 0;
    }
    idxs[0] = i;
    mms[0]  = cgraph->nodes[i];
    int count = 1;
    int j = i + 1;
    while (count < 6 && j < cgraph->n_nodes) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes) {
            break;
        }
        ggml_tensor * cand = cgraph->nodes[j];
        if (cand->op != GGML_OP_MUL_MAT || cand->src[1] != src1 || !weight_ok(cand)) {
            break;
        }
        bool reads_prev = false;
        for (int a = 0; a < count; ++a) {
            if (cand->src[0] == mms[a]) {
                reads_prev = true;
                break;
            }
        }
        if (reads_prev) {
            break;
        }
        idxs[count] = j;
        mms[count]  = cand;
        ++count;
        ++j;
    }
    // Do not steal MUL_MAT nodes feeding an immediately following GLU op on Volta+ (sm_60 skips mul_mat_vec_q GLU fusion).
    if (count >= 2 && ggml_cuda_info().devices[ggml_cuda_get_device()].cc >= GGML_CUDA_CC_VOLTA) {
        int next = idxs[count - 1] + 1;
        while (next < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[next])) {
            ++next;
        }
        if (next < cgraph->n_nodes && cgraph->nodes[next]->op == GGML_OP_GLU) {
            const ggml_tensor * glu = cgraph->nodes[next];
            for (int a = 0; a < count; ++a) {
                if (glu->src[0] == mms[a] || glu->src[1] == mms[a]) {
                    count = a;
                    break;
                }
            }
        }
    }
    return count >= 2 ? count : 0;
}

static int ggml_cuda_try_fuse_multi_mul_mat(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool prefill_enabled = getenv("GGML_CUDA_FN_MULTI_MM_PREFILL") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_PREFILL")) != 0;
    static const bool decode_enabled = getenv("GGML_CUDA_FN_MULTI_MM_DECODE") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_DECODE")) != 0;
    if (!prefill_enabled && !decode_enabled) {
        return 0;
    }

    int           idxs[6];
    ggml_tensor * mms[6];
    const int count = ggml_cuda_collect_multi_mul_mat(cgraph, i, idxs, mms);
    if (count < 2) {
        return 0;
    }

    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const ggml_op ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
    };
    for (int k = count; k >= 2; --k) {
        bool any_planar = false;
        for (int a = 0; a < k; ++a) {
            if (ggml_cuda_any_fn_planar(mms[a]->src[0])) {
                any_planar = true;
                break;
            }
        }
        const bool use_prefill    = ggml_cuda_multi_mul_mat_prefill_supported(mms, k, cc);
        const bool use_decode_mm  = !any_planar && !use_prefill && ggml_cuda_multi_mul_mat_decode_sm60_supported(mms, k, cc);
        const bool use_decode_a16 = !any_planar && !use_prefill && !use_decode_mm && ggml_cuda_mul_mat_vec_q5_0_a16_multi_supported(mms, k, cc);
        if (!use_prefill && !use_decode_mm && !use_decode_a16) {
            continue;
        }
        if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, k, ops, idxs, k)) {
            continue;
        }
        if (!ggml_cuda_check_fusion_memory_ranges(cgraph, idxs[0], idxs[k - 1] - idxs[0] + 1, idxs, k, nullptr, true)) {
            continue;
        }
        bool overlap = false;
        for (int a = 0; a < k && !overlap; ++a) {
            for (int b = a + 1; b < k; ++b) {
                if (ggml_cuda_tensors_overlap(mms[a], mms[b])) {
                    overlap = true;
                    break;
                }
            }
        }
        if (overlap) {
            continue;
        }
        const char * path_name = nullptr;
        if (use_prefill) {
            ggml_cuda_op_multi_mul_mat_prefill(*cuda_ctx, mms, k);
            path_name = "prefill";
        } else if (use_decode_mm) {
            ggml_cuda_op_multi_mul_mat_decode_sm60(*cuda_ctx, mms, k);
            path_name = "decode_mm";
        } else {
            ggml_cuda_mul_mat_vec_q5_0_a16_multi(*cuda_ctx, mms, k);
            path_name = "a16_multi";
        }
        static const bool w6e_prof_mm = getenv("LLAMA_W6E_PROF") != nullptr && atoi(getenv("LLAMA_W6E_PROF")) != 0;
        if (w6e_prof_mm) {
            static int n_logged_mm = 0;
            if (n_logged_mm < 16) {
                ++n_logged_mm;
                fprintf(stderr, "[FUSED_MULTI_MM] path=%s k=%d T=%lld mms=[",
                        path_name, k, (long long) mms[0]->src[1]->ne[1]);
                for (int a = 0; a < k; ++a) {
                    fprintf(stderr, "%s%s:%s(%lld)", a > 0 ? "," : "",
                            mms[a]->src[0]->name, ggml_type_name(mms[a]->src[0]->type),
                            (long long) mms[a]->src[0]->ne[1]);
                }
                fprintf(stderr, "]\n");
            }
        }
        return idxs[k - 1] - i;
    }
    return 0;
}

static void ggml_cuda_add_multi_mul_mat_alloc_deps(ggml_cgraph * cgraph, int & i, ggml_backend_graph_optimize_params * params) {
    static const bool prefill_enabled = getenv("GGML_CUDA_FN_MULTI_MM_PREFILL") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_PREFILL")) != 0;
    static const bool decode_enabled = getenv("GGML_CUDA_FN_MULTI_MM_DECODE") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_DECODE")) != 0;
    if (!prefill_enabled && !decode_enabled) {
        return;
    }
    int           idxs[6];
    ggml_tensor * mms[6];
    const int k = ggml_cuda_collect_multi_mul_mat(cgraph, i, idxs, mms);
    if (k < 2) {
        return;
    }
    ggml_tensor * src1 = mms[0]->src[1];
    ggml_tensor * last = mms[k - 1];
    params->add_alloc_dep(params->user_data, src1, last);
    for (int a = 0; a < k - 1; ++a) {
        params->add_alloc_dep(params->user_data, mms[a], last);
    }
    i = idxs[k - 1];
}

// ============================================================================
// A3: Fused RMS_NORM(768) + MUL(w_norm) + MUL_MAT(Q5_0, [768, M]) -> mm_n
// Keeps mm_n output intact so FUSED_ADD_HC_WRITE_READ[_DUAL] still fires 28/28x.
// ============================================================================
struct ggml_cuda_rms_norm_mul_mm_q5_match {
    int                 idxs[3] = { -1, -1, -1 };
    const ggml_tensor * x       = nullptr;
    const ggml_tensor * w_norm  = nullptr;
    const ggml_tensor * w_mm    = nullptr;
    ggml_tensor *       rms_n   = nullptr;
    ggml_tensor *       mul_n   = nullptr;
    ggml_tensor *       mm_n    = nullptr;
    float               eps     = 0.0f;
};

static bool ggml_cuda_match_rms_norm_mul_mm_q5(
        const ggml_cgraph * cgraph, int i, const int cc, const bool check_mem,
        ggml_cuda_rms_norm_mul_mm_q5_match & m) {
    m = {};
    if (i < 0 || i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return false;
    }
    const ggml_op want[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT };
    int j = i;
    for (int k = 0; k < 3; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != want[k]) {
            return false;
        }
        m.idxs[k] = j;
    }

    m.rms_n = cgraph->nodes[m.idxs[0]];
    m.mul_n = cgraph->nodes[m.idxs[1]];
    m.mm_n  = cgraph->nodes[m.idxs[2]];
    m.x     = m.rms_n->src[0];
    m.w_norm = (m.mul_n->src[0] == m.rms_n) ? m.mul_n->src[1] :
               (m.mul_n->src[1] == m.rms_n) ? m.mul_n->src[0] : nullptr;
    m.w_mm   = m.mm_n->src[0];

    if (m.x == nullptr || m.w_norm == nullptr || m.w_mm == nullptr ||
            m.mm_n->src[1] != m.mul_n || m.w_norm == m.rms_n) {
        return false;
    }
    if (ggml_get_src_scale(m.mm_n, 0) != nullptr || ggml_get_src_scale(m.mm_n, 1) != nullptr) {
        return false;
    }
    if (!ggml_are_same_shape(m.x, m.rms_n) || !ggml_are_same_shape(m.rms_n, m.mul_n)) {
        return false;
    }
    memcpy(&m.eps, m.rms_n->op_params, sizeof(float));
    if (m.eps < 0.0f) {
        return false;
    }
    if (ggml_cuda_any_fn_planar(m.w_mm)) {
        return false;
    }
    if (!ggml_cuda_rms_norm_mul_mm_q5_0_a16_supported(m.x, m.w_norm, m.w_mm, m.mm_n, cc, check_mem)) {
        return false;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, m.idxs, 3, want, &m.idxs[2], 1)) {
        return false;
    }
    if (!check_mem) {
        return true;
    }
    if (ggml_cuda_convert_scratch(m.mul_n) != nullptr) {
        return false;
    }
    if (m.x->buffer == nullptr || m.w_norm->buffer == nullptr ||
            m.w_mm->buffer == nullptr || m.mm_n->buffer == nullptr) {
        return false;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, m.idxs[0], m.idxs[2] - m.idxs[0] + 1, &m.idxs[2], 1, nullptr, true)) {
        return false;
    }
    if (ggml_cuda_tensors_overlap(m.mm_n, m.x) ||
            ggml_cuda_tensors_overlap(m.mm_n, m.w_norm) ||
            ggml_cuda_tensors_overlap(m.mm_n, m.w_mm)) {
        return false;
    }
    return true;
}

static int ggml_cuda_try_fuse_rms_norm_mul_mm_q5(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    ggml_cuda_rms_norm_mul_mm_q5_match m;
    if (!ggml_cuda_match_rms_norm_mul_mm_q5(cgraph, i, cc, /*check_mem =*/ true, m)) {
        return 0;
    }
    ggml_cuda_rms_norm_mul_mm_q5_0_a16(*cuda_ctx, m.x, m.w_norm, m.eps, m.w_mm, m.mm_n);
    return m.idxs[2] - i;
}

static void ggml_cuda_add_rms_norm_mul_mm_q5_alloc_deps(
        const ggml_cgraph * cgraph, int & i, const int cc, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_rms_norm_mul_mm_q5_match m;
    if (!ggml_cuda_match_rms_norm_mul_mm_q5(cgraph, i, cc, /*check_mem =*/ false, m)) {
        return;
    }
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.x), m.mm_n);
    const ggml_tensor * x_root = ggml_cuda_view_root(m.x);
    if (x_root != nullptr && x_root != m.x) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x_root), m.mm_n);
    }
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.w_norm), m.mm_n);
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.w_mm), m.mm_n);
    i = m.idxs[2];
}

// ============================================================================
// A4: Fused Router+Latent Multi-MM (k=2) + TopK-MoE (512 experts, 1 <= T <= 8).
// ============================================================================
struct ggml_cuda_router_latent_topk_match {
    ggml_tensor *           router_mm   = nullptr;
    ggml_tensor *           latent_mm   = nullptr;
    ggml_tensor *           weights     = nullptr;
    ggml_tensor *           ids         = nullptr;
    const ggml_tensor *     denom       = nullptr;
    const ggml_tensor *     scale       = nullptr;
    const ggml_tensor *     bias        = nullptr;
    ggml_cuda_topk_moe_args topk_args   = {};
    int                     router_idx  = -1;
    int                     latent_idx  = -1;
    int                     ids_idx     = -1;
    int                     weights_idx = -1;
};

static bool ggml_cuda_match_router_latent_topk(
        const ggml_cgraph * cgraph, int i, const int cc, const bool check_mem,
        ggml_cuda_router_latent_topk_match & m) {
    m = {};
    int           mm_idxs[6];
    ggml_tensor * mms[6];
    const int count = ggml_cuda_collect_multi_mul_mat(cgraph, i, mm_idxs, mms);
    if (count != 2) {
        return false;
    }

    int topk_start = mm_idxs[1] + 1;
    while (topk_start < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[topk_start])) {
        ++topk_start;
    }
    if (topk_start >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * topk_first = cgraph->nodes[topk_start];
    if (topk_first->op != GGML_OP_UNARY && topk_first->op != GGML_OP_SOFT_MAX) {
        return false;
    }

    if (!ggml_cuda_topk_moe_fusion(cgraph, topk_start, m.topk_args) ||
            m.topk_args.delayed_softmax || m.topk_args.n_groups != 0) {
        return false;
    }

    const ggml_tensor * logits_src = topk_first->src[0];
    int router_slot = -1;
    if (logits_src == mms[0]) {
        router_slot = 0;
    } else if (logits_src == mms[1]) {
        router_slot = 1;
    } else {
        return false;
    }

    m.router_mm  = mms[router_slot];
    m.latent_mm  = mms[1 - router_slot];
    m.router_idx = mm_idxs[router_slot];
    m.latent_idx = mm_idxs[1 - router_slot];

    std::vector<ggml_op> topk_ops;
    topk_ops.reserve(13);
    if (m.topk_args.sigmoid) {
        topk_ops.push_back(GGML_OP_UNARY);
    } else if (m.topk_args.sqrt_softplus) {
        topk_ops.insert(topk_ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
    } else {
        topk_ops.push_back(GGML_OP_SOFT_MAX);
    }
    topk_ops.push_back(GGML_OP_RESHAPE);
    if (m.topk_args.prob_bias) {
        topk_ops.push_back(GGML_OP_ADD);
        m.bias = cgraph->nodes[topk_start + (int) topk_ops.size() - 1]->src[1];
    }
    topk_ops.insert(topk_ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
    m.ids_idx = topk_start + (int) topk_ops.size() - 2;
    m.ids     = cgraph->nodes[m.ids_idx];

    if (m.topk_args.norm) {
        topk_ops.insert(topk_ops.end(), {
            GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
            m.topk_args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
            GGML_OP_DIV, GGML_OP_RESHAPE
        });
        m.denom = cgraph->nodes[topk_start + (int) topk_ops.size() - 3];
    }
    if (m.topk_args.scale) {
        topk_ops.push_back(GGML_OP_SCALE);
        m.scale = cgraph->nodes[topk_start + (int) topk_ops.size() - 1];
    }
    m.weights_idx = topk_start + (int) topk_ops.size() - 1;
    m.weights     = cgraph->nodes[m.weights_idx];

    if (!ggml_cuda_should_use_topk_moe(topk_first, m.weights, m.router_mm, m.ids)) {
        return false;
    }
    if (ggml_cuda_any_fn_planar(m.router_mm->src[0]) || ggml_cuda_any_fn_planar(m.latent_mm->src[0])) {
        return false;
    }
    if (check_mem && !ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk_supported(
            m.router_mm, m.latent_mm, m.weights, m.ids, m.bias, m.topk_args, cc)) {
        return false;
    }
    if (!check_mem) {
        // Batch-size & pointer-independent check for graph_optimize / alloc_deps.
        const ggml_tensor * w0 = m.router_mm->src[0];
        const ggml_tensor * w1 = m.latent_mm->src[0];
        if (m.router_mm->ne[0] != 512 || m.weights->ne[1] < 1 || m.weights->ne[1] > 32 ||
                (w0->type != GGML_TYPE_F16 && w0->type != GGML_TYPE_Q5_0) ||
                (w1->type != GGML_TYPE_F16 && w1->type != GGML_TYPE_Q5_0)) {
            return false;
        }
    }

    int     sub_idxs[20];
    ggml_op sub_ops[20];
    int     n_sub = 0;
    sub_idxs[n_sub]  = mm_idxs[0];
    sub_ops[n_sub++] = GGML_OP_MUL_MAT;
    sub_idxs[n_sub]  = mm_idxs[1];
    sub_ops[n_sub++] = GGML_OP_MUL_MAT;
    for (int k = 0; k < (int) topk_ops.size(); ++k) {
        if (n_sub >= 20) {
            return false;
        }
        sub_idxs[n_sub]  = topk_start + k;
        sub_ops[n_sub++] = topk_ops[k];
    }

    const int outs[3] = { m.latent_idx, m.ids_idx, m.weights_idx };
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, 3)) {
        return false;
    }
    if (!check_mem) {
        return true;
    }

    const int span = m.weights_idx - mm_idxs[0] + 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, mm_idxs[0], span, outs, 3, nullptr, true)) {
        return false;
    }
    const ggml_tensor * src1 = m.router_mm->src[1];
    if (m.router_mm->buffer == nullptr || m.latent_mm->buffer == nullptr ||
            m.ids->buffer == nullptr || m.weights->buffer == nullptr || src1->buffer == nullptr) {
        return false;
    }
    // router_mm (logits) is written by seg0 CTAs and read via __ldcg by the last seg0 CTA while
    // seg1 CTAs write latent_mm; ensure logits/latent/ids/weights/src1/bias are mutually disjoint.
    const ggml_tensor * bufs[4] = { m.router_mm, m.latent_mm, m.ids, m.weights };
    for (int a = 0; a < 4; ++a) {
        if (ggml_cuda_tensors_overlap(bufs[a], src1)) {
            return false;
        }
        if (m.bias != nullptr && m.bias->buffer != nullptr && ggml_cuda_tensors_overlap(bufs[a], m.bias)) {
            return false;
        }
        for (int b = a + 1; b < 4; ++b) {
            if (ggml_cuda_tensors_overlap(bufs[a], bufs[b])) {
                return false;
            }
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_router_latent_topk(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->curr_stream_no != 0 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    ggml_cuda_router_latent_topk_match m;
    if (!ggml_cuda_match_router_latent_topk(cgraph, i, cc, /*check_mem =*/ true, m)) {
        return 0;
    }
    ggml_cuda_mul_mat_vec_q5_0_a16_multi_router_topk(
            *cuda_ctx, m.router_mm, m.latent_mm, m.weights, m.ids, m.denom, m.scale, m.bias, m.topk_args);
    return m.weights_idx - i;
}

static void ggml_cuda_add_router_latent_topk_alloc_deps(
        const ggml_cgraph * cgraph, int & i, const int cc, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_router_latent_topk_match m;
    if (!ggml_cuda_match_router_latent_topk(cgraph, i, cc, /*check_mem =*/ false, m)) {
        return;
    }
    const ggml_tensor * src1   = m.router_mm->src[1];
    const ggml_tensor * s1root = ggml_cuda_view_root(src1);
    auto keep_until = [&](const ggml_tensor * t, ggml_tensor * until) {
        if (t != nullptr && until != nullptr && t != until) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until);
        }
    };
    for (const ggml_tensor * t : { src1, s1root, (const ggml_tensor *) m.router_mm, m.bias }) {
        keep_until(t, m.latent_mm);
        keep_until(t, m.ids);
        keep_until(t, m.weights);
    }
    keep_until(m.latent_mm, m.ids);
    keep_until(m.latent_mm, m.weights);
    keep_until(m.ids, m.weights);
    i = m.weights_idx;
}

// Fused SCALE(1/cap) -> TANH -> SCALE(cap) -> RELU -> SQR (F32, cap > 0 && inv_cap > 0).
static int ggml_cuda_try_fuse_softcap_relu_sqr(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_SOFTCAP_RELU_SQR");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || i + 4 >= cgraph->n_nodes) {
        return 0;
    }

    static const ggml_op ops5[5] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR,
    };
    const int out5[1] = { i + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops5, out5, 1) ||
            !ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}})) {
        return 0;
    }

    ggml_tensor *       scale1 = cgraph->nodes[i + 0];
    const ggml_tensor * tanh_n = cgraph->nodes[i + 1];
    ggml_tensor *       scale2 = cgraph->nodes[i + 2];
    const ggml_tensor * relu_n = cgraph->nodes[i + 3];
    ggml_tensor *       sqr_n  = cgraph->nodes[i + 4];
    const ggml_tensor * x      = scale1->src[0];
    if (x == nullptr ||
            ggml_get_unary_op(tanh_n) != GGML_UNARY_OP_TANH ||
            ggml_get_unary_op(relu_n) != GGML_UNARY_OP_RELU) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || scale1->type != GGML_TYPE_F32 || tanh_n->type != GGML_TYPE_F32 ||
            scale2->type != GGML_TYPE_F32 || relu_n->type != GGML_TYPE_F32 || sqr_n->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(sqr_n)) {
        return 0;
    }
    if (ggml_get_op_params_f32(scale1, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
        return 0;
    }
    const float inv_cap = ggml_get_op_params_f32(scale1, 0);
    const float cap     = ggml_get_op_params_f32(scale2, 0);
    if (!std::isfinite(inv_cap) || !std::isfinite(cap) || inv_cap <= 0.0f || cap <= 0.0f) {
        return 0;
    }

    const bool x_in_place = x->data == sqr_n->data &&
                            x->type == sqr_n->type &&
                            ggml_nbytes(x) == ggml_nbytes(sqr_n) &&
                            ggml_is_contiguous(x) &&
                            ggml_is_contiguous(sqr_n);
    const ggml_tensor * may_alias = x_in_place ? x : nullptr;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out5, 1, may_alias, true)) {
        return 0;
    }

    ggml_cuda_op_softcap_relu_sqr(*cuda_ctx, scale1, scale2, sqr_n);
    return 4;
}

// Fused ADD(a, b) -> RMS_NORM -> MUL(w) [+ optional a16_cache] on F32 ne0 in {768, 3072}, ne1 in 1..8.
// Env kill-switch: GGML_CUDA_FN_ADD_NORM_MUL_A16 (default 1, 0 disables).
static bool ggml_cuda_fn_add_norm_mul_a16_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_ADD_NORM_MUL_A16") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_ADD_NORM_MUL_A16")) != 0;
    return enabled;
}

static bool ggml_cuda_match_add_rms_norm_mul_a16(
        const ggml_cgraph *  cgraph,
        const int            i,
        bool &               write_add,
        ggml_tensor * &      add_n,
        ggml_tensor * &      rms_n,
        ggml_tensor * &      mul_n,
        const ggml_tensor *& a,
        const ggml_tensor *& b,
        const ggml_tensor *& mul_src,
        const bool           check_mem) {
    if (!ggml_cuda_fn_add_norm_mul_a16_enabled() || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    if (cgraph->nodes[i]->op != GGML_OP_ADD ||
            cgraph->nodes[i + 1]->op != GGML_OP_RMS_NORM ||
            cgraph->nodes[i + 2]->op != GGML_OP_MUL ||
            (cgraph->nodes[i]->ne[0] != 768 && cgraph->nodes[i]->ne[0] != 3072) ||
            cgraph->nodes[i]->ne[1] < 1 || cgraph->nodes[i]->ne[1] > 8) {
        return false;
    }
    static const ggml_op ops3[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int out1[] = { i + 2 };
    const int out2[] = { i, i + 2 };
    if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out1, 1)) {
        write_add = false;
    } else if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out2, 2)) {
        write_add = true;
    } else {
        return false;
    }

    add_n = cgraph->nodes[i];
    rms_n = cgraph->nodes[i + 1];
    mul_n = cgraph->nodes[i + 2];
    if (rms_n->src[0] != add_n) {
        return false;
    }
    mul_src = (mul_n->src[0] == rms_n) ? mul_n->src[1] :
              (mul_n->src[1] == rms_n) ? mul_n->src[0] : nullptr;
    a = add_n->src[0];
    b = add_n->src[1];
    if (a == nullptr || b == nullptr || mul_src == nullptr) {
        return false;
    }

    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || mul_src->type != GGML_TYPE_F32 ||
            add_n->type != GGML_TYPE_F32 || rms_n->type != GGML_TYPE_F32 || mul_n->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t ne00 = add_n->ne[0];
    const int64_t ne01 = add_n->ne[1];
    if ((ne00 != 768 && ne00 != 3072) || ne01 < 1 || ne01 > 8 ||
            add_n->ne[2] != 1 || add_n->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(a, add_n) || !ggml_are_same_shape(b, add_n) ||
            !ggml_are_same_shape(rms_n, add_n) || !ggml_are_same_shape(mul_n, add_n)) {
        return false;
    }
    if (mul_src->ne[0] != ne00 || mul_src->ne[1] != 1 || mul_src->ne[2] != 1 || mul_src->ne[3] != 1) {
        return false;
    }
    if (a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || mul_src->nb[0] != sizeof(float) ||
            (a->nb[1] % 16) != 0 || (b->nb[1] % 16) != 0 ||
            a->nb[1] < (size_t) ne00 * sizeof(float) || b->nb[1] < (size_t) ne00 * sizeof(float) ||
            !ggml_is_contiguous(add_n) || !ggml_is_contiguous(mul_n) || !ggml_is_contiguous(mul_src)) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_n->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }

    if (!check_mem) {
        return true;
    }
    if (ggml_cuda_convert_scratch(mul_n) != nullptr) {
        return false;
    }
    if (a->buffer == nullptr || b->buffer == nullptr || mul_src->buffer == nullptr ||
            mul_n->buffer == nullptr || (write_add && add_n->buffer == nullptr) ||
            a->data == nullptr || b->data == nullptr || mul_src->data == nullptr ||
            mul_n->data == nullptr || (write_add && add_n->data == nullptr)) {
        return false;
    }
    const uintptr_t align_or = reinterpret_cast<uintptr_t>(a->data) |
                               reinterpret_cast<uintptr_t>(b->data) |
                               reinterpret_cast<uintptr_t>(mul_src->data) |
                               reinterpret_cast<uintptr_t>(mul_n->data) |
                               (write_add ? reinterpret_cast<uintptr_t>(add_n->data) : 0u);
    if ((align_or & 15u) != 0u) {
        return false;
    }

    // Per-element in-place aliasing of add_n or mul_n onto a or b (exact same base & stride) is safe
    // because each thread reads its own float4 from a and b before writing add_n/mul_n.
    auto ok_out_vs_in = [](const ggml_tensor * out, const ggml_tensor * in) -> bool {
        return !ggml_cuda_tensors_overlap(out, in) ||
               (out->data == in->data && out->nb[1] == in->nb[1]);
    };
    if (!ok_out_vs_in(mul_n, a) || !ok_out_vs_in(mul_n, b) || ggml_cuda_tensors_overlap(mul_n, mul_src)) {
        return false;
    }
    if (write_add) {
        if (!ok_out_vs_in(add_n, a) || !ok_out_vs_in(add_n, b) ||
                ggml_cuda_tensors_overlap(add_n, mul_src) ||
                ggml_cuda_tensors_overlap(add_n, mul_n)) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_add_rms_norm_mul_a16(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    bool                write_add = false;
    ggml_tensor *       add_n     = nullptr;
    ggml_tensor *       rms_n     = nullptr;
    ggml_tensor *       mul_n     = nullptr;
    const ggml_tensor * a         = nullptr;
    const ggml_tensor * b         = nullptr;
    const ggml_tensor * mul_src   = nullptr;
    if (!ggml_cuda_match_add_rms_norm_mul_a16(
            cgraph, i, write_add, add_n, rms_n, mul_n, a, b, mul_src, /*check_mem =*/ true)) {
        return 0;
    }
    ggml_cuda_op_add_rms_norm_mul_a16(*cuda_ctx, add_n, rms_n, mul_n, write_add);
    return 2;
}

// Fused dual F32 RMS_NORM + MUL (each ne0 == 3072) + CONCAT(dim=0) -> [6144, T] [+ optional a16_cache].
// Env kill-switch: GGML_CUDA_FN_DUAL_NORM_CONCAT (default 1, 0 disables).
static bool ggml_cuda_fn_dual_norm_concat_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_DUAL_NORM_CONCAT") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_DUAL_NORM_CONCAT")) != 0;
    return enabled;
}

static bool ggml_cuda_match_dual_rms_norm_mul_concat_a16(
        const ggml_cgraph * cgraph,
        const int           i,
        ggml_tensor * &     e_rms,
        ggml_tensor * &     e_mul,
        ggml_tensor * &     h_rms,
        ggml_tensor * &     h_mul,
        ggml_tensor * &     comb,
        const bool          check_mem) {
    if (!ggml_cuda_fn_dual_norm_concat_enabled() || i + 4 >= cgraph->n_nodes) {
        return false;
    }
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM ||
            cgraph->nodes[i + 4]->op != GGML_OP_CONCAT ||
            cgraph->nodes[i + 4]->ne[0] != 6144 ||
            cgraph->nodes[i + 4]->ne[1] < 1 || cgraph->nodes[i + 4]->ne[1] > 8) {
        return false;
    }
    static const ggml_op ops5[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CONCAT };
    const int out5[] = { i + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops5, out5, 1)) {
        return false;
    }

    ggml_tensor * rms0 = cgraph->nodes[i];
    ggml_tensor * mul0 = cgraph->nodes[i + 1];
    ggml_tensor * rms1 = cgraph->nodes[i + 2];
    ggml_tensor * mul1 = cgraph->nodes[i + 3];
    comb               = cgraph->nodes[i + 4];

    if (ggml_get_op_params_i32(comb, 0) != 0) {
        return false;
    }
    if (comb->src[0] == mul0 && comb->src[1] == mul1) {
        e_rms = rms0; e_mul = mul0;
        h_rms = rms1; h_mul = mul1;
    } else if (comb->src[0] == mul1 && comb->src[1] == mul0) {
        e_rms = rms1; e_mul = mul1;
        h_rms = rms0; h_mul = mul0;
    } else {
        return false;
    }

    const ggml_tensor * e_x = e_rms->src[0];
    const ggml_tensor * h_x = h_rms->src[0];
    const ggml_tensor * e_w = (e_mul->src[0] == e_rms) ? e_mul->src[1] :
                              (e_mul->src[1] == e_rms) ? e_mul->src[0] : nullptr;
    const ggml_tensor * h_w = (h_mul->src[0] == h_rms) ? h_mul->src[1] :
                              (h_mul->src[1] == h_rms) ? h_mul->src[0] : nullptr;
    if (e_x == nullptr || h_x == nullptr || e_w == nullptr || h_w == nullptr) {
        return false;
    }

    if (e_x->type != GGML_TYPE_F32 || h_x->type != GGML_TYPE_F32 ||
            e_w->type != GGML_TYPE_F32 || h_w->type != GGML_TYPE_F32 ||
            e_rms->type != GGML_TYPE_F32 || e_mul->type != GGML_TYPE_F32 ||
            h_rms->type != GGML_TYPE_F32 || h_mul->type != GGML_TYPE_F32 ||
            comb->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t T = comb->ne[1];
    if (comb->ne[0] != 6144 || T < 1 || T > 8 || comb->ne[2] != 1 || comb->ne[3] != 1) {
        return false;
    }
    auto ok_half_shape = [&](const ggml_tensor * t) -> bool {
        return t->ne[0] == 3072 && t->ne[1] == T && t->ne[2] == 1 && t->ne[3] == 1;
    };
    if (!ok_half_shape(e_x) || !ok_half_shape(e_rms) || !ok_half_shape(e_mul) ||
            !ok_half_shape(h_x) || !ok_half_shape(h_rms) || !ok_half_shape(h_mul)) {
        return false;
    }
    if (e_w->ne[0] != 3072 || e_w->ne[1] != 1 || e_w->ne[2] != 1 || e_w->ne[3] != 1 ||
            h_w->ne[0] != 3072 || h_w->ne[1] != 1 || h_w->ne[2] != 1 || h_w->ne[3] != 1) {
        return false;
    }
    if (e_x->nb[0] != sizeof(float) || h_x->nb[0] != sizeof(float) ||
            e_w->nb[0] != sizeof(float) || h_w->nb[0] != sizeof(float) ||
            (e_x->nb[1] % 16) != 0 || (h_x->nb[1] % 16) != 0 ||
            e_x->nb[1] < 3072 * sizeof(float) || h_x->nb[1] < 3072 * sizeof(float) ||
            !ggml_is_contiguous(e_w) || !ggml_is_contiguous(h_w) || !ggml_is_contiguous(comb)) {
        return false;
    }

    float e_eps = 0.0f;
    float h_eps = 0.0f;
    memcpy(&e_eps, e_rms->op_params, sizeof(float));
    memcpy(&h_eps, h_rms->op_params, sizeof(float));
    if (e_eps < 0.0f || h_eps < 0.0f) {
        return false;
    }

    if (!check_mem) {
        return true;
    }
    if (ggml_cuda_convert_scratch(e_mul) != nullptr || ggml_cuda_convert_scratch(h_mul) != nullptr) {
        return false;
    }
    if (e_x->buffer == nullptr || h_x->buffer == nullptr || e_w->buffer == nullptr ||
            h_w->buffer == nullptr || comb->buffer == nullptr ||
            e_x->data == nullptr || h_x->data == nullptr || e_w->data == nullptr ||
            h_w->data == nullptr || comb->data == nullptr) {
        return false;
    }
    const uintptr_t align_or = reinterpret_cast<uintptr_t>(e_x->data) |
                               reinterpret_cast<uintptr_t>(h_x->data) |
                               reinterpret_cast<uintptr_t>(e_w->data) |
                               reinterpret_cast<uintptr_t>(h_w->data) |
                               reinterpret_cast<uintptr_t>(comb->data);
    if ((align_or & 15u) != 0u) {
        return false;
    }
    return ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out5, 1, nullptr, true);
}

static int ggml_cuda_try_fuse_dual_rms_norm_mul_concat_a16(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * e_rms = nullptr;
    ggml_tensor * e_mul = nullptr;
    ggml_tensor * h_rms = nullptr;
    ggml_tensor * h_mul = nullptr;
    ggml_tensor * comb  = nullptr;
    if (!ggml_cuda_match_dual_rms_norm_mul_concat_a16(
            cgraph, i, e_rms, e_mul, h_rms, h_mul, comb, /*check_mem =*/ true)) {
        return 0;
    }
    ggml_cuda_op_dual_rms_norm_mul_concat_a16(*cuda_ctx, e_rms, e_mul, h_rms, h_mul, comb);
    return 4;
}

// Fused Q5_0/Q4_0 MUL_MAT + [SCALE(1/limit) -> TANH -> SCALE(limit) ->] RELU -> SQR (sm_60 HFMA2 decode).
static int ggml_cuda_try_fuse_mm_q5_0_relu_sqr(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 ||
            ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return 0;
    }

    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool is_q4 = node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_Q4_0;
    static const ggml_op ops6[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
    static const ggml_op ops3[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_SQR };

    const int out6[] = { i + 5 };
    if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, out6, 1) &&
            ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}}) &&
            ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_TANH &&
            ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_RELU) {
        const ggml_tensor * scale1 = cgraph->nodes[i + 1];
        const ggml_tensor * tanh_n = cgraph->nodes[i + 2];
        const ggml_tensor * scale2 = cgraph->nodes[i + 3];
        const ggml_tensor * relu_n = cgraph->nodes[i + 4];
        ggml_tensor *       out    = cgraph->nodes[i + 5];
        const float inv_limit = ggml_get_op_params_f32(scale1, 0);
        const float bias1     = ggml_get_op_params_f32(scale1, 1);
        const float limit     = ggml_get_op_params_f32(scale2, 0);
        const float bias2     = ggml_get_op_params_f32(scale2, 1);
        const bool fn_ok      = ggml_cuda_fn_mul_mat_relu_sqr_supported(node->src[0], node->src[1], out);
        const bool planar     = ggml_cuda_any_fn_planar(node->src[0]);
        const bool supported  = fn_ok || (!planar && (is_q4
            ? ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr_supported(node->src[0], node->src[1], out, cc)
            : ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr_supported(node->src[0], node->src[1], out, cc)));
        if (scale1->type == GGML_TYPE_F32 && tanh_n->type == GGML_TYPE_F32 &&
                scale2->type == GGML_TYPE_F32 && relu_n->type == GGML_TYPE_F32 &&
                out->type == GGML_TYPE_F32 &&
                bias1 == 0.0f && bias2 == 0.0f &&
                std::isfinite(inv_limit) && std::isfinite(limit) &&
                inv_limit > 0.0f && limit > 0.0f &&
                std::fabs(inv_limit * limit - 1.0f) < 1e-4f &&
                ggml_are_same_shape(node, scale1) && ggml_are_same_shape(node, scale2) &&
                ggml_are_same_shape(node, out) && ggml_are_same_stride(node, out) &&
                supported &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, out6, 1, nullptr, true)) {
            if (fn_ok) {
                ggml_cuda_fn_mul_mat_relu_sqr(*cuda_ctx, node->src[0], node->src[1], out, inv_limit, limit);
            } else if (is_q4) {
                ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr(*cuda_ctx, node->src[0], node->src[1], out, inv_limit, limit);
            } else {
                ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr(*cuda_ctx, node->src[0], node->src[1], out, inv_limit, limit);
            }
            return 5;
        }
    }

    const int out3[] = { i + 2 };
    if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 1) &&
            ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}}) &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_RELU) {
        const ggml_tensor * relu_n = cgraph->nodes[i + 1];
        ggml_tensor *       out    = cgraph->nodes[i + 2];
        const bool fn_ok      = ggml_cuda_fn_mul_mat_relu_sqr_supported(node->src[0], node->src[1], out);
        const bool planar     = ggml_cuda_any_fn_planar(node->src[0]);
        const bool supported  = fn_ok || (!planar && (is_q4
            ? ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr_supported(node->src[0], node->src[1], out, cc)
            : ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr_supported(node->src[0], node->src[1], out, cc)));
        if (relu_n->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node, out) && ggml_are_same_stride(node, out) &&
                supported &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out3, 1, nullptr, true)) {
            if (fn_ok) {
                ggml_cuda_fn_mul_mat_relu_sqr(*cuda_ctx, node->src[0], node->src[1], out, 0.0f, 0.0f);
            } else if (is_q4) {
                ggml_cuda_mul_mat_vec_q4_0_a16_relu_sqr(*cuda_ctx, node->src[0], node->src[1], out, 0.0f, 0.0f);
            } else {
                ggml_cuda_mul_mat_vec_q5_0_a16_relu_sqr(*cuda_ctx, node->src[0], node->src[1], out, 0.0f, 0.0f);
            }
            return 2;
        }
    }
    return 0;
}

// Fused Q5_0 MUL_MAT + CONCAT(prefix, mm, dim=0) -> comb (sm_60 HFMA2 decode, e.g. nemochonk shared+latent).
static int ggml_cuda_try_fuse_mm_q5_0_concat(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mm   = cgraph->nodes[i];
    ggml_tensor *       comb = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || comb->op != GGML_OP_CONCAT) {
        return 0;
    }
    static const ggml_op ops2[] = { GGML_OP_MUL_MAT, GGML_OP_CONCAT };
    const int out2[] = { i + 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 2, ops2, out2, 1)) {
        return 0;
    }
    const ggml_tensor * prefix = comb->src[0];
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool fn_ok = ggml_cuda_fn_mul_mat_concat_supported(mm, prefix, comb);
    if (!fn_ok && (ggml_cuda_any_fn_planar(mm->src[0]) || !ggml_cuda_mul_mat_vec_q5_0_a16_concat_supported(mm, prefix, comb, cc))) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out2, 1, nullptr, true)) {
        return 0;
    }
    if (fn_ok) {
        ggml_cuda_fn_mul_mat_concat(*cuda_ctx, mm, prefix, comb);
    } else {
        ggml_cuda_mul_mat_vec_q5_0_a16_concat(*cuda_ctx, mm, prefix, comb);
    }
    return 1;
}

static void ggml_cuda_add_mm_q5_0_concat_alloc_deps(
        const ggml_cgraph * cgraph, int & i, const int cc, ggml_backend_graph_optimize_params * params) {
    if (i + 1 >= cgraph->n_nodes) {
        return;
    }
    ggml_tensor * mm   = cgraph->nodes[i];
    ggml_tensor * comb = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || comb->op != GGML_OP_CONCAT) {
        return;
    }
    static const ggml_op ops2[] = { GGML_OP_MUL_MAT, GGML_OP_CONCAT };
    const int out2[] = { i + 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 2, ops2, out2, 1)) {
        return;
    }
    if (!ggml_cuda_mul_mat_vec_q5_0_a16_concat_supported(mm, comb->src[0], comb, cc)) {
        return;
    }
    params->add_alloc_dep(params->user_data, mm->src[0], comb);
    params->add_alloc_dep(params->user_data, mm->src[1], comb);
    params->add_alloc_dep(params->user_data, comb->src[0], comb);
    ++i;
}

// NemoChonk GDP post-norm memory safety check: allow exact full-tensor in-place aliasing of dst (mul1)
// onto g (silu->src[0]) or, when cont_node == nullptr, onto x_in, because each lane reads its own
// element before writing dst. Never allow overlap with norm or with strided cont_node->src[0]/view_root.
static bool ggml_cuda_gdp_post_norm_mem_ok(
        const ggml_cgraph * cgraph,
        const int *         sub_idxs,
        int                 n_sub,
        const ggml_tensor * cont_node,
        const ggml_tensor * x_in,
        const ggml_tensor * silu_node,
        const ggml_tensor * norm,
        const ggml_tensor * mul1_node) {
    if (mul1_node->buffer == nullptr) {
        return false;
    }
    const ggml_tensor * g = silu_node->src[0];
    auto is_exact_inplace = [&](const ggml_tensor * s) {
        return s != nullptr &&
               s->data == mul1_node->data &&
               s->type == mul1_node->type &&
               ggml_nbytes(s) == ggml_nbytes(mul1_node) &&
               ggml_is_contiguous(s) &&
               ggml_is_contiguous(mul1_node);
    };

    for (int s_i = 0; s_i < n_sub; ++s_i) {
        const ggml_tensor * n = cgraph->nodes[sub_idxs[s_i]];
        for (int src_i = 0; src_i < GGML_MAX_SRC; ++src_i) {
            const ggml_tensor * src = n->src[src_i];
            if (src == nullptr || (src->op == GGML_OP_NONE && src->buffer == nullptr)) {
                continue;
            }
            bool internal = false;
            for (int k = 0; k < s_i; ++k) {
                if (cgraph->nodes[sub_idxs[k]] == src) {
                    internal = true;
                    break;
                }
            }
            if (internal) {
                continue;
            }
            if (src->buffer == nullptr) {
                return false;
            }
            if (!ggml_cuda_tensors_overlap(mul1_node, src)) {
                continue;
            }
            if (src == g && is_exact_inplace(g)) {
                continue;
            }
            if (cont_node == nullptr && src == x_in && is_exact_inplace(x_in)) {
                continue;
            }
            return false;
        }
    }

    if (norm->buffer != nullptr && ggml_cuda_tensors_overlap(mul1_node, norm)) {
        return false;
    }
    if (cont_node != nullptr) {
        const ggml_tensor * x_src = cont_node->src[0];
        const ggml_tensor * x_root = ggml_cuda_view_root(x_src);
        if (x_src->buffer == nullptr || x_root->buffer == nullptr ||
                ggml_cuda_tensors_overlap(mul1_node, x_src) ||
                ggml_cuda_tensors_overlap(mul1_node, x_root)) {
            return false;
        }
    }
    return true;
}

// NemoChonk GDP post-norm: [CONT ->] SILU -> MUL -> [RESHAPE] -> RMS_NORM -> [RESHAPE] -> MUL(ssm_norm)
static int ggml_cuda_try_fuse_nemochonk_gdp_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_nemochonk_gdp_post_norm_enabled()) {
        return 0;
    }

    ggml_tensor * first = cgraph->nodes[i];
    int core_idxs[5];
    int n_core = 0;

    const ggml_tensor * cont_node = nullptr;
    const ggml_tensor * silu_node = nullptr;
    int mul0_idx = -1, rmsn_idx = -1, mul1_idx = -1;

    if (first->op == GGML_OP_CONT) {
        const ggml_op want[5] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
        int j = i;
        for (int k = 0; k < 5; ++k, ++j) {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != want[k]) {
                return 0;
            }
            core_idxs[k] = j;
        }
        n_core    = 5;
        cont_node = cgraph->nodes[core_idxs[0]];
        silu_node = cgraph->nodes[core_idxs[1]];
        mul0_idx  = core_idxs[2];
        rmsn_idx  = core_idxs[3];
        mul1_idx  = core_idxs[4];
    } else if (first->op == GGML_OP_UNARY && ggml_get_unary_op(first) == GGML_UNARY_OP_SILU) {
        int j = i + 1;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        if (cgraph->nodes[j]->op == GGML_OP_CONT) {
            core_idxs[0] = i;
            core_idxs[1] = j;
            const ggml_op want[3] = { GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
            ++j;
            for (int k = 0; k < 3; ++k, ++j) {
                while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                    ++j;
                }
                if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != want[k]) {
                    return 0;
                }
                core_idxs[2 + k] = j;
            }
            n_core    = 5;
            silu_node = cgraph->nodes[core_idxs[0]];
            cont_node = cgraph->nodes[core_idxs[1]];
            mul0_idx  = core_idxs[2];
            rmsn_idx  = core_idxs[3];
            mul1_idx  = core_idxs[4];
        } else if (cgraph->nodes[j]->op == GGML_OP_MUL) {
            core_idxs[0] = i;
            core_idxs[1] = j;
            const ggml_op want[2] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
            ++j;
            for (int k = 0; k < 2; ++k, ++j) {
                while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                    ++j;
                }
                if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != want[k]) {
                    return 0;
                }
                core_idxs[2 + k] = j;
            }
            n_core    = 4;
            silu_node = cgraph->nodes[core_idxs[0]];
            mul0_idx  = core_idxs[1];
            rmsn_idx  = core_idxs[2];
            mul1_idx  = core_idxs[3];
        } else {
            return 0;
        }
    } else {
        return 0;
    }

    const ggml_tensor * mul0_node = cgraph->nodes[mul0_idx];
    const ggml_tensor * rmsn_node = cgraph->nodes[rmsn_idx];
    ggml_tensor *       mul1_node = cgraph->nodes[mul1_idx];

    if (ggml_get_unary_op(silu_node) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x_in = (mul0_node->src[0] == silu_node) ? mul0_node->src[1] :
                               (mul0_node->src[1] == silu_node) ? mul0_node->src[0] : nullptr;
    if (x_in == nullptr || x_in == silu_node) {
        return 0;
    }
    if (cont_node != nullptr && x_in != cont_node) {
        return 0;
    }

    const ggml_tensor * rms_in  = rmsn_node->src[0];
    const ggml_tensor * mul1_in = (mul1_node->src[0] == rmsn_node ||
                                   (mul1_node->src[0] != nullptr && mul1_node->src[0]->op == GGML_OP_RESHAPE &&
                                    mul1_node->src[0]->src[0] == rmsn_node)) ? mul1_node->src[0] : mul1_node->src[1];
    const ggml_tensor * norm    = (mul1_in == mul1_node->src[0]) ? mul1_node->src[1] : mul1_node->src[0];

    if (!ggml_cuda_nemochonk_gdp_post_norm_supported(cont_node, x_in, silu_node, mul0_node, rmsn_node, mul1_node, norm, true)) {
        return 0;
    }

    int     sub_idxs[7];
    ggml_op sub_ops[7];
    int     n_sub = 0;
    for (int k = 0; k < n_core - 2; ++k) {
        sub_idxs[n_sub]  = core_idxs[k];
        sub_ops[n_sub++] = cgraph->nodes[core_idxs[k]]->op;
    }
    if (rms_in != mul0_node) {
        int resh0_idx = -1;
        for (int k = mul0_idx + 1; k < rmsn_idx; ++k) {
            if (cgraph->nodes[k] == rms_in) {
                resh0_idx = k;
                break;
            }
        }
        if (resh0_idx < 0) {
            return 0;
        }
        sub_idxs[n_sub]  = resh0_idx;
        sub_ops[n_sub++] = rms_in->op;
    }
    sub_idxs[n_sub]  = rmsn_idx;
    sub_ops[n_sub++] = GGML_OP_RMS_NORM;
    if (mul1_in != rmsn_node) {
        int resh1_idx = -1;
        for (int k = rmsn_idx + 1; k < mul1_idx; ++k) {
            if (cgraph->nodes[k] == mul1_in) {
                resh1_idx = k;
                break;
            }
        }
        if (resh1_idx < 0) {
            return 0;
        }
        sub_idxs[n_sub]  = resh1_idx;
        sub_ops[n_sub++] = mul1_in->op;
    }
    sub_idxs[n_sub]  = mul1_idx;
    sub_ops[n_sub++] = GGML_OP_MUL;

    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, &mul1_idx, 1)) {
        return 0;
    }

    if (!ggml_cuda_gdp_post_norm_mem_ok(cgraph, sub_idxs, n_sub, cont_node, x_in, silu_node, norm, mul1_node)) {
        return 0;
    }

    ggml_cuda_op_nemochonk_gdp_post_norm(*cuda_ctx, cont_node, x_in, silu_node, rmsn_node, norm, mul1_node);
    return mul1_idx - i;
}

// Fused GDN_CACHE + GDP_POST_CONT for NemoChonk r=3 (d_k=128, d_v=64, F32, n_seqs=1, n_tokens_gdn<=32):
// consumes gdn + cache CPYs (up to i+skip) + CONT/SILU -> MUL -> [RESHAPE] -> RMS_NORM -> [RESHAPE] -> MUL(ssm_norm).
static int ggml_cuda_try_fuse_gdn_cache_post_norm(
        ggml_backend_cuda_context * cuda_ctx,
        ggml_cgraph *               cgraph,
        int                         i,
        int                         skip,
        const ggml_cuda_gated_delta_net_fused_cache & cache) {
    if (!ggml_cuda_gdn_post_norm_enabled()) {
        return 0;
    }

    ggml_tensor * gdn = cgraph->nodes[i];
    if (gdn->src[0] == nullptr || gdn->src[2] == nullptr ||
            gdn->type != GGML_TYPE_F32 || gdn->src[0]->type != GGML_TYPE_F32 || gdn->src[2]->type != GGML_TYPE_F32) {
        return 0;
    }
    const int64_t H            = gdn->src[2]->ne[1];
    const int64_t n_tokens_gdn = gdn->src[0]->ne[2];
    if (gdn->src[0]->ne[0] != 128 || gdn->src[2]->ne[0] != 64 ||
            gdn->src[0]->ne[1] != H || gdn->src[2]->ne[2] != n_tokens_gdn ||
            gdn->src[0]->ne[3] != 1 || gdn->src[2]->ne[3] != 1 ||
            n_tokens_gdn < 3 || n_tokens_gdn > 32 || (n_tokens_gdn % 3) != 0 ||
            H < 1 || H > 32 || ggml_get_op_params_i32(gdn, 3) != 3) {
        return 0;
    }
    const int64_t n_tokens = n_tokens_gdn / 3;

    // Match CONT -> SILU or SILU -> CONT, then MUL -> RMS_NORM -> MUL immediately after i + skip.
    int j = i + skip + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }

    int cont_idx = -1, silu_idx = -1, mul0_idx = -1, rmsn_idx = -1, mul1_idx = -1;
    if (cgraph->nodes[j]->op == GGML_OP_CONT) {
        cont_idx = j++;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_UNARY) {
            return 0;
        }
        silu_idx = j++;
    } else if (cgraph->nodes[j]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[j]) == GGML_UNARY_OP_SILU) {
        silu_idx = j++;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONT) {
            return 0;
        }
        cont_idx = j++;
    } else {
        return 0;
    }

    const ggml_op tail_ops[3] = { GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
    int tail_idxs[3];
    for (int k = 0; k < 3; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != tail_ops[k]) {
            return 0;
        }
        tail_idxs[k] = j;
    }
    mul0_idx = tail_idxs[0];
    rmsn_idx = tail_idxs[1];
    mul1_idx = tail_idxs[2];

    const ggml_tensor * cont_node = cgraph->nodes[cont_idx];
    const ggml_tensor * silu_node = cgraph->nodes[silu_idx];
    const ggml_tensor * mul0_node = cgraph->nodes[mul0_idx];
    const ggml_tensor * rmsn_node = cgraph->nodes[rmsn_idx];
    ggml_tensor *       mul1_node = cgraph->nodes[mul1_idx];

    if (ggml_get_unary_op(silu_node) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * wg = silu_node->src[0];
    if (wg == nullptr || cont_node->src[0] == nullptr) {
        return 0;
    }
    const bool mul0_ok = (mul0_node->src[0] == cont_node && mul0_node->src[1] == silu_node) ||
                         (mul0_node->src[1] == cont_node && mul0_node->src[0] == silu_node);
    if (!mul0_ok) {
        return 0;
    }

    const ggml_tensor * rms_in = rmsn_node->src[0];
    const bool rms_in_ok = (rms_in == mul0_node) ||
                           (rms_in != nullptr && rms_in->op == GGML_OP_RESHAPE &&
                            rms_in->src[0] == mul0_node && rms_in->view_src == mul0_node && rms_in->view_offs == 0);
    if (!rms_in_ok) {
        return 0;
    }

    const ggml_tensor * mul1_in = nullptr;
    const ggml_tensor * norm    = nullptr;
    if (mul1_node->src[0] == rmsn_node ||
            (mul1_node->src[0] != nullptr && mul1_node->src[0]->op == GGML_OP_RESHAPE &&
             mul1_node->src[0]->src[0] == rmsn_node && mul1_node->src[0]->view_src == rmsn_node && mul1_node->src[0]->view_offs == 0)) {
        mul1_in = mul1_node->src[0];
        norm    = mul1_node->src[1];
    } else if (mul1_node->src[1] == rmsn_node ||
            (mul1_node->src[1] != nullptr && mul1_node->src[1]->op == GGML_OP_RESHAPE &&
             mul1_node->src[1]->src[0] == rmsn_node && mul1_node->src[1]->view_src == rmsn_node && mul1_node->src[1]->view_offs == 0)) {
        mul1_in = mul1_node->src[1];
        norm    = mul1_node->src[0];
    } else {
        return 0;
    }
    if (norm == nullptr) {
        return 0;
    }

    float eps = 0.0f;
    memcpy(&eps, rmsn_node->op_params, sizeof(float));
    if (eps < 0.0f) {
        return 0;
    }
    if (rmsn_node->ne[0] != 64 || rmsn_node->ne[1] != H || rmsn_node->ne[2] != n_tokens || rmsn_node->ne[3] != 1) {
        return 0;
    }
    for (const ggml_tensor * t : { wg, silu_node, cont_node, mul0_node, rms_in, rmsn_node, mul1_in, norm, (const ggml_tensor *) mul1_node }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (wg->ne[0] != H * 64 || wg->ne[1] != n_tokens || wg->ne[2] != 1 || wg->ne[3] != 1 ||
            wg->nb[0] != sizeof(float) || (wg->nb[1] % sizeof(float)) != 0 ||
            mul1_node->ne[0] != H * 64 || mul1_node->ne[1] != n_tokens || mul1_node->ne[2] != 1 || mul1_node->ne[3] != 1 ||
            mul1_node->nb[0] != sizeof(float) || (mul1_node->nb[1] % sizeof(float)) != 0 ||
            (norm->ne[0] != 64 && norm->ne[0] != H * 64) || norm->ne[1] != 1 || norm->ne[2] != 1 || norm->ne[3] != 1 ||
            norm->nb[0] != sizeof(float) ||
            ggml_cuda_convert_scratch(mul1_node) != nullptr) {
        return 0;
    }

    // Verify cont_node->src[0] views step r-1 (2) with stride r (3) of gdn output.
    const ggml_tensor * csrc = cont_node->src[0];
    if (gdn->buffer == nullptr || csrc->buffer == nullptr ||
            csrc->type != GGML_TYPE_F32 ||
            csrc->ne[0] != 64 || csrc->ne[1] != H || csrc->ne[2] != n_tokens || csrc->ne[3] != 1 ||
            csrc->nb[0] != sizeof(float) || csrc->nb[1] != 64 * sizeof(float) ||
            csrc->nb[2] != (size_t) (3 * 64 * H) * sizeof(float) ||
            csrc->data != (const uint8_t *) gdn->data + (size_t) (2 * 64 * H) * sizeof(float)) {
        return 0;
    }

    // Collect subgraph: gdn + view chain(csrc -> gdn) + snapshot view(s) of gdn + cache CPYs + post-norm nodes.
    int     sub_idxs[31];
    ggml_op sub_ops[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    const ggml_tensor * cache_dsts[8];
    int                 n_cache_dst = 0;

    sub_idxs[n_sub++] = i;
    for (const ggml_tensor * v = csrc; v != gdn; v = v->src[0]) {
        if (v == nullptr || v->op != GGML_OP_VIEW || v->view_src != gdn || n_sub >= 31) {
            return 0;
        }
        int v_idx = -1;
        for (int k = i + 1; k < cont_idx; ++k) {
            if (cgraph->nodes[k] == v) {
                v_idx = k;
                break;
            }
        }
        if (v_idx < 0) {
            return 0;
        }
        sub_idxs[n_sub++] = v_idx;
    }

    const ggml_tensor * snap_dst = nullptr;
    for (int k = i + 1; k <= i + skip; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_CPY) {
            if (n_sub >= 31 || n_out >= 8 || n_cache_dst >= 8 || t->src[1] == nullptr || t->src[1]->buffer == nullptr) {
                return 0;
            }
            if (snap_dst == nullptr) {
                snap_dst = t->src[1];
            }
            sub_idxs[n_sub++]           = k;
            outs[n_out++]               = k;
            cache_dsts[n_cache_dst++]   = t->src[1];
        } else if (t->op == GGML_OP_VIEW && t->view_src == gdn) {
            if (n_sub >= 31) {
                return 0;
            }
            sub_idxs[n_sub++] = k;
        }
    }
    if (n_cache_dst == 0 || snap_dst == nullptr) {
        return 0;
    }

    auto push_idx = [&](int idx) -> bool {
        if (n_sub >= 31) {
            return false;
        }
        sub_idxs[n_sub++] = idx;
        return true;
    };
    if (!push_idx(cont_idx) || !push_idx(silu_idx) || !push_idx(mul0_idx)) {
        return 0;
    }
    if (rms_in != mul0_node) {
        int resh0_idx = -1;
        for (int k = mul0_idx + 1; k < rmsn_idx; ++k) {
            if (cgraph->nodes[k] == rms_in) {
                resh0_idx = k;
                break;
            }
        }
        if (resh0_idx < 0 || !push_idx(resh0_idx)) {
            return 0;
        }
    }
    if (!push_idx(rmsn_idx)) {
        return 0;
    }
    if (mul1_in != rmsn_node) {
        int resh1_idx = -1;
        for (int k = rmsn_idx + 1; k < mul1_idx; ++k) {
            if (cgraph->nodes[k] == mul1_in) {
                resh1_idx = k;
                break;
            }
        }
        if (resh1_idx < 0 || !push_idx(resh1_idx)) {
            return 0;
        }
    }
    if (!push_idx(mul1_idx) || n_out >= 8) {
        return 0;
    }
    outs[n_out++] = mul1_idx;

    std::sort(sub_idxs, sub_idxs + n_sub);
    n_sub = (int) (std::unique(sub_idxs, sub_idxs + n_sub) - sub_idxs);
    for (int k = 0; k < n_sub; ++k) {
        sub_ops[k] = cgraph->nodes[sub_idxs[k]]->op;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, n_out)) {
        return 0;
    }

    // Non-overlap checks: post.dst vs wg/norm/gdn/gdn inputs/cache dsts; gdn inputs vs cache dsts
    // (allowing exact in-place state == snap_dst for rs_in_place decode).
    if (wg->buffer == nullptr || norm->buffer == nullptr || mul1_node->buffer == nullptr ||
            ggml_cuda_tensors_overlap(mul1_node, wg) ||
            ggml_cuda_tensors_overlap(mul1_node, norm) ||
            ggml_cuda_tensors_overlap(mul1_node, gdn)) {
        return 0;
    }
    for (int d = 0; d < n_cache_dst; ++d) {
        if (ggml_cuda_tensors_overlap(mul1_node, cache_dsts[d])) {
            return 0;
        }
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = gdn->src[s];
        if (src == nullptr) {
            continue;
        }
        if (src->buffer == nullptr || ggml_cuda_tensors_overlap(mul1_node, src)) {
            return 0;
        }
        for (int d = 0; d < n_cache_dst; ++d) {
            if (!ggml_cuda_tensors_overlap(src, cache_dsts[d])) {
                continue;
            }
            const bool exact_state_inplace = (s == 5 && d == 0 &&
                                              src->data == snap_dst->data &&
                                              src->type == snap_dst->type &&
                                              ggml_nbytes(src) == ggml_nbytes(snap_dst));
            const bool exact_replay_inplace = (cache.in_dst[0] != nullptr) &&
                                              ((s == 6 && d == 1) ||
                                               (s == 7 && d == 2) ||
                                               (s == 8 && (d == 3 || d == 4)));
            if (!exact_state_inplace && !exact_replay_inplace) {
                return 0;
            }
        }
    }

    ggml_cuda_gdn_post_norm post = {};
    post.wg       = (const float *) wg->data;
    post.wg_s1    = (int64_t) (wg->nb[1] / sizeof(float));
    post.ssm_norm = (const float *) norm->data;
    post.norm_sh  = (norm->ne[0] == H * 64) ? 64 : 0;
    post.dst      = (float *) mul1_node->data;
    post.dst_s1   = (int64_t) (mul1_node->nb[1] / sizeof(float));
    post.eps      = eps;
    post.r        = 3;

    ggml_cuda_op_gated_delta_net_fused_cache_post(*cuda_ctx, gdn, cache, post);
    return mul1_idx - i;
}

// In nemochonk.cpp build_gdp, LEFT_TO_RIGHT traversal emits cont -> mm_wg -> silu -> mul0 -> resh0 -> rmsn -> resh1 -> mul1.
// Gather cont directly before silu (or silu before cont) and keep inputs alive until mul1.
static void ggml_cuda_gather_nemochonk_gdp_post_norm(
        ggml_cgraph * cgraph,
        int mul1_idx,
        ggml_backend_graph_optimize_params * params,
        bool for_meta = false,
        std::unordered_map<const ggml_tensor *, int> * node_to_idx = nullptr) {
    if (!ggml_cuda_nemochonk_gdp_post_norm_enabled()) {
        return;
    }

    ggml_tensor * mul1 = cgraph->nodes[mul1_idx];
    if (mul1->op != GGML_OP_MUL || mul1->src[0] == nullptr || mul1->src[1] == nullptr) {
        return;
    }

    const ggml_tensor * mul1_in = nullptr;
    const ggml_tensor * norm    = nullptr;
    for (int s = 0; s < 2; ++s) {
        const ggml_tensor * cand = mul1->src[s];
        if (cand->op == GGML_OP_RMS_NORM || (cand->op == GGML_OP_RESHAPE && cand->src[0] != nullptr && cand->src[0]->op == GGML_OP_RMS_NORM)) {
            mul1_in = cand;
            norm    = mul1->src[1 - s];
            break;
        }
    }
    if (mul1_in == nullptr || norm == nullptr) {
        return;
    }
    const ggml_tensor * rmsn = (mul1_in->op == GGML_OP_RMS_NORM) ? mul1_in : mul1_in->src[0];
    if (rmsn->src[0] == nullptr) {
        return;
    }
    const ggml_tensor * rms_in = rmsn->src[0];
    const ggml_tensor * mul0   = (rms_in->op == GGML_OP_MUL) ? rms_in :
                                 (rms_in->op == GGML_OP_RESHAPE && rms_in->src[0] != nullptr && rms_in->src[0]->op == GGML_OP_MUL) ? rms_in->src[0] : nullptr;
    if (mul0 == nullptr || mul0->src[0] == nullptr || mul0->src[1] == nullptr) {
        return;
    }

    const ggml_tensor * cont = nullptr;
    const ggml_tensor * x_in = nullptr;
    const ggml_tensor * silu = nullptr;
    if (mul0->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(mul0->src[0]) == GGML_UNARY_OP_SILU) {
        silu = mul0->src[0];
        x_in = mul0->src[1];
    } else if (mul0->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(mul0->src[1]) == GGML_UNARY_OP_SILU) {
        silu = mul0->src[1];
        x_in = mul0->src[0];
    } else {
        return;
    }
    if (x_in->op == GGML_OP_CONT) {
        cont = x_in;
    }

    if (!ggml_cuda_nemochonk_gdp_post_norm_supported(cont, x_in, silu, mul0, rmsn, mul1, norm, false)) {
        return;
    }

    const int x_idx    = (cont != nullptr) ? ggml_cuda_node_idx(cgraph, cont, 0, mul1_idx, node_to_idx) : -1;
    const int silu_idx = ggml_cuda_node_idx(cgraph, silu, 0, mul1_idx, node_to_idx);
    if ((cont != nullptr && x_idx < 0) || silu_idx < 0) {
        return;
    }
    if ((cont != nullptr && !(cont->flags & GGML_TENSOR_FLAG_COMPUTE)) ||
            !(silu->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !(mul1->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return;
    }

    if (cont != nullptr) {
        const ggml_tensor * view_root = ggml_cuda_view_root(cont->src[0]);
        const ggml_tensor * g_root    = ggml_cuda_view_root(silu->src[0]);
        if (x_idx < silu_idx && ggml_node_has_n_uses(cgraph, x_idx, 1)) {
            bool need_gather = false;
            for (int k = x_idx + 1; k < silu_idx; ++k) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    need_gather = true;
                    break;
                }
            }
            if (need_gather) {
                bool safe = true;
                for (int k = x_idx + 1; k < silu_idx; ++k) {
                    const ggml_tensor * t = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(t)) {
                        continue;
                    }
                    if (for_meta && ggml_cuda_is_meta_barrier_op(t)) {
                        safe = false;
                        break;
                    }
                    const ggml_tensor * t_root   = ggml_cuda_view_root(t);
                    const ggml_tensor * dst_root = (t->op == GGML_OP_CPY && t->src[1]) ? ggml_cuda_view_root(t->src[1]) :
                                                   (t->op == GGML_OP_SET_ROWS && t->src[2]) ? ggml_cuda_view_root(t->src[2]) : nullptr;
                    if (t_root == view_root || dst_root == view_root) {
                        safe = false;
                        break;
                    }
                }
                if (safe) {
                    ggml_cuda_gather_nodes(cgraph, { x_idx }, silu_idx, nullptr, node_to_idx);
                }
            }
        } else if (silu_idx < x_idx && ggml_node_has_n_uses(cgraph, silu_idx, 1)) {
            bool need_gather = false;
            for (int k = silu_idx + 1; k < x_idx; ++k) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    need_gather = true;
                    break;
                }
            }
            if (need_gather) {
                bool safe = true;
                for (int k = silu_idx + 1; k < x_idx; ++k) {
                    const ggml_tensor * t = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(t)) {
                        continue;
                    }
                    if (for_meta && ggml_cuda_is_meta_barrier_op(t)) {
                        safe = false;
                        break;
                    }
                    const ggml_tensor * t_root   = ggml_cuda_view_root(t);
                    const ggml_tensor * dst_root = (t->op == GGML_OP_CPY && t->src[1]) ? ggml_cuda_view_root(t->src[1]) :
                                                   (t->op == GGML_OP_SET_ROWS && t->src[2]) ? ggml_cuda_view_root(t->src[2]) : nullptr;
                    if (t_root == g_root || dst_root == g_root) {
                        safe = false;
                        break;
                    }
                }
                if (safe) {
                    ggml_cuda_gather_nodes(cgraph, { silu_idx }, x_idx, nullptr, node_to_idx);
                }
            }
        }

        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(cont->src[0]), mul1);
        if (view_root != cont->src[0]) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(view_root), mul1);
        }
        if (ggml_cuda_gdn_post_norm_enabled() &&
                view_root->op == GGML_OP_GATED_DELTA_NET &&
                ggml_get_op_params_i32(view_root, 3) == 3) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (view_root->src[s] != nullptr) {
                    params->add_alloc_dep(params->user_data, view_root->src[s], mul1);
                    const ggml_tensor * sr = ggml_cuda_view_root(view_root->src[s]);
                    if (sr != nullptr && sr != view_root->src[s]) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(sr), mul1);
                    }
                }
            }
        }
    } else {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x_in), mul1);
    }
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(silu->src[0]), mul1);
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(norm), mul1);
}

// In nemochonk.cpp, LEFT_TO_RIGHT traversal emits mm_mix before the entire attn/GDP/MoE block and mm_w after it.
// Gather {mm_mix, mm_w} directly in front of add_dst and keep their inputs alive until add_dst.
static void ggml_cuda_gather_nemochonk_hc(
        ggml_cgraph * cgraph,
        int add_idx,
        ggml_backend_graph_optimize_params * params,
        bool for_meta = false,
        std::unordered_map<const ggml_tensor *, int> * node_to_idx = nullptr) {
    ggml_tensor * add_dst = cgraph->nodes[add_idx];
    if (add_dst->op != GGML_OP_ADD || add_dst->src[0] == nullptr || add_dst->src[1] == nullptr) {
        return;
    }
    if (add_dst->src[0]->op != GGML_OP_MUL_MAT || add_dst->src[1]->op != GGML_OP_MUL_MAT) {
        return;
    }

    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_w   = nullptr;
    if (ggml_cuda_nemochonk_hc_write_mix_add_supported(add_dst->src[0], add_dst->src[1], add_dst)) {
        mm_mix = add_dst->src[0];
        mm_w   = add_dst->src[1];
    } else if (ggml_cuda_nemochonk_hc_write_mix_add_supported(add_dst->src[1], add_dst->src[0], add_dst)) {
        mm_mix = add_dst->src[1];
        mm_w   = add_dst->src[0];
    } else {
        return;
    }

    const int idx_mix = ggml_cuda_node_idx(cgraph, mm_mix, 0, add_idx, node_to_idx);
    const int idx_w   = ggml_cuda_node_idx(cgraph, mm_w,   0, add_idx, node_to_idx);
    if (idx_mix < 0 || idx_w < 0) {
        return;
    }
    if (!ggml_node_has_n_uses(cgraph, idx_mix, 1) || !ggml_node_has_n_uses(cgraph, idx_w, 1) ||
            (mm_mix->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm_w->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !(mm_mix->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mm_w->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !(add_dst->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return;
    }

    const int early_idx = std::min(idx_mix, idx_w);
    const int late_idx  = std::max(idx_mix, idx_w);

    bool need_gather = false;
    for (int k = early_idx + 1; k < add_idx; ++k) {
        if (k != late_idx && !ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            need_gather = true;
            break;
        }
    }

    if (need_gather) {
        const ggml_tensor * early_node = cgraph->nodes[early_idx];
        const ggml_tensor * late_node  = cgraph->nodes[late_idx];
        const ggml_tensor * early_roots[2] = {
            ggml_cuda_view_root(early_node->src[0]),
            ggml_cuda_view_root(early_node->src[1]),
        };
        const ggml_tensor * late_roots[2] = {
            ggml_cuda_view_root(late_node->src[0]),
            ggml_cuda_view_root(late_node->src[1]),
        };

        // Ensure no intervening kept node writes in-place to early_node's inputs (over [early_idx+1, add_idx))
        // or late_node's inputs (over [late_idx+1, add_idx)).
        for (int k = early_idx + 1; k < add_idx; ++k) {
            if (k == late_idx) {
                continue;
            }
            const ggml_tensor * t = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (for_meta && ggml_cuda_is_meta_barrier_op(t)) {
                return;
            }
            const ggml_tensor * t_root   = ggml_cuda_view_root(t);
            const ggml_tensor * dst_root = (t->op == GGML_OP_CPY && t->src[1]) ? ggml_cuda_view_root(t->src[1]) :
                                           (t->op == GGML_OP_SET_ROWS && t->src[2]) ? ggml_cuda_view_root(t->src[2]) : nullptr;
            for (const ggml_tensor * r : early_roots) {
                if (t_root == r || dst_root == r) {
                    return;
                }
            }
            if (k > late_idx) {
                for (const ggml_tensor * r : late_roots) {
                    if (t_root == r || dst_root == r) {
                        return;
                    }
                }
            }
        }

        if (!ggml_cuda_gather_nodes(cgraph, { early_idx, late_idx }, add_idx, nullptr, node_to_idx)) {
            return;
        }
    }

    for (const ggml_tensor * t : { mm_mix->src[0], mm_mix->src[1], mm_w->src[0], mm_w->src[1] }) {
        if (t == nullptr) {
            continue;
        }
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), add_dst);
        const ggml_tensor * root = ggml_cuda_view_root(t);
        if (root != nullptr && root != t) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root), add_dst);
        }
    }
}

// Keep HC write inputs and read weights/norms alive across adjacent HC_WRITE + HC_READ(_DUAL)
// so add_dst, mul_a, and mul_b never alias any input read by the fused write+read kernel.
static void ggml_cuda_gather_nemochonk_hc_write_read(ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FN_NEMOCHONK_HC_WRITE_READ");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return;
    }

    auto collect_ops = [&](int start, const ggml_op * ops, int n, int * out_idxs) -> bool {
        int j = start;
        for (int k = 0; k < n; ++k, ++j) {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
                return false;
            }
            out_idxs[k] = j;
        }
        return true;
    };

    const ggml_op wr_ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD,
        GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    int idxs[9];
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || !collect_ops(i, wr_ops, 6, idxs)) {
        return;
    }

    const ggml_tensor * mm0     = cgraph->nodes[idxs[0]];
    const ggml_tensor * mm1     = cgraph->nodes[idxs[1]];
    ggml_tensor *       add_dst = cgraph->nodes[idxs[2]];
    const ggml_tensor * mm_a    = cgraph->nodes[idxs[3]];
    const ggml_tensor * rmsn_a  = cgraph->nodes[idxs[4]];
    ggml_tensor *       mul_a   = cgraph->nodes[idxs[5]];

    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_w   = nullptr;
    if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm0, mm1, add_dst, mm_a, rmsn_a, mul_a)) {
        mm_mix = mm0;
        mm_w   = mm1;
    } else if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm1, mm0, add_dst, mm_a, rmsn_a, mul_a)) {
        mm_mix = mm1;
        mm_w   = mm0;
    } else {
        return;
    }

    auto read_chain_ok = [&](int idx_mm, int idx_rmsn, int idx_mul) -> bool {
        const ggml_tensor * mm_n   = cgraph->nodes[idx_mm];
        const ggml_tensor * rmsn_n = cgraph->nodes[idx_rmsn];
        const ggml_tensor * mul_n  = cgraph->nodes[idx_mul];
        if ((mm_n->flags & GGML_TENSOR_FLAG_OUTPUT) || (rmsn_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                !(mm_n->flags & GGML_TENSOR_FLAG_COMPUTE) || !(rmsn_n->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !(mul_n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        const ggml_tensor * rms_in = rmsn_n->src[0];
        if (rms_in != mm_n) {
            int ri_idx = -1;
            for (int k = idx_mm + 1; k < idx_rmsn; ++k) {
                if (cgraph->nodes[k] == rms_in) {
                    ri_idx = k;
                    break;
                }
            }
            if (ri_idx < 0 || (rms_in->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    rms_in->view_src != mm_n || ggml_node_get_use_count(cgraph, ri_idx) != 1) {
                return false;
            }
        }
        return ggml_node_has_n_uses(cgraph, idx_mm, 1) && ggml_node_has_n_uses(cgraph, idx_rmsn, 1);
    };

    if ((mm0->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !(mm0->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mm1->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !(add_dst->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_node_has_n_uses(cgraph, idxs[0], 1) || !ggml_node_has_n_uses(cgraph, idxs[1], 1)) {
        return;
    }
    if (!read_chain_ok(idxs[3], idxs[4], idxs[5])) {
        return;
    }

    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * streams = mm_mix->src[1];
    const ggml_tensor * w_wr    = mm_w->src[0];
    const ggml_tensor * u       = mm_w->src[1];
    const ggml_tensor * w_a     = mm_a->src[0];
    const ggml_tensor * norm_a  = (mul_a->src[0] == rmsn_a) ? mul_a->src[1] : mul_a->src[0];

    auto add_alloc_dep_with_root = [&](const ggml_tensor * t, ggml_tensor * until) {
        if (t == nullptr) {
            return;
        }
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until);
        const ggml_tensor * root = ggml_cuda_view_root(t);
        if (root != nullptr && root != t) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root), until);
        }
    };

    for (const ggml_tensor * t : { mix, streams, w_wr, u, w_a, norm_a, (const ggml_tensor *) add_dst }) {
        add_alloc_dep_with_root(t, mul_a);
    }
    for (const ggml_tensor * t : { w_a, norm_a }) {
        add_alloc_dep_with_root(t, add_dst);
    }

    const ggml_op rd_ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
    if (collect_ops(idxs[5] + 1, rd_ops, 3, idxs + 6)) {
        const ggml_tensor * mm_b   = cgraph->nodes[idxs[6]];
        const ggml_tensor * rmsn_b = cgraph->nodes[idxs[7]];
        ggml_tensor *       mul_b  = cgraph->nodes[idxs[8]];
        if (ggml_cuda_nemochonk_hc_write_read_norm_dual_supported(mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b) &&
                read_chain_ok(idxs[6], idxs[7], idxs[8])) {
            const ggml_tensor * w_b    = mm_b->src[0];
            const ggml_tensor * norm_b = (mul_b->src[0] == rmsn_b) ? mul_b->src[1] : mul_b->src[0];
            for (const ggml_tensor * t : { mix, streams, w_wr, u, w_a, norm_a, w_b, norm_b,
                                           (const ggml_tensor *) add_dst, (const ggml_tensor *) mul_a }) {
                add_alloc_dep_with_root(t, mul_b);
            }
            for (const ggml_tensor * t : { w_b, norm_b }) {
                add_alloc_dep_with_root(t, add_dst);
                add_alloc_dep_with_root(t, mul_a);
            }
        }
    }
}

// Keep u_add->src[0..1] (and their roots) alive across ADD + HC_WRITE_READ(_DUAL) so add_dst/mul_a/mul_b
// cannot alias the inputs read on the fly by the fused kernel.
static void ggml_cuda_add_nemochonk_hc_add_write_read_alloc_deps(
        ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_nemochonk_hc_add_fuse_enabled()) {
        return;
    }
    const ggml_tensor * u_add = cgraph->nodes[i];
    if (u_add->op != GGML_OP_ADD || u_add->type != GGML_TYPE_F32 ||
            (u_add->flags & GGML_TENSOR_FLAG_OUTPUT) || !(u_add->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            u_add->src[0] == nullptr || u_add->src[1] == nullptr) {
        return;
    }

    auto collect_ops = [&](int start, const ggml_op * ops, int n, int * out_idxs) -> bool {
        int j = start;
        for (int k = 0; k < n; ++k, ++j) {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
                return false;
            }
            out_idxs[k] = j;
        }
        return true;
    };

    const ggml_op wr_ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD,
        GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    int idxs[9];
    if (!collect_ops(i + 1, wr_ops, 6, idxs)) {
        return;
    }

    const ggml_tensor * mm0     = cgraph->nodes[idxs[0]];
    const ggml_tensor * mm1     = cgraph->nodes[idxs[1]];
    ggml_tensor *       add_dst = cgraph->nodes[idxs[2]];
    const ggml_tensor * mm_a    = cgraph->nodes[idxs[3]];
    const ggml_tensor * rmsn_a  = cgraph->nodes[idxs[4]];
    ggml_tensor *       mul_a   = cgraph->nodes[idxs[5]];

    auto unwraps_to_add = [&](const ggml_tensor * mm_w_cand) -> bool {
        const ggml_tensor * t = mm_w_cand->src[1];
        for (int d = 0; d < 4 && t != nullptr && t != u_add; ++d) {
            if (t->op != GGML_OP_RESHAPE && !(t->op == GGML_OP_VIEW && t->view_offs == 0)) {
                return false;
            }
            t = t->view_src;
        }
        return t == u_add;
    };

    const ggml_tensor * mm_mix = nullptr;
    const ggml_tensor * mm_w   = nullptr;
    if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm0, mm1, add_dst, mm_a, rmsn_a, mul_a, u_add) &&
            unwraps_to_add(mm1)) {
        mm_mix = mm0;
        mm_w   = mm1;
    } else if (ggml_cuda_nemochonk_hc_write_read_norm_supported(mm1, mm0, add_dst, mm_a, rmsn_a, mul_a, u_add) &&
            unwraps_to_add(mm0)) {
        mm_mix = mm1;
        mm_w   = mm0;
    } else {
        return;
    }

    auto add_alloc_dep_with_root = [&](const ggml_tensor * t, ggml_tensor * until) {
        if (t == nullptr) {
            return;
        }
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until);
        const ggml_tensor * root = ggml_cuda_view_root(t);
        if (root != nullptr && root != t) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root), until);
        }
    };

    add_alloc_dep_with_root(u_add->src[0], add_dst);
    add_alloc_dep_with_root(u_add->src[1], add_dst);
    add_alloc_dep_with_root(u_add->src[0], mul_a);
    add_alloc_dep_with_root(u_add->src[1], mul_a);

    const ggml_op rd_ops[3] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
    if (collect_ops(idxs[5] + 1, rd_ops, 3, idxs + 6)) {
        const ggml_tensor * mm_b   = cgraph->nodes[idxs[6]];
        const ggml_tensor * rmsn_b = cgraph->nodes[idxs[7]];
        ggml_tensor *       mul_b  = cgraph->nodes[idxs[8]];
        if (ggml_cuda_nemochonk_hc_write_read_norm_dual_supported(mm_mix, mm_w, add_dst, mm_a, rmsn_a, mul_a, mm_b, rmsn_b, mul_b, u_add)) {
            add_alloc_dep_with_root(u_add->src[0], mul_b);
            add_alloc_dep_with_root(u_add->src[1], mul_b);
        }
    }
}

// Fused 3-way F32 concat: CONCAT(CONCAT(a, b, dim), c, dim) -> dst (skipping VIEW/no-op nodes between tmp and dst)
static int ggml_cuda_try_fuse_concat3(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * tmp = cgraph->nodes[i];
    if (tmp->op != GGML_OP_CONCAT || tmp->type != GGML_TYPE_F32) {
        return 0;
    }

    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor * dst = cgraph->nodes[j];
    if (dst->op != GGML_OP_CONCAT || dst->src[0] != tmp || dst->src[1] == tmp) {
        return 0;
    }

    const int dim = ggml_get_op_params_i32(dst, 0);
    if (ggml_get_op_params_i32(tmp, 0) != dim) {
        return 0;
    }

    const ggml_tensor * a = tmp->src[0];
    const ggml_tensor * b = tmp->src[1];
    const ggml_tensor * c = dst->src[1];
    if (!ggml_cuda_concat3_f32_supported(a, b, c, dst, dim) || tmp->ne[dim] != a->ne[dim] + b->ne[dim]) {
        return 0;
    }

    const int     idxs[2] = { i, j };
    const ggml_op ops[2]  = { GGML_OP_CONCAT, GGML_OP_CONCAT };
    const int     outs[1] = { j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, outs, 1)) {
        return 0;
    }

    if (ggml_cuda_tensors_overlap(dst, a) ||
        ggml_cuda_tensors_overlap(dst, b) ||
        ggml_cuda_tensors_overlap(dst, c)) {
        return 0;
    }

    ggml_cuda_op_concat3_f32(*cuda_ctx, a, b, c, dst, dim);
    return j - i;
}

// Gather tmp = CONCAT(a, b, dim) right before dst = CONCAT(tmp, c, dim) (e.g. build_gdp qkv where mm(wv, x)
// sits between tmp and dst), and keep a and b alive until dst so ggml-alloc cannot alias dst onto them.
// No pointer-alignment or batch-size checks here (graph_optimize runs before allocation).
static void ggml_cuda_gather_concat3(
        ggml_cgraph * cgraph,
        int dst_idx,
        ggml_backend_graph_optimize_params * params,
        bool for_meta = false,
        std::unordered_map<const ggml_tensor *, int> * node_to_idx = nullptr) {
    ggml_tensor * dst = cgraph->nodes[dst_idx];
    if (dst->op != GGML_OP_CONCAT || dst->type != GGML_TYPE_F32) {
        return;
    }
    const ggml_tensor * tmp = dst->src[0];
    if (!tmp || tmp->op != GGML_OP_CONCAT || dst->src[1] == tmp) {
        return;
    }

    const int dim = ggml_get_op_params_i32(dst, 0);
    if (ggml_get_op_params_i32(tmp, 0) != dim) {
        return;
    }

    const ggml_tensor * a = tmp->src[0];
    const ggml_tensor * b = tmp->src[1];
    const ggml_tensor * c = dst->src[1];
    if (!ggml_cuda_concat3_f32_supported(a, b, c, dst, dim) || tmp->ne[dim] != a->ne[dim] + b->ne[dim]) {
        return;
    }

    const int tmp_idx = ggml_cuda_node_idx(cgraph, tmp, 0, dst_idx, node_to_idx);
    if (tmp_idx < 0 || !ggml_node_has_n_uses(cgraph, tmp_idx, 1) ||
            !(tmp->flags & GGML_TENSOR_FLAG_COMPUTE) || !(dst->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return;
    }

    bool need_gather = false;
    for (int k = tmp_idx + 1; k < dst_idx; ++k) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            need_gather = true;
            break;
        }
    }

    if (need_gather) {
        const ggml_tensor * a_root = ggml_cuda_view_root(a);
        const ggml_tensor * b_root = ggml_cuda_view_root(b);
        for (int k = tmp_idx + 1; k < dst_idx; ++k) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (for_meta && ggml_cuda_is_meta_barrier_op(t)) {
                return;
            }
            const ggml_tensor * t_root   = ggml_cuda_view_root(t);
            const ggml_tensor * dst_root = (t->op == GGML_OP_CPY && t->src[1]) ? ggml_cuda_view_root(t->src[1]) :
                                           (t->op == GGML_OP_SET_ROWS && t->src[2]) ? ggml_cuda_view_root(t->src[2]) : nullptr;
            if (t_root == a_root || t_root == b_root || dst_root == a_root || dst_root == b_root) {
                return;
            }
        }

        if (!ggml_cuda_gather_nodes(cgraph, { tmp_idx }, dst_idx, nullptr, node_to_idx)) {
            return;
        }
    }

    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(a), dst);
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(b), dst);
}

// Gather concat3 (c1, c2, optional reshape qkv) right before win of ssm_conv_hist (e.g. past rs_replay GET_ROWS
// pk/pv/pgb and hist_rows) so pk/pv/pgb get deferred cleanly by GDN_REPLAY_GATHER and c1..silu fuse into one launch.
static void ggml_cuda_gather_concat3_ssm_conv_hist(
        ggml_cgraph * cgraph,
        int silu_idx,
        ggml_backend_graph_optimize_params * params,
        bool for_meta = false,
        std::unordered_map<const ggml_tensor *, int> * node_to_idx = nullptr) {
    if (!ggml_cuda_ssm_conv_concat3_enabled() || silu_idx < 11) {
        return;
    }
    static constexpr ggml_op ops[10] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    const int win_idx = silu_idx - 9;
    for (int k = 0; k < 10; ++k) {
        if (cgraph->nodes[win_idx + k]->op != ops[k]) {
            return;
        }
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * cat  = cgraph->nodes[win_idx + 1];
    const ggml_tensor * x    = cat->src[1];
    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || x == nullptr || x->type != GGML_TYPE_F32) {
        return;
    }

    // Walk optional RESHAPE/VIEW chain from cat->src[1] back to c2 = CONCAT(c1, v, 0).
    std::vector<const ggml_tensor *> view_chain;
    const ggml_tensor * c2 = x;
    while (c2 != nullptr && c2->op != GGML_OP_CONCAT) {
        if (view_chain.size() >= 4 || (c2->op != GGML_OP_RESHAPE && !(c2->op == GGML_OP_VIEW && c2->view_offs == 0)) ||
                c2->view_src == nullptr || !ggml_is_contiguous(c2)) {
            return;
        }
        view_chain.push_back(c2);
        c2 = c2->view_src;
    }
    if (c2 == nullptr || c2->op != GGML_OP_CONCAT || c2->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(c2, 0) != 0) {
        return;
    }
    const ggml_tensor * c1 = c2->src[0];
    if (c1 == nullptr || c1->op != GGML_OP_CONCAT || c1->type != GGML_TYPE_F32 ||
            c2->src[1] == c1 || ggml_get_op_params_i32(c1, 0) != 0) {
        return;
    }
    const ggml_tensor * seg[3] = { c1->src[0], c1->src[1], c2->src[1] };
    if (seg[0] == nullptr || seg[1] == nullptr || seg[2] == nullptr) {
        return;
    }

    const int lo     = std::max(0, win_idx - 128);
    const int c1_idx = ggml_cuda_node_idx(cgraph, c1, lo, win_idx, node_to_idx);
    const int c2_idx = ggml_cuda_node_idx(cgraph, c2, c1_idx + 1, win_idx, node_to_idx);
    if (c1_idx < 0 || c2_idx < 0 ||
            !ggml_node_has_n_uses(cgraph, c1_idx, 1) ||
            !(c1->flags & GGML_TENSOR_FLAG_COMPUTE) || !(c2->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return;
    }

    std::vector<int> moved;
    moved.reserve(2 + view_chain.size());
    moved.push_back(c1_idx);
    moved.push_back(c2_idx);
    for (auto it = view_chain.rbegin(); it != view_chain.rend(); ++it) {
        const int v_idx = ggml_cuda_node_idx(cgraph, *it, moved.back() + 1, win_idx, node_to_idx);
        if (v_idx < 0 || !((*it)->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return;
        }
        moved.push_back(v_idx);
    }

    bool need_gather = false;
    for (int k = moved.front() + 1; k < win_idx; ++k) {
        if (!std::binary_search(moved.begin(), moved.end(), k) && !ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            need_gather = true;
            break;
        }
    }

    if (need_gather) {
        const ggml_tensor * seg_roots[3] = {
            ggml_cuda_view_root(seg[0]),
            ggml_cuda_view_root(seg[1]),
            ggml_cuda_view_root(seg[2]),
        };
        for (int k = moved.front() + 1; k < win_idx; ++k) {
            if (std::binary_search(moved.begin(), moved.end(), k)) {
                continue;
            }
            const ggml_tensor * t = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (for_meta && ggml_cuda_is_meta_barrier_op(t)) {
                return;
            }
            for (const ggml_tensor * r : seg_roots) {
                if (ggml_cuda_node_writes_into(t, r)) {
                    return;
                }
            }
        }
        if (!ggml_cuda_gather_nodes(cgraph, moved, win_idx, nullptr, node_to_idx)) {
            return;
        }
    }

    for (const ggml_tensor * s : seg) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(s), silu);
        const ggml_tensor * root = ggml_cuda_view_root(s);
        if (root != nullptr && root != s) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(root), silu);
        }
    }
}

static bool ggml_cuda_gdp_prep_r3_is_view_of(const ggml_tensor * t, const ggml_tensor * src, int64_t & out_off) {
    if (!t || t->op != GGML_OP_VIEW || t->view_src != src || t->type != GGML_TYPE_F32) {
        return false;
    }
    if ((t->view_offs % sizeof(float)) != 0) {
        return false;
    }
    out_off = (int64_t) (t->view_offs / sizeof(float));
    return true;
}

static bool ggml_cuda_gdp_prep_r3_pad_is(const ggml_tensor * pad, int lp0, int rp0, int lp1, int rp1, int lp2, int rp2, int lp3, int rp3) {
    if (!pad || pad->op != GGML_OP_PAD || pad->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t * p = (const int32_t *) pad->op_params;
    return p[0] == lp0 && p[1] == rp0 && p[2] == lp1 && p[3] == rp1 &&
           p[4] == lp2 && p[5] == rp2 && p[6] == lp3 && p[7] == rp3 && p[8] == 0;
}

struct ggml_cuda_gdp_prep_r3_match {
    const ggml_tensor * mixed    = nullptr;
    const ggml_tensor * beta_mm  = nullptr;
    const ggml_tensor * alpha_mm = nullptr;
    const ggml_tensor * dt_b     = nullptr;
    const ggml_tensor * ssm_a    = nullptr;
    ggml_tensor * q_pad = nullptr;
    ggml_tensor * k_sc  = nullptr;
    ggml_tensor * v_c2  = nullptr;
    ggml_tensor * g_pad = nullptr;
    ggml_tensor * b_c2  = nullptr;
    int64_t q_off = 0;
    int64_t k_off[3] = {};
    int64_t v_off[3] = {};
    int64_t b_off[3] = {};
    float eps_q = 0.0f, q_scale = 0.0f;
    float eps_k = 0.0f, k_scale = 0.0f;
    bool has_clamp = false;
    float clamp_min = 0.0f, clamp_max = 0.0f;
    int sub_idxs[24] = {};
    ggml_op sub_ops[24] = {};
    int n_sub = 0;
    int outs[5] = {};
    int last_idx = -1;
};

static bool ggml_cuda_match_nemochonk_gdp_prep_r3(ggml_cgraph * cgraph, int i, ggml_cuda_gdp_prep_r3_match & m) {
    if (!ggml_cuda_nemochonk_gdp_prep_r3_enabled()) {
        return false;
    }
    static const bool dbg = getenv("GGML_CUDA_FN_GDP_PREP_R3_DEBUG") != nullptr && atoi(getenv("GGML_CUDA_FN_GDP_PREP_R3_DEBUG")) != 0;
    static int dbg_ok = 0, dbg_miss = 0;
    auto miss = [&](const char * step) -> bool {
        if (dbg && dbg_miss < 8) {
            dbg_miss++;
            fprintf(stderr, "[GDP_PREP_R3] MISS at %s (node=%d op=%s)\n", step, i, ggml_op_name(cgraph->nodes[i]->op));
        }
        return false;
    };
    auto next_compute = [&](int pos) -> int {
        while (pos < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
            ++pos;
        }
        return pos;
    };
    auto add_sub = [&](int idx) -> bool {
        if (idx < 0 || idx >= cgraph->n_nodes || m.n_sub >= 24) {
            return false;
        }
        m.sub_idxs[m.n_sub] = idx;
        m.sub_ops[m.n_sub]  = cgraph->nodes[idx]->op;
        m.n_sub++;
        return true;
    };

    const int q_rms_idx = i;
    ggml_tensor * q_rms = cgraph->nodes[q_rms_idx];
    if (q_rms->op != GGML_OP_RMS_NORM || q_rms->type != GGML_TYPE_F32 ||
            q_rms->ne[0] != 128 || q_rms->ne[1] < 1 || q_rms->ne[2] != 1 || q_rms->ne[3] < 1) {
        return false;
    }
    const ggml_tensor * q_v0 = q_rms->src[0];
    if (!q_v0 || q_v0->op != GGML_OP_VIEW || !q_v0->view_src || q_v0->type != GGML_TYPE_F32) {
        return miss("q_v0_type");
    }
    m.mixed = q_v0->view_src;
    const int64_t h        = q_rms->ne[1];
    const int64_t n_tokens = q_rms->ne[3];
    if (!ggml_cuda_gdp_prep_r3_is_view_of(q_v0, m.mixed, m.q_off) ||
            m.mixed->ne[2] != 1 || m.mixed->ne[3] != 1 || m.mixed->ne[1] != n_tokens ||
            m.mixed->nb[0] != sizeof(float) ||
            q_v0->nb[1] != 128 * sizeof(float) || q_v0->nb[3] != m.mixed->nb[1] ||
            (m.mixed->nb[1] % sizeof(float)) != 0) {
        return miss("q_v0_stride");
    }
    memcpy(&m.eps_q, q_rms->op_params, sizeof(float));

    const int q_sc_idx = next_compute(q_rms_idx + 1);
    if (q_sc_idx >= cgraph->n_nodes) return miss("q_sc_oob");
    ggml_tensor * q_sc = cgraph->nodes[q_sc_idx];
    if (q_sc->op != GGML_OP_SCALE || q_sc->src[0] != q_rms || q_sc->type != GGML_TYPE_F32) return miss("q_sc");
    memcpy(&m.q_scale, q_sc->op_params, sizeof(float));
    float q_bias = 0.0f;
    memcpy(&q_bias, (const char *) q_sc->op_params + sizeof(float), sizeof(float));
    if (q_bias != 0.0f) return miss("q_sc_bias");

    const int q_pad_idx = next_compute(q_sc_idx + 1);
    if (q_pad_idx >= cgraph->n_nodes) return miss("q_pad_oob");
    m.q_pad = cgraph->nodes[q_pad_idx];
    if (m.q_pad->src[0] != q_sc || !ggml_cuda_gdp_prep_r3_pad_is(m.q_pad, 0,0, 0,0, 2,0, 0,0)) return miss("q_pad");
    if (m.q_pad->ne[0] != 128 || m.q_pad->ne[1] != h || m.q_pad->ne[2] != 3 || m.q_pad->ne[3] != n_tokens) return miss("q_pad_ne");

    const int k_c1_idx = next_compute(q_pad_idx + 1);
    if (k_c1_idx >= cgraph->n_nodes) return miss("k_c1_oob");
    ggml_tensor * k_c1 = cgraph->nodes[k_c1_idx];
    if (k_c1->op != GGML_OP_CONCAT || ggml_get_op_params_i32(k_c1, 0) != 2 || k_c1->type != GGML_TYPE_F32) return miss("k_c1");
    if (!ggml_cuda_gdp_prep_r3_is_view_of(k_c1->src[0], m.mixed, m.k_off[0]) ||
            !ggml_cuda_gdp_prep_r3_is_view_of(k_c1->src[1], m.mixed, m.k_off[1])) return miss("k_c1_view");
    if (k_c1->src[0]->ne[0] != 128 || k_c1->src[0]->ne[1] != h || k_c1->src[0]->ne[2] != 1 || k_c1->src[0]->ne[3] != n_tokens ||
            k_c1->src[1]->ne[0] != 128 || k_c1->src[1]->ne[1] != h || k_c1->src[1]->ne[2] != 1 || k_c1->src[1]->ne[3] != n_tokens) return miss("k_c1_ne");
    if (k_c1->src[0]->nb[1] != 128 * sizeof(float) || k_c1->src[0]->nb[3] != m.mixed->nb[1] ||
            k_c1->src[1]->nb[1] != 128 * sizeof(float) || k_c1->src[1]->nb[3] != m.mixed->nb[1]) return miss("k_c1_stride");

    const int k_c2_idx = next_compute(k_c1_idx + 1);
    if (k_c2_idx >= cgraph->n_nodes) return miss("k_c2_oob");
    ggml_tensor * k_c2 = cgraph->nodes[k_c2_idx];
    if (k_c2->op != GGML_OP_CONCAT || ggml_get_op_params_i32(k_c2, 0) != 2 || k_c2->src[0] != k_c1 || k_c2->type != GGML_TYPE_F32) return miss("k_c2");
    if (!ggml_cuda_gdp_prep_r3_is_view_of(k_c2->src[1], m.mixed, m.k_off[2])) return miss("k_c2_view");
    if (k_c2->src[1]->ne[0] != 128 || k_c2->src[1]->ne[1] != h || k_c2->src[1]->ne[2] != 1 || k_c2->src[1]->ne[3] != n_tokens ||
            k_c2->src[1]->nb[1] != 128 * sizeof(float) || k_c2->src[1]->nb[3] != m.mixed->nb[1]) return miss("k_c2_stride");

    const int k_rms_idx = next_compute(k_c2_idx + 1);
    if (k_rms_idx >= cgraph->n_nodes) return miss("k_rms_oob");
    ggml_tensor * k_rms = cgraph->nodes[k_rms_idx];
    if (k_rms->op != GGML_OP_RMS_NORM || k_rms->src[0] != k_c2 || k_rms->type != GGML_TYPE_F32) return miss("k_rms");
    memcpy(&m.eps_k, k_rms->op_params, sizeof(float));

    const int k_sc_idx = next_compute(k_rms_idx + 1);
    if (k_sc_idx >= cgraph->n_nodes) return miss("k_sc_oob");
    m.k_sc = cgraph->nodes[k_sc_idx];
    if (m.k_sc->op != GGML_OP_SCALE || m.k_sc->src[0] != k_rms || m.k_sc->type != GGML_TYPE_F32) return miss("k_sc");
    memcpy(&m.k_scale, m.k_sc->op_params, sizeof(float));
    float k_bias = 0.0f;
    memcpy(&k_bias, (const char *) m.k_sc->op_params + sizeof(float), sizeof(float));
    if (k_bias != 0.0f) return miss("k_sc_bias");

    const int v_c1_idx = next_compute(k_sc_idx + 1);
    if (v_c1_idx >= cgraph->n_nodes) return miss("v_c1_oob");
    ggml_tensor * v_c1 = cgraph->nodes[v_c1_idx];
    if (v_c1->op != GGML_OP_CONCAT || ggml_get_op_params_i32(v_c1, 0) != 2 || v_c1->type != GGML_TYPE_F32) return miss("v_c1");
    if (!ggml_cuda_gdp_prep_r3_is_view_of(v_c1->src[0], m.mixed, m.v_off[0]) ||
            !ggml_cuda_gdp_prep_r3_is_view_of(v_c1->src[1], m.mixed, m.v_off[1])) return miss("v_c1_view");
    if (v_c1->src[0]->ne[0] != 64 || v_c1->src[0]->ne[1] != h || v_c1->src[0]->ne[2] != 1 || v_c1->src[0]->ne[3] != n_tokens ||
            v_c1->src[1]->ne[0] != 64 || v_c1->src[1]->ne[1] != h || v_c1->src[1]->ne[2] != 1 || v_c1->src[1]->ne[3] != n_tokens) return miss("v_c1_ne");
    if (v_c1->src[0]->nb[1] != 64 * sizeof(float) || v_c1->src[0]->nb[3] != m.mixed->nb[1] ||
            v_c1->src[1]->nb[1] != 64 * sizeof(float) || v_c1->src[1]->nb[3] != m.mixed->nb[1]) return miss("v_c1_stride");

    const int v_c2_idx = next_compute(v_c1_idx + 1);
    if (v_c2_idx >= cgraph->n_nodes) return miss("v_c2_oob");
    m.v_c2 = cgraph->nodes[v_c2_idx];
    if (m.v_c2->op != GGML_OP_CONCAT || ggml_get_op_params_i32(m.v_c2, 0) != 2 || m.v_c2->src[0] != v_c1 || m.v_c2->type != GGML_TYPE_F32) return miss("v_c2");
    if (!ggml_cuda_gdp_prep_r3_is_view_of(m.v_c2->src[1], m.mixed, m.v_off[2])) return miss("v_c2_view");
    if (m.v_c2->src[1]->ne[0] != 64 || m.v_c2->src[1]->ne[1] != h || m.v_c2->src[1]->ne[2] != 1 || m.v_c2->src[1]->ne[3] != n_tokens ||
            m.v_c2->src[1]->nb[1] != 64 * sizeof(float) || m.v_c2->src[1]->nb[3] != m.mixed->nb[1]) return miss("v_c2_stride");

    const int g_add_idx = next_compute(v_c2_idx + 1);
    if (g_add_idx >= cgraph->n_nodes) return miss("g_add_oob");
    ggml_tensor * g_add = cgraph->nodes[g_add_idx];
    if (g_add->op != GGML_OP_ADD || g_add->type != GGML_TYPE_F32 ||
            g_add->ne[0] != h || g_add->ne[1] != n_tokens || g_add->ne[2] != 1 || g_add->ne[3] != 1) return miss("g_add");
    m.alpha_mm = g_add->src[0];
    m.dt_b     = g_add->src[1];
    if (!m.alpha_mm || !m.dt_b || m.alpha_mm->type != GGML_TYPE_F32 || m.dt_b->type != GGML_TYPE_F32 ||
            m.alpha_mm->ne[0] != h || m.alpha_mm->ne[1] != n_tokens || m.alpha_mm->ne[2] != 1 || m.alpha_mm->ne[3] != 1 ||
            m.alpha_mm->nb[0] != sizeof(float) || (m.alpha_mm->nb[1] % sizeof(float)) != 0 ||
            m.dt_b->ne[0] != h || m.dt_b->ne[1] != 1 || !ggml_is_contiguous(m.dt_b)) return miss("g_add_src");

    const int g_sp_idx = next_compute(g_add_idx + 1);
    if (g_sp_idx >= cgraph->n_nodes) return miss("g_sp_oob");
    ggml_tensor * g_sp = cgraph->nodes[g_sp_idx];
    if (g_sp->op != GGML_OP_UNARY || ggml_get_unary_op(g_sp) != GGML_UNARY_OP_SOFTPLUS || g_sp->src[0] != g_add || g_sp->type != GGML_TYPE_F32) return miss("g_sp");

    const int g_mul_idx = next_compute(g_sp_idx + 1);
    if (g_mul_idx >= cgraph->n_nodes) return miss("g_mul_oob");
    ggml_tensor * g_mul = cgraph->nodes[g_mul_idx];
    if (g_mul->op != GGML_OP_MUL || g_mul->src[0] != g_sp || g_mul->type != GGML_TYPE_F32) return miss("g_mul");
    m.ssm_a = g_mul->src[1];
    if (!m.ssm_a || m.ssm_a->type != GGML_TYPE_F32 || m.ssm_a->ne[0] != h || m.ssm_a->ne[1] != 1 || !ggml_is_contiguous(m.ssm_a)) return miss("ssm_a");

    int g_last_idx = g_mul_idx;
    int g_clamp_idx = -1;
    int g_next_idx = next_compute(g_mul_idx + 1);
    if (g_next_idx >= cgraph->n_nodes) return miss("g_next_oob");
    if (cgraph->nodes[g_next_idx]->op == GGML_OP_CLAMP) {
        ggml_tensor * g_cl = cgraph->nodes[g_next_idx];
        if (g_cl->src[0] != g_mul || g_cl->type != GGML_TYPE_F32) return miss("g_clamp");
        m.has_clamp = true;
        memcpy(&m.clamp_min, g_cl->op_params, sizeof(float));
        memcpy(&m.clamp_max, (const char *) g_cl->op_params + sizeof(float), sizeof(float));
        g_clamp_idx = g_next_idx;
        g_last_idx  = g_clamp_idx;
        g_next_idx  = next_compute(g_clamp_idx + 1);
        if (g_next_idx >= cgraph->n_nodes) return miss("g_pad_oob");
    }

    const int g_pad_idx = g_next_idx;
    m.g_pad = cgraph->nodes[g_pad_idx];
    if (!ggml_cuda_gdp_prep_r3_pad_is(m.g_pad, 0,0, 0,2, 0,0, 0,0) ||
            m.g_pad->ne[0] != h || m.g_pad->ne[1] != 3 || m.g_pad->ne[2] != n_tokens || m.g_pad->ne[3] != 1) return miss("g_pad");
    const ggml_tensor * g_resh = m.g_pad->src[0];
    int g_resh_idx = -1;
    if (!g_resh || g_resh->op != GGML_OP_RESHAPE || g_resh->src[0] != cgraph->nodes[g_last_idx]) return miss("g_resh");
    for (int k = g_last_idx + 1; k < g_pad_idx; ++k) {
        if (cgraph->nodes[k] == g_resh) { g_resh_idx = k; break; }
    }
    if (g_resh_idx < 0) return miss("g_resh_idx");

    const int b_sig_idx = next_compute(g_pad_idx + 1);
    if (b_sig_idx >= cgraph->n_nodes) return miss("b_sig_oob");
    ggml_tensor * b_sig = cgraph->nodes[b_sig_idx];
    if (b_sig->op != GGML_OP_UNARY || ggml_get_unary_op(b_sig) != GGML_UNARY_OP_SIGMOID || b_sig->type != GGML_TYPE_F32) return miss("b_sig");
    m.beta_mm = b_sig->src[0];
    if (!m.beta_mm || m.beta_mm->type != GGML_TYPE_F32 ||
            m.beta_mm->ne[0] != 3 * h || m.beta_mm->ne[1] != n_tokens || m.beta_mm->ne[2] != 1 || m.beta_mm->ne[3] != 1 ||
            m.beta_mm->nb[0] != sizeof(float) || (m.beta_mm->nb[1] % sizeof(float)) != 0) return miss("beta_mm");

    const int b_c1_idx = next_compute(b_sig_idx + 1);
    if (b_c1_idx >= cgraph->n_nodes) return miss("b_c1_oob");
    ggml_tensor * b_c1 = cgraph->nodes[b_c1_idx];
    if (b_c1->op != GGML_OP_CONCAT || ggml_get_op_params_i32(b_c1, 0) != 2 || b_c1->type != GGML_TYPE_F32) return miss("b_c1");
    if (!ggml_cuda_gdp_prep_r3_is_view_of(b_c1->src[0], b_sig, m.b_off[0]) ||
            !ggml_cuda_gdp_prep_r3_is_view_of(b_c1->src[1], b_sig, m.b_off[1])) return miss("b_c1_view");
    if (b_c1->src[0]->ne[0] != 1 || b_c1->src[0]->ne[1] != h || b_c1->src[0]->ne[2] != 1 || b_c1->src[0]->ne[3] != n_tokens ||
            b_c1->src[1]->ne[0] != 1 || b_c1->src[1]->ne[1] != h || b_c1->src[1]->ne[2] != 1 || b_c1->src[1]->ne[3] != n_tokens) return miss("b_c1_ne");
    if (b_c1->src[0]->nb[1] != sizeof(float) || b_c1->src[0]->nb[3] != m.beta_mm->nb[1] ||
            b_c1->src[1]->nb[1] != sizeof(float) || b_c1->src[1]->nb[3] != m.beta_mm->nb[1]) return miss("b_c1_stride");

    const int b_c2_idx = next_compute(b_c1_idx + 1);
    if (b_c2_idx >= cgraph->n_nodes) return miss("b_c2_oob");
    m.b_c2 = cgraph->nodes[b_c2_idx];
    if (m.b_c2->op != GGML_OP_CONCAT || ggml_get_op_params_i32(m.b_c2, 0) != 2 || m.b_c2->src[0] != b_c1 || m.b_c2->type != GGML_TYPE_F32) return miss("b_c2");
    if (!ggml_cuda_gdp_prep_r3_is_view_of(m.b_c2->src[1], b_sig, m.b_off[2])) return miss("b_c2_view");
    if (m.b_c2->src[1]->ne[0] != 1 || m.b_c2->src[1]->ne[1] != h || m.b_c2->src[1]->ne[2] != 1 || m.b_c2->src[1]->ne[3] != n_tokens ||
            m.b_c2->src[1]->nb[1] != sizeof(float) || m.b_c2->src[1]->nb[3] != m.beta_mm->nb[1]) return miss("b_c2_stride");

    // Collect strictly increasing subgraph indices including internal reshape and beta views.
    int b_v0_idx = -1, b_v1_idx = -1, b_v2_idx = -1;
    for (int k = b_sig_idx + 1; k < b_c2_idx; ++k) {
        if (cgraph->nodes[k] == b_c1->src[0]) b_v0_idx = k;
        else if (cgraph->nodes[k] == b_c1->src[1]) b_v1_idx = k;
        else if (cgraph->nodes[k] == m.b_c2->src[1]) b_v2_idx = k;
    }
    if (b_v0_idx < 0 || b_v1_idx < 0 || b_v2_idx < 0) return miss("b_v_idx");
    if (dbg && dbg_ok < 5) {
        dbg_ok++;
        fprintf(stderr, "[GDP_PREP_R3] MATCH h=%lld t=%lld clamp=%d q_off=%lld k=[%lld,%lld,%lld] v=[%lld,%lld,%lld] b=[%lld,%lld,%lld]\n",
                (long long) h, (long long) n_tokens, (int) m.has_clamp,
                (long long) m.q_off, (long long) m.k_off[0], (long long) m.k_off[1], (long long) m.k_off[2],
                (long long) m.v_off[0], (long long) m.v_off[1], (long long) m.v_off[2],
                (long long) m.b_off[0], (long long) m.b_off[1], (long long) m.b_off[2]);
    }

    int raw_idxs[24];
    int n_raw = 0;
    raw_idxs[n_raw++] = q_rms_idx;
    raw_idxs[n_raw++] = q_sc_idx;
    raw_idxs[n_raw++] = q_pad_idx;
    raw_idxs[n_raw++] = k_c1_idx;
    raw_idxs[n_raw++] = k_c2_idx;
    raw_idxs[n_raw++] = k_rms_idx;
    raw_idxs[n_raw++] = k_sc_idx;
    raw_idxs[n_raw++] = v_c1_idx;
    raw_idxs[n_raw++] = v_c2_idx;
    raw_idxs[n_raw++] = g_add_idx;
    raw_idxs[n_raw++] = g_sp_idx;
    raw_idxs[n_raw++] = g_mul_idx;
    if (g_clamp_idx >= 0) raw_idxs[n_raw++] = g_clamp_idx;
    raw_idxs[n_raw++] = g_resh_idx;
    raw_idxs[n_raw++] = g_pad_idx;
    raw_idxs[n_raw++] = b_sig_idx;
    raw_idxs[n_raw++] = b_v0_idx;
    raw_idxs[n_raw++] = b_v1_idx;
    raw_idxs[n_raw++] = b_c1_idx;
    raw_idxs[n_raw++] = b_v2_idx;
    raw_idxs[n_raw++] = b_c2_idx;
    std::sort(raw_idxs, raw_idxs + n_raw);
    for (int k = 0; k < n_raw; ++k) {
        if (!add_sub(raw_idxs[k])) return false;
    }
    m.outs[0] = q_pad_idx;
    m.outs[1] = k_sc_idx;
    m.outs[2] = v_c2_idx;
    m.outs[3] = g_pad_idx;
    m.outs[4] = b_c2_idx;
    m.last_idx = b_c2_idx;
    return true;
}

static int ggml_cuda_try_fuse_nemochonk_gdp_prep_r3(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_gdp_prep_r3_match m;
    if (!ggml_cuda_match_nemochonk_gdp_prep_r3(cgraph, i, m)) {
        return 0;
    }
    ggml_tensor * outs_t[5] = { m.q_pad, m.k_sc, m.v_c2, m.g_pad, m.b_c2 };
    const ggml_tensor * inps_t[5] = { m.mixed, m.beta_mm, m.alpha_mm, m.dt_b, m.ssm_a };
    for (int a = 0; a < 5; ++a) {
        if (!ggml_is_contiguous(outs_t[a])) {
            return 0;
        }
        for (int b = 0; b < 5; ++b) {
            if (ggml_cuda_tensors_overlap(outs_t[a], inps_t[b])) {
                return 0;
            }
        }
        for (int b = a + 1; b < 5; ++b) {
            if (ggml_cuda_tensors_overlap(outs_t[a], outs_t[b])) {
                return 0;
            }
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, m.sub_idxs, m.n_sub, m.sub_ops, m.outs, 5)) {
        return 0;
    }
    ggml_cuda_op_nemochonk_gdp_prep_r3(
        *cuda_ctx,
        m.mixed, m.beta_mm, m.alpha_mm, m.dt_b, m.ssm_a,
        m.q_off,
        m.k_off[0], m.k_off[1], m.k_off[2],
        m.v_off[0], m.v_off[1], m.v_off[2],
        m.b_off[0], m.b_off[1], m.b_off[2],
        m.eps_q, m.q_scale,
        m.eps_k, m.k_scale,
        m.has_clamp, m.clamp_min, m.clamp_max,
        m.q_pad, m.k_sc, m.v_c2, m.g_pad, m.b_c2);
    return m.last_idx - i;
}

static void ggml_cuda_gather_nemochonk_gdp_prep_r3(ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_gdp_prep_r3_match m;
    if (!ggml_cuda_match_nemochonk_gdp_prep_r3(cgraph, i, m)) {
        return;
    }
    ggml_tensor * outs_t[5] = { m.q_pad, m.k_sc, m.v_c2, m.g_pad, m.b_c2 };
    const ggml_tensor * inps_t[5] = { m.mixed, m.beta_mm, m.alpha_mm, m.dt_b, m.ssm_a };
    for (int a = 0; a < 5; ++a) {
        for (int b = 0; b < 5; ++b) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(inps_t[b]), outs_t[a]);
        }
    }
}

// Snapshot the row indices at the position the GET_ROWS occupied and record the deferral.
// Reading src[1] at the deferred position instead would see corrupted values, because galloc may
// have reused those addresses for another tensor in the meantime (which really happens with the
// small per-slot compute buffers).
static bool ggml_cuda_defer_gather(ggml_backend_cuda_context * cuda_ctx, ggml_tensor * node,
                                   const ggml_tensor * owner) {
    const size_t n_idx = (size_t) ggml_nelements(node->src[1]);
    if (n_idx == 0 || n_idx > 4096) {
        return false;
    }
    if (cuda_ctx->gdn_rows_scratch_n < n_idx) {
        if (cuda_ctx->gdn_rows_scratch != nullptr) {
            CUDA_CHECK(cudaFree(cuda_ctx->gdn_rows_scratch));
        }
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaMalloc((void **) &cuda_ctx->gdn_rows_scratch, 4096 * sizeof(int32_t)));
        cuda_ctx->gdn_rows_scratch_n = 4096;
    }
    // Reuse the existing snapshot when the index tensor is the same.  Every SSM layer uses the
    // same tensor, so one copy per graph suffices; doing it per layer stacks up a 1.8 us
    // device-to-device copy for every layer.
    if (cuda_ctx->gdn_rows_src != node->src[1]) {
        CUDA_CHECK(cudaMemcpyAsync(cuda_ctx->gdn_rows_scratch, node->src[1]->data,
                                   n_idx * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                   cuda_ctx->stream()));
        cuda_ctx->gdn_rows_src = node->src[1];
    }
    cuda_ctx->gdn_gather_node  = node;
    cuda_ctx->gdn_gather_owner = owner;
    return true;
}

static bool ggml_cuda_take_deferred_gather(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * gdn,
                                           ggml_cuda_gated_delta_net_fused_gather & out) {
    if (cuda_ctx->gdn_gather_owner != gdn || cuda_ctx->gdn_gather_node == nullptr) {
        return false;
    }
    const ggml_tensor * gr = cuda_ctx->gdn_gather_node;
    out.base       = (const float *) gr->src[0]->data;
    out.rows       = cuda_ctx->gdn_rows_scratch;
    out.row_stride = (int64_t) (gr->src[0]->nb[1] / sizeof(float));
    out.gather_dst = (float *) gr->data;
    cuda_ctx->gdn_gather_clear();
    return out.base != nullptr && out.rows != nullptr && out.gather_dst != nullptr && out.row_stride > 0;
}


// Fused NemoChonk decode mega-kernel (FUSED_GDN_MEGA_R3):
//   ([concat3] + ssm_conv_hist/state) -> gdp_prep_r3 -> [empty rs views] -> gdn_ext(r=3) -> cache CPYs -> post_norm
static int ggml_cuda_try_fuse_gdn_mega_r3(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_gdn_mega_r3_enabled() || !ggml_cuda_gdn_post_norm_enabled()) {
        return 0;
    }
    if (ggml_cuda_info().devices[cuda_ctx->device].warp_size != 32) {
        return 0;
    }

    auto next_compute = [&](int pos) -> int {
        while (pos < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
            ++pos;
        }
        return pos;
    };

    int     sub_idxs[96];
    ggml_op sub_ops[96];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    auto push_sub = [&](int idx) -> bool {
        if (idx < 0 || idx >= cgraph->n_nodes || n_sub >= 96) {
            return false;
        }
        sub_idxs[n_sub++] = idx;
        return true;
    };
    auto find_node = [&](const ggml_tensor * t, int lo, int hi) -> int {
        for (int k = lo; k < hi; ++k) {
            if (cgraph->nodes[k] == t) {
                return k;
            }
        }
        return -1;
    };

    // ---------------- Stage 1: Match conv (concat3+conv_hist, conv_hist, or conv_state) ----------------
    const ggml_tensor * conv_state = nullptr;
    const ggml_tensor * conv_cols  = nullptr;
    const ggml_tensor * conv_store = nullptr;
    const ggml_tensor * conv_w     = nullptr;
    const ggml_tensor * flat_x     = nullptr;
    const ggml_tensor * seg[3]     = { nullptr, nullptr, nullptr };
    const ggml_tensor * mixed      = nullptr;
    int64_t state_sc = 0, state_sj = 0, store_sc = 0, store_sj = 0, conv_n_dst = 0;
    int64_t C = 0, n_t = 0;
    int     silu_idx = -1;
    int     conv_cpy_idx = -1;

    const ggml_tensor * start_node = cgraph->nodes[i];
    if (start_node->op == GGML_OP_CONCAT && start_node->type == GGML_TYPE_F32 &&
            ggml_get_op_params_i32(start_node, 0) == 0 && start_node->src[1] != nullptr &&
            start_node->src[1]->op != GGML_OP_TRANSPOSE) {
        // Pattern 1A: concat3 + conv_hist
        const ggml_tensor * c1 = start_node;
        const int c2_idx = next_compute(i + 1);
        if (c2_idx >= cgraph->n_nodes) return 0;
        const ggml_tensor * c2 = cgraph->nodes[c2_idx];
        if (c2->op != GGML_OP_CONCAT || c2->type != GGML_TYPE_F32 ||
                c2->src[0] != c1 || c2->src[1] == c1 || ggml_get_op_params_i32(c2, 0) != 0) {
            return 0;
        }
        const int win_idx = next_compute(c2_idx + 1);
        static constexpr ggml_op ops[10] = {
            GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
            GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        };
        if (win_idx + 10 > cgraph->n_nodes) return 0;
        for (int k = 0; k < 10; ++k) {
            if (cgraph->nodes[win_idx + k]->op != ops[k]) return 0;
        }
        ggml_tensor ** nd = cgraph->nodes + win_idx;
        const ggml_tensor * win = nd[0], * cat = nd[1], * tail = nd[2], * store = nd[4], * conv = nd[8], * silu = nd[9];
        const ggml_tensor * hist = win->src[0], * cols = win->src[1], * x = cat->src[1], * w = conv->src[1];
        if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
                nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
                conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
            return 0;
        }
        if (!push_sub(i) || !push_sub(c2_idx)) return 0;
        const ggml_tensor * cur = x;
        int n_v = 0;
        while (cur != c2) {
            if (!cur || n_v >= 4 || (cur->op != GGML_OP_RESHAPE && !(cur->op == GGML_OP_VIEW && cur->view_offs == 0)) ||
                    !cur->view_src || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) ||
                    ggml_nelements(cur) != ggml_nelements(c2)) return 0;
            const int vi = find_node(cur, c2_idx + 1, win_idx);
            if (vi < 0 || !push_sub(vi)) return 0;
            cur = cur->view_src;
            ++n_v;
        }
        C = cat->ne[0]; n_t = x->ne[1];
        if (win->ne[1] != 3 || w->ne[0] != 4 || w->ne[1] != C || cat->ne[2] != 1 || cat->ne[3] != 1 ||
                n_t < 1 || n_t > 8 || hist->ne[0] != C || hist->ne[2] != 1 ||
                cols->ne[0] != 3 || cols->ne[1] != 1 || cols->nb[0] != sizeof(int32_t) ||
                x->ne[0] != C || x->ne[2] != 1 || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
                !ggml_is_contiguous(c2) || c2->ne[0] != C ||
                silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != 1) return 0;
        conv_n_dst = tail->ne[1];
        if (conv_n_dst < 1 || conv_n_dst > 3 + n_t || tail->ne[0] != C || tail->ne[2] != 1 ||
                tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
                tail->view_offs != (size_t) (3 + n_t - conv_n_dst) * cat->nb[1] || !ggml_are_same_shape(tail, store)) return 0;
        seg[0] = c1->src[0]; seg[1] = c1->src[1]; seg[2] = c2->src[1];
        int64_t c_sum = 0;
        for (int k = 0; k < 3; ++k) {
            if (!seg[k] || seg[k]->type != GGML_TYPE_F32 || seg[k]->nb[0] != sizeof(float) ||
                    seg[k]->ne[0] <= 0 || seg[k]->ne[1] != n_t || seg[k]->ne[2] != 1 || seg[k]->ne[3] != 1 ||
                    (seg[k]->nb[1] % sizeof(float)) != 0) return 0;
            c_sum += seg[k]->ne[0];
        }
        if (seg[0]->ne[0] + seg[1]->ne[0] != c1->ne[0] || c_sum != C) return 0;
        if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) return 0;
        for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, silu, c1, c2 }) {
            if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return 0;
        }
        for (int k : { 0, 1, 2, 5, 6, 7, 8, 9 }) {
            if (!push_sub(win_idx + k)) return 0;
        }
        conv_state = hist; conv_cols = cols; conv_store = store; conv_w = w; mixed = silu;
        state_sc = 1; state_sj = hist->nb[1] / sizeof(float);
        store_sc = 1; store_sj = store->nb[1] / sizeof(float);
        conv_cpy_idx = win_idx + 5;
        silu_idx     = win_idx + 9;
    } else if (start_node->op == GGML_OP_GET_ROWS) {
        // Pattern 1B: conv_hist without concat3
        static constexpr ggml_op ops[10] = {
            GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
            GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        };
        if (i + 10 > cgraph->n_nodes) return 0;
        for (int k = 0; k < 10; ++k) {
            if (cgraph->nodes[i + k]->op != ops[k]) return 0;
        }
        ggml_tensor ** nd = cgraph->nodes + i;
        const ggml_tensor * win = nd[0], * cat = nd[1], * tail = nd[2], * store = nd[4], * conv = nd[8], * silu = nd[9];
        const ggml_tensor * hist = win->src[0], * cols = win->src[1], * x = cat->src[1], * w = conv->src[1];
        if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
                nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
                conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) return 0;
        C = cat->ne[0]; n_t = x->ne[1];
        if (win->ne[1] != 3 || w->ne[0] != 4 || w->ne[1] != C || cat->ne[2] != 1 || cat->ne[3] != 1 ||
                n_t < 1 || n_t > 8 || hist->ne[0] != C || hist->ne[2] != 1 ||
                cols->ne[0] != 3 || cols->ne[1] != 1 || cols->nb[0] != sizeof(int32_t) ||
                x->ne[0] != C || x->ne[2] != 1 || (x->nb[1] % sizeof(float)) != 0 ||
                !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
                silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != 1) return 0;
        conv_n_dst = tail->ne[1];
        if (conv_n_dst < 1 || conv_n_dst > 3 + n_t || tail->ne[0] != C || tail->ne[2] != 1 ||
                tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
                tail->view_offs != (size_t) (3 + n_t - conv_n_dst) * cat->nb[1] || !ggml_are_same_shape(tail, store)) return 0;
        if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) return 0;
        for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, silu }) {
            if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return 0;
        }
        for (int k : { 0, 1, 2, 5, 6, 7, 8, 9 }) {
            if (!push_sub(i + k)) return 0;
        }
        conv_state = hist; conv_cols = cols; conv_store = store; conv_w = w; flat_x = x; mixed = silu;
        state_sc = 1; state_sj = hist->nb[1] / sizeof(float);
        store_sc = 1; store_sj = store->nb[1] / sizeof(float);
        conv_cpy_idx = i + 5;
        silu_idx     = i + 9;
    } else if (start_node->op == GGML_OP_CONCAT) {
        // Pattern 1C: conv_state without rollback
        static constexpr ggml_op ops[6] = {
            GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
        };
        if (i + 6 > cgraph->n_nodes) return 0;
        for (int k = 0; k < 6; ++k) {
            if (cgraph->nodes[i + k]->op != ops[k]) return 0;
        }
        ggml_tensor ** nd = cgraph->nodes + i;
        const ggml_tensor * cat = nd[0], * tail = nd[1], * store = nd[2], * conv = nd[4], * silu = nd[5];
        const ggml_tensor * st  = cat->src[0], * xt = cat->src[1], * w = conv->src[1];
        if (ggml_get_op_params_i32(cat, 0) != 0 || !xt || xt->op != GGML_OP_TRANSPOSE ||
                tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store ||
                conv->src[0] != cat || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) return 0;
        const ggml_tensor * x = xt->src[0];
        C = cat->ne[1]; n_t = x->ne[1]; conv_n_dst = 3;
        if (st->ne[0] != 3 || w->ne[0] != 4 || w->ne[1] != C || n_t < 1 || n_t > 8 ||
                cat->ne[2] != 1 || cat->ne[3] != 1 || st->ne[1] != C || st->ne[2] != 1 ||
                x->ne[0] != C || x->ne[2] != 1 || (x->nb[1] % sizeof(float)) != 0 ||
                !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
                silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != 1) return 0;
        if (tail->ne[0] != 3 || tail->ne[1] != C || tail->ne[2] != 1 || tail->nb[1] != cat->nb[1] ||
                tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) n_t * sizeof(float) ||
                store->ne[0] != 3 * C || store->ne[1] != 1 || store->ne[2] != 1 || store->ne[3] != 1) return 0;
        if (st->data != store->data || st->nb[1] != 3 * sizeof(float) || st->nb[2] != store->nb[1]) return 0;
        for (const ggml_tensor * t : { st, x, cat, tail, store, w, conv, silu }) {
            if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return 0;
        }
        for (int k : { 0, 1, 3, 4, 5 }) {
            if (!push_sub(i + k)) return 0;
        }
        conv_state = st; conv_cols = nullptr; conv_store = store; conv_w = w; flat_x = x; mixed = silu;
        state_sc = 3; state_sj = 1;
        store_sc = 3; store_sj = 1;
        conv_cpy_idx = i + 3;
        silu_idx     = i + 5;
    } else {
        return 0;
    }
    outs[n_out++] = conv_cpy_idx;

    // ---------------- Stage 2: Match GDP_PREP_R3 immediately after mixed (silu_idx) ----------------
    const int prep_start = next_compute(silu_idx + 1);
    if (prep_start >= cgraph->n_nodes || cgraph->nodes[prep_start]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    ggml_cuda_gdp_prep_r3_match pm;
    if (!ggml_cuda_match_nemochonk_gdp_prep_r3(cgraph, prep_start, pm) || pm.mixed != mixed) {
        return 0;
    }
    const int64_t H = pm.q_pad->ne[1];
    if (H < 1 || H > 32 || pm.q_pad->ne[3] != n_t || C != 704 * H) {
        return 0;
    }
    // Verify the 7 channel groups [q, k0..2, v0..2] partition [0, 704*H) disjointly.
    struct ch_seg { int64_t lo, hi; };
    ch_seg chs[7] = {
        { pm.q_off,    pm.q_off    + 128 * H },
        { pm.k_off[0], pm.k_off[0] + 128 * H },
        { pm.k_off[1], pm.k_off[1] + 128 * H },
        { pm.k_off[2], pm.k_off[2] + 128 * H },
        { pm.v_off[0], pm.v_off[0] +  64 * H },
        { pm.v_off[1], pm.v_off[1] +  64 * H },
        { pm.v_off[2], pm.v_off[2] +  64 * H },
    };
    std::sort(chs, chs + 7, [](const ch_seg & a, const ch_seg & b) { return a.lo < b.lo; });
    if (chs[0].lo != 0 || chs[6].hi != C) return 0;
    for (int k = 0; k < 6; ++k) {
        if (chs[k].hi != chs[k + 1].lo) return 0;
    }

    auto resolve_seg = [&](int64_t off, int64_t len, const float * & ptr, int64_t & st) -> bool {
        if (seg[0] != nullptr) {
            int64_t base = 0;
            for (int s = 0; s < 3; ++s) {
                if (off >= base && off + len <= base + seg[s]->ne[0]) {
                    ptr = (const float *) seg[s]->data + (off - base);
                    st  = (int64_t) (seg[s]->nb[1] / sizeof(float));
                    return seg[s]->buffer != nullptr;
                }
                base += seg[s]->ne[0];
            }
            return false;
        }
        ptr = (const float *) flat_x->data + off;
        st  = (int64_t) (flat_x->nb[1] / sizeof(float));
        return flat_x->buffer != nullptr;
    };

    ggml_cuda_gdn_mega_r3_args ma = {};
    if (!resolve_seg(pm.q_off, 128 * H, ma.x_q, ma.x_q_st)) return 0;
    for (int ri = 0; ri < 3; ++ri) {
        if (!resolve_seg(pm.k_off[ri], 128 * H, ma.x_k[ri], ma.x_k_st[ri])) return 0;
        if (!resolve_seg(pm.v_off[ri],  64 * H, ma.x_v[ri], ma.x_v_st[ri])) return 0;
    }

    for (int k = silu_idx + 1; k < pm.last_idx; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_VIEW && t->view_src == mixed) {
            if (!push_sub(k)) return 0;
        }
    }
    for (int k = 0; k < pm.n_sub; ++k) {
        if (!push_sub(pm.sub_idxs[k])) return 0;
    }

    // ---------------- Stage 3: Match GATED_DELTA_NET + cache CPYs + POST_NORM ----------------
    const int gdn_idx = next_compute(pm.last_idx + 1);
    if (gdn_idx >= cgraph->n_nodes || cgraph->nodes[gdn_idx]->op != GGML_OP_GATED_DELTA_NET) {
        return 0;
    }
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_get_op_params_i32(gdn, 0) != 1 || ggml_get_op_params_i32(gdn, 3) != 3) {
        return 0;
    }
    const ggml_tensor * prep_outs[5] = { pm.q_pad, pm.k_sc, pm.v_c2, pm.g_pad, pm.b_c2 };
    for (int s = 0; s < 5; ++s) {
        const ggml_tensor * gs = gdn->src[s];
        if (!gs || gs->type != GGML_TYPE_F32 || !ggml_is_contiguous(gs)) return 0;
        if (gs != prep_outs[s]) {
            if (gs->op != GGML_OP_RESHAPE || gs->src[0] != prep_outs[s] || gs->view_src != prep_outs[s] || gs->view_offs != 0) {
                return 0;
            }
            const int ri = find_node(gs, pm.sub_idxs[0], gdn_idx);
            if (ri < 0 || !push_sub(ri)) return 0;
        }
    }
    const ggml_tensor * gdn_state_in = gdn->src[5];
    if (!gdn_state_in || gdn_state_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(gdn_state_in) ||
            gdn_state_in->ne[0] != 128 || gdn_state_in->ne[1] != 64 || gdn_state_in->ne[2] != H || gdn_state_in->ne[3] != 1 ||
            gdn->src[0]->ne[0] != 128 || gdn->src[0]->ne[1] != H || gdn->src[0]->ne[2] != 3 * n_t || gdn->src[0]->ne[3] != 1 ||
            gdn->src[2]->ne[0] != 64  || gdn->src[2]->ne[1] != H || gdn->src[2]->ne[2] != 3 * n_t || gdn->src[2]->ne[3] != 1 ||
            gdn->src[3]->ne[0] != 1) {
        return 0;
    }

    ggml_cuda_gated_delta_net_fused_cache cache = {};
    const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, cache);
    if (cache_skip <= 0 || cache.data == nullptr) {
        return 0;
    }
    if (((reinterpret_cast<uintptr_t>(gdn_state_in->data) | reinterpret_cast<uintptr_t>(cache.data)) & 15u) != 0u) {
        return 0;
    }

    // Match POST_NORM (CONT/SILU -> MUL -> [RESHAPE] -> RMS_NORM -> [RESHAPE] -> MUL(ssm_norm))
    int j = next_compute(gdn_idx + cache_skip + 1);
    if (j >= cgraph->n_nodes) return 0;
    int cont_idx = -1, silu_wg_idx = -1;
    if (cgraph->nodes[j]->op == GGML_OP_CONT) {
        cont_idx = j;
        j = next_compute(j + 1);
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_UNARY) return 0;
        silu_wg_idx = j;
    } else if (cgraph->nodes[j]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[j]) == GGML_UNARY_OP_SILU) {
        silu_wg_idx = j;
        j = next_compute(j + 1);
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONT) return 0;
        cont_idx = j;
    } else {
        return 0;
    }
    const int mul0_idx = next_compute(j + 1);
    if (mul0_idx >= cgraph->n_nodes || cgraph->nodes[mul0_idx]->op != GGML_OP_MUL) return 0;
    const int rmsn_idx = next_compute(mul0_idx + 1);
    if (rmsn_idx >= cgraph->n_nodes || cgraph->nodes[rmsn_idx]->op != GGML_OP_RMS_NORM) return 0;
    const int mul1_idx = next_compute(rmsn_idx + 1);
    if (mul1_idx >= cgraph->n_nodes || cgraph->nodes[mul1_idx]->op != GGML_OP_MUL) return 0;

    const ggml_tensor * cont_node = cgraph->nodes[cont_idx];
    const ggml_tensor * silu_wg   = cgraph->nodes[silu_wg_idx];
    const ggml_tensor * mul0_node = cgraph->nodes[mul0_idx];
    const ggml_tensor * rmsn_node = cgraph->nodes[rmsn_idx];
    ggml_tensor *       mul1_node = cgraph->nodes[mul1_idx];
    if (ggml_get_unary_op(silu_wg) != GGML_UNARY_OP_SILU) return 0;
    const ggml_tensor * wg = silu_wg->src[0];
    if (!wg || !cont_node->src[0]) return 0;
    if (!((mul0_node->src[0] == cont_node && mul0_node->src[1] == silu_wg) ||
          (mul0_node->src[1] == cont_node && mul0_node->src[0] == silu_wg))) return 0;
    const ggml_tensor * rms_in = rmsn_node->src[0];
    if (rms_in != mul0_node && !(rms_in && rms_in->op == GGML_OP_RESHAPE && rms_in->src[0] == mul0_node && rms_in->view_src == mul0_node && rms_in->view_offs == 0)) {
        return 0;
    }
    const ggml_tensor * mul1_in = nullptr;
    const ggml_tensor * ssm_norm = nullptr;
    if (mul1_node->src[0] == rmsn_node ||
            (mul1_node->src[0] && mul1_node->src[0]->op == GGML_OP_RESHAPE && mul1_node->src[0]->src[0] == rmsn_node && mul1_node->src[0]->view_src == rmsn_node && mul1_node->src[0]->view_offs == 0)) {
        mul1_in  = mul1_node->src[0];
        ssm_norm = mul1_node->src[1];
    } else if (mul1_node->src[1] == rmsn_node ||
            (mul1_node->src[1] && mul1_node->src[1]->op == GGML_OP_RESHAPE && mul1_node->src[1]->src[0] == rmsn_node && mul1_node->src[1]->view_src == rmsn_node && mul1_node->src[1]->view_offs == 0)) {
        mul1_in  = mul1_node->src[1];
        ssm_norm = mul1_node->src[0];
    } else {
        return 0;
    }
    float post_eps = 0.0f;
    memcpy(&post_eps, rmsn_node->op_params, sizeof(float));
    if (post_eps < 0.0f || !ssm_norm || rmsn_node->ne[0] != 64 || rmsn_node->ne[1] != H || rmsn_node->ne[2] != n_t || rmsn_node->ne[3] != 1) return 0;
    for (const ggml_tensor * t : { wg, silu_wg, cont_node, mul0_node, rms_in, rmsn_node, mul1_in, ssm_norm, (const ggml_tensor *) mul1_node }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return 0;
    }
    if (wg->ne[0] != H * 64 || wg->ne[1] != n_t || wg->ne[2] != 1 || wg->ne[3] != 1 ||
            wg->nb[0] != sizeof(float) || (wg->nb[1] % sizeof(float)) != 0 ||
            mul1_node->ne[0] != H * 64 || mul1_node->ne[1] != n_t || mul1_node->ne[2] != 1 || mul1_node->ne[3] != 1 ||
            mul1_node->nb[0] != sizeof(float) || (mul1_node->nb[1] % sizeof(float)) != 0 ||
            (ssm_norm->ne[0] != 64 && ssm_norm->ne[0] != H * 64) || ssm_norm->ne[1] != 1 || ssm_norm->ne[2] != 1 || ssm_norm->ne[3] != 1 ||
            ssm_norm->nb[0] != sizeof(float) || ggml_cuda_convert_scratch(mul1_node) != nullptr) {
        return 0;
    }
    const ggml_tensor * csrc = cont_node->src[0];
    if (!gdn->buffer || !csrc->buffer || csrc->type != GGML_TYPE_F32 ||
            csrc->ne[0] != 64 || csrc->ne[1] != H || csrc->ne[2] != n_t || csrc->ne[3] != 1 ||
            csrc->nb[0] != sizeof(float) || csrc->nb[1] != 64 * sizeof(float) ||
            csrc->nb[2] != (size_t) (3 * 64 * H) * sizeof(float) ||
            csrc->data != (const uint8_t *) gdn->data + (size_t) (2 * 64 * H) * sizeof(float)) {
        return 0;
    }

    if (!push_sub(gdn_idx)) return 0;
    for (const ggml_tensor * v = csrc; v != gdn; v = v->src[0]) {
        if (!v || v->op != GGML_OP_VIEW || v->view_src != gdn) return 0;
        const int vi = find_node(v, gdn_idx + 1, cont_idx);
        if (vi < 0 || !push_sub(vi)) return 0;
    }
    const ggml_tensor * cache_dsts[8];
    int n_cache_dst = 0;
    for (int k = gdn_idx + 1; k <= gdn_idx + cache_skip; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_CPY) {
            if (n_out >= 8 || n_cache_dst >= 8 || !t->src[1] || !t->src[1]->buffer) return 0;
            if (!push_sub(k)) return 0;
            outs[n_out++] = k;
            cache_dsts[n_cache_dst++] = t->src[1];
            if (t->src[0] && t->src[0]->op == GGML_OP_VIEW) {
                const ggml_tensor * vs = t->src[0]->view_src;
                if (vs == gdn || vs == gdn->src[1] || vs == gdn->src[2] || vs == gdn->src[3] || vs == gdn->src[4] ||
                        vs == pm.k_sc || vs == pm.v_c2 || vs == pm.g_pad || vs == pm.b_c2) {
                    const int vi = find_node(t->src[0], gdn_idx + 1, k);
                    if (vi >= 0 && !push_sub(vi)) return 0;
                }
            }
        } else if (t->op == GGML_OP_VIEW && t->view_src == gdn) {
            if (!push_sub(k)) return 0;
        }
    }
    if (n_cache_dst == 0) return 0;
    if (!push_sub(cont_idx) || !push_sub(silu_wg_idx) || !push_sub(mul0_idx)) return 0;
    if (rms_in != mul0_node) {
        const int ri = find_node(rms_in, mul0_idx + 1, rmsn_idx);
        if (ri < 0 || !push_sub(ri)) return 0;
    }
    if (!push_sub(rmsn_idx)) return 0;
    if (mul1_in != rmsn_node) {
        const int ri = find_node(mul1_in, rmsn_idx + 1, mul1_idx);
        if (ri < 0 || !push_sub(ri)) return 0;
    }
    if (!push_sub(mul1_idx) || n_out >= 8) return 0;
    outs[n_out++] = mul1_idx;

    std::sort(sub_idxs, sub_idxs + n_sub);
    n_sub = (int) (std::unique(sub_idxs, sub_idxs + n_sub) - sub_idxs);
    for (int k = 0; k < n_sub; ++k) {
        sub_ops[k] = cgraph->nodes[sub_idxs[k]]->op;
    }
    for (int k = i; k <= mul1_idx; ++k) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k]) &&
                !std::binary_search(sub_idxs, sub_idxs + n_sub, k)) {
            return 0;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, n_sub, sub_ops, outs, n_out)) {
        return 0;
    }

    const bool has_replay = gdn->src[6] != nullptr;
    bool direct_rep = false;
    const ggml_tensor * rep_g[3] = { nullptr, nullptr, nullptr };
    if (has_replay) {
        if (!gdn->src[7] || !gdn->src[8] || !gdn->src[9] ||
                !gdn->src[6]->buffer || !gdn->src[7]->buffer || !gdn->src[8]->buffer || !gdn->src[9]->buffer) {
            return 0;
        }
        if (((reinterpret_cast<uintptr_t>(gdn->src[6]->data) & 15u) != 0u) ||
                ((gdn->src[6]->nb[1] / sizeof(float)) & 3) != 0 ||
                ((gdn->src[6]->nb[2] / sizeof(float)) & 3) != 0) {
            return 0;
        }
        if (cache.in_dst[0] != nullptr &&
                (((reinterpret_cast<uintptr_t>(cache.in_dst[0]) & 15u) != 0u) || (cache.in_nb2[0] & 3) != 0)) {
            return 0;
        }
        if (cuda_ctx->gdn_rep_gather_n == 3) {
            bool all_ok = true;
            for (int r = 0; r < 3 && all_ok; ++r) {
                const ggml_tensor * root = ggml_cuda_view_root_contig(gdn->src[6 + r]);
                const ggml_tensor * found = nullptr;
                for (int k = 0; k < 3; ++k) {
                    if (cuda_ctx->gdn_rep_gather[k] == root) {
                        found = cuda_ctx->gdn_rep_gather[k];
                        break;
                    }
                }
                if (!found || found->ne[1] != 1 || !found->src[0] || !found->src[1] ||
                        !found->src[0]->buffer || !found->src[1]->buffer ||
                        (found->src[0]->nb[1] % sizeof(float)) != 0 ||
                        (r == 0 && (((reinterpret_cast<uintptr_t>(found->src[0]->data) & 15u) != 0u) ||
                                    ((found->src[0]->nb[1] / sizeof(float)) & 3) != 0))) {
                    all_ok = false;
                    break;
                }
                if (found->flags & GGML_TENSOR_FLAG_OUTPUT) {
                    all_ok = false;
                    break;
                }
                for (int k = mul1_idx + 1; k < cgraph->n_nodes && all_ok; ++k) {
                    if (ggml_cuda_node_reads(cgraph->nodes[k], found)) {
                        all_ok = false;
                    }
                }
                rep_g[r] = found;
            }
            direct_rep = all_ok;
        }
    }

    const ggml_tensor * inps[] = {
        seg[0], seg[1], seg[2], flat_x, conv_state, conv_cols, conv_w,
        pm.beta_mm, pm.alpha_mm, pm.dt_b, pm.ssm_a,
        gdn_state_in, wg, ssm_norm,
        has_replay ? (direct_rep ? rep_g[0]->src[0] : gdn->src[6]) : nullptr,
        has_replay ? (direct_rep ? rep_g[1]->src[0] : gdn->src[7]) : nullptr,
        has_replay ? (direct_rep ? rep_g[2]->src[0] : gdn->src[8]) : nullptr,
        has_replay ? gdn->src[9] : nullptr,
        (has_replay && direct_rep) ? rep_g[0]->src[1] : nullptr,
        (has_replay && direct_rep) ? rep_g[1]->src[1] : nullptr,
        (has_replay && direct_rep) ? rep_g[2]->src[1] : nullptr,
    };
    if (!conv_state->buffer || !conv_store->buffer || !conv_w->buffer ||
            !pm.beta_mm->buffer || !pm.alpha_mm->buffer || !pm.dt_b->buffer || !pm.ssm_a->buffer ||
            !gdn_state_in->buffer || !wg->buffer || !ssm_norm->buffer || !mul1_node->buffer) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(mul1_node, conv_store)) return 0;
    for (int d = 0; d < n_cache_dst; ++d) {
        if (ggml_cuda_tensors_overlap(mul1_node, cache_dsts[d]) ||
                ggml_cuda_tensors_overlap(conv_store, cache_dsts[d])) {
            return 0;
        }
    }
    for (const ggml_tensor * src : inps) {
        if (!src) continue;
        if (!src->buffer || ggml_cuda_tensors_overlap(mul1_node, src)) return 0;
        if (src != conv_state && ggml_cuda_tensors_overlap(conv_store, src)) return 0;
        for (int d = 0; d < n_cache_dst; ++d) {
            if (!ggml_cuda_tensors_overlap(src, cache_dsts[d])) continue;
            const bool state_inplace = (src == gdn_state_in && d == 0 &&
                                        src->data == cache_dsts[0]->data &&
                                        ggml_nbytes(src) == ggml_nbytes(cache_dsts[0]));
            const bool rep_inplace   = has_replay && (cache.in_dst[0] != nullptr) &&
                                       ((direct_rep && ((src == rep_g[0]->src[0] && d == 1) ||
                                                        (src == rep_g[1]->src[0] && d == 2) ||
                                                        (src == rep_g[2]->src[0] && (d == 3 || d == 4)))) ||
                                        (!direct_rep && ((src == gdn->src[6] && d == 1) ||
                                                         (src == gdn->src[7] && d == 2) ||
                                                         (src == gdn->src[8] && (d == 3 || d == 4)))));
            if (!state_inplace && !rep_inplace) return 0;
        }
    }

    if (direct_rep) {
        cuda_ctx->gdn_rep_gather_clear();
    } else if (cuda_ctx->gdn_rep_gather_n > 0) {
        ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
    }

    ma.conv_state = (const float *) conv_state->data;
    ma.state_sc   = state_sc;
    ma.state_sj   = state_sj;
    ma.conv_cols  = conv_cols ? (const int32_t *) conv_cols->data : nullptr;
    ma.conv_store = (float *) conv_store->data;
    ma.store_sc   = store_sc;
    ma.store_sj   = store_sj;
    ma.conv_n_dst = conv_n_dst;
    ma.conv_w     = (const float *) conv_w->data;
    ma.conv_w_sc  = (int64_t) (conv_w->nb[1] / sizeof(float));
    ma.q_off      = pm.q_off;
    for (int ri = 0; ri < 3; ++ri) {
        ma.k_off[ri] = pm.k_off[ri];
        ma.v_off[ri] = pm.v_off[ri];
        ma.b_off[ri] = pm.b_off[ri];
    }
    ma.beta_mm    = (const float *) pm.beta_mm->data;
    ma.beta_s1    = (int64_t) (pm.beta_mm->nb[1] / sizeof(float));
    ma.alpha_mm   = (const float *) pm.alpha_mm->data;
    ma.alpha_s1   = (int64_t) (pm.alpha_mm->nb[1] / sizeof(float));
    ma.dt_b       = (const float *) pm.dt_b->data;
    ma.ssm_a      = (const float *) pm.ssm_a->data;
    ma.eps_q      = pm.eps_q;
    ma.q_scale    = pm.q_scale;
    ma.eps_k      = pm.eps_k;
    ma.k_scale    = pm.k_scale;
    ma.has_clamp  = pm.has_clamp ? 1 : 0;
    ma.clamp_min  = pm.clamp_min;
    ma.clamp_max  = pm.clamp_max;

    ma.gdn_state_in  = (const float *) gdn_state_in->data;
    ma.gdn_state_out = cache.data;
    ma.gdn_scale     = 1.0f / sqrtf(128.0f);
    ma.has_replay    = has_replay ? 1 : 0;
    if (has_replay) {
        ma.n_pend  = ggml_get_op_params_i32(gdn, 1);
        ma.keep    = ggml_get_op_params_i32(gdn, 2) != 0 ? 1 : 0;
        ma.n_rep   = (const int32_t *) gdn->src[9]->data;
        ma.rep_pk  = (const float *) gdn->src[6]->data;
        ma.rep_pv  = (const float *) gdn->src[7]->data;
        ma.rep_pgb = (const float *) gdn->src[8]->data;
        ma.rep_sk1 = (int64_t) (gdn->src[6]->nb[1] / sizeof(float));
        ma.rep_sk2 = (int64_t) (gdn->src[6]->nb[2] / sizeof(float));
        ma.rep_sv1 = (int64_t) (gdn->src[7]->nb[1] / sizeof(float));
        ma.rep_sv2 = (int64_t) (gdn->src[7]->nb[2] / sizeof(float));
        ma.rep_sg1 = (int64_t) (gdn->src[8]->nb[1] / sizeof(float));
        ma.rep_sg2 = (int64_t) (gdn->src[8]->nb[2] / sizeof(float));
        if (direct_rep) {
            for (int r = 0; r < 3; ++r) {
                ma.rep_src[r]    = (const float *) rep_g[r]->src[0]->data;
                ma.rep_rows[r]   = (const int32_t *) rep_g[r]->src[1]->data;
                ma.rep_src_s1[r] = (int64_t) (rep_g[r]->src[0]->nb[1] / sizeof(float));
            }
        }
        for (int c = 0; c < 4; ++c) {
            ma.rep_st[c]  = cache.in_dst[c];
            ma.rep_st2[c] = cache.in_nb2[c];
        }
    }
    ma.H        = H;
    ma.n_tokens = n_t;

    ma.post.wg       = (const float *) wg->data;
    ma.post.wg_s1    = (int64_t) (wg->nb[1] / sizeof(float));
    ma.post.ssm_norm = (const float *) ssm_norm->data;
    ma.post.norm_sh  = (ssm_norm->ne[0] == H * 64) ? 64 : 0;
    ma.post.dst      = (float *) mul1_node->data;
    ma.post.dst_s1   = (int64_t) (mul1_node->nb[1] / sizeof(float));
    ma.post.eps      = post_eps;
    ma.post.r        = 3;

    ggml_cuda_op_gdn_mega_r3(*cuda_ctx, ma);
    return mul1_idx - i;
}

// Keep all FUSED_GDN_MEGA_R3 inputs alive until mul1 (post-norm output) so ggml_gallocr never aliases mul1 with them.
static void ggml_cuda_add_gdn_mega_r3_alloc_deps(
        ggml_cgraph * cgraph, int mul1_idx, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_gdn_mega_r3_enabled() || !ggml_cuda_gdn_post_norm_enabled()) {
        return;
    }
    ggml_tensor * mul1 = cgraph->nodes[mul1_idx];
    if (!mul1 || mul1->op != GGML_OP_MUL || !mul1->src[0] || !mul1->src[1]) return;

    const ggml_tensor * rmsn = nullptr;
    for (int s = 0; s < 2; ++s) {
        const ggml_tensor * c = mul1->src[s];
        if (c->op == GGML_OP_RMS_NORM) { rmsn = c; break; }
        if (c->op == GGML_OP_RESHAPE && c->src[0] && c->src[0]->op == GGML_OP_RMS_NORM) { rmsn = c->src[0]; break; }
    }
    if (!rmsn || !rmsn->src[0]) return;
    const ggml_tensor * mul0 = rmsn->src[0]->op == GGML_OP_MUL ? rmsn->src[0]
        : (rmsn->src[0]->op == GGML_OP_RESHAPE && rmsn->src[0]->src[0] && rmsn->src[0]->src[0]->op == GGML_OP_MUL ? rmsn->src[0]->src[0] : nullptr);
    if (!mul0 || !mul0->src[0] || !mul0->src[1]) return;
    const ggml_tensor * cont = mul0->src[0]->op == GGML_OP_CONT ? mul0->src[0]
        : (mul0->src[1]->op == GGML_OP_CONT ? mul0->src[1] : nullptr);
    if (!cont || !cont->src[0]) return;
    const ggml_tensor * gdn = ggml_cuda_view_root(cont->src[0]);
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET || ggml_get_op_params_i32(gdn, 3) != 3) return;

    auto dep = [&](const ggml_tensor * t) {
        if (!t) return;
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), mul1);
        const ggml_tensor * r = ggml_cuda_view_root(t);
        if (r && r != t) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(r), mul1);
        }
    };

    const ggml_tensor * q_pad = gdn->src[0] ? (gdn->src[0]->op == GGML_OP_RESHAPE ? gdn->src[0]->src[0] : gdn->src[0]) : nullptr;
    if (q_pad && q_pad->op == GGML_OP_PAD && q_pad->src[0] && q_pad->src[0]->op == GGML_OP_SCALE &&
            q_pad->src[0]->src[0] && q_pad->src[0]->src[0]->op == GGML_OP_RMS_NORM &&
            q_pad->src[0]->src[0]->src[0] && q_pad->src[0]->src[0]->src[0]->op == GGML_OP_VIEW) {
        const ggml_tensor * mixed = q_pad->src[0]->src[0]->src[0]->view_src;
        if (mixed && mixed->op == GGML_OP_UNARY && mixed->src[0] && mixed->src[0]->op == GGML_OP_SSM_CONV) {
            const ggml_tensor * conv = mixed->src[0];
            dep(conv->src[1]);
            const ggml_tensor * cat = conv->src[0];
            if (cat && cat->op == GGML_OP_CONT && cat->src[0] && cat->src[0]->op == GGML_OP_TRANSPOSE) {
                cat = cat->src[0]->src[0];
            }
            if (cat && cat->op == GGML_OP_CONCAT) {
                const ggml_tensor * win = cat->src[0];
                const ggml_tensor * x   = cat->src[1];
                if (win && win->op == GGML_OP_GET_ROWS) {
                    dep(win->src[0]);
                    dep(win->src[1]);
                } else {
                    dep(win);
                }
                if (x && x->op == GGML_OP_TRANSPOSE) {
                    x = x->src[0];
                }
                dep(x);
                const ggml_tensor * c2 = x;
                while (c2 && (c2->op == GGML_OP_RESHAPE || (c2->op == GGML_OP_VIEW && c2->view_offs == 0))) {
                    c2 = c2->view_src;
                }
                if (c2 && c2->op == GGML_OP_CONCAT && c2->src[0] && c2->src[0]->op == GGML_OP_CONCAT) {
                    const ggml_tensor * c1 = c2->src[0];
                    dep(c1->src[0]);
                    dep(c1->src[1]);
                    dep(c2->src[1]);
                }
            }
        }
    }

    const ggml_tensor * g_pad = gdn->src[3] ? (gdn->src[3]->op == GGML_OP_RESHAPE ? gdn->src[3]->src[0] : gdn->src[3]) : nullptr;
    if (g_pad && g_pad->op == GGML_OP_PAD && g_pad->src[0] && g_pad->src[0]->op == GGML_OP_RESHAPE) {
        const ggml_tensor * g_last = g_pad->src[0]->src[0];
        if (g_last && g_last->op == GGML_OP_CLAMP) g_last = g_last->src[0];
        if (g_last && g_last->op == GGML_OP_MUL) {
            dep(g_last->src[1]);
            const ggml_tensor * g_sp = g_last->src[0];
            if (g_sp && g_sp->op == GGML_OP_UNARY && g_sp->src[0] && g_sp->src[0]->op == GGML_OP_ADD) {
                dep(g_sp->src[0]->src[0]);
                dep(g_sp->src[0]->src[1]);
            }
        }
    }

    const ggml_tensor * b_c2 = gdn->src[4] ? (gdn->src[4]->op == GGML_OP_RESHAPE ? gdn->src[4]->src[0] : gdn->src[4]) : nullptr;
    if (b_c2 && b_c2->op == GGML_OP_CONCAT && b_c2->src[0] && b_c2->src[0]->op == GGML_OP_CONCAT &&
            b_c2->src[0]->src[0] && b_c2->src[0]->src[0]->op == GGML_OP_VIEW) {
        const ggml_tensor * b_sig = b_c2->src[0]->src[0]->view_src;
        if (b_sig && b_sig->op == GGML_OP_UNARY) {
            dep(b_sig->src[0]);
        }
    }

    for (int s = 6; s <= 8; ++s) {
        if (gdn->src[s] != nullptr) {
            const ggml_tensor * r = ggml_cuda_view_root_contig(gdn->src[s]);
            if (r && r->op == GGML_OP_GET_ROWS) {
                dep(r->src[0]);
                dep(r->src[1]);
            }
        }
    }
}

// try and fuse nodes and return the number of nodes to skip (or GGML_CUDA_FUSE_DEFERRED)
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool allow_defer) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_gdn_mega_r3(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
        // GGML_CUDA_GDN_REPLAY_GATHER=1: defer the 3 tiny rs_replay GET_ROWS (spk, spv, spgb)
        // and execute them as extra CTAs piggybacked onto the immediately following ssm_conv_state kernel.
        static const bool gdn_rep_gather_on = getenv("GGML_CUDA_GDN_REPLAY_GATHER") == nullptr ||
                                              atoi(getenv("GGML_CUDA_GDN_REPLAY_GATHER")) != 0;
        if (allow_defer && gdn_rep_gather_on && cuda_ctx->gdn_rep_gather_n < 3 &&
                cuda_ctx->stream_context().concurrent_events.empty() &&
                node->type == GGML_TYPE_F32 && node->buffer != nullptr &&
                node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
                node->src[1] != nullptr && node->src[1]->buffer != nullptr &&
                node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32 &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_is_contiguous(node) &&
                ggml_is_contiguous_rows(node->src[0]) && node->src[0]->nb[0] == sizeof(float) &&
                ggml_is_contiguous(node->src[1]) && node->src[1]->nb[0] == sizeof(int32_t) &&
                node->src[1]->ne[0] == node->ne[1] && node->src[1]->ne[1] == 1 &&
                node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                node->ne[1] >= 1 && node->ne[1] <= 8 && node->ne[2] == 1 && node->ne[3] == 1 &&
                node->ne[0] >= 1 && node->ne[0] <= 131072 &&
                !ggml_cuda_tensors_overlap(node, node->src[0]) &&
                !ggml_cuda_tensors_overlap(node, node->src[1])) {
            bool batch_ok = true;
            for (int k = 0; k < cuda_ctx->gdn_rep_gather_n; ++k) {
                const ggml_tensor * prev = cuda_ctx->gdn_rep_gather[k];
                if (prev->ne[1] != node->ne[1] || ggml_cuda_tensors_overlap(prev, node) ||
                        ggml_cuda_tensors_overlap(prev, node->src[0]) ||
                        ggml_cuda_tensors_overlap(prev, node->src[1]) ||
                        ggml_cuda_tensors_overlap(node, prev->src[0])) {
                    batch_ok = false;
                    break;
                }
            }
            if (batch_ok) {
                bool saw_conv = false;
                bool ok_gdn   = false;
                const int win = std::min(cgraph->n_nodes, i + 96);
                for (int j = i + 1; j < win; ++j) {
                    const ggml_tensor * n = cgraph->nodes[j];
                    if (ggml_cuda_is_view_or_noop(n)) {
                        continue;
                    }
                    if (n->op == GGML_OP_SSM_CONV && n->ne[2] == node->ne[1] && n->ne[1] <= 32) {
                        saw_conv = true;
                    }
                    if (n->op == GGML_OP_GATED_DELTA_NET && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                        // In llama.cpp-nm ggml_gated_delta_net_impl: src[6]=pend_k, src[7]=pend_v, src[8]=pend_gb, src[9]=n_rep.
                        const bool reads_as_rep =
                            (n->src[6] != nullptr && ggml_cuda_view_root_contig(n->src[6]) == node) ||
                            (n->src[7] != nullptr && ggml_cuda_view_root_contig(n->src[7]) == node) ||
                            (n->src[8] != nullptr && ggml_cuda_view_root_contig(n->src[8]) == node);
                        if (saw_conv && reads_as_rep) {
                            ok_gdn = true;
                        }
                        break;
                    }
                    if (ggml_cuda_node_reads(n, node) || ggml_cuda_node_writes_into(n, node) ||
                            ggml_cuda_node_writes_into(n, node->src[0]) || ggml_cuda_node_writes_into(n, node->src[1])) {
                        break;
                    }
                }
                if (ok_gdn) {
                    cuda_ctx->gdn_rep_gather[cuda_ctx->gdn_rep_gather_n++] = node;
                    return GGML_CUDA_FUSE_DEFERRED;
                }
            }
        }
    }

    if (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node)) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (node->op == GGML_OP_CONCAT) {
            if (int n = ggml_cuda_try_fuse_gdn_mega_r3(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_ssm_conv_prefill(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_concat3_ssm_conv_hist(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_concat3(cuda_ctx, cgraph, i)) {
                return n;
            }
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_nemochonk_gdp_prep_r3(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_dual_rms_norm_mul_concat_a16(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_rms_norm_mul_mm_q5(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // shared expert: gate, up, swiglu, down and the sigmoid-gated scale -> two kernels
    if (node->op == GGML_OP_MUL_MAT) {
        ggml_cuda_shexp_args sx_args;
        bool                 sx_planar;
        if (ggml_cuda_shexp_match(cgraph, i, sx_args, &sx_planar)) {
            if (sx_planar) {
                ggml_cuda_fn_shexp(*cuda_ctx, sx_args);
            } else {
                ggml_cuda_shexp(*cuda_ctx, sx_args);
            }
            return 6;
        }
    }

    // the rest of a shared expert whose gate and up went into the launch of the router
    if (node->op == GGML_OP_GLU) {
        ggml_cuda_shexp_args sx_args;
        if (ggml_cuda_fn_shexp_tail_match(cgraph, i, sx_args)) {
            ggml_cuda_fn_shexp_tail(*cuda_ctx, sx_args);
            return 4;
        }
    }

    // qwen4exp hyper-connection read: norm, down, scale, silu, up, gated mean -> three kernels
    if (node->op == GGML_OP_RMS_NORM) {
        ggml_cuda_hc_mix_args hc_args;
        if (ggml_cuda_hc_mix_match(cgraph, i, hc_args)) {
            const bool planar = ggml_cuda_any_fn_planar(hc_args.mm_down->src[0]) || ggml_cuda_any_fn_planar(hc_args.mm_up->src[0]);
            if (!planar && hc_args.lo_view == nullptr) {
                ggml_cuda_hc_mix(*cuda_ctx, hc_args);
                return hc_args.n_nodes - 1;
            }
            if (planar && ggml_cuda_fn_hc_mix_supported(hc_args)) {
                ggml_cuda_fn_hc_mix(*cuda_ctx, hc_args);
                return hc_args.n_nodes - 1;
            }
        }
    }

    // the input side of a gated delta net layer: its nodes around the CONCAT of the conv input are computed at the
    // SSM_CONV, with the convolution and what follows it
    if (node->op == GGML_OP_CONCAT) {
        const int n_pre = ggml_cuda_fn_gdn_pre_begin(*cuda_ctx, cgraph, i);
        if (n_pre > 0) {
            return n_pre;
        }
    }
    if (node->op == GGML_OP_SSM_CONV) {
        const int n_pre = ggml_cuda_fn_gdn_pre(*cuda_ctx, cgraph, i);
        if (n_pre > 0) {
            return n_pre;
        }
    }

    // the output of a gated delta net layer: norm, norm weights, gate and the activations of its projection
    if (node->op == GGML_OP_RMS_NORM) {
        const int n_gdn = ggml_cuda_fn_gdn_out(*cuda_ctx, cgraph, i);
        if (n_gdn > 0) {
            return n_gdn;
        }
    }
    // ... of an attention layer: the sigmoid gate and the activations of its projection
    if (node->op == GGML_OP_CONT) {
        const int n_gate = ggml_cuda_fn_gate_out(*cuda_ctx, cgraph, i);
        if (n_gate > 0) {
            return n_gate;
        }
        const int n_df_conv = ggml_cuda_fn_dflash2_conv(*cuda_ctx, cgraph, i);
        if (n_df_conv > 0) {
            return n_df_conv;
        }
    }
    if (node->op == GGML_OP_MUL && cuda_ctx->fn_dflash2_conv_w0 != nullptr) {
        const int n_df_fin = ggml_cuda_fn_dflash2_conv_finish(*cuda_ctx, cgraph, i);
        if (n_df_fin > 0) {
            return n_df_fin;
        }
    }
    if (node->op == GGML_OP_REPEAT) {
        const int n_df_sel = ggml_cuda_fn_dflash2_selector_score(*cuda_ctx, cgraph, i);
        if (n_df_sel > 0) {
            return n_df_sel;
        }
    }
    if (node->op == GGML_OP_ADD) {
        const int n_hm = ggml_cuda_fn_hc_stream_mean(*cuda_ctx, cgraph, i);
        if (n_hm > 0) {
            return n_hm;
        }
    }
    // the selection of a QSA attention layer and the attention over it
    if (node->op == GGML_OP_SCALE) {
        const int n_attn = ggml_cuda_fn_qsa_attn(*cuda_ctx, cgraph, i);
        if (n_attn > 0) {
            return n_attn;
        }
    }
    // the pooled keys of a QSA attention layer
    if (node->op == GGML_OP_SET_ROWS) {
        const int n_pool = ggml_cuda_fn_qsa_pool(*cuda_ctx, cgraph, i);
        if (n_pool > 0) {
            return n_pool;
        }
    }

    // the same read when its norm was computed with an AllReduce (tensor-split windows)
    if (node->op == GGML_OP_MUL_MAT) {
        ggml_cuda_hc_mix_args hc_args;
        if (ggml_cuda_fn_hc_tail_match(cgraph, i, hc_args)) {
            ggml_cuda_fn_hc_tail(*cuda_ctx, hc_args);
            return hc_args.n_nodes - 1;
        }
    }

    // the projections of one vector with planar weights: one launch
    if (node->op == GGML_OP_MUL_MAT) {
        const int n_run = ggml_cuda_fn_mul_mat_run_match(cgraph, i);
        if (n_run > 0) {
            ggml_cuda_fn_mul_mat_run(*cuda_ctx, cgraph->nodes + i, n_run);
            return n_run - 1;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    // sm_60 K-quant (Q4_K / Q5_K / Q6_K) fused gate + up + SwiGLU with in-kernel expert deduplication (n = 1..8)
    if (node->op == GGML_OP_MUL_MAT_ID && !scaled_mm && i + 2 < cgraph->n_nodes &&
            cuda_ctx->stream_context().concurrent_events.empty() &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor *       glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                        (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        const ggml_op ops[3] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
        const int out_node = i + 2;
        if (ok && ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out_node, 1) &&
                ggml_cuda_fn_moe_kq_up_matches(gate, up, glu, cuda_ctx->device, /*check_batch =*/ true) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_node, 1, up->src[1])) {
            ggml_cuda_fn_moe_kq_up(*cuda_ctx, gate, up, glu);
            return 2;
        }
    }

    // sm_60 prefill MUL_MAT_ID MoE LIFO pool reuse ({up, gate, GLU, down} or {up, gate}, ne12 > 8, W3-K5A)
    if (node->op == GGML_OP_MUL_MAT_ID && !scaled_mm && !ggml_cuda_mmid_cold(node)) {
        const int n_mmid_skip = ggml_cuda_try_mmid16_prefill_group(*cuda_ctx, cgraph, i);
        if (n_mmid_skip > 0) {
            return n_mmid_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && !ggml_cuda_mmid_cold(node) && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // Several identically shaped strided copies in a row (recurrent rollback snapshots) become
    // one launch.  Two are not worth the wider grid, so require at least three.
    if (node->op == GGML_OP_CPY) {
        int idx[GGML_CUDA_CPY_BATCH_MAX];
        int span  = 1;
        const int n_cpy = ggml_cuda_cpy_batch_plan(cgraph, i, GGML_CUDA_CPY_BATCH_MAX, idx, &span);
        if (n_cpy >= 3) {
            ggml_cuda_cpy_batch(*cuda_ctx, cgraph, idx, n_cpy);
            static std::atomic<bool> logged { false };
            if (!logged.exchange(true)) {
                GGML_LOG_DEBUG("%s: batching %d strided copies in one launch\n", __func__, n_cpy);
            }
            return span - 1;
        }
    }

    if (cuda_ctx->fn_ar_wred_add_node != nullptr && node == cuda_ctx->fn_ar_wred_add_node) {
        return GGML_CUDA_FUSE_DEFERRED;
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            if (ggml_is_empty(match.dst)) {
                return match.node_count - 1;
            }
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                static const bool ar_wred_on = getenv("GGML_CUDA_FN_AR_WREDUCE") == nullptr ||
                                               atoi(getenv("GGML_CUDA_FN_AR_WREDUCE")) != 0;
                if (ar_wred_on && allow_defer && cuda_ctx->window_active && cuda_ctx->fn_ar_wred_dst == nullptr &&
                        match.expert_scale == nullptr && !(match.dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        match.experts->type == GGML_TYPE_F32 && ggml_is_contiguous(match.experts) &&
                        match.weights->type == GGML_TYPE_F32 && ggml_is_contiguous(match.weights) &&
                        match.dst->type == GGML_TYPE_F32 && ggml_is_contiguous(match.dst) &&
                        match.experts->ne[0] >= 128 && (match.experts->ne[0] % 4) == 0 &&
                        match.experts->ne[1] >= 2 && match.experts->ne[1] <= 16 &&
                        match.experts->ne[2] >= 1 && match.experts->ne[2] <= FN_MAX_T &&
                        match.experts->ne[3] == 1 &&
                        match.dst->ne[0] == match.experts->ne[0] &&
                        match.dst->ne[1] == match.experts->ne[2] &&
                        match.dst->ne[2] == 1 && match.dst->ne[3] == 1 &&
                        (((uintptr_t) match.experts->data) & 0xF) == 0 &&
                        (((uintptr_t) match.dst->data) & 0xF) == 0) {
                    auto bytes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                        if (!a || !b || !a->data || !b->data) {
                            return false;
                        }
                        const char * a0 = (const char *) a->data;
                        const char * b0 = (const char *) b->data;
                        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
                    };
                    bool only_views_after = true;
                    for (int k = output_idx + 1; k < cgraph->n_nodes; ++k) {
                        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                            only_views_after = false;
                            break;
                        }
                    }
                    ggml_tensor * last = cgraph->nodes[cgraph->n_nodes - 1];
                    if (only_views_after && last->data == match.dst->data &&
                            ggml_nelements(last) == ggml_nelements(match.dst) &&
                            !(last->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        cuda_ctx->fn_ar_wred_dst       = last;
                        cuda_ctx->fn_ar_wred_moe_dst   = match.dst;
                        cuda_ctx->fn_ar_wred_experts   = match.experts;
                        cuda_ctx->fn_ar_wred_weights   = match.weights;
                        cuda_ctx->fn_ar_wred_add_node  = nullptr;
                        cuda_ctx->fn_ar_wred_add_other = nullptr;
                        return match.node_count - 1;
                    }
                    if (!only_views_after && last->op == GGML_OP_ADD &&
                            !(last->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            last->type == GGML_TYPE_F32 && ggml_is_contiguous(last) &&
                            ggml_are_same_shape(last, match.dst) && (((uintptr_t) last->data) & 0xF) == 0 &&
                            (last->src[0] == match.dst || last->src[1] == match.dst)) {
                        const ggml_tensor * other = last->src[0] == match.dst ? last->src[1] : last->src[0];
                        if (other != nullptr && other != match.dst &&
                                other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                                ggml_are_same_shape(other, match.dst) && (((uintptr_t) other->data) & 0xF) == 0 &&
                                !bytes_overlap(other, match.experts) && !bytes_overlap(other, match.weights)) {
                            bool mid_ok = true;
                            for (int k = output_idx + 1; k < cgraph->n_nodes - 1; ++k) {
                                const ggml_tensor * nk = cgraph->nodes[k];
                                if (nk->view_src == match.dst || ggml_cuda_node_reads(nk, match.dst)) {
                                    mid_ok = false;
                                    break;
                                }
                                if (!ggml_cuda_is_view_or_noop(nk) &&
                                        (bytes_overlap(nk, match.experts) || bytes_overlap(nk, match.weights))) {
                                    mid_ok = false;
                                    break;
                                }
                            }
                            if (mid_ok) {
                                cuda_ctx->fn_ar_wred_dst       = last;
                                cuda_ctx->fn_ar_wred_moe_dst   = match.dst;
                                cuda_ctx->fn_ar_wred_experts   = match.experts;
                                cuda_ctx->fn_ar_wred_weights   = match.weights;
                                cuda_ctx->fn_ar_wred_add_node  = last;
                                cuda_ctx->fn_ar_wred_add_other = other;
                                return match.node_count - 1;
                            }
                        }
                    }
                }
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // Fold the SSM state GET_ROWS into the following GATED_DELTA_NET.
    if (allow_defer && node->op == GGML_OP_GET_ROWS && cuda_ctx->gdn_gather_node == nullptr) {
        if (node->type == GGML_TYPE_F32 && node->src[0] != nullptr &&
            node->src[1] != nullptr && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[1]->type == GGML_TYPE_I32 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_is_contiguous(node) && ggml_is_contiguous_rows(node->src[0]) &&
            node->src[0]->nb[0] == sizeof(float) && node->ne[2] == 1 && node->ne[3] == 1) {

            const ggml_tensor * gdn = nullptr;
            const int           win = std::min(cgraph->n_nodes, i + 64);   // keep the scan bounded
            for (int j = i + 1; j < win; ++j) {
                ggml_tensor * n = cgraph->nodes[j];
                if (n->op == GGML_OP_GATED_DELTA_NET && n->src[5] != nullptr &&
                    n->src[0] != nullptr && n->src[2] != nullptr && n->src[0]->ne[0] == n->src[2]->ne[0] &&
                    ggml_cuda_view_root_contig(n->src[5]) == node &&
                    ggml_nelements(n->src[5]) == ggml_nelements(node) &&
                    (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !ggml_cuda_is_view_or_noop(n)) {
                    gdn = n;
                    break;
                }
                if (ggml_cuda_is_view_or_noop(n)) {
                    continue;
                }
                if (ggml_cuda_node_reads(n, node)) {
                    break;      // something reads it before gdn does, so it cannot be deferred
                }
            }
            if (gdn != nullptr && ggml_cuda_defer_gather(cuda_ctx, node, gdn)) {
                return GGML_CUDA_FUSE_DEFERRED;
            }
        }
    }

    // Fold the conv-state GET_ROWS into the CONCAT that immediately follows it.
    if (allow_defer && node->op == GGML_OP_GET_ROWS && cuda_ctx->gdn_gather_node == nullptr) {
        const ggml_tensor * cc  = nullptr;
        const int           win = std::min(cgraph->n_nodes, i + 16);
        for (int j = i + 1; j < win; ++j) {
            ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_CONCAT && n->src[0] != nullptr &&
                ggml_cuda_view_root_contig(n->src[0]) == node &&
                ggml_nelements(n->src[0]) == ggml_nelements(node) &&
                (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                ggml_cuda_concat_can_fuse_gather(n, node)) {
                cc = n;
                break;
            }
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            if (ggml_cuda_node_reads(n, node)) {
                break;      // something reads it before CONCAT does, so it cannot be deferred
            }
            if (ggml_cuda_node_writes_into(n, node->src[0])) {
                break;
            }
        }
        if (cc != nullptr && ggml_cuda_defer_gather(cuda_ctx, node, cc)) {
            return GGML_CUDA_FUSE_DEFERRED;
        }
    }

    // W4-K2 (GGML_CUDA_GDN_REPLAY_GATHER=1): defer the 3 tiny rs_replay GET_ROWS (spk, spv, spgb)
    // and execute them as extra CTAs piggybacked onto the immediately following ssm_conv_state kernel.
    static const bool gdn_rep_gather_on = getenv("GGML_CUDA_GDN_REPLAY_GATHER") == nullptr ||
                                          atoi(getenv("GGML_CUDA_GDN_REPLAY_GATHER")) != 0;
    if (allow_defer && gdn_rep_gather_on && node->op == GGML_OP_GET_ROWS && cuda_ctx->gdn_rep_gather_n < 3 &&
            cuda_ctx->stream_context().concurrent_events.empty() &&
            node->type == GGML_TYPE_F32 && node->src[0] != nullptr && node->src[1] != nullptr &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32 &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_is_contiguous(node) &&
            ggml_is_contiguous_rows(node->src[0]) && node->src[0]->nb[0] == sizeof(float) &&
            ggml_is_contiguous(node->src[1]) && node->src[1]->nb[0] == sizeof(int32_t) &&
            node->src[1]->ne[0] == node->ne[1] && node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->ne[1] >= 1 && node->ne[1] <= 8 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[0] >= 1 && node->ne[0] <= 131072 && !ggml_cuda_tensors_overlap(node, node->src[0])) {
        bool batch_ok = true;
        for (int k = 0; k < cuda_ctx->gdn_rep_gather_n; ++k) {
            const ggml_tensor * prev = cuda_ctx->gdn_rep_gather[k];
            if (prev->ne[1] != node->ne[1] || ggml_cuda_tensors_overlap(prev, node) ||
                    ggml_cuda_tensors_overlap(prev, node->src[0]) || ggml_cuda_tensors_overlap(node, prev->src[0])) {
                batch_ok = false;
                break;
            }
        }
        if (batch_ok) {
            bool saw_conv = false;
            bool ok_gdn   = false;
            const int win = std::min(cgraph->n_nodes, i + 64);
            for (int j = i + 1; j < win; ++j) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (ggml_cuda_is_view_or_noop(n)) {
                    continue;
                }
                if (n->op == GGML_OP_SSM_CONV && n->ne[2] == node->ne[1]) {
                    saw_conv = true;
                }
                if (n->op == GGML_OP_GATED_DELTA_NET && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                    const bool reads_as_rep =
                        (n->src[7] != nullptr && ggml_cuda_view_root_contig(n->src[7]) == node) ||
                        (n->src[8] != nullptr && ggml_cuda_view_root_contig(n->src[8]) == node) ||
                        (n->src[9] != nullptr && ggml_cuda_view_root_contig(n->src[9]) == node);
                    if (saw_conv && reads_as_rep) {
                        ok_gdn = true;
                    }
                    break;
                }
                if (ggml_cuda_node_reads(n, node) || ggml_cuda_node_writes_into(n, node) ||
                        ggml_cuda_node_writes_into(n, node->src[0]) || ggml_cuda_node_writes_into(n, node->src[1])) {
                    break;
                }
            }
            if (ok_gdn) {
                cuda_ctx->gdn_rep_gather[cuda_ctx->gdn_rep_gather_n++] = node;
                return GGML_CUDA_FUSE_DEFERRED;
            }
        }
    }

    // SIGMOID -> (view) -> GATED_DELTA_NET
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        if (node->type == GGML_TYPE_F32 && node->src[0] != nullptr &&
            node->src[0]->type == GGML_TYPE_F32 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
            ggml_are_same_shape(node, node->src[0]) && ggml_are_same_stride(node, node->src[0])) {

            int j = i + 1;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            ggml_tensor * gdn = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
            if (gdn != nullptr && gdn->op == GGML_OP_GATED_DELTA_NET && gdn->src[4] == node &&
                gdn->src[0] != nullptr && gdn->src[2] != nullptr && gdn->src[0]->ne[0] == gdn->src[2]->ne[0]) {
                ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
                const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, j, fused_state_cpy);
                ggml_cuda_gated_delta_net_fused_gather gather;
                const bool has_gather = ggml_cuda_take_deferred_gather(cuda_ctx, gdn, gather);
#ifdef GGML_CUDA_DEBUG
                GGML_LOG_INFO("%s: fused sigmoid into gated_delta_net beta for %s (cache_skip %d, gather %d)\n",
                              __func__, gdn->name, cache_skip, (int) has_gather);
#endif
                ggml_cuda_op_gated_delta_net_fused(*cuda_ctx, gdn,
                        cache_skip > 0 ? &fused_state_cpy : nullptr, /*fuse_beta_sigmoid =*/ true,
                        has_gather ? &gather : nullptr);
                return (j - i) + cache_skip;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        ggml_cuda_gated_delta_net_fused_gather gather;
        const bool has_gather = ggml_cuda_take_deferred_gather(cuda_ctx, node, gather);
        if (nodes_to_skip > 0 && !has_gather) {
            if (int post_skip = ggml_cuda_try_fuse_gdn_cache_post_norm(cuda_ctx, cgraph, i, nodes_to_skip, fused_state_cpy)) {
                return post_skip;
            }
        }
        if (nodes_to_skip > 0 || has_gather) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes, gather %d)\n",
                          __func__, node->name, nodes_to_skip, (int) has_gather);
#endif
            ggml_cuda_op_gated_delta_net_fused(*cuda_ctx, node,
                    nodes_to_skip > 0 ? &fused_state_cpy : nullptr, /*fuse_beta_sigmoid =*/ false,
                    has_gather ? &gather : nullptr);
            return nodes_to_skip > 0 ? nodes_to_skip : GGML_CUDA_FUSE_DEFERRED;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // Fused F32 router GEMV (MUL_MAT) + topk-moe (W3-K3, GGML_CUDA_ROUTER_TOPK_FUSED=1)
    if (node->op == GGML_OP_MUL_MAT && !scaled_mm && i + 1 < cgraph->n_nodes &&
            cuda_ctx->w3_sync_mem != nullptr && cuda_ctx->stream_context().concurrent_events.empty() &&
            node->src[0] != nullptr && node->src[1] != nullptr &&
            !ggml_cuda_any_fn_planar(node->src[0]) && ggml_cuda_fn_router_rest(*cuda_ctx, node) == nullptr) {
        ggml_tensor * gating = cgraph->nodes[i + 1];
        if ((gating->op == GGML_OP_UNARY || gating->op == GGML_OP_SOFT_MAX || gating->op == GGML_OP_ARGSORT) &&
                gating->src[0] == node) {
            ggml_cuda_topk_moe_args args;
            if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, args)) {
                std::vector<ggml_op> ops;
                ops.reserve(16);
                ops.push_back(GGML_OP_MUL_MAT);
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;
                const ggml_tensor * bias    = nullptr;
                const ggml_tensor * denom   = nullptr;
                const ggml_tensor * scale   = nullptr;
                auto bytes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                    const char * a0 = (const char *) a->data;
                    const char * b0 = (const char *) b->data;
                    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
                };

                if (!args.delayed_softmax) {
                    int out_nodes[2];
                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    ops.push_back(GGML_OP_RESHAPE);
                    if (args.prob_bias) {
                        ops.push_back(GGML_OP_ADD);
                        bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                    }
                    if (args.n_groups > 0) {
                        for (const auto & p : topk_moe_group_pattern) {
                            ops.push_back(p.op);
                        }
                    }
                    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i + (int) ops.size() - 2;
                    ids          = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                                GGML_OP_DIV, GGML_OP_RESHAPE });
                        denom = cgraph->nodes[i + ops.size() - 3];
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                        scale = cgraph->nodes[i + ops.size() - 1];
                    }
                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + (int) ops.size() - 1;

                    bool has_cold_mmid = false;
                    for (int k = i + (int) ops.size(); k < std::min(cgraph->n_nodes, i + (int) ops.size() + 12); ++k) {
                        if (cgraph->nodes[k]->op == GGML_OP_MUL_MAT_ID) {
                            has_cold_mmid = ggml_cuda_mmid_cold(cgraph->nodes[k]);
                            break;
                        }
                    }
                    if (!has_cold_mmid &&
                            !bytes_overlap(node, node->src[0]) && !bytes_overlap(node, node->src[1]) &&
                            ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe_gemv(gating, weights, node, ids) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2)) {
                        ggml_cuda_op_topk_moe_gemv(*cuda_ctx, node, weights, ids, denom, scale, bias, args);
                        return (int) ops.size() - 1;
                    }
                } else if (!args.norm && !args.prob_bias) {
                    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                            GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                    weights                     = cgraph->nodes[i + 6];
                    ids                         = cgraph->nodes[i + 2];
                    const ggml_tensor * softmax = cgraph->nodes[i + 5];
                    int out_nodes[2]            = { i + 2, i + 6 };
                    if (!bytes_overlap(node, node->src[0]) && !bytes_overlap(node, node->src[1]) &&
                            ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe_gemv(softmax, weights, node, ids) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2)) {
                        ggml_cuda_op_topk_moe_gemv(*cuda_ctx, node, weights, ids, denom, scale, bias, args);
                        return (int) ops.size() - 1;
                    }
                }
            }
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    // a decode window of a hot/cold layer: the routing, the expert positions and the publish as one kernel
                    const bool route = node->op == GGML_OP_SOFT_MAX && denom != nullptr && denom->op == GGML_OP_CLAMP &&
                        scale == nullptr && bias == nullptr &&
                        ggml_cuda_moe_host_route(*cuda_ctx, cgraph, i + (int) ops.size(), logits, weights, ids, ggml_get_op_params_f32(denom, 0));
                    if (!route) {
                        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    }
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    if (node->op == GGML_OP_ADD) {
        if (int n = ggml_cuda_try_fuse_nemochonk_hc_add_write_read_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_add_rms_norm_mul_a16(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // the fused kernels read an F32 bias, a BF16 MUL_MAT result may be added to a tensor of another type
    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * bias = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                bias = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                bias = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            bias = bias_node->src[1];
        }
        return bias && bias->type == GGML_TYPE_F32 ? bias : nullptr;
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        static const ggml_op ops6[] = { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
        static const ggml_op ops3[] = { GGML_OP_MUL_MAT_ID, GGML_OP_UNARY, GGML_OP_SQR };
        const int out6[] = { i + 5 };
        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, out6, 1) &&
                ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}}) &&
                ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_TANH &&
                ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_RELU &&
                ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(node, cgraph->nodes[i + 5], cgraph->nodes[i + 1], cgraph->nodes[i + 3]) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, out6, 1, nullptr, true)) {
            ggml_cuda_mmid_mxfp4_sm60_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 5], cgraph->nodes[i + 1], cgraph->nodes[i + 3]);
            return 5;
        }
        const int out3[] = { i + 2 };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 1) &&
                ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}}) &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_RELU &&
                ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(node, cgraph->nodes[i + 2]) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out3, 1, nullptr, true)) {
            ggml_cuda_mmid_mxfp4_sm60_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 2]);
            return 2;
        }
        // Planar PMX4 down_exps + MOE_WEIGHTED_RED fusion (atomic weighted sum directly into match.dst).
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            int mul_idx = i + 1;
            while (mul_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[mul_idx])) {
                ++mul_idx;
            }
            if (mul_idx < cgraph->n_nodes && cgraph->nodes[mul_idx]->op == GGML_OP_MUL) {
                ggml_cuda_moe_weighted_reduction_match match;
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (ggml_cuda_match_moe_weighted_reduction(cgraph, mul_idx, match) &&
                        match.experts == node && match.expert_scale == nullptr &&
                        ggml_cuda_mul_mat_id_mxfp4_weighted_red_supported(node, match.weights, match.dst, cc)) {
                    const int output_idx = mul_idx + match.node_count - 1;
                    // Ensure down_node is not consumed outside the matched weighted-reduction subgraph.
                    bool down_closed = true;
                    for (int k = output_idx + 1; k < cgraph->n_nodes && down_closed; ++k) {
                        const ggml_tensor * nd = cgraph->nodes[k];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (nd->src[s] == node || (nd->src[s] != nullptr && nd->src[s]->view_src == node)) {
                                down_closed = false;
                                break;
                            }
                        }
                    }
                    if (down_closed &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, output_idx - i + 1, &output_idx, 1, nullptr, true)) {
                        ggml_cuda_mul_mat_id_mxfp4_weighted_red(*cuda_ctx, node, match.weights, match.dst);
                        return output_idx - i;
                    }
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_nemochonk_hc_write_read_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_nemochonk_hc_write_mix_add(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_nemochonk_hc_read_norm_dual(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_nemochonk_hc_read_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int span = ggml_cuda_fn_nm_mul_mat_run_match(cgraph, i)) {
            int out_idxs[FN_MAX_SEG];
            int n_out = 0;
            bool overlap = false;
            for (int k = 0; k < span && n_out < FN_MAX_SEG; ++k) {
                if (cgraph->nodes[i + k]->op == GGML_OP_MUL_MAT) {
                    out_idxs[n_out++] = i + k;
                }
            }
            for (int a = 0; a < n_out && !overlap; ++a) {
                for (int b = a + 1; b < n_out; ++b) {
                    if (ggml_cuda_tensors_overlap(cgraph->nodes[out_idxs[a]], cgraph->nodes[out_idxs[b]])) {
                        overlap = true;
                        break;
                    }
                }
            }
            if (!overlap && n_out >= 2 &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, span, out_idxs, n_out, nullptr, true)) {
                ggml_cuda_fn_nm_mul_mat_run(*cuda_ctx, cgraph->nodes + i, span);
                return span - 1;
            }
        }
        if (int n = ggml_cuda_try_fuse_router_latent_topk(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_multi_mul_mat(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_dual_mm_q8_0(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_mm_q5_0_relu_sqr(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_mm_q5_0_concat(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONT || node->op == GGML_OP_UNARY) {
        if (int n = ggml_cuda_try_fuse_nemochonk_gdp_post_norm(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_vec_q_group(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused_pre_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    // the same into rows of a view of the cache (a part of wider rows: the pooled keys of a k-pool indexer); the
    // view of the destination is a node between the two and is read again later
    if (node->op == GGML_OP_RMS_NORM && i + 5 < cgraph->n_nodes) {
        static const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_SET_ROWS };
        ggml_tensor * mul      = cgraph->nodes[i + 1];
        ggml_tensor * rope     = cgraph->nodes[i + 2];
        ggml_tensor * view     = cgraph->nodes[i + 3];
        ggml_tensor * dst_view = cgraph->nodes[i + 4];
        ggml_tensor * set_rows = cgraph->nodes[i + 5];
        if (ggml_cuda_fn_pattern_closed(cgraph, i, ops, 6, 1u << 4) &&
            mul->src[0] == node && rope->src[0] == mul && view->src[0] == rope && set_rows->src[0] == view &&
            set_rows->src[2] == dst_view && dst_view->view_src != nullptr &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(node, mul, rope) && ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, mul, rope, set_rows);
            return 5;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_RMS_NORM && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            i + 1 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i, 1) &&
            ggml_cuda_dsv4_hc_rms_mm_supported(node, cgraph->nodes[i + 1])) {
        ggml_cuda_op_dsv4_hc_rms_mm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (node->op == GGML_OP_SCALE) {
        if (int n = ggml_cuda_try_fuse_softcap_relu_sqr(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
            node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(cgraph->nodes[i + 1]) &&
            ggml_are_same_shape(node->src[0], cgraph->nodes[i + 1])) {
        ggml_cuda_op_scale_silu(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // ADD(x, bias) -> UNARY -> MUL(., scale), e.g. the gated-delta-net gate softplus(alpha + dt_bias) * A:
    // three launches over a few hundred elements, dominated by launch overhead
    if (node->op == GGML_OP_ADD && ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }) &&
        ggml_cuda_op_fused_add_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_meta_graph_optimize(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (cgraph == nullptr || params == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params, /*for_meta =*/ true);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_hc_read_dual(cgraph, i, params, /*for_meta =*/ true);
    }
    // Build node -> index map after passes that reorder nodes without updating it;
    // subsequent passes update moved ranges in place via ggml_cuda_gather_nodes.
    std::unordered_map<const ggml_tensor *, int> node_to_idx;
    node_to_idx.reserve((size_t) std::max(cgraph->n_nodes, 0) * 2u);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        node_to_idx.emplace(cgraph->nodes[i], i);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_hc(cgraph, i, params, /*for_meta =*/ true, &node_to_idx);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_hc_write_read(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_nemochonk_hc_add_write_read_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_multi_mul_mat_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_gdp_prep_r3(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_gdp_post_norm(cgraph, i, params, /*for_meta =*/ true, &node_to_idx);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_concat3(cgraph, i, params, /*for_meta =*/ true, &node_to_idx);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_concat3_ssm_conv_hist(cgraph, i, params, /*for_meta =*/ true, &node_to_idx);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_gdn_mega_r3_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_ssm_conv_prefill_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            } else if (match.experts != nullptr && match.experts->op == GGML_OP_MUL_MAT_ID) {
                if (match.experts->src[1] != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts->src[1]), match.dst);
                }
                if (match.experts->src[2] != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts->src[2]), match.dst);
                }
            }
            i += match.node_count - 1;
        }
    }
    // Keep same-input dense MUL_MAT runs (up to FN_MAX_SEG=6, e.g. GDN wq..alpha & MQA wq..idx_proj) non-overlapping.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * first = cgraph->nodes[i];
        if (first == nullptr || first->op != GGML_OP_MUL_MAT || first->type != GGML_TYPE_F32 ||
                first->src[0] == nullptr || first->src[1] == nullptr || first->src[0]->ne[0] < 32) {
            continue;
        }
        ggml_tensor * mms[FN_MAX_SEG];
        mms[0] = first;
        int n_mm = 1;
        int j = i + 1;
        while (n_mm < FN_MAX_SEG && j < cgraph->n_nodes) {
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            if (j >= cgraph->n_nodes) {
                break;
            }
            ggml_tensor * cand = cgraph->nodes[j];
            if (cand == nullptr || cand->op != GGML_OP_MUL_MAT || cand->type != GGML_TYPE_F32 ||
                    cand->src[0] == nullptr || cand->src[1] != first->src[1] ||
                    cand->src[0]->ne[0] != first->src[0]->ne[0]) {
                break;
            }
            mms[n_mm++] = cand;
            ++j;
        }
        if (n_mm >= 2) {
            ggml_tensor * last = mms[n_mm - 1];
            params->add_alloc_dep(params->user_data, first->src[1], last);
            for (int a = 0; a < n_mm - 1; ++a) {
                params->add_alloc_dep(params->user_data, mms[a], last);
            }
            i = j - 1;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->type == GGML_TYPE_F32 &&
                cgraph->nodes[i]->src[0] != nullptr &&
                (cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q5_0 || cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q4_0) &&
                ggml_get_src_scale(cgraph->nodes[i], 0) == nullptr && ggml_get_src_scale(cgraph->nodes[i], 1) == nullptr) {
            static const ggml_op ops6[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
            static const ggml_op ops3[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_SQR };
            const int out6[] = { i + 5 };
            const int out3[] = { i + 2 };
            if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, out6, 1) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}}) &&
                    ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_TANH &&
                    ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_RELU &&
                    cgraph->nodes[i + 5]->type == GGML_TYPE_F32 &&
                    ggml_get_op_params_f32(cgraph->nodes[i + 1], 1) == 0.0f &&
                    ggml_get_op_params_f32(cgraph->nodes[i + 3], 1) == 0.0f) {
                const float inv_limit = ggml_get_op_params_f32(cgraph->nodes[i + 1], 0);
                const float limit     = ggml_get_op_params_f32(cgraph->nodes[i + 3], 0);
                if (std::isfinite(inv_limit) && std::isfinite(limit) && inv_limit > 0.0f && limit > 0.0f &&
                        std::fabs(inv_limit * limit - 1.0f) < 1e-4f) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 5]);
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], cgraph->nodes[i + 5]);
                    i += 5;
                    continue;
                }
            }
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 1) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}}) &&
                    ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_RELU &&
                    cgraph->nodes[i + 2]->type == GGML_TYPE_F32) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 2]);
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], cgraph->nodes[i + 2]);
                i += 2;
                continue;
            }
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_mm_q5_0_concat_alloc_deps(cgraph, i, /*cc =*/ GGML_CUDA_CC_PASCAL, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_rms_norm_mul_mm_q5_alloc_deps(cgraph, i, /*cc =*/ GGML_CUDA_CC_PASCAL, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_router_latent_topk_alloc_deps(cgraph, i, /*cc =*/ GGML_CUDA_CC_PASCAL, params);
    }
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_hc_read_dual(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_hc(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_hc_write_read(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_nemochonk_hc_add_write_read_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
            continue;
        }
        int j = i + 1;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        const int cc_opt = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (j < cgraph->n_nodes &&
                (ggml_cuda_dual_mm_q8_0_f16_prefill_sm60_supported(cgraph->nodes[i], cgraph->nodes[j], cc_opt) ||
                 ggml_cuda_mul_mat_q8_small_m_dual_prefill_sm60_supported(cgraph->nodes[i], cgraph->nodes[j], cc_opt) ||
                 ggml_cuda_dual_mm_q8_0_supported(cgraph->nodes[i], cgraph->nodes[j]))) {
            ggml_tensor * mm_a = cgraph->nodes[i];
            ggml_tensor * mm_b = cgraph->nodes[j];
            for (ggml_tensor * t : { mm_a->src[0], mm_a->src[1], mm_b->src[0], mm_a }) {
                params->add_alloc_dep(params->user_data, t, mm_b);
            }
            params->add_alloc_dep(params->user_data, mm_b->src[0], mm_a);
            i = j;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_multi_mul_mat_alloc_deps(cgraph, i, params);
    }
    {
        const int cc_opt = ggml_cuda_info().devices[cuda_ctx->device].cc;
        bool has_router_topk = false;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const int prev_i = i;
            ggml_cuda_add_router_latent_topk_alloc_deps(cgraph, i, cc_opt, params);
            if (i != prev_i) {
                has_router_topk = true;
            }
        }
        if (has_router_topk) {
            ggml_cuda_router_topk_ensure_counter(cuda_ctx->device, cuda_ctx->stream());
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_add_rms_norm_mul_mm_q5_alloc_deps(cgraph, i, cc_opt, params);
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_gdp_prep_r3(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_nemochonk_gdp_post_norm(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_concat3(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_concat3_ssm_conv_hist(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_gdn_mega_r3_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_add_ssm_conv_prefill_alloc_deps(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep W5-K2 split DFlash2 conv (side=1) dynamic & base tensors alive across Attn/FFN until result.
        if (cgraph->nodes[i]->op == GGML_OP_CONT) {
            ggml_tensor * dyn_root  = nullptr;
            ggml_tensor * base_root = nullptr;
            ggml_tensor * conv_res  = nullptr;
            if (ggml_cuda_fn_dflash2_conv_split_deps(cgraph, i, &dyn_root, &base_root, &conv_res)) {
                params->add_alloc_dep(params->user_data, dyn_root,  conv_res);
                params->add_alloc_dep(params->user_data, base_root, conv_res);
            }
        }

        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        // The gate and up outputs are not kept: the fused kernel never writes them, so the GLU output may reuse them in place.
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && (ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device) ||
                       ggml_cuda_fn_moe_kq_up_matches(gate, up, glu, cuda_ctx->device, /*check_batch =*/ false))) {
                for (const ggml_tensor * mm : { gate, up }) {
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (mm->src[j]) {
                            params->add_alloc_dep(params->user_data, mm->src[j], glu);
                        }
                    }
                }
                i += 2;
                continue;
            }
        }

        // Keep the inputs of the fused depth mix alive until its output so that they cannot alias it.
        ggml_cuda_depth_mix_match depth_mix;
        if (const int n = ggml_cuda_match_depth_mix(cgraph, i, depth_mix)) {
            for (const ggml_tensor * t : { depth_mix.stack, depth_mix.cur, depth_mix.query }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), depth_mix.dst);
            }
            i += n - 1;
            continue;
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            ggml_tensor * keep_until = match.dst;
            for (int k = i + match.node_count; k < std::min(cgraph->n_nodes, i + match.node_count + 12); ++k) {
                if (cgraph->nodes[k]->op == GGML_OP_ADD &&
                        (cgraph->nodes[k]->src[0] == match.dst || cgraph->nodes[k]->src[1] == match.dst)) {
                    keep_until = cgraph->nodes[k];
                    break;
                }
            }
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), keep_until);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), keep_until);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), keep_until);
            } else if (match.experts != nullptr && match.experts->op == GGML_OP_MUL_MAT_ID) {
                if (match.experts->src[1] != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts->src[1]), keep_until);
                }
                if (match.experts->src[2] != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts->src[2]), keep_until);
                }
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes &&
                (cgraph->nodes[i + 1]->op == GGML_OP_UNARY || cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX ||
                 cgraph->nodes[i + 1]->op == GGML_OP_ARGSORT) &&
                cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
            ggml_cuda_topk_moe_args args;
            if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, args)) {
                std::vector<ggml_op> ops;
                ops.reserve(16);
                ops.push_back(GGML_OP_MUL_MAT);
                const ggml_tensor * logits  = cgraph->nodes[i];
                const ggml_tensor * gating  = cgraph->nodes[i + 1];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;
                if (!args.delayed_softmax) {
                    int out_nodes[2];
                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    ops.push_back(GGML_OP_RESHAPE);
                    if (args.prob_bias) {
                        ops.push_back(GGML_OP_ADD);
                    }
                    if (args.n_groups > 0) {
                        for (const auto & p : topk_moe_group_pattern) {
                            ops.push_back(p.op);
                        }
                    }
                    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i + (int) ops.size() - 2;
                    ids          = cgraph->nodes[out_nodes[0]];
                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                                GGML_OP_DIV, GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }
                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + (int) ops.size() - 1;
                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe_gemv(gating, weights, logits, ids)) {
                        add_alloc_deps(i, out_nodes[1]);
                        i += (int) ops.size() - 1;
                        continue;
                    }
                } else if (!args.norm && !args.prob_bias) {
                    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                            GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                    weights                     = cgraph->nodes[i + 6];
                    ids                         = cgraph->nodes[i + 2];
                    const ggml_tensor * softmax = cgraph->nodes[i + 5];
                    int out_nodes[2]            = { i + 2, i + 6 };
                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe_gemv(softmax, weights, logits, ids)) {
                        add_alloc_deps(i, out_nodes[1]);
                        i += (int) ops.size() - 1;
                        continue;
                    }
                }
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID) {
            static const ggml_op ops6[] = { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
            static const ggml_op ops3[] = { GGML_OP_MUL_MAT_ID, GGML_OP_UNARY, GGML_OP_SQR };
            const int out6[] = { i + 5 };
            const int out3[] = { i + 2 };
            if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, out6, 1) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}}) &&
                    ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_TANH &&
                    ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_RELU &&
                    ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(cgraph->nodes[i], cgraph->nodes[i + 5], cgraph->nodes[i + 1], cgraph->nodes[i + 3])) {
                add_alloc_deps(i, i + 5);
                i += 5;
                continue;
            }
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 1) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}}) &&
                    ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_RELU &&
                    ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(cgraph->nodes[i], cgraph->nodes[i + 2])) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->type == GGML_TYPE_F32 &&
                cgraph->nodes[i]->src[0] != nullptr &&
                (cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q5_0 || cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q4_0) &&
                ggml_get_src_scale(cgraph->nodes[i], 0) == nullptr && ggml_get_src_scale(cgraph->nodes[i], 1) == nullptr) {
            static const ggml_op ops6[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
            static const ggml_op ops3[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_SQR };
            const int out6[] = { i + 5 };
            const int out3[] = { i + 2 };
            if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, out6, 1) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}}) &&
                    ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_TANH &&
                    ggml_get_unary_op(cgraph->nodes[i + 4]) == GGML_UNARY_OP_RELU &&
                    cgraph->nodes[i + 5]->type == GGML_TYPE_F32 &&
                    ggml_get_op_params_f32(cgraph->nodes[i + 1], 1) == 0.0f &&
                    ggml_get_op_params_f32(cgraph->nodes[i + 3], 1) == 0.0f) {
                const float inv_limit = ggml_get_op_params_f32(cgraph->nodes[i + 1], 0);
                const float limit     = ggml_get_op_params_f32(cgraph->nodes[i + 3], 0);
                if (std::isfinite(inv_limit) && std::isfinite(limit) && inv_limit > 0.0f && limit > 0.0f &&
                        std::fabs(inv_limit * limit - 1.0f) < 1e-4f) {
                    add_alloc_deps(i, i + 5);
                    i += 5;
                    continue;
                }
            }
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 1) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}}) &&
                    ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_RELU &&
                    cgraph->nodes[i + 2]->type == GGML_TYPE_F32) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }
        ggml_cuda_add_mm_q5_0_concat_alloc_deps(cgraph, i, ggml_cuda_info().devices[cuda_ctx->device].cc, params);

        if (cgraph->nodes[i]->op == GGML_OP_ADD) {
            bool                write_add = false;
            ggml_tensor *       add_n     = nullptr;
            ggml_tensor *       rms_n     = nullptr;
            ggml_tensor *       mul_n     = nullptr;
            const ggml_tensor * a         = nullptr;
            const ggml_tensor * b         = nullptr;
            const ggml_tensor * mul_src   = nullptr;
            if (ggml_cuda_match_add_rms_norm_mul_a16(
                    cgraph, i, write_add, add_n, rms_n, mul_n, a, b, mul_src, /*check_mem =*/ false)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(a), mul_n);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(b), mul_n);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(mul_src), mul_n);
                if (write_add) {
                    params->add_alloc_dep(params->user_data, add_n, mul_n);
                }
                i += 2;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            ggml_tensor * e_rms = nullptr;
            ggml_tensor * e_mul = nullptr;
            ggml_tensor * h_rms = nullptr;
            ggml_tensor * h_mul = nullptr;
            ggml_tensor * comb  = nullptr;
            if (ggml_cuda_match_dual_rms_norm_mul_concat_a16(
                    cgraph, i, e_rms, e_mul, h_rms, h_mul, comb, /*check_mem =*/ false)) {
                const ggml_tensor * e_w = (e_mul->src[0] == e_rms) ? e_mul->src[1] : e_mul->src[0];
                const ggml_tensor * h_w = (h_mul->src[0] == h_rms) ? h_mul->src[1] : h_mul->src[0];
                params->add_alloc_dep(params->user_data, e_rms->src[0], comb);
                params->add_alloc_dep(params->user_data, h_rms->src[0], comb);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(e_w), comb);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(h_w), comb);
                i += 4;
                continue;
            }
        }
    }
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();
    static const bool skip_a16_env = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH_SM60_SKIP_A16");
        return env == nullptr || atoi(env) != 0;
    }();
    static const bool mmvq_a16_env = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_A16");
        return env == nullptr || atoi(env) != 0;
    }();
    const int  dev = ggml_cuda_get_device();
    const int  cc  = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].cc : 0;
    const bool skip_a16_sm60 = skip_a16_env && mmvq_a16_env &&
        GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A;

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        if (skip_a16_sm60 && (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q5_0 ||
                src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_MXFP4)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}

// the reorder looks for group members in the MMVQ_GROUP_LOOKAHEAD - 1 nodes after the head (like NUM_TO_CHECK in the Vulkan reorder); the farthest member seen so far is 65 nodes away
static constexpr int MMVQ_GROUP_LOOKAHEAD = 80;

bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_mul_mat_vec_q_group_supported(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }

    bool grouped = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_mul_mat_vec_q_group_candidate(node) || ggml_cuda_mul_mat_fused_with_next(cgraph, i)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < std::min(i + MMVQ_GROUP_LOOKAHEAD, cgraph->n_nodes) && n < MMVQ_MAX_GROUP_SIZE; ++j) {
            const ggml_tensor * cand = cgraph->nodes[j];
            // stop at a SOFT_MAX or MUL_MAT_ID, as moved outputs would stay allocated across their large intermediates
            if (cand->op == GGML_OP_SOFT_MAX || cand->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cand->src[1] != node->src[1] || !ggml_cuda_mul_mat_vec_q_group_candidate(cand) ||
                    ggml_cuda_mul_mat_fused_with_next(cgraph, j) || !ggml_cuda_can_move_before(cgraph, i + n, j)) {
                continue;
            }
            std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++n;
        }
        grouped = grouped || n > 1;
        i += n - 1;
    }

    return grouped;
}
