#include "llama-context.h"
#include "fn-prof.h"
FN_PROF_DECL("llama");
static int64_t fn_prof_t_window[2] = { 0, 0 };
static int     fn_prof_n_window[2] = { 0, 0 };

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>

// Pascal sm_60 defaults to 8 hardware work queues (CUDA_DEVICE_MAX_CONNECTIONS=8); ctx_tgt + ctx_dft +
// ar_pipeline + in_stream create >= 10-14 non-blocking streams per GPU, wrapping modulo 8 and aliasing
// onto k_in_gate's FIFO hardware queue during LLAMA_SPEC_AHEAD=1 unless raised to 32 before CUDA init.
namespace {
struct llama_cuda_max_conn_init {
    llama_cuda_max_conn_init() {
#if !defined(_WIN32)
        setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", /*overwrite =*/ 0);
#endif
    }
} s_llama_cuda_max_conn_init;
} // namespace


static thread_local int64_t g_w6e_t_build_us = 0;
static thread_local int64_t g_w6e_t_inp_us   = 0;
static thread_local int64_t g_w6e_t_comp_us  = 0;

static bool w6e_prof_enabled() {
    static const bool enabled = getenv("LLAMA_W6E_PROF") != nullptr && atoi(getenv("LLAMA_W6E_PROF")) != 0;
    return enabled;
}

static bool mtp_step_trace_enabled() {
    static const bool enabled = getenv("LLAMA_MTP_STEP_TRACE") != nullptr && atoi(getenv("LLAMA_MTP_STEP_TRACE")) != 0;
    return enabled;
}

static bool rs_z_memset_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_RS_Z_MEMSET");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool async_zero_rs_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_ASYNC_ZERO_RS");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static const llama_memory_recurrent_context * get_recr_mctx(const llama_memory_context_i * mctx) {
    if (const auto * recr = dynamic_cast<const llama_memory_recurrent_context *>(mctx)) {
        return recr;
    }
    if (const auto * hyb = dynamic_cast<const llama_memory_hybrid_context *>(mctx)) {
        return hyb->get_recr();
    }
    if (const auto * iswa = dynamic_cast<const llama_memory_hybrid_iswa_context *>(mctx)) {
        return iswa->get_recr();
    }
    return nullptr;
}

struct rs_z_prof {
    bool         async     = true;
    size_t       fail_i    = 0;
    const char * fail_name = "-";
};

static void maybe_zero_rs_z(
        const llama_memory_context_i * mctx,
                ggml_backend_sched_t   sch,
                            uint32_t   n_layer,
                                bool   already_synced,
                           rs_z_prof * prof = nullptr) {
    if (!rs_z_memset_enabled() || mctx == nullptr) {
        return;
    }
    const auto * recr = get_recr_mctx(mctx);
    if (recr == nullptr) {
        return;
    }
    const int32_t rs_z = recr->get_rs_z();
    if (rs_z < 0) {
        return;
    }

    std::vector<ggml_tensor *> tensors;
    tensors.reserve((size_t) n_layer * 6);
    auto collect_row = [&](ggml_tensor * t) {
        if (t != nullptr && t->buffer != nullptr) {
            GGML_ASSERT(rs_z < t->ne[1]);
            tensors.push_back(t);
        }
    };
    for (uint32_t il = 0; il < n_layer; ++il) {
        collect_row(recr->get_r_l(il));
        collect_row(recr->get_s_l(il));
        collect_row(recr->get_p_l(il));
        collect_row(recr->get_spk_l(il));
        collect_row(recr->get_spv_l(il));
        collect_row(recr->get_spgb_l(il));
    }
    if (tensors.empty()) {
        return;
    }

    size_t sync_from = 0;
    if (async_zero_rs_enabled() && sch != nullptr) {
        const int n_backends = ggml_backend_sched_get_n_backends(sch);
        auto find_buf_backend = [&](ggml_backend_buffer_t buf) -> ggml_backend_t {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            if (dev == nullptr) {
                return nullptr;
            }
            for (int i = 0; i < n_backends; ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sch, i);
                if (b != nullptr && ggml_backend_get_device(b) == dev) {
                    return b;
                }
            }
            // ggml_backend_is_meta / ggml_backend_buffer_is_meta are declared in internal ggml-backend-impl.h
            // (not in src/CMakeLists.txt include path), so detect meta devices via reg == nullptr
            // (matching preprocess_graph). ggml_backend_meta_memset_tensor_async validates is_meta and simple_devs_match.
            if (ggml_backend_dev_backend_reg(dev) == nullptr) {
                for (int i = 0; i < n_backends; ++i) {
                    ggml_backend_t b = ggml_backend_sched_get_backend(sch, i);
                    ggml_backend_dev_t bdev = b != nullptr ? ggml_backend_get_device(b) : nullptr;
                    if (bdev != nullptr && ggml_backend_dev_backend_reg(bdev) == nullptr) {
                        return b;
                    }
                }
            }
            return nullptr;
        };
        ggml_backend_buffer_t last_buf = nullptr;
        ggml_backend_t last_backend = nullptr;
        bool all_async = true;
        for (size_t i = 0; i < tensors.size(); ++i) {
            ggml_tensor * t = tensors[i];
            if (t->buffer != last_buf) {
                last_buf = t->buffer;
                last_backend = find_buf_backend(last_buf);
            }
            if (last_backend == nullptr ||
                    !ggml_backend_meta_memset_tensor_async(last_backend, t, 0, (size_t) rs_z * t->nb[1], t->nb[1])) {
                all_async = false;
                sync_from = i;
                break;
            }
        }
        if (all_async) {
            return;
        }
        if (prof != nullptr) {
            prof->async     = false;
            prof->fail_i    = sync_from;
            prof->fail_name = tensors[sync_from]->name[0] ? tensors[sync_from]->name : "-";
        }
    } else if (prof != nullptr) {
        prof->async     = false;
        prof->fail_i    = 0;
        prof->fail_name = tensors[0]->name[0] ? tensors[0]->name : "-";
    }

    // ggml_backend_cuda_buffer_memset_tensor runs on cudaStreamPerThread while
    // compute runs on non-blocking backend streams, so sync before zeroing rs_z.
    if (!already_synced) {
        ggml_backend_sched_synchronize(sch);
    }
    for (size_t i = sync_from; i < tensors.size(); ++i) {
        ggml_tensor * t = tensors[i];
        ggml_backend_tensor_memset(t, 0, (size_t) rs_z * t->nb[1], t->nb[1]);
    }
}

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_out_prod_probe = {
    /*.op               =*/ LLM_FUSED_OP_OUT_PROD,
    /*.name             =*/ "outer product",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    bool has_recr_layer = false;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.is_recr(il)) {
            has_recr_layer = true;
            break;
        }
    }
    ctx_has_recr_layers = has_recr_layer && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP;
    if (has_recr_layer && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        if (const char * env_rs = getenv("LLAMA_N_RS_SEQ")) {
            cparams.n_rs_seq = std::max(cparams.n_rs_seq, (uint32_t) std::max(0, atoi(env_rs)));
        } else if (const char * env_pp = getenv("LLAMA_PP_STAGE"); env_pp && atoi(env_pp) >= 0) {
            cparams.n_rs_seq = std::max(cparams.n_rs_seq, 3u);
        } else if (const char * env_k3 = getenv("GGML_CUDA_K3_RANK"); env_k3 && env_k3[0] != '\0' && atoi(env_k3) >= 0 && atoi(env_k3) < 3) {
            cparams.n_rs_seq = std::max(cparams.n_rs_seq, 3u);
        }
    }
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        // a model with recurrent state and no in-place rollback makes speculative decoding fall back to saving the whole
        // recurrent state every round (tens of ms per step): say so loudly, it is easy to lose an arch from the list
        if (llm_arch_is_recurrent(model.arch) || llm_arch_is_hybrid(model.arch)) {
            LLAMA_LOG_WARN("%s: n_rs_seq=%u requested but %s is not in llm_arch_supports_rs_rollback(); speculative "
                           "rollback falls back to full recurrent-state checkpoints (slow); clamping to 0\n",
                           __func__, cparams.n_rs_seq, llm_arch_name(model.arch));
        } else {
            LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                            __func__, cparams.n_rs_seq);
        }
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    if (cparams.rs_replay && cparams.n_rs_seq > 0) {
        // Align rs_replay capacity with per-seq output limit (capped at 7 so verify T <= 8)
        // when hybrid MTP + context-copy extends drafts past --spec-draft-n-max.
        const uint32_t out_per_seq = params.n_outputs_max_per_seq > 0
            ? params.n_outputs_max_per_seq
            : (cparams.n_seq_max <= 1 ? params.n_outputs_max : 0u);
        if (out_per_seq > cparams.n_rs_seq + 1) {
            const uint32_t target_rs = std::min<uint32_t>(7u, out_per_seq - 1u);
            if (target_rs > cparams.n_rs_seq) {
                cparams.n_rs_seq = target_rs;
            }
        }
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.layer_begin             = model.layer_begin;
    cparams.layer_end               = model.layer_end;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_source = 0;
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        if (params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    // (qwen4exp selects its cells with GGML_OP_FLASH_ATTN_SEL and never builds the mask: no probe, no extra reserve)
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0 && model.arch != LLM_ARCH_QWEN4EXP;
    // LLAMA_FUSED_TOP_K_MASK=0 builds the mask from the unfused ops, as before the op existed
    if (const char * env = getenv("LLAMA_FUSED_TOP_K_MASK"); env != nullptr && atoi(env) == 0) {
        cparams.fused_top_k_mask = false;
        cparams.auto_ftkm        = false;
    }

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // only the Inkling 2 depth mix uses it, skip the probe for the other models
    cparams.fused_out_prod = true;
    cparams.auto_fop       = model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // resolved for each reserve, see resolve_act_type()
    cparams.act_type_req = params.type_act;
    cparams.act_type     = GGML_TYPE_F32;

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    cparams.n_graph_slots = std::max(1u, params.n_graph_slots);
    {
        // A recurrent or hybrid model decodes the first token of a sequence with a zeroed state (rs_z >= 0) and the
        // rest in place (rs_z == -1): with one graph slot (llama-bench, or a caller without speculation) the two shapes
        // evict each other on every sequence (two rebuilds per tg128 run, ~1.4 ms/tok). Keep at least two small-ubatch
        // slots (~3 MiB/slot, released on OOM); LLAMA_GRAPH_SLOTS_MIN overrides the floor (1 = single slot).
        const char * env = getenv("LLAMA_GRAPH_SLOTS_MIN");
        const uint32_t min_slots = env != nullptr ? (uint32_t) std::max(1, atoi(env)) :
            (!cparams.embeddings && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
             (llm_arch_is_recurrent(model.arch) || llm_arch_is_hybrid(model.arch)) ? 2u : 1u);
        cparams.n_graph_slots = std::max(cparams.n_graph_slots, min_slots);
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * env_gs  = getenv("LLAMA_GRAPH_SLOTS");
        const char * env_dft = getenv("LLAMA_DFT_GRAPH_SLOTS");

        int slots = 1;
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            if (env_dft != nullptr) {
                slots = atoi(env_dft);
            } else if (env_gs != nullptr) {
                slots = atoi(env_gs);
            } else {
                slots = 24;
            }
        } else {
            if (env_gs != nullptr) {
                slots = atoi(env_gs);
            } else {
                slots = cparams.n_seq_max == 1 ? 4 : 1;
            }
        }

        cparams.n_graph_slots = (uint32_t) std::max(1, slots);
        if (graph_reuse_disable) {
            cparams.n_graph_slots = 1;
        }
        LLAMA_LOG_INFO("%s: n_graph_slots         = %u\n", __func__, cparams.n_graph_slots);
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        if (backend_cpu != nullptr) {
            auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            if (reg) {
                cpu_set_threadpool_fn   = (cpu_set_threadpool_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
                cpu_threadpool_pause_fn = (cpu_threadpool_pause_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        // a model whose memory keeps no layer in the file does not support it (the draft heads may have none)
        if (!cparams.kv_offload_dir.empty() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr &&
                (!memory || memory->n_layers_in_file() == 0)) {
            throw std::runtime_error(std::string("kv_offload_dir is not supported for ") + llm_arch_name(model.arch));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        ctx_needs_host_input_sync = false;
        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto * dev  = ggml_backend_get_device(backend.get());
            auto backend_type = ggml_backend_dev_type(dev);

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & mdev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(mdev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            } else if (backend_type != GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_dev_backend_reg(dev) != nullptr) {
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (props.caps.fast_async_host_input) {
                    ctx_needs_host_input_sync = true;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        // tensor overrides usually move weights to the CPU, where it does not pay off; LLAMA_PIPELINE_PARALLEL=1
        // enables it anyway (e.g. for overrides that keep weights in host memory the GPUs read themselves), except
        // for an MTP context: its single block runs on one device
        const char * pp_env = getenv("LLAMA_PIPELINE_PARALLEL");
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            (!model.has_tensor_overrides() ||
             (pp_env != nullptr && atoi(pp_env) != 0 && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP)) &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        // Must run before sched_reserve() so DFlash2's worst-case reserve graph uses the sharded top-k path on Meta
        dflash2_gather_init();

        sched_reserve();

        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            draft_chain_init();
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                const bool peer_gpu_ok =
                    device_fused != nullptr &&
                    device_layer != nullptr &&
                    ggml_backend_dev_type(device_fused) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                    ggml_backend_dev_supports_op(device_layer, node.tensor);
                if (!peer_gpu_ok) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                            "is assigned to device %s (usually due to missing support)\n",
                            func, node.il,
                            device_layer ? ggml_backend_dev_name(device_layer) : "none",
                            probe.name,
                            device_fused ? ggml_backend_dev_name(device_fused) : "none");
                    device_mismatch = true;
                    break;
                }
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    if (cparams.auto_fop) {
        resolve(llm_fused_op_out_prod_probe, cparams.fused_out_prod);
        cparams.auto_fop = false;
    }

    return fa_auto_disabled;
}

void llama_context::resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    cparams.act_type = GGML_TYPE_F32;

    if (cparams.act_type_req == GGML_TYPE_F32) {
        return;
    }

    const ggml_type act_type = cparams.act_type_req;

    std::string reason;
    std::set<ggml_backend_dev_t> devs;

    if (!llm_arch_supports_act_bf16(model.arch)) {
        reason = "the model architecture is not supported";
    } else if (loras && !loras->empty()) {
        reason = "LoRA adapters are not supported";
    } else if (cparams.cb_eval) {
        // eval callbacks (imatrix, cvector-generator) read the activations as F32
        reason = "eval callbacks are not supported";
    } else if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        reason = "the tensor split mode is not supported";
    } else if (!cparams.offload_kqv) {
        reason = "the KV cache must be offloaded";
    } else if (cparams.moe_cache_size > 0) {
        reason = "the MoE cache is not supported";
    } else {
        // the CPU backend accepts most ops with any type in supports_op, so the check below cannot test the layers on the CPU
        for (int il = 0; il <= (int) model.hparams.n_layer_all; ++il) {
            ggml_backend_dev_t dev = il < (int) model.hparams.n_layer_all ? model.dev_layer(il) : model.dev_output();
            if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                reason = il < (int) model.hparams.n_layer_all ? "layer " + std::to_string(il) + " is on the CPU" : "the output layer is on the CPU";
                break;
            }
            devs.insert(dev);
        }
    }

    // every op of the prompt and token graphs that reads or writes the activation type must be supported by the device that runs it
    // the graphs are checked before they reach the scheduler, which aborts on an op that no backend supports
    if (reason.empty()) {
        // the device of a weight or KV tensor that a GPU uses in place, else nullptr
        auto buffer_dev = [](const ggml_tensor * t) -> ggml_backend_dev_t {
            t = t->view_src ? t->view_src : t;
            if (t->buffer == nullptr || llm_graph_buffer_cpu_only(t->buffer)) {
                return nullptr;
            }
            return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        };

        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        // the prompt graph with all sequences and with one, and the token graph
        std::vector<std::pair<uint32_t, uint32_t>> shapes = { { n_tokens, n_seqs }, { n_seqs, n_seqs } };
        if (n_seqs > 1) {
            shapes.push_back({ n_tokens, 1 });
        }

        cparams.act_type = act_type;

        // the backends check the result type of a matmul, but not always the types of the other ops
        // so at least one matmul must write the activation type
        bool mm_writes_act = false;

        for (const auto & [n_tokens_probe, n_seqs_probe] : shapes) {
            ggml_cgraph * gf = graph_build_reserve(n_tokens_probe, n_seqs_probe, std::min(n_tokens_probe, cparams.n_outputs_max), mctx);
            if (!gf) {
                throw std::runtime_error("failed to build graph for the activation type check");
            }

            for (int i = 0; i < ggml_graph_n_nodes(gf) && reason.empty(); ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);

                bool uses_act_type = node->type == act_type;
                ggml_backend_dev_t dev_node = nullptr;
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] == nullptr) {
                        continue;
                    }
                    uses_act_type = uses_act_type || node->src[j]->type == act_type;
                    dev_node = dev_node ? dev_node : buffer_dev(node->src[j]);
                }
                if (!uses_act_type) {
                    continue;
                }

                // a matmul with weights in host memory must read and write F32, see llm_graph_f32_act()
                // build_lora_mm() and build_lora_mm_id() do this, this check catches the other matmuls
                const bool is_mm = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
                const ggml_tensor * w = is_mm ? (node->src[0]->view_src ? node->src[0]->view_src : node->src[0]) : nullptr;
                if (w && w->buffer != nullptr && buffer_dev(w) == nullptr && (node->type == act_type || node->src[1]->type == act_type)) {
                    reason = format("the weights of %s (%s) are in host memory", ggml_op_desc(node), node->name);
                    break;
                }

                // a node with a weight or KV source runs on the device of that source, the others can run on any layer device
                ggml_backend_dev_t dev_bad = nullptr;
                if (dev_node) {
                    dev_bad = ggml_backend_dev_supports_op(dev_node, node) ? nullptr : dev_node;
                } else {
                    for (ggml_backend_dev_t dev : devs) {
                        if (!ggml_backend_dev_supports_op(dev, node)) {
                            dev_bad = dev;
                            break;
                        }
                    }
                }
                if (dev_bad) {
                    reason = format("%s (%s) is not supported on %s", ggml_op_desc(node), node->name, ggml_backend_dev_name(dev_bad));
                }
                mm_writes_act = mm_writes_act || (is_mm && node->type == act_type);
            }

            if (!reason.empty()) {
                break;
            }
        }

        if (reason.empty() && !mm_writes_act) {
            reason = format("no matmul writes a %s result", ggml_type_name(act_type));
        }

        cparams.act_type = GGML_TYPE_F32;
    }

    if (reason.empty()) {
        cparams.act_type = act_type;
    }

    // sched_reserve() runs again after setting changes, log only a new result
    const std::string msg = reason.empty() ?
        format("act_type = %s", ggml_type_name(act_type)) :
        format("act_type = %s is not used, %s - using f32", ggml_type_name(act_type), reason.c_str());
    if (msg != act_type_msg) {
        act_type_msg = msg;
        if (reason.empty()) {
            LLAMA_LOG_INFO("%s: %s\n", __func__, msg.c_str());
        } else {
            LLAMA_LOG_WARN("%s: %s\n", __func__, msg.c_str());
        }
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || parent->get_model().split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        LLAMA_LOG_INFO("%s: split mode tensor, not sharing the parent compute buffers\n", __func__);
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}


// the draft chain (llama_set_draft_chain): the tensors a ubatch's graph leaves for the next one, and the token
// embeddings of the draft vocabulary on the device, the rows of a host-resident table gathered here once
extern "C" {
    // ggml-backend-impl.h: the layout of a tensor in a meta buffer
    GGML_API enum ggml_backend_meta_split_axis ggml_backend_meta_tensor_split_axis(const struct ggml_tensor * tensor);
    GGML_API size_t ggml_backend_meta_tensor_shards(const struct ggml_tensor * tensor, int64_t * ne, size_t n_max);
}

void llama_context::dflash2_gather_init() {
    const auto & hparams = model.hparams;
    if (model.arch != LLM_ARCH_DFLASH || hparams.dflash_selector_top_k == 0) {
        return;
    }
    static const bool enabled = getenv("LLAMA_DFLASH2_SHARD_TOPK") == nullptr || atoi(getenv("LLAMA_DFLASH2_SHARD_TOPK")) != 0;
    if (!enabled) {
        return;
    }

    const ggml_tensor * lm_head = model.output ? model.output : (cparams.ctx_other ? cparams.ctx_other->get_model().output : nullptr);
    if (lm_head == nullptr || ggml_backend_meta_tensor_split_axis(lm_head) != GGML_BACKEND_SPLIT_AXIS_1) {
        return;
    }

    ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_META) {
        if (cparams.ctx_other) {
            dev = cparams.ctx_other->get_model().dev_output();
        }
    }
    ggml_backend_buffer_type_t buft = (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META)
            ? ggml_backend_dev_buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        return;
    }

    int64_t shard_ne[16] = {};
    const size_t n_shards_all = ggml_backend_meta_tensor_shards(lm_head, shard_ne, 16);
    size_t n_shards = 0;
    int64_t shard_size = 0;
    bool equal_shards = true;
    for (size_t j = 0; j < n_shards_all; ++j) {
        if (shard_ne[j] > 0) {
            if (n_shards == 0) {
                shard_size = shard_ne[j];
            } else if (shard_ne[j] != shard_size) {
                equal_shards = false;
            }
            n_shards++;
        }
    }
    if (n_shards <= 1 || !equal_shards) {
        return;
    }

    const int64_t top_k = (int64_t) hparams.dflash_selector_top_k;
    const int64_t k_tot = top_k * (int64_t) n_shards;

    ggml_init_params ip = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    dflash2_gather.ctx.reset(ggml_init(ip));
    dflash2_gather.eye = ggml_new_tensor_2d(dflash2_gather.ctx.get(), GGML_TYPE_F32, k_tot, k_tot);
    ggml_set_name(dflash2_gather.eye, "dflash2_gather_eye");
    dflash2_gather.off = ggml_new_tensor_1d(dflash2_gather.ctx.get(), GGML_TYPE_F32, k_tot);
    ggml_set_name(dflash2_gather.off, "dflash2_gather_off");

    dflash2_gather.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(dflash2_gather.ctx.get(), buft));
    if (dflash2_gather.buf == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate DFlash2 distributed top-k gather buffer\n", __func__);
        dflash2_gather.eye = nullptr;
        dflash2_gather.off = nullptr;
        dflash2_gather.ctx.reset();
        return;
    }

    // Verify the allocated gather tensors split cleanly into top_k rows per active shard
    int64_t off_ne[16] = {};
    const size_t n_off_shards = ggml_backend_meta_tensor_shards(dflash2_gather.off, off_ne, 16);
    bool off_ok = (n_off_shards == n_shards_all);
    for (size_t j = 0; j < n_shards_all && off_ok; ++j) {
        const int64_t expect = shard_ne[j] > 0 ? top_k : 0;
        if (off_ne[j] != expect) {
            off_ok = false;
        }
    }
    if (!off_ok) {
        LLAMA_LOG_WARN("%s: DFlash2 gather shard layout mismatch, disabling sharded top-k\n", __func__);
        dflash2_gather.buf.reset();
        dflash2_gather.eye = nullptr;
        dflash2_gather.off = nullptr;
        dflash2_gather.ctx.reset();
        return;
    }

    std::vector<float> eye((size_t) k_tot * k_tot, 0.0f);
    std::vector<float> off((size_t) k_tot, 0.0f);
    for (int64_t i = 0; i < k_tot; ++i) {
        eye[(size_t) i * k_tot + i] = 1.0f;
    }
    int64_t row = 0;
    int64_t dst = 0;
    for (size_t j = 0; j < n_shards_all; ++j) {
        if (shard_ne[j] > 0) {
            for (int64_t k = 0; k < top_k; ++k) {
                off[(size_t) (dst + k)] = (float) row;
            }
            dst += top_k;
            row += shard_ne[j];
        }
    }
    ggml_backend_tensor_set(dflash2_gather.eye, eye.data(), 0, eye.size()*sizeof(float));
    ggml_backend_tensor_set(dflash2_gather.off, off.data(), 0, off.size()*sizeof(float));
    LLAMA_LOG_INFO("%s: DFlash2 distributed top-k gather enabled (top_k=%lld, n_shards=%zu, shard_vocab=%lld)\n",
            __func__, (long long) top_k, n_shards, (long long) shard_size);
}

void llama_context::draft_chain_init() {
    const auto & hparams = model.hparams;
    if (hparams.n_layer_nextn != 1 || model.layers.size() <= hparams.n_layer() || !model.draft_chain_supported()) {
        return;
    }
    const auto & layer = model.layers[hparams.n_layer()];
    if (layer.nextn.shared_head_head == nullptr || model.tok_embd == nullptr) {
        return;
    }
    static const bool enabled = getenv("LLAMA_DRAFT_CHAIN") == nullptr || atoi(getenv("LLAMA_DRAFT_CHAIN")) != 0;
    if (!enabled) {
        return;
    }

    ggml_backend_dev_t dev = model.dev_output();
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        return;
    }

    const int64_t n_embd     = model.tok_embd->ne[0];
    const int64_t n_vocab_dr = llama_model_n_vocab_draft(&model);
    const bool    host_table = llm_graph_tok_embd_host(model.tok_embd);
    const int64_t * d2t      = llama_model_d2t(&model);
    if (!host_table && d2t != nullptr) {
        LLAMA_LOG_WARN("%s: draft chain unavailable: the token embeddings are on the device and the draft vocabulary is reduced\n", __func__);
        return;
    }

    static const bool chain_q4 = getenv("LLAMA_DRAFT_CHAIN_Q4") == nullptr || atoi(getenv("LLAMA_DRAFT_CHAIN_Q4")) != 0;
    // a table of the draft vocabulary's rows in a type the device gathers from: the model's own when it is one of
    // them, Q4_0 (or Q8_0 when LLAMA_DRAFT_CHAIN_Q4=0) for the others (a K-quant)
    ggml_type type_table = model.tok_embd->type;
    switch (type_table) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
            break;
        default:
            type_table = chain_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
    }

    // a head sharded over the vocabulary: the shards' first rows, for the merge of their best rows on the device
    int64_t shard_ne[16];
    const size_t n_shards = ggml_backend_meta_tensor_split_axis(layer.nextn.shared_head_head) == GGML_BACKEND_SPLIT_AXIS_1 ?
            ggml_backend_meta_tensor_shards(layer.nextn.shared_head_head, shard_ne, 16) : 0;

    ggml_init_params ip = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    draft_chain.ctx.reset(ggml_init(ip));
    draft_chain.tok[0] = ggml_new_tensor_1d(draft_chain.ctx.get(), GGML_TYPE_I32, 1);
    ggml_set_name(draft_chain.tok[0], "draft_chain_tok0");
    draft_chain.tok[1] = ggml_new_tensor_1d(draft_chain.ctx.get(), GGML_TYPE_I32, 1);
    ggml_set_name(draft_chain.tok[1], "draft_chain_tok1");
    draft_chain.h[0]   = ggml_new_tensor_1d(draft_chain.ctx.get(), GGML_TYPE_F32, hparams.n_embd_out());
    ggml_set_name(draft_chain.h[0], "draft_chain_h0");
    draft_chain.h[1]   = ggml_new_tensor_1d(draft_chain.ctx.get(), GGML_TYPE_F32, hparams.n_embd_out());
    ggml_set_name(draft_chain.h[1], "draft_chain_h1");
    if (host_table) {
        draft_chain.tok_embd = ggml_new_tensor_2d(draft_chain.ctx.get(), type_table, n_embd, n_vocab_dr);
        ggml_set_name(draft_chain.tok_embd, "draft_chain_tok_embd");
    }
    if (n_shards > 1) {
        draft_chain.eye = ggml_new_tensor_2d(draft_chain.ctx.get(), GGML_TYPE_F32, n_shards, n_shards);
        ggml_set_name(draft_chain.eye, "draft_chain_eye");
        draft_chain.off = ggml_new_tensor_1d(draft_chain.ctx.get(), GGML_TYPE_F32, n_shards);
        ggml_set_name(draft_chain.off, "draft_chain_off");
    }
    draft_chain.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(draft_chain.ctx.get(), buft));
    if (draft_chain.buf == nullptr) {
        LLAMA_LOG_WARN("%s: draft chain unavailable: could not allocate its buffer\n", __func__);
        draft_chain.tok[0] = draft_chain.tok[1] = nullptr;
        draft_chain.h[0]   = draft_chain.h[1]   = nullptr;
        draft_chain.tok_embd = draft_chain.eye = draft_chain.off = nullptr;
        draft_chain.ctx.reset();
        return;
    }
    ggml_backend_buffer_clear(draft_chain.buf.get(), 0);

    if (n_shards > 1) {
        std::vector<float> eye((size_t) n_shards*n_shards, 0.0f);
        std::vector<float> off(n_shards, 0.0f);
        int64_t row = 0;
        for (size_t j = 0; j < n_shards; ++j) {
            eye[j*n_shards + j] = 1.0f;
            off[j] = (float) row;
            row += shard_ne[j];
        }
        ggml_backend_tensor_set(draft_chain.eye, eye.data(), 0, eye.size()*sizeof(float));
        ggml_backend_tensor_set(draft_chain.off, off.data(), 0, off.size()*sizeof(float));
        LLAMA_LOG_INFO("%s: draft chain: the draft head is sharded over %zu devices, the shards' best rows merge on the device\n", __func__, n_shards);
    }

    if (host_table) {
        const int64_t t0 = ggml_time_us();
        const ggml_tensor * src = model.tok_embd;
        const size_t row_src = src->nb[1];
        const size_t row_dst = ggml_row_size(type_table, n_embd);
        const int64_t n_chunk = 4096;
        std::vector<uint8_t> rows((size_t) n_chunk*row_dst);
        std::vector<float>   tmp;
        const auto * traits = ggml_get_type_traits(src->type);
        for (int64_t r0 = 0; r0 < n_vocab_dr; r0 += n_chunk) {
            const int64_t n = std::min(n_chunk, n_vocab_dr - r0);
            for (int64_t r = 0; r < n; ++r) {
                const int64_t id = d2t != nullptr ? d2t[r0 + r] : r0 + r;
                GGML_ASSERT(id >= 0 && id < src->ne[1]);
                const uint8_t * s = (const uint8_t *) src->data + (size_t) id*row_src;
                uint8_t * d = rows.data() + (size_t) r*row_dst;
                if (type_table == src->type) {
                    memcpy(d, s, row_dst);
                } else {
                    tmp.resize(n_embd);
                    if (src->type == GGML_TYPE_F32) {
                        memcpy(tmp.data(), s, n_embd*sizeof(float));
                    } else {
                        traits->to_float(s, tmp.data(), n_embd);
                    }
                    ggml_quantize_chunk(type_table, tmp.data(), d, 0, 1, n_embd, nullptr);
                }
            }
            ggml_backend_tensor_set(draft_chain.tok_embd, rows.data(), (size_t) r0*row_dst, (size_t) n*row_dst);
        }
        LLAMA_LOG_INFO("%s: draft chain: %lld token embeddings of the draft vocabulary on the device as %s (%.1f MiB, %.2f s)\n", __func__,
                (long long) n_vocab_dr, ggml_type_name(type_table), ggml_nbytes(draft_chain.tok_embd)/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
    } else {
        LLAMA_LOG_INFO("%s: draft chain: the token embeddings are gathered on the device\n", __func__);
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    // what this reservation covers: small (keyed) or no samplers
    sampling.reserved_small = true;
    for (const auto & [seq_id, key] : sampling.sampler_keys) {
        sampling.reserved_small = sampling.reserved_small && !key.empty();
    }
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        sampling.reserved_small = sampling.reserved_small && sampling.sampler_keys.count(seq_id) > 0;
    }

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;
    gf_slots_invalidate();
    gf_slots.clear();
    main_sched_held_large = false;
    gf_slots_kept         = false;
    if (cparams.training) {
        cparams.n_graph_slots = 1;
    }

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // the fused-op probes use F32 activations, the activation type is resolved after them
    // a fused op without a BF16 version on its device makes the whole context use F32, the op is not unfused
    cparams.act_type = GGML_TYPE_F32;

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    resolve_act_type(mctx.get(), n_seqs);

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            // WARN: the server's log drops INFO at load, and the per-device sizes of a prompt ubatch are what Q3 measures
            LLAMA_LOG_WARN("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    gf_params_scratch_dirty = true;

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    static const bool sync_elide = []() {
        const char * env = getenv("LLAMA_CTX_SYNC_ELIDE");
        return env == nullptr || atoi(env) != 0;
    }();
    if (sync_elide && is_synced && n_queued_tokens == 0) {
        return;
    }

    FN_PROF_T(t_s0);
    ggml_backend_sched_synchronize(sched_active() ? sched_active() : sched.get());
    is_synced = true;

    for (auto & slot : gf_slots) {
        ggml_backend_sched_synchronize(slot.sched.get());
    }
    FN_PROF_ADD("ctx.synchronize", t_s0);
    {
        // a decode and the wait for its results
        const int tag = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? 0 : 1;
        if (g_fn_prof.on && fn_prof_t_window[tag] != 0) {
            const int n = fn_prof_n_window[tag];
            ggml_fn_prof_tag = tag;
            FN_PROF_ADD(n == 1 ? "window(T=1)" : n == 2 ? "window(T=2)" : n == 3 ? "window(T=3)" :
                        n == 4 ? "window(T=4)" : n <= 8 ? "window(T=5..8)" : "window(T>8)", fn_prof_t_window[tag]);
            FN_PROF_ADD(n == 1 ? "window.wait(T=1)" : n == 2 ? "window.wait(T=2)" : n == 3 ? "window.wait(T=3)" :
                        n == 4 ? "window.wait(T=4)" : n <= 8 ? "window.wait(T=5..8)" : "window.wait(T>8)", t_s0);
            fn_prof_t_window[tag] = 0;
        }
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        gf_slots_invalidate();

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        is_synced = false;
        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        const int64_t n_logits_out = model.output ? model.output->ne[1] : (model.hparams.n_vocab_out_impl > 0 ? (int64_t) model.hparams.n_vocab_out_impl : (int64_t) model.vocab.n_tokens());
        return logits.data + j*n_logits_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_active(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

uint32_t llama_context::nextn_row_width() const {
    const bool partial_end = cparams.layer_end >= 0 && cparams.layer_end < (int32_t) model.hparams.n_layer();
    if (partial_end && model.arch == LLM_ARCH_NEMOCHONK) {
        return model.hparams.dsv4_hc_mult * model.hparams.n_embd;
    }
    return model.hparams.n_embd_nextn();
}

int32_t llama_context::get_embeddings_nextn_slots() const {
    if (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked || hc_in.nextn_all == nullptr || hc_in.nextn_n_slots < 2) {
        return 1;
    }
    const size_t slot_floats = (size_t) nextn_row_width() * cparams.n_batch;
    return hc_in.nextn_all_size >= slot_floats * hc_in.nextn_n_slots ? hc_in.nextn_n_slots : 1;
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = nextn_row_width();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        if (!tp_topk.vals.empty()) {
            try {
                const int64_t row = output_resolve_row(idx);
                if ((size_t) row < tp_topk.counts.size() && tp_topk.counts[row] > 0) {
                    return tp_topk.vals.data() + (size_t) row * tp_topk.k_cap;
                }
            } catch (const std::exception &) {
                return nullptr;
            }
        }
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        const int64_t n_logits_out = model.output ? model.output->ne[1] : (model.hparams.n_vocab_out_impl > 0 ? (int64_t) model.hparams.n_vocab_out_impl : (int64_t) model.vocab.n_tokens());
        return sampling.logits.data + row*n_logits_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            const int64_t n_logits_out = model.output ? model.output->ne[1] : (model.hparams.n_vocab_out_impl > 0 ? (int64_t) model.hparams.n_vocab_out_impl : (int64_t) model.vocab.n_tokens());
            return sampling.candidates.data + row*n_logits_out;
        }
        if (!sampling.candidates.has_data() && !tp_topk.ids.empty() &&
            (size_t) row < tp_topk.counts.size() && tp_topk.counts[row] > 0) {
            return tp_topk.ids.data() + (size_t) row * tp_topk.k_cap;
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        if (!tp_topk.ids.empty()) {
            try {
                const int64_t row = output_resolve_row(idx);
                if ((size_t) row < tp_topk.counts.size() && tp_topk.counts[row] > 0) {
                    return tp_topk.counts[row];
                }
            } catch (const std::exception &) {
                return 0;
            }
        }
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        if (!tp_topk.vals.empty()) {
            try {
                const int64_t row = output_resolve_row(idx);
                if ((size_t) row < tp_topk.counts.size() && tp_topk.counts[row] > 0) {
                    return tp_topk.counts[row];
                }
            } catch (const std::exception &) {
                return 0;
            }
        }
        return model.output ? (size_t) model.output->ne[1] : (model.hparams.n_vocab_out_impl > 0 ? (size_t) model.hparams.n_vocab_out_impl : (size_t) model.vocab.n_tokens());
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
    last_graph_tp_set      = false;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
    last_graph_tp_set      = false;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
    last_graph_n_threads    = -1;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // a pooled context computes the logits only without embeddings, so the toggle changes the graph shape
    if (cparams.embeddings != value && cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }

    // pre-allocate double-buffered unmasked nextn slots at startup so the first prompt request neither
    // pays a mid-request pinned host realloc nor sees n_slots == 1 before its first decode_impl()
    if (value && !masked) {
        output_reserve(cparams.n_seq_max);
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;
    has_layer_inp_enabled = false;
    for (bool v : cparams.embeddings_layer_inp) {
        if (v) {
            has_layer_inp_enabled = true;
            break;
        }
    }

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_source(int32_t source) {
    LLAMA_LOG_DEBUG("%s: source = %d\n", __func__, source);

    if (cparams.embeddings_layer_inp_source != source) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_source = source;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }

    if (backend_cpu && ggml_backend_supports_buft(backend_cpu, buft)) {
        return true;
    }

    // backends also includes the devices added only for ctx_other, e.g. the target's GPU when the draft is on another GPU.
    // On a simple device the rows are gathered there and only they are copied.
    // A meta (tensor split) buffer would be copied whole before GET_ROWS, the host copies are faster then.
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(buft);
    if (src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }
    if (value && nextn_row_width() != model.hparams.n_embd_nextn()) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

// LLAMA_DSV41_LAYER_SKIP: 0 off (default), 1 on, 2 on and a drafter's layer-input taps past the last stream source read
// zeros for the skipped rows (1 does not skip while such a tap is requested)
static int dsv41_layer_skip_mode() {
    const char * env = getenv("LLAMA_DSV41_LAYER_SKIP");
    return env != nullptr ? atoi(env) : 0;
}

int32_t llama_context::set_prompt_end(llama_seq_id seq_id, llama_pos pos_end) {
    const auto & hp = model.hparams;

    if (pos_end < 0 || dsv41_layer_skip_mode() == 0 || hp.dsv41_skip_src < 0 || hp.dsv41_skip_tail == 0) {
        prompt_end.erase(seq_id);
        return 0;
    }

    prompt_end[seq_id] = pos_end;

    // LLAMA_DSV41_SKIP_TAIL=N: a different tail, for the tests that show a tail that is too short is seen
    const char * tail_env = getenv("LLAMA_DSV41_SKIP_TAIL");
    prompt_tail = tail_env != nullptr ? (uint32_t) std::max(atoi(tail_env), 0) : hp.dsv41_skip_tail;

    return (int32_t) prompt_tail;
}

bool llama_context::prompt_skip_for(const llama_ubatch & ubatch, uint32_t n_out, llm_graph_type gtype) const {
    const auto & hp = model.hparams;

    // a ubatch that outputs anything, the draft and encoder graphs and the pooled embeddings run in full
    if (prompt_end.empty() || n_out != 0 || gtype != LLM_GRAPH_TYPE_DEFAULT || hp.dsv41_skip_src < 0) {
        return false;
    }
    if (cparams.embeddings) {
        return false;
    }
    if (cparams.embeddings_nextn) {
        // a stage of a pipelined prefill (llama_set_layer_range) skips like the whole model would: a stage that sends
        // its residual on must end at the last stream source or before it (it runs in full: the skip starts at the
        // source), the last stage must start there or before it; anything else reads its nextn rows in full
        const int32_t src = hp.dsv41_skip_src;
        const bool ranged = cparams.layer_begin > 0 || cparams.layer_end >= 0;
        const bool fits   = cparams.layer_end >= 0 ? cparams.layer_end <= src : cparams.layer_begin <= src;
        if (!ranged || !fits) {
            return false;
        }
    }
    if (ubatch.n_tokens == 0 || ubatch.n_seqs_unq != 1 || ubatch.pos == nullptr || ubatch.output == nullptr) {
        return false;
    }

    if (dsv41_layer_skip_mode() < 2) {
        for (size_t il = (size_t) hp.dsv41_skip_src + 1; il < cparams.embeddings_layer_inp.size(); ++il) {
            if (cparams.embeddings_layer_inp[il]) {
                return false;
            }
        }
    }

    const auto it = prompt_end.find(ubatch.seq_id_unq[0]);
    if (it == prompt_end.end() || it->second < (llama_pos) prompt_tail) {
        return false;
    }

    // the rows from the cut on, and the ubatch the cut falls in, run every layer
    const llama_pos cut = it->second - (llama_pos) prompt_tail;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i] != 0 || ubatch.seq_id[i][0] != ubatch.seq_id_unq[0] || ubatch.pos[i] >= cut) {
            return false;
        }
    }

    return true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_layer_range(int32_t il_begin, int32_t il_end) {
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    il_begin = std::max(0, il_begin);
    if (il_end >= n_layer) {
        il_end = -1;
    }
    GGML_ASSERT(il_end < 0 || il_begin < il_end);
    GGML_ASSERT(il_begin < n_layer);
    const int32_t m_end   = model.layer_end < 0 ? n_layer : model.layer_end;
    const int32_t eff_end = il_end < 0 ? n_layer : il_end;
    if (il_begin < model.layer_begin || eff_end > m_end) {
        throw std::runtime_error(format("requested layer range [%d, %d) exceeds loaded model range [%d, %d)",
                il_begin, eff_end, model.layer_begin, m_end));
    }
    if (cparams.layer_begin != il_begin || cparams.layer_end != il_end) {
        sched_need_reserve = true;
    }
    cparams.layer_begin = il_begin;
    cparams.layer_end   = il_end;
}

void llama_context::set_hc_input(const float * data, llama_pos pos0, int64_t n_rows) {
    if (n_rows < 0) {
        set_embeddings_nextn_slot((int32_t) pos0);
        return;
    }
    const int64_t width = model.arch == LLM_ARCH_NEMOCHONK
        ? (int64_t) model.hparams.dsv4_hc_mult * model.hparams.n_embd
        : (int64_t) model.hparams.n_embd_nextn();
    hc_in.width  = width;
    hc_in.pos0   = pos0;
    hc_in.n_rows = n_rows;
    hc_in.data   = data; // caller's buffer, read by the next llama_decode (not copied)
}

void llama_context::set_embeddings_nextn_slot(int32_t slot) {
    slot = std::max<int32_t>(0, std::min<int32_t>(slot, hc_in.nextn_n_slots - 1));
    if (slot != hc_in.nextn_slot && hc_in.nextn_all != nullptr && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked) {
        const size_t slot_size = hc_in.nextn_all_size / hc_in.nextn_n_slots;
        embd_nextn = buffer_view<float>{hc_in.nextn_all + (size_t) slot*slot_size, slot_size};
    }
    hc_in.nextn_slot = slot;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

// A tensor-split model shards the vocabulary across devices.  The one backend
// sampler that can run on a sharded row is a terminal argmax, which the meta
// backend reduces across shards; any other chain stays on the CPU.
static bool sampler_is_bare_greedy(llama_sampler * sampler) {
    // Callers may hand over a chain, or a chain wrapping a chain; descend
    // while there is exactly one element.
    llama_sampler * s = sampler;
    while (llama_sampler_chain_get(s, 0) != nullptr) {
        if (llama_sampler_chain_n(s) != 1) {
            return false;
        }
        s = llama_sampler_chain_get(s, 0);
    }
    // A backend sampler decorates its name with its probe result once
    // initialized ("+greedy" / "-greedy"); compare past that.
    const char * name = llama_sampler_name(s);
    while (*name == '+' || *name == '-') {
        ++name;
    }
    return strcmp(name, "greedy") == 0;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    gf_params_scratch_dirty = true;

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    bool on_meta = false;
    for (const auto & dev : model.devices) {
        on_meta |= dev.is_meta;
    }
    if (sampler && on_meta && !sampler_is_bare_greedy(sampler) && llama_sampler_chain_get_preselect_k(sampler) > 0) {
        static bool announced = false;
        if (!announced) {
            LLAMA_LOG_INFO("%s: tensor-split model: the chain samples on the CPU from the top-%d candidates of every shard\n",
                    __func__, llama_sampler_chain_get_preselect_k(sampler));
            announced = true;
        }
    } else if (sampler && on_meta && !sampler_is_bare_greedy(sampler)) {
        static bool warned = false;
        if (!warned) {
            std::string chain_desc;
            if (llama_sampler_chain_get(sampler, 0) != nullptr) {
                for (int i = 0; i < llama_sampler_chain_n(sampler); ++i) {
                    chain_desc += std::string(i ? " -> " : "") + llama_sampler_name(llama_sampler_chain_get(sampler, i));
                }
            } else {
                chain_desc = llama_sampler_name(sampler);
            }
            LLAMA_LOG_WARN("%s: a tensor-split model runs only a bare greedy chain on the backend, got '%s'; using CPU\n",
                    __func__, chain_desc.c_str());
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        sampling.sampler_keys.erase(seq_id);
        return false;
    }
    if (sampler && on_meta && llama_sampler_chain_get_preselect_k(sampler) == 0) {
        static bool announced = false;
        if (!announced) {
            LLAMA_LOG_INFO("%s: tensor-split model: greedy chain runs on the backend\n", __func__);
            announced = true;
        }
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id]     = sampler;
        sampling.sampler_keys[seq_id] = llama_sampler_graph_key(sampler);

        // a small sampler after a reservation made with small or no samplers: the compute buffers hold its graph
        // (LLAMA_SAMPLER_RESERVE=1: reserve at every change of sampler, as before)
        static const bool reserve_always = getenv("LLAMA_SAMPLER_RESERVE") != nullptr && atoi(getenv("LLAMA_SAMPLER_RESERVE")) != 0;
        if (reserve_always || !(sampling.reserved_small && !sampling.sampler_keys[seq_id].empty())) {
            sched_need_reserve = true;
        }

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);
        sampling.sampler_keys.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);
    sampling.sampler_keys.erase(seq_id);

    // no sampler at all is less than the reservation holds
    if (!sampling.reserved_small) {
        sched_need_reserve = true;
    }

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    FN_PROF_T(t_pu0);
    if (g_fn_prof.on && ggml_fn_prof_tag == 0) {
        // the period of the ubatches of one decode: a window with everything around it
        static int64_t t_last = 0;
        static int     n_last = 0;
        const int n = (int) ubatch.n_tokens;
        if (t_last != 0 && n == n_last && n <= 8 && t_pu0 - t_last < 2000000000) {
            FN_PROF_ADD(n == 1 ? "ubatch.period(T=1)" : n == 2 ? "ubatch.period(T=2)" : n == 3 ? "ubatch.period(T=3)" :
                        n == 4 ? "ubatch.period(T=4)" : "ubatch.period(T=5..8)", t_last);
        }
        t_last = t_pu0;
        n_last = n;
    }
    struct recr_meta_snap {
        llama_memory_recurrent *             recr = nullptr;
        uint32_t                             head = 0;
        uint32_t                             used = 0;
        uint32_t                             n    = 0;
        int32_t                              rs_z = -1;
        std::vector<uint32_t>                rs_idx;
        std::vector<llama_memory_recurrent::mem_cell> cells;
    } recr_snap;

    if ((prepare_cur || disallow_graph_alloc) && memory) {
        if (auto * r = dynamic_cast<llama_memory_recurrent *>(memory.get())) {
            recr_snap.recr = r;
        } else if (auto * h = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            recr_snap.recr = h->get_mem_recr();
        }
        if (recr_snap.recr) {
            recr_snap.head   = recr_snap.recr->head;
            recr_snap.used   = recr_snap.recr->used;
            recr_snap.n      = recr_snap.recr->n;
            recr_snap.rs_z   = recr_snap.recr->rs_z;
            recr_snap.rs_idx = recr_snap.recr->rs_idx;
            recr_snap.cells  = recr_snap.recr->cells;
        }
    }

    const bool mtp_tr = mtp_step_trace_enabled() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    const int64_t t_apply0 = mtp_tr ? ggml_time_us() : 0;
    const bool mctx_ok = !mctx || mctx->apply();
    FN_PROF_ADD("pu.mctx_apply", t_pu0);
    FN_PROF_T(t_pu1);
    if (!mctx_ok) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    if (mtp_tr) {
        mtp_trace.cur_mctx_apply_us += ggml_time_us() - t_apply0;
    }

    // small ubatches can use one of the extra graph slots, so that alternating shapes do not evict each other
    if (cparams.n_graph_slots > 1 && gf_slots.empty() && !graph_reuse_disable && !cparams.training &&
            !sched_child && ctx_children.empty() && !(moe_cache && moe_cache->borrow_active())) {
        const size_t max_nodes = this->graph_max_nodes();

        gf_slots.resize(cparams.n_graph_slots);

        for (auto & slot : gf_slots) {
            slot.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
            ggml_backend_sched_set_copy_callback(slot.sched.get(), sched_copy_experts, this);
            ggml_backend_sched_set_realloc_callback(slot.sched.get(), sched_graph_realloc, this);
            slot.res.reset(new llm_graph_result(max_nodes));
        }

        LLAMA_LOG_DEBUG("%s: graph slots = %zu (n_tokens <= %d)\n", __func__, gf_slots.size(), LLAMA_GRAPH_SLOT_N_TOKENS_MAX);
    }

    static const int slot_max_tokens = []() {
        const char * v = getenv("LLAMA_GRAPH_SLOT_MAX_TOKENS");
        const int n = v != nullptr ? atoi(v) : LLAMA_GRAPH_SLOT_N_TOKENS_MAX;
        return std::max(1, std::min(LLAMA_GRAPH_SLOT_N_TOKENS_MAX, n));
    }();
    const bool use_slot = !gf_slots.empty() && (int) ubatch.n_tokens <= slot_max_tokens;

    if (!gf_slots.empty()) {
        static const size_t keep_max = (getenv("LLAMA_GRAPH_SLOTS_KEEP_MIB") != nullptr ? (size_t) std::max(0, atoi(getenv("LLAMA_GRAPH_SLOTS_KEEP_MIB"))) : 256) * 1024ULL * 1024ULL;
        static const bool   gs_dbg   = getenv("LLAMA_GRAPH_SLOTS_DEBUG") != nullptr && atoi(getenv("LLAMA_GRAPH_SLOTS_DEBUG")) != 0;
        if (!use_slot) {
            if (!main_sched_held_large) {
                const size_t held_initial = gf_slots_compute_size();
                size_t held = held_initial;
                size_t n_trimmed = 0;
                if (held > keep_max) {
                    // Trim cold/LRU slots down to keep_max instead of dropping every cached
                    // decode graph (which forces rebuilds and [META_K3_SG]/[META_TP2_SG] re-captures).
                    static const bool protect_warm = getenv("LLAMA_GRAPH_SLOT_PROTECT") == nullptr || atoi(getenv("LLAMA_GRAPH_SLOT_PROTECT")) != 0;
                    bool synced = false;
                    while (held > keep_max) {
                        int cold_lru = -1;
                        int any_lru  = -1;
                        for (int i = 0; i < (int) gf_slots.size(); ++i) {
                            if (!gf_slots[i].valid || !gf_slots[i].sched) {
                                continue;
                            }
                            if (any_lru < 0 || gf_slots[i].last_use < gf_slots[any_lru].last_use) {
                                any_lru = i;
                            }
                            if (protect_warm && gf_slots[i].n_compute < 2) {
                                if (cold_lru < 0 || gf_slots[i].last_use < gf_slots[cold_lru].last_use) {
                                    cold_lru = i;
                                }
                            }
                        }
                        const int victim = cold_lru >= 0 ? cold_lru : any_lru;
                        if (victim < 0) {
                            break;
                        }
                        if (!synced) {
                            synchronize();
                            synced = true;
                        }
                        size_t victim_sz = 0;
                        for (const auto & backend : backend_ptrs) {
                            victim_sz += ggml_backend_sched_get_buffer_size(gf_slots[victim].sched.get(), backend);
                        }
                        gf_slots_recreate_one(gf_slots[victim]);
                        if (gf_slot_cur == victim) {
                            gf_slot_cur = -1;
                        }
                        held = held >= victim_sz ? held - victim_sz : 0;
                        ++n_trimmed;
                    }
                    if (n_trimmed > 0) {
                        held = gf_slots_compute_size();
                    }
                }
                gf_slots_kept = held > 0 && held <= keep_max;
                if (!gf_slots_kept && held > 0) {
                    gf_slots_release_compute(false);
                }
                if (gs_dbg) {
                    LLAMA_LOG_WARN("%s: graph slots hold %.1f MiB of compute buffers (trimmed %zu -> %.1f MiB), %s\n",
                            __func__, held_initial / 1024.0 / 1024.0, n_trimmed, held / 1024.0 / 1024.0,
                            gf_slots_kept ? "kept" : "released");
                }
            }
            main_sched_held_large = true;
        } else if (main_sched_held_large) {
            if (!gf_slots_kept) {
                gf_main_sched_recreate();
            }
            main_sched_held_large = false;
        }
    }

    llm_graph_result *   res  = nullptr;
    ggml_backend_sched_t sch  = nullptr;
    int                  slot = -1;
    bool                 hit  = false;

    const int64_t t_gfind0 = mtp_tr ? ggml_time_us() : 0;
    auto & gparams_reuse = graph_params_reuse(ubatch, mctx, gtype);
    struct gparams_reuse_guard {
        llm_graph_params & gp;
        ~gparams_reuse_guard() {
            gp.ubatch = {};
            gp.mctx   = nullptr;
        }
    } gparams_guard { gparams_reuse };

    if (use_slot) {
        if (!graph_reuse_disable) {
            if (gf_slot_cur >= 0 && gf_slot_cur < (int) gf_slots.size() && gf_slots[gf_slot_cur].valid &&
                    gf_slots[gf_slot_cur].res->can_reuse(gparams_reuse) &&
                    ggml_backend_sched_can_reuse(gf_slots[gf_slot_cur].sched.get())) {
                slot = gf_slot_cur;
                hit  = true;
            } else {
                for (int i = 0; i < (int) gf_slots.size(); ++i) {
                    if (i == gf_slot_cur || !gf_slots[i].valid) {
                        continue;
                    }

                    if (gf_slots[i].res->can_reuse(gparams_reuse) &&
                            ggml_backend_sched_can_reuse(gf_slots[i].sched.get())) {
                        slot = i;
                        hit  = true;
                        break;
                    }
                }
            }
        }

        if (slot < 0) {
            // take a free slot, otherwise evict the least recently used slot.
            // Prefer evicting stale slots (e.g. dead startup warmup or old n_kv buckets, age >= 64),
            // then cold one-shot slots (n_compute < 2, age >= 8) before evicting any active warm slot.
            static const bool protect_warm = getenv("LLAMA_GRAPH_SLOT_PROTECT") == nullptr || atoi(getenv("LLAMA_GRAPH_SLOT_PROTECT")) != 0;
            int free_slot = -1;
            int stale_lru = -1;
            int cold_lru  = -1;
            int any_lru   = 0;
            for (int i = 0; i < (int) gf_slots.size(); ++i) {
                if (!gf_slots[i].valid) {
                    free_slot = i;
                    break;
                }
                const uint64_t age = gf_slot_clock >= gf_slots[i].last_use ? (gf_slot_clock - gf_slots[i].last_use) : 0;
                if (gf_slots[i].last_use < gf_slots[any_lru].last_use) {
                    any_lru = i;
                }
                if (age >= 64) {
                    if (stale_lru < 0 || gf_slots[i].last_use < gf_slots[stale_lru].last_use) {
                        stale_lru = i;
                    }
                }
                if (protect_warm && gf_slots[i].n_compute < 2 && age >= 8) {
                    if (cold_lru < 0 || gf_slots[i].last_use < gf_slots[cold_lru].last_use) {
                        cold_lru = i;
                    }
                }
            }
            slot = free_slot >= 0 ? free_slot : (stale_lru >= 0 ? stale_lru : (cold_lru >= 0 ? cold_lru : any_lru));
        }

        gf_slots[slot].last_use = ++gf_slot_clock;

        res = gf_slots[slot].res.get();
        sch = gf_slots[slot].sched.get();
    } else {
        res = get_gf_res_prev();
        sch = sched.get();
    }

    gf_slot_cur = use_slot ? slot : -1;

    auto * gf = res->get_gf();

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    if (!use_slot) {
        hit = !graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams_reuse) && ggml_backend_sched_can_reuse(sch);
    }

    if (mtp_tr) {
        mtp_trace.cur_gfind_us += ggml_time_us() - t_gfind0;
        mtp_trace.cur_hit = hit;
    }

    {
        static const int gs_dbg_lvl = getenv("LLAMA_GRAPH_SLOTS_DEBUG") != nullptr ? atoi(getenv("LLAMA_GRAPH_SLOTS_DEBUG")) : 0;
        if (gs_dbg_lvl > 0 && (!hit || gs_dbg_lvl >= 2)) {
            LLAMA_LOG_WARN("%s: ctx %d %s slot %d, n_tokens %u, n_outputs %d, n_nodes %d\n", __func__,
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? 0 : 1, hit ? "hit" : "miss",
                    use_slot ? slot : -1, ubatch.n_tokens, (int) n_outputs,
                    hit ? ggml_graph_n_nodes(gf) : 0);
        }
    }

    const bool w6e_p = w6e_prof_enabled();
    int64_t w6e_t_build_us = 0;
    if (hit) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        const auto gparams = graph_params(res, ubatch, mctx, gtype, sch);
        const int64_t w6e_tb0 = w6e_p ? ggml_time_us() : 0;
        int64_t w6e_t_graph_us = 0;
        int64_t w6e_t_pre_us   = 0;
        int64_t w6e_t_alloc_us = 0;
        if (!use_slot) {
            gf_res_prev_active = nullptr;
        }
        res->reset();

        if (use_slot) {
            gf_slots[slot].valid     = false;
            gf_slots[slot].n_compute = 0;
        }

        ggml_backend_sched_reset(sch);
        ggml_backend_sched_set_eval_callback(sch, cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        FN_PROF_T(t_bg);
        const int64_t w6e_tg0 = (w6e_p || mtp_tr) ? ggml_time_us() : 0;
        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }
        FN_PROF_ADD("pu.build_graph", t_bg);
        if (w6e_p || mtp_tr) {
            const int64_t dt = ggml_time_us() - w6e_tg0;
            if (w6e_p)  { w6e_t_graph_us += dt; }
            if (mtp_tr) { mtp_trace.cur_gbuild_us += dt; }
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            gf_slot_cur = -1;
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        FN_PROF_T(t_al);
        auto preprocess_graph = [&](ggml_cgraph * g) {
            const int64_t w6e_tp0 = (w6e_p || mtp_tr) ? ggml_time_us() : 0;
            for (auto & backend : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                if (reg == nullptr) {
                    ggml_backend_meta_graph_preprocess(backend.get(), g);
                    continue;
                }
                auto * graph_preprocess_fn = (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess");
                if (graph_preprocess_fn) {
                    graph_preprocess_fn(dev, g);
                }
            }
            if (w6e_p || mtp_tr) {
                const int64_t dt = ggml_time_us() - w6e_tp0;
                if (w6e_p)  { w6e_t_pre_us += dt; }
                if (mtp_tr) { mtp_trace.cur_gbuild_us += dt; }
            }
        };
        preprocess_graph(gf);

        const int64_t w6e_ta0 = (w6e_p || mtp_tr) ? ggml_time_us() : 0;
        bool allocated = ggml_backend_sched_alloc_graph(sch, gf);
        if (w6e_p || mtp_tr) {
            const int64_t dt = ggml_time_us() - w6e_ta0;
            if (w6e_p)  { w6e_t_alloc_us += dt; }
            if (mtp_tr) { mtp_trace.cur_sched_alloc_us += dt; }
        }

        const auto rebuild = [&](ggml_backend_sched_t s, llm_graph_result * r) -> ggml_cgraph * {
            r->reset();
            ggml_backend_sched_reset(s);
            ggml_backend_sched_set_eval_callback(s, cparams.cb_eval, cparams.cb_eval_user_data);
            try {
                const int64_t w6e_trg0 = w6e_p ? ggml_time_us() : 0;
                ggml_cgraph * g = model.build_graph(graph_params(r, ubatch, mctx, gtype, s));
                if (w6e_p) {
                    w6e_t_graph_us += ggml_time_us() - w6e_trg0;
                }
                if (g) {
                    preprocess_graph(g);
                }
                return g;
            } catch (const std::exception & err) {
                LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
                return nullptr;
            }
        };

        auto alloc_timed = [&](ggml_backend_sched_t s, ggml_cgraph * g) -> bool {
            const int64_t w6e_tar0 = w6e_p ? ggml_time_us() : 0;
            const bool ok = ggml_backend_sched_alloc_graph(s, g);
            if (w6e_p) {
                w6e_t_alloc_us += ggml_time_us() - w6e_tar0;
            }
            return ok;
        };

        if (!allocated && use_slot) {
            bool freed_sibling = false;
            for (int i = 0; i < (int) gf_slots.size(); ++i) {
                if (i == slot || !gf_slots[i].valid) {
                    continue;
                }
                if (!freed_sibling) {
                    synchronize();
                }
                gf_slots_recreate_one(gf_slots[i]);
                freed_sibling = true;
            }
            if (freed_sibling) {
                LLAMA_LOG_WARN("%s: released sibling graph slots after alloc failure, retrying slot %d\n", __func__, slot);
                gf = rebuild(sch, res);
                allocated = gf != nullptr && alloc_timed(sch, gf);
            }

            if (!allocated) {
                LLAMA_LOG_WARN("%s: graph slot %d cannot hold this graph, using the main scheduler\n", __func__, slot);

                sch = sched.get();
                gf_slot_cur = -1;

                for (auto & r : gf_res_prev) {
                    if (r) {
                        r->reset();
                    }
                }
                gf_res_prev_active = nullptr;

                res = get_gf_res_prev();
                gf  = rebuild(sch, res);
                allocated = gf != nullptr && alloc_timed(sch, gf);
            }
        }

        if (!allocated && !gf_slots.empty() && !sched_child && ctx_children.empty()) {
            gf_slots_release_compute(true);
            gf_main_sched_recreate();
            main_sched_held_large = !use_slot;
            gf_slots_kept         = false;
            sch = sched.get();
            gf_slot_cur = -1;
            res = get_gf_res_prev();
            gf  = rebuild(sch, res);
            allocated = gf != nullptr && alloc_timed(sch, gf);
            if (allocated) {
                LLAMA_LOG_WARN("%s: allocated the graph after dropping every cached graph\n", __func__);
            }
        }

        if (!allocated) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            gf_slot_cur = -1;
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (use_slot && gf_slot_cur >= 0) {
            gf_slots[slot].valid = true;
        } else {
            gf_res_prev_active = res;
        }
        if (w6e_p) {
            w6e_t_build_us = ggml_time_us() - w6e_tb0;
            if (ubatch.n_tokens >= 256) {
                fprintf(stderr, "[W6E_BUILD] tok=%u graph=%.1f pre=%.1f alloc=%.1f tot=%.1f ms\n",
                        ubatch.n_tokens,
                        w6e_t_graph_us / 1000.0,
                        w6e_t_pre_us / 1000.0,
                        w6e_t_alloc_us / 1000.0,
                        w6e_t_build_us / 1000.0);
            }
        }
    }

    FN_PROF_ADD(hit ? "pu.sync(hit)" : "pu.build+alloc", t_pu1);
    FN_PROF_T(t_pu3);
    // set the input data for the input tensors
    const int64_t w6e_t0 = (w6e_p || mtp_tr) ? ggml_time_us() : 0;
    int64_t w6e_t_rsz_us = 0;
    int64_t w6e_t_set_us = 0;
    rs_z_prof w6e_rsz_prof;
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        // the previous graph may still read the device input or deferred host inputs (GGML_SCHED_DEFER_HOST_SYNC=1)
        bool synced = false;
        if (ubatch.has_embd() && cparams.embeddings_input_dev) {
            ggml_backend_sched_synchronize(sch);
            synced = true;
        } else if (!is_synced && ctx_needs_host_input_sync) {
            ggml_backend_sched_synchronize(sch);
            is_synced = true;
            synced = true;
        }
        const int64_t w6e_r0 = w6e_p ? ggml_time_us() : 0;
        if (ctx_has_recr_layers) {
            maybe_zero_rs_z(mctx, sch, model.hparams.n_layer(), synced, w6e_p ? &w6e_rsz_prof : nullptr);
        }
        const int64_t w6e_r1 = w6e_p ? ggml_time_us() : 0;
        res->set_inputs(&ubatch);
        if (w6e_p) {
            w6e_t_rsz_us = w6e_r1 - w6e_r0;
            w6e_t_set_us = ggml_time_us() - w6e_r1;
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }
    FN_PROF_ADD("pu.set_inputs", t_pu3);
    if (ubatch.n_tokens > 8) { FN_PROF_ADD("pu.set_inputs(T>8)", t_pu3); }
    FN_PROF_T(t_pu4);
        const int64_t w6e_t1 = (w6e_p || mtp_tr) ? ggml_time_us() : 0;
    if (mtp_tr) {
        mtp_trace.cur_set_inp_us += w6e_t1 - w6e_t0;
    }
    if (w6e_p && (w6e_t1 - w6e_t0) > 2000) {
        fprintf(stderr, "[W6E_INP] rsz=%.2f set_inp=%.2f async=%d fail_i=%zu fail_name=%s tot=%.2f ms\n",
                w6e_t_rsz_us / 1000.0,
                w6e_t_set_us / 1000.0,
                (int) w6e_rsz_prof.async,
                w6e_rsz_prof.fail_i,
                w6e_rsz_prof.fail_name ? w6e_rsz_prof.fail_name : "-",
                (w6e_t1 - w6e_t0) / 1000.0);
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    FN_PROF_ADD("pu.graph_compute", t_pu4);
    if (ubatch.n_tokens > 8) { FN_PROF_ADD("pu.graph_compute(T>8)", t_pu4); }
        const int64_t w6e_t2 = (w6e_p || mtp_tr) ? ggml_time_us() : 0;
    if (mtp_tr) {
        mtp_trace.cur_compute_us += w6e_t2 - w6e_t1;
        mtp_trace.cur_splits      = ggml_backend_sched_get_n_splits(sched_active());
    }
    if (w6e_p) {
        g_w6e_t_build_us = w6e_t_build_us;
        g_w6e_t_inp_us   = w6e_t1 - w6e_t0;
        g_w6e_t_comp_us  = w6e_t2 - w6e_t1;
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }
    if (use_slot && gf_slot_cur >= 0) {
        gf_slots[gf_slot_cur].n_compute++;
    }

    if (use_slot && gf_slot_cur >= 0) {
        gf_slots[gf_slot_cur].n_compute++;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.output ? model.output->ne[1] : (model.hparams.n_vocab_out_impl > 0 ? (int64_t) model.hparams.n_vocab_out_impl : (int64_t) model.vocab.n_tokens());

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    uint32_t max_out_id = 0;
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        const int32_t out_id = out_ids[i];
        output_ids[out_id] = i;
        if ((uint32_t) out_id + 1 > max_out_id) {
            max_out_id = (uint32_t) out_id + 1;
        }
    }
    output_ids_dirty_end = std::max(output_ids_dirty_end, max_out_id);

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_active(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_active(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_active(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = nextn_row_width();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        // Copy element-wise in the destination type rather than ggml_nbytes: a
        // packed I64 argmax on a sharded vocabulary reads back as I32 token ids.
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, n_elements*sizeof(T));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            const auto it = samplers.find(seq_id);
            if (it == samplers.end() || llama_sampler_chain_get_preselect_raw(it->second)) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

static int64_t decode_t_last_end = 0; // FN_PROF: the end of the last decode, for the time between two

int llama_context::decode(const llama_batch_ext & batch_inp) {
    return decode_impl(batch_inp, false);
}

int llama_context::decode_prepare(const llama_batch_ext & batch_inp) {
    GGML_ASSERT(!pending.active && "a prepared decode is waiting for its tokens (decode_commit)");
    return decode_impl(batch_inp, true);
}

int llama_context::decode_commit(const llama_token * tokens, size_t n_tokens) {
    GGML_ASSERT(pending.active && "no prepared decode (decode_prepare)");
    ggml_fn_prof_tag = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? 0 : 1;
    FN_PROF_T(t_c0);
    pending.active = false;

    const llama_ubatch & ubatch = pending.mctx->get_ubatch();
    GGML_ASSERT(n_tokens == ubatch.n_tokens && ubatch.token != nullptr);
    for (size_t i = 0; i < n_tokens; ++i) {
        ubatch.token[i] = tokens[i];
    }
    pending.mctx->reapply_tokens();

    // the inputs hashed or gathered from the ids, to the device, and the graph released
    std::vector<ggml_tensor *> tensors;
    pending.res->set_token_inputs(&ubatch, tensors);
    for (ggml_tensor * t : tensors) {
        if (!ggml_backend_sched_copy_input(pending.sch, t)) {
            LLAMA_LOG_WARN("%s: the token input %s is not an input of the computed graph\n", __func__, t->name);
        }
    }
    is_synced = false;
    ggml_backend_sched_fire(pending.sch);
    FN_PROF_ADD("decode.commit", t_c0);

    decode_extract(pending.res, ubatch, pending.n_outputs_all, pending.n_outputs_prev, pending.n_tokens_prev, pending.t_d0, t_c0);
    // the ubatch is done (the memory's bookkeeping of a consumed ubatch, e.g. the indexer's re-pooled blocks)
    const bool more = pending.mctx->next();
    GGML_ASSERT(!more);
    decode_finish(pending.n_outputs_all, pending.t_d0);
    pending.mctx.reset();
    pending.res = nullptr;
    pending.sch = nullptr;

    return 0;
}

int llama_context::decode_impl(const llama_batch_ext & batch_inp, bool prepare) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        GGML_ASSERT(!prepare);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    ggml_fn_prof_tag = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? 0 : 1;
    FN_PROF_T(t_d0);
    fn_prof_t_window[ggml_fn_prof_tag] = t_d0;
    fn_prof_n_window[ggml_fn_prof_tag] = (int) batch_inp.tokens.size();
    if (decode_t_last_end != 0) { FN_PROF_ADD("decode.between", decode_t_last_end); }
    if (decode_t_last_end != 0 && batch_inp.tokens.size() > 8) { FN_PROF_ADD("decode.between(T>8)", decode_t_last_end); }
    const int64_t n_vocab = model.output ? model.output->ne[1] : (hparams.n_vocab_out_impl > 0 ? (int64_t) hparams.n_vocab_out_impl : (int64_t) vocab.n_tokens());

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    const bool mtp_tr = mtp_step_trace_enabled() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    mtp_trace.cur_active = mtp_tr;
    mtp_trace.cur_t_dec0 = mtp_tr ? ggml_time_us() : 0;
    mtp_trace.cur_t_ba0  = 0;
    mtp_trace.cur_t_ba1  = 0;
    mtp_trace.cur_t_mi0  = 0;
    mtp_trace.cur_t_mi1  = 0;
    mtp_trace.cur_n_tokens_all = 0;
    if (mtp_tr) {
        mtp_trace.cur_mctx_apply_us  = 0;
        mtp_trace.cur_gfind_us       = 0;
        mtp_trace.cur_gbuild_us      = 0;
        mtp_trace.cur_sched_alloc_us = 0;
        mtp_trace.cur_set_inp_us     = 0;
        mtp_trace.cur_compute_us     = 0;
        mtp_trace.cur_out_us         = 0;
        mtp_trace.cur_splits         = 0;
        mtp_trace.cur_hit            = false;
    }

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    mtp_trace.cur_t_ba0 = mtp_tr ? ggml_time_us() : 0;
    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }
    mtp_trace.cur_t_ba1 = mtp_tr ? ggml_time_us() : 0;

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    mtp_trace.cur_n_tokens_all = n_tokens_all;
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers && (n_outputs_all > cparams.n_outputs_max_per_seq || cparams.n_outputs_max_per_seq == 0)) {
        int32_t seq_output_count[LLAMA_MAX_SEQ];
        GGML_ASSERT(n_seq_max <= LLAMA_MAX_SEQ);
        std::fill_n(seq_output_count, n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();
    if (!tp_topk.counts.empty()) {
        std::fill(tp_topk.counts.begin(), tp_topk.counts.end(), 0u);
    }

    FN_PROF_ADD("decode.balloc", t_d0);
    FN_PROF_T(t_d1);
    sched_reserve();

    mtp_trace.cur_t_mi0 = mtp_tr ? ggml_time_us() : 0;
    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);
    FN_PROF_ADD("decode.reserve+memupd", t_d1);
    FN_PROF_T(t_d2);

    llama_memory_context_ptr mctx;

    // temporary switch: a short prompt in ubatches of a decode window's size, LLAMA_UBATCH_SMALL=<n> (0 = off), for prompts
    // of up to LLAMA_UBATCH_SMALL_MAX tokens. A prompt of 19 tokens took 1.1-1.6 s as one ubatch: a graph of its own,
    // every cold expert it routes to streamed to the devices, the batched kernels; the windows take ~40 ms each
    static const uint32_t ub_small     = getenv("LLAMA_UBATCH_SMALL") != nullptr ? (uint32_t) std::max(0, atoi(getenv("LLAMA_UBATCH_SMALL"))) : 8;
    static const uint32_t ub_small_max = getenv("LLAMA_UBATCH_SMALL_MAX") != nullptr ? (uint32_t) std::max(0, atoi(getenv("LLAMA_UBATCH_SMALL_MAX"))) : 256;
    // the trailing n_rs_seq + 1 tokens of a sequence stay in one ubatch (split_equal), so a ubatch needs more than that many
    const uint32_t ub_small_eff = std::max(ub_small, cparams.n_rs_seq > 0 ? cparams.n_rs_seq + 2 : 0u);
    const uint32_t n_ubatch_eff = ub_small > 0 && n_tokens_all > ub_small_eff && n_tokens_all <= ub_small_max && ub_small_eff < cparams.n_ubatch ?
        ub_small_eff : cparams.n_ubatch;

    // the draft chain: the last n_chain rows each in a ubatch of their own (llama_set_draft_chain, this decode only)
    const uint32_t n_chain = draft_chain.tok[0] != nullptr && !prepare && draft_chain.n > 0 && (uint32_t) draft_chain.n < n_tokens_all ? draft_chain.n : 0;
    draft_chain.n = 0;
    balloc->set_n_chain(n_chain);

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch_eff, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    FN_PROF_ADD("decode.init_batch", t_d2);

    if (prepare) {
        // a prepared decode must be held by a gate on the device: a window the backend captures. The backend
        // captures the second compute of a graph (the first one runs as submitted), so the graph of this batch has
        // to be one of the kept graphs (the slots) computed at least twice: then its launch is gated, or the graph
        // is rebuilt into a shape the backend knows and captures at once. Otherwise the caller decodes the batch
        // with llama_process, which is what makes the shape known
        const auto & ubatch = mctx->get_ubatch();
        uint32_t n_outputs_ub = 0;
        for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
            n_outputs_ub += (uint32_t) (ubatch.output[i] != 0 || n_outputs_all == n_tokens_all);
        }
        n_outputs = n_outputs_ub;
        bool gated = false;
        if (!graph_reuse_disable && !gf_slots.empty() && (int) ubatch.n_tokens <= LLAMA_GRAPH_SLOT_N_TOKENS_MAX) {
            for (const auto & slot : gf_slots) {
                if (slot.valid && slot.n_compute >= 2 &&
                        slot.res->allow_reuse(graph_params(slot.res.get(), ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type), slot.sched.get()))) {
                    gated = true;
                    break;
                }
            }
        }
        if (!gated) {
            LLAMA_LOG_DEBUG("%s: no gated window for a decode of %u tokens yet: decode it with llama_process\n", __func__, ubatch.n_tokens);
            return 3;
        }
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };
    mtp_trace.cur_t_mi1 = mtp_tr ? ggml_time_us() : 0;

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    // decode_finish records the reader event (a launched-ahead decode finishes in llama_decode_commit)
    inject_src_cur     = inject_src;
    inject_backend_cur = inject_backend;
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    // when state_src == this (self-chained MTP on a single backend stream), reads and writes are already ordered on-stream
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src && state_src != this) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_backend == nullptr && state_src->h_nextn_dev != nullptr && state_src->h_nextn_dev->buffer != nullptr) {
            // distinct Meta() device instances (e.g. target vs MTP model) can share the same underlying devices
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(state_src->h_nextn_dev->buffer);
            for (const auto & backend : backends) {
                if (ggml_backend_supports_buft(backend.get(), buft)) {
                    state_backend = backend.get();
                    break;
                }
            }
        }
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }
    // decode_finish records the h_nextn events (a launched-ahead decode finishes in llama_decode_commit)
    write_h_nextn_cur = write_h_nextn;
    state_src_cur     = state_src;
    state_backend_cur = state_backend;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;

            // the prompt of a sequence is read once a ubatch of it outputs: its end is no longer a cut for what follows
            if (n_outputs_new > 0 && !prompt_end.empty()) {
                for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
                    prompt_end.erase(ubatch.seq_id_unq[i]);
                }
            }
        }

        ggml_status status;

        // a chain ubatch reads the chain tensors, the ubatch before one writes them (ping-ponged across slots 0/1)
        draft_chain.cur_in  = n_chain > 0 && n_tokens_prev >= (int64_t) (n_tokens_all - n_chain);
        draft_chain.cur_out = n_chain > 0 && n_tokens_prev + ubatch.n_tokens >= n_tokens_all - n_chain && n_tokens_prev + ubatch.n_tokens < n_tokens_all;
        if (draft_chain.cur_in) {
            GGML_ASSERT(ubatch.n_tokens == 1 && "a chain row is a ubatch of its own");
            const int chain_step = (int) (n_tokens_prev - (n_tokens_all - n_chain));
            draft_chain.cur_in_idx  = chain_step & 1;
            draft_chain.cur_out_idx = (chain_step + 1) & 1;
        } else {
            draft_chain.cur_in_idx  = 0;
            draft_chain.cur_out_idx = 0;
        }
        if (draft_chain.cur_out && n_outputs != 1) {
            LLAMA_LOG_ERROR("%s: the ubatch before a chain row must have one output, it has %d\n", __func__, (int) n_outputs);
            draft_chain.cur_in      = false;
            draft_chain.cur_out     = false;
            draft_chain.cur_in_idx  = 0;
            draft_chain.cur_out_idx = 0;
            return -1;
        }

        // A prompt-sized ubatch without outputs, in a batch that outputs (in a later ubatch), is built with one output row
        // anyway (the last row, read by nothing), so that it has the topology of the ubatch that outputs: the large graphs
        // share the main scheduler, which keeps one graph (gf_res_prev_active), and a batch of -b 2048 at -ub 1024
        // alternated 0 and 1 outputs, so every prompt ubatch rebuilt and reallocated its graph (33 ms of the ~780 ms of a
        // 1024-token ubatch, 48 of 48 misses). The extra row costs the output head on one row (~0.8 ms); a batch without
        // outputs (the head of a long prompt) keeps its graph of none. Not with backend samplers (they would sample the
        // row), not for a draft graph, nor when the prompt skip applies (it needs a ubatch without outputs).
        // LLAMA_PROMPT_OUT_PAD=0: as before.
        const int32_t n_outputs_real = n_outputs;
        {
            static const bool out_pad = getenv("LLAMA_PROMPT_OUT_PAD") == nullptr || atoi(getenv("LLAMA_PROMPT_OUT_PAD")) != 0;
            const llm_graph_type gtype_cur = ctx_type_to_graph_type(cparams.ctx_type);
            if (out_pad && n_outputs_real == 0 && n_outputs_all > 0 && !prepare && n_chain == 0 && memory &&
                    !cparams.embeddings && gtype_cur == LLM_GRAPH_TYPE_DEFAULT &&
                    (int) ubatch.n_tokens > LLAMA_GRAPH_SLOT_N_TOKENS_MAX && sampling.samplers.empty() &&
                    !prompt_skip_for(ubatch, 0, gtype_cur)) {
                n_outputs = 1;
            }
        }

        FN_PROF_T(t_d4);
        declined_no_window = false;
        prepare_cur        = prepare;
        if (prepare) {
            ggml_backend_sched_set_deferred_inputs(sched.get(), true);
            for (auto & slot : gf_slots) {
                ggml_backend_sched_set_deferred_inputs(slot.sched.get(), true);
            }
        }
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        prepare_cur             = false;
        draft_chain.cur_in      = false;
        draft_chain.cur_out     = false;
        draft_chain.cur_in_idx  = 0;
        draft_chain.cur_out_idx = 0;
        if (prepare) {
            ggml_backend_sched_set_deferred_inputs(sched.get(), false);
            for (auto & slot : gf_slots) {
                ggml_backend_sched_set_deferred_inputs(slot.sched.get(), false);
            }
        }
        FN_PROF_ADD("decode.process_ubatch", t_d4);
        // the outputs that are read (a padded ubatch has none)
        n_outputs = n_outputs_real;

        if (!res) {
            if (declined_no_window) {
                declined_no_window = false;
                return prepare ? 3 : 2;
            }
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        if (prepare) {
            if (!ggml_backend_sched_gate_pending(sched_active())) {
                // no gate held the graph: it computed with the placeholders (the check above should not let this
                // happen). Its rows are taken out of the memory as far as it can
                LLAMA_LOG_ERROR("%s: the backend did not hold the prepared decode (no gated window)\n", __func__);
                ggml_backend_sched_synchronize(sched_active());
                if (!memory->seq_rm(ubatch.seq_id[0][0], ubatch.pos[0], -1)) {
                    LLAMA_LOG_ERROR("%s: the rows of the decode could not be removed from the memory\n", __func__);
                    return -3;
                }
                return 3;
            }
            // the graph waits for its tokens on the device: the outputs are extracted at the commit
            pending.active         = true;
            pending.res            = const_cast<llm_graph_result *>(res);
            pending.sch            = sched_active();
            pending.n_outputs_all  = n_outputs_all;
            pending.n_outputs_prev = n_outputs_prev;
            pending.n_tokens_prev  = n_tokens_prev;
            pending.t_d0           = t_d0;
            GGML_ASSERT(n_tokens_all == ubatch.n_tokens && "a prepared decode is one ubatch");
            pending.mctx = std::move(mctx);
            return 0;
        }

        decode_extract(res, ubatch, n_outputs_all, n_outputs_prev, n_tokens_prev, t_d0, t_d4);
    } while (mctx->next());

    decode_finish(n_outputs_all, t_d0);

    return 0;
}

void llama_context::decode_extract(const llm_graph_result * res, const llama_ubatch & ubatch, uint32_t n_outputs_all, int64_t & n_outputs_prev, int64_t & n_tokens_prev, int64_t t_d0, int64_t t_d4) {
    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;
    const int64_t n_vocab = vocab.n_tokens();
    const bool has_samplers = !sampling.samplers.empty();
    FN_PROF_T(t_d5);
    {
        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;
        FN_PROF_T(t_x0);

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits (defer TP=2 GPU top-k until after t_h_nextn async D2H is queued)
        const int64_t t_out0 = mtp_trace.cur_active ? ggml_time_us() : 0;
        const int64_t w6e_dh0 = w6e_prof_enabled() ? ggml_time_us() : 0;
        bool did_tp_topk_prof = false;
        const bool fast_all_sampled = sampling.samplers.size() == 1 &&
            sampling.samplers.begin()->first == 0 &&
            ubatch.n_seqs_unq == 1 &&
            ubatch.seq_id_unq[0] == 0;
        const bool want_raw_logits = !fast_all_sampled && logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers);
        ggml_backend_t backend_logits = want_raw_logits ? ggml_backend_sched_get_tensor_backend(sched_active(), t_logits) : nullptr;
        const bool try_tp_topk = want_raw_logits && backend_logits != nullptr && sampling.samplers.empty() &&
            tp_topk_active() && t_logits->buffer != nullptr;
        if (want_raw_logits && !try_tp_topk) {
            GGML_ASSERT(backend_logits != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                const int64_t n_vocab_t = t_logits->ne[0];
                if (n_vocab_t == n_vocab) {
                    ggml_backend_tensor_get_async(backend_logits, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                } else {
                    // a draft head of a reduced vocabulary (see llama_model_draft_logits_reduced): its rows at the
                    // stride of the full vocabulary, the columns past it -inf
                    GGML_ASSERT(n_vocab_t < n_vocab && ggml_is_contiguous(t_logits));
                    for (int64_t i = 0; i < n_outputs; ++i) {
                        ggml_backend_tensor_get_async(backend_logits, t_logits, logits_out + i*n_vocab, i*n_vocab_t*sizeof(float), n_vocab_t*sizeof(float));
                        std::fill(logits_out + i*n_vocab + n_vocab_t, logits_out + (i + 1)*n_vocab, -INFINITY);
                    }
                }
            }
        }
        const int64_t w6e_dl_pre = w6e_prof_enabled() ? ggml_time_us() : 0;

        FN_PROF_ADD("extract.logits", t_x0);
        FN_PROF_T(t_x1);
        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_active(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        FN_PROF_ADD("extract.embd", t_x1);
        FN_PROF_T(t_x2);
        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);
        FN_PROF_ADD("extract.layer_inputs", t_x2);
        FN_PROF_T(t_x3);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn_cur) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_active(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = nextn_row_width();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        const int64_t w6e_dh1 = w6e_prof_enabled() ? ggml_time_us() : 0;
        if (try_tp_topk) {
            GGML_ASSERT(logits.data != nullptr);
            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
            GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);

            bool did_tp_topk = false;
            const int32_t k_use = std::min<int32_t>(std::min<int32_t>(tp_topk_k_effective(), 64), (int32_t) n_vocab);
            if (k_use > 0) {
                const size_t need_rows = (size_t) n_outputs_all;
                if (tp_topk.k_cap < k_use || tp_topk.counts.size() < need_rows) {
                    const int32_t new_cap = std::max(tp_topk.k_cap, k_use);
                    if (new_cap != tp_topk.k_cap && !tp_topk.ids.empty() && n_outputs_prev > 0) {
                        std::vector<llama_token> new_ids(need_rows * (size_t) new_cap);
                        std::vector<float>       new_vals(need_rows * (size_t) new_cap);
                        for (int64_t r = 0; r < n_outputs_prev; ++r) {
                            std::memcpy(new_ids.data()  + (size_t) r * new_cap, tp_topk.ids.data()  + (size_t) r * tp_topk.k_cap, (size_t) tp_topk.k_cap * sizeof(llama_token));
                            std::memcpy(new_vals.data() + (size_t) r * new_cap, tp_topk.vals.data() + (size_t) r * tp_topk.k_cap, (size_t) tp_topk.k_cap * sizeof(float));
                        }
                        tp_topk.ids.swap(new_ids);
                        tp_topk.vals.swap(new_vals);
                    } else {
                        tp_topk.ids.resize(need_rows * (size_t) new_cap);
                        tp_topk.vals.resize(need_rows * (size_t) new_cap);
                    }
                    tp_topk.k_cap = new_cap;
                    tp_topk.counts.resize(need_rows, 0);
                }

                const int32_t row_stride = tp_topk.k_cap;
                llama_token * ids_base  = tp_topk.ids.data()  + (size_t) n_outputs_prev * row_stride;
                float *       vals_base = tp_topk.vals.data() + (size_t) n_outputs_prev * row_stride;
                std::vector<int32_t> tmp_ids;
                std::vector<float>   tmp_vals;
                int32_t * dst_ids  = (row_stride == k_use) ? ids_base  : (tmp_ids.resize((size_t) n_outputs * k_use),  tmp_ids.data());
                float *   dst_vals = (row_stride == k_use) ? vals_base : (tmp_vals.resize((size_t) n_outputs * k_use), tmp_vals.data());

                bool got_topk = ggml_backend_meta_get_logits_topk(backend_logits, t_logits, n_outputs, k_use, dst_ids, dst_vals, tp_topk.min_p_floor);
                const bool from_meta = got_topk;
                if (!got_topk && t_logits->type == GGML_TYPE_F32 &&
                        t_logits->ne[0] >= k_use && t_logits->ne[1] >= (int64_t) n_outputs &&
                        t_logits->ne[2] == 1 && t_logits->ne[3] == 1) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(backend_logits);
                    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    if (reg != nullptr && reg != cuda_topk_reg) {
                        cuda_topk_launch_pinned = (cuda_topk_launch_pinned_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_topk_f32_launch_pinned");
                        cuda_topk_read          = (cuda_topk_read_fn_t)          ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_topk_f32_read");
                        cuda_topk_reg           = reg;
                    }
                    auto launch_pinned = reg != nullptr ? cuda_topk_launch_pinned : nullptr;
                    auto read_fn       = reg != nullptr ? cuda_topk_read          : nullptr;
                    if (launch_pinned != nullptr && read_fn != nullptr &&
                            launch_pinned(backend_logits, t_logits, n_outputs, k_use, 0)) {
                        ggml_backend_synchronize(backend_logits);
                        int32_t nan_stack[64];
                        std::vector<int32_t> nan_heap;
                        int32_t * nan_ptr = n_outputs <= 64 ? nan_stack : (nan_heap.resize(n_outputs), nan_heap.data());
                        std::fill_n(nan_ptr, n_outputs, 0);
                        if (read_fn(backend_logits, n_outputs, k_use, dst_ids, dst_vals, nan_ptr)) {
                            bool any_nan = false;
                            for (uint32_t r = 0; r < n_outputs; ++r) {
                                if (nan_ptr[r] != 0) {
                                    any_nan = true;
                                    break;
                                }
                            }
                            got_topk = !any_nan;
                        }
                    }
                }
                if (got_topk) {
                    bool all_ok = true;
                    if (!from_meta && tp_topk.min_p_floor > 0.0f && k_use < (int32_t) n_vocab) {
                        const float log_min_p = logf(tp_topk.min_p_floor);
                        for (uint32_t r = 0; r < n_outputs; ++r) {
                            const float * rv = dst_vals + (size_t) r * k_use;
                            if (!std::isfinite(rv[0]) || rv[k_use - 1] >= rv[0] + log_min_p) {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if (all_ok) {
                        if (row_stride != k_use) {
                            for (uint32_t r = 0; r < n_outputs; ++r) {
                                std::memcpy(ids_base  + (size_t) r * row_stride, dst_ids  + (size_t) r * k_use, (size_t) k_use * sizeof(int32_t));
                                std::memcpy(vals_base + (size_t) r * row_stride, dst_vals + (size_t) r * k_use, (size_t) k_use * sizeof(float));
                            }
                        }
                        for (uint32_t r = 0; r < n_outputs; ++r) {
                            tp_topk.counts[(size_t) n_outputs_prev + r] = (uint32_t) k_use;
                        }
                        did_tp_topk = true;
                        did_tp_topk_prof = true;
                    }
                }
            }
            if (!did_tp_topk) {
                if (w6e_prof_enabled()) {
                    static int n_fb = 0;
                    if (n_fb++ < 20) {
                        LLAMA_LOG_WARN("[W6E_PROF] tp_topk FALLBACK ctx_type=%d n_out=%u k=%d\n", (int) cparams.ctx_type, n_outputs, k_use);
                    }
                }
                float * logits_out = logits.data + n_outputs_prev*n_vocab;
                ggml_backend_tensor_get_async(backend_logits, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }
        const int64_t w6e_dl_end = w6e_prof_enabled() ? ggml_time_us() : 0;
        if (w6e_prof_enabled() && ubatch.n_tokens <= 8) {
            static std::atomic<int> w6e_prof_n{0};
            const int n_seen = w6e_prof_n.fetch_add(1, std::memory_order_relaxed);
            if (n_seen < 40) {
                const double inp_ms    = g_w6e_t_inp_us / 1000.0;
                const double comp_ms   = g_w6e_t_comp_us / 1000.0;
                const double h_ms      = (w6e_dh1 - w6e_dl_pre) / 1000.0;
                const double logits_ms = ((w6e_dl_pre - w6e_dh0) + (w6e_dl_end - w6e_dh1)) / 1000.0;
                const double tot_ms    = (w6e_dl_end - t_d0) / 1000.0;
                const double proc_ms   = (t_d4 - t_d0) / 1000.0;
                fprintf(stderr, "[W6E_PROF] tok=%u out=%u try_topk=%d did_topk=%d active=%d nv=%lld inp=%.2f comp=%.2f proc=%.2f h=%.2f logits=%.2f tot=%.2f ms\n",
                        ubatch.n_tokens, n_outputs, (int) try_tp_topk, (int) did_tp_topk_prof, (int) tp_topk_active(),
                        (long long) n_vocab, inp_ms, comp_ms, proc_ms, h_ms, logits_ms, tot_ms);
            }
        } else if (w6e_prof_enabled() && ubatch.n_tokens >= 256) {
            const double build_ms = g_w6e_t_build_us / 1000.0;
            const double inp_ms   = g_w6e_t_inp_us / 1000.0;
            const double comp_ms  = g_w6e_t_comp_us / 1000.0;
            const double tot_ms   = (w6e_dl_end - t_d0) / 1000.0;
            fprintf(stderr, "[W6E_PREFILL] tok=%u build=%.2f inp=%.2f comp=%.2f tot=%.2f ms\n",
                    ubatch.n_tokens, build_ms, inp_ms, comp_ms, tot_ms);
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        FN_PROF_ADD("extract.h_nextn", t_x3);
        if (ubatch.n_tokens > 8) { FN_PROF_ADD("extract.h_nextn(T>8)", t_x3); }
        FN_PROF_T(t_x4);
        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            ggml_backend_sched_t sch = sched_active();
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sch);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sch, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sch, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sch, &sampling.candidates_count);
        }
        if (mtp_trace.cur_active) {
            mtp_trace.cur_out_us += ggml_time_us() - t_out0;
        }

        FN_PROF_ADD("extract.sampled", t_x4);
        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        FN_PROF_ADD("decode.extract", t_d5);
        if (g_fn_prof.on && ggml_fn_prof_tag == 0 && ubatch.n_tokens == 3 && ggml_fn_probe_ns[2] > t_d4 && ggml_fn_probe_ns[0] > ggml_fn_probe_ns[2] &&
            ggml_fn_probe_ns[1] > ggml_fn_probe_ns[0]) {
            // temporary (GGML_CUDA_FN_PROBE=1): where a decode window's wall time goes around the device's own
            g_fn_prof.add("probe.decode_start..launch",   ggml_fn_probe_ns[2] - t_d0);
            g_fn_prof.add("probe.launch..gpu_start",      ggml_fn_probe_ns[0] - ggml_fn_probe_ns[2]);
            g_fn_prof.add("probe.launch_call",            ggml_fn_probe_ns[3] - ggml_fn_probe_ns[2]);
            g_fn_prof.add("probe.gpu_start..gpu_end",     ggml_fn_probe_ns[1] - ggml_fn_probe_ns[0]);
            g_fn_prof.add("probe.gpu_end..extract_end",   fn_prof_now() - ggml_fn_probe_ns[1]);
        }
    }
    GGML_UNUSED(hparams);
}

void llama_context::decode_finish(uint32_t n_outputs_all, int64_t t_d0) {
    FN_PROF_T(t_d6);

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn_cur && cparams.ctx_state_src != this) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
        write_h_nextn_cur = false;
    }
    if (state_src_cur && state_src_cur != this) {
        if (state_backend_cur) {
            ggml_backend_event_record(state_src_cur->ev_h_nextn_read.get(), state_backend_cur);
            state_src_cur->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
        state_src_cur     = nullptr;
        state_backend_cur = nullptr;
    }
    if (inject_src_cur) {
        if (inject_backend_cur) {
            ggml_backend_event_record(inject_src_cur->ev_layer_inp_read.get(), inject_backend_cur);
            inject_src_cur->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
        inject_src_cur     = nullptr;
        inject_backend_cur = nullptr;
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        uint32_t max_out_id = 0;
        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if ((uint32_t) out_id + 1 > max_out_id) {
                max_out_id = (uint32_t) out_id + 1;
            }
            if (out_id != i) {
                sorted_output = false;
            }
        }
        output_ids_dirty_end = std::max(output_ids_dirty_end, max_out_id);

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            if (output_ids_dirty_end > 0) {
                const size_t n_clr = std::min<size_t>(output_ids_dirty_end, output_ids.size());
                std::fill_n(output_ids.begin(), n_clr, -1);
                output_ids_dirty_end = 0;
            }

            for (uint32_t i = 0; i < n_outputs; ++i) {
                const int32_t out_id = out_ids[i];
                output_ids[out_id] = i;
                output_ids_dirty_end = std::max(output_ids_dirty_end, (uint32_t) out_id + 1);
            }
        }
    }

    if (mtp_trace.cur_active) {
        const int64_t t_dec1   = ggml_time_us();
        const int64_t tot_us   = t_dec1 - mtp_trace.cur_t_dec0;
        const int64_t ba_us    = mtp_trace.cur_t_ba1 - mtp_trace.cur_t_ba0;
        const int64_t pre_us   = mtp_trace.cur_t_mi0 > mtp_trace.cur_t_ba1 ? (mtp_trace.cur_t_mi0 - mtp_trace.cur_t_ba1) : 0;
        const int64_t mi_us    = (mtp_trace.cur_t_mi1 - mtp_trace.cur_t_mi0) + mtp_trace.cur_mctx_apply_us;
        const int64_t known_us = ba_us + pre_us + mi_us + mtp_trace.cur_gfind_us + mtp_trace.cur_gbuild_us +
                                 mtp_trace.cur_sched_alloc_us + mtp_trace.cur_set_inp_us + mtp_trace.cur_compute_us +
                                 mtp_trace.cur_out_us;
        const int64_t post_us  = tot_us > known_us ? (tot_us - known_us) : 0;

        mtp_trace.calls++;
        if (mtp_trace.cur_hit) {
            mtp_trace.hits++;
        } else {
            mtp_trace.misses++;
        }
        if (mtp_trace.cur_n_tokens_all == 1) {
            mtp_trace.tok1_calls++;
            mtp_trace.sum_tok1_tot_us  += tot_us;
            mtp_trace.sum_tok1_comp_us += mtp_trace.cur_compute_us;
            mtp_trace.sum_tok1_post_us += post_us;
        }
        mtp_trace.sum_splits         += (uint64_t) std::max<int32_t>(0, mtp_trace.cur_splits);
        mtp_trace.sum_balloc_us      += ba_us;
        mtp_trace.sum_pre_us         += pre_us;
        mtp_trace.sum_mem_init_us    += mi_us;
        mtp_trace.sum_gfind_us       += mtp_trace.cur_gfind_us;
        mtp_trace.sum_gbuild_us      += mtp_trace.cur_gbuild_us;
        mtp_trace.sum_sched_alloc_us += mtp_trace.cur_sched_alloc_us;
        mtp_trace.sum_set_inp_us     += mtp_trace.cur_set_inp_us;
        mtp_trace.sum_compute_us     += mtp_trace.cur_compute_us;
        mtp_trace.sum_out_us         += mtp_trace.cur_out_us;
        mtp_trace.sum_post_us        += post_us;
        mtp_trace.sum_tot_us         += tot_us;

        if ((mtp_trace.calls % 100) == 0) {
            const double inv = 1.0 / (double) mtp_trace.calls;
            const double hit_pct = 100.0 * (double) mtp_trace.hits * inv;
            const double tok1_inv = mtp_trace.tok1_calls > 0 ? (1.0 / (double) mtp_trace.tok1_calls) : 0.0;
            fprintf(stderr,
                    "[MTP_STEP_TRACE] calls=%llu hits=%llu/%llu(%.1f%%) tok1=%llu splits=%.2f "
                    "| balloc=%.1f pre=%.1f mem_init=%.1f gfind=%.1f gbuild=%.1f sched_alloc=%.1f set_inp=%.1f compute=%.1f out=%.1f post=%.1f tot=%.1f us (tok1: comp=%.1f post=%.1f tot=%.1f us)\n",
                    (unsigned long long) mtp_trace.calls,
                    (unsigned long long) mtp_trace.hits,
                    (unsigned long long) mtp_trace.calls,
                    hit_pct,
                    (unsigned long long) mtp_trace.tok1_calls,
                    (double) mtp_trace.sum_splits * inv,
                    (double) mtp_trace.sum_balloc_us * inv,
                    (double) mtp_trace.sum_pre_us * inv,
                    (double) mtp_trace.sum_mem_init_us * inv,
                    (double) mtp_trace.sum_gfind_us * inv,
                    (double) mtp_trace.sum_gbuild_us * inv,
                    (double) mtp_trace.sum_sched_alloc_us * inv,
                    (double) mtp_trace.sum_set_inp_us * inv,
                    (double) mtp_trace.sum_compute_us * inv,
                    (double) mtp_trace.sum_out_us * inv,
                    (double) mtp_trace.sum_post_us * inv,
                    (double) mtp_trace.sum_tot_us * inv,
                    (double) mtp_trace.sum_tok1_comp_us * tok1_inv,
                    (double) mtp_trace.sum_tok1_post_us * tok1_inv,
                    (double) mtp_trace.sum_tok1_tot_us * tok1_inv);
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();
    FN_PROF_ADD("decode.tail", t_d6);
    FN_PROF_ADD("decode.total", t_d0);
    if (fn_prof_n_window[ggml_fn_prof_tag] > 8) { FN_PROF_ADD("decode.total(T>8)", t_d0); }
    decode_t_last_end = g_fn_prof.on ? fn_prof_now() : 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = model.output ? (uint32_t) model.output->ne[1] : (hparams.n_vocab_out_impl > 0 ? hparams.n_vocab_out_impl : (uint32_t) vocab.n_tokens());
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = nextn_row_width();
    const bool partial_end  = cparams.layer_end >= 0 && cparams.layer_end < (int32_t) hparams.n_layer();

    bool has_logits     = !partial_end && (!cparams.embeddings || graph_has_logits);
    bool has_embd       = !partial_end && cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn && !cparams.embeddings_nextn_dev;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    // pipelined prefill (server-prefill-peer): the unmasked nextn rows are double-buffered (llama_hc_input::nextn_slot),
    // and a head or peer reserves them at creation, so no pinned reallocation happens on the first ubatch of a prompt
    {
        // the async drafter catch-up (common_speculative_process_async) reads the previous batch's rows from the other slot;
        // evaluate want_double & n_slots per call (not static!) because cparams.embeddings_nextn is toggled after init
        static const bool    catchup_env  = getenv("LLAMA_SPEC_CATCHUP_ASYNC") == nullptr || atoi(getenv("LLAMA_SPEC_CATCHUP_ASYNC")) != 0;
        static const bool    has_peer_env = getenv("LLAMA_PREFILL_PEER") != nullptr || getenv("LLAMA_PREFILL_PEER_SERVE") != nullptr || getenv("LLAMA_PREFILL_PEER_LISTEN") != nullptr;
        static const int32_t slots_env    = getenv("LLAMA_PREFILL_PEER_NEXTN_SLOTS") != nullptr ? atoi(getenv("LLAMA_PREFILL_PEER_NEXTN_SLOTS")) : 0;
        const bool           want_double  = has_peer_env ||
                                            (catchup_env && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && has_embd_nextn && !cparams.embeddings_nextn_masked);
        const int32_t        n_slots      = std::max(1, slots_env > 0 ? slots_env : (want_double ? 2 : 1));
        hc_in.nextn_n_slots        = n_slots;
        hc_in.nextn_reserve_floats = want_double ? (size_t) n_embd_nextn * n_batch * n_slots : 0;
    }
    const size_t nextn_slot_floats = embd_nextn.size;
    const size_t nextn_floats      = (has_embd_nextn && !cparams.embeddings_nextn_masked) ? nextn_slot_floats * hc_in.nextn_n_slots : nextn_slot_floats;
    const size_t nextn_alloc       = std::max(nextn_floats, hc_in.nextn_reserve_floats);

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.assign(n_batch, -1);
        output_ids_dirty_end = 0;
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + nextn_alloc + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            hc_in.nextn_all = nullptr;
            hc_in.nextn_all_size = 0;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    if (has_embd_nextn) {
        hc_in.nextn_all      = (float *) (base + offset);
        hc_in.nextn_all_size = nextn_floats;
        const int32_t slot   = (nextn_floats > nextn_slot_floats) ? std::min<int32_t>(hc_in.nextn_slot, hc_in.nextn_n_slots - 1) : 0;
        embd_nextn = buffer_view<float>{hc_in.nextn_all + (size_t) slot*nextn_slot_floats, nextn_slot_floats};
    } else {
        hc_in.nextn_all      = nullptr;
        hc_in.nextn_all_size = 0;
        embd_nextn = buffer_view<float>{nullptr, 0};
    }
    offset += nextn_alloc * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set previously written ids as invalid (negative)
    if (output_ids_dirty_end > 0) {
        const size_t n_clr = std::min<size_t>(output_ids_dirty_end, output_ids.size());
        std::fill_n(output_ids.begin(), n_clr, -1);
        output_ids_dirty_end = 0;
    }

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (!has_layer_inp_enabled || cparams.embeddings_layer_inp_dev || cparams.layer_begin > 0 || cparams.layer_end >= 0) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_active(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.output ? (uint64_t) model.output->ne[1] : (model.hparams.n_vocab_out_impl > 0 ? (uint64_t) model.hparams.n_vocab_out_impl : (uint64_t) model.vocab.n_tokens());
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out   = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = nextn_row_width();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        } else if (!tp_topk.counts.empty() && i0 < tp_topk.counts.size() && i1 < tp_topk.counts.size()) {
            const int32_t k_cap = tp_topk.k_cap;
            for (int32_t k = 0; k < k_cap; ++k) {
                std::swap(tp_topk.ids [i0 * k_cap + k], tp_topk.ids [i1 * k_cap + k]);
                std::swap(tp_topk.vals[i0 * k_cap + k], tp_topk.vals[i1 * k_cap + k]);
            }
            std::swap(tp_topk.counts[i0], tp_topk.counts[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // the fork keeps the ubatch term: its graphs still add nodes per token chunk (qwen4exp build_qsa_sel, sel_chunk) and
    // the graph slots size their schedulers from it (upstream removed it in ccd360f06 together with the non-fused GDN)
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(res, n_tokens * 160);
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(res, n_tokens * 80);
    } else if (model.arch == LLM_ARCH_INKLING2_LOOP) {
        res = std::max<uint32_t>(res, std::max<uint32_t>(n_tokens * 80, 96u * model.n_tensors()));
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_METIS16 ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_ZONOS3 ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_CLOVER_MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        model.arch == LLM_ARCH_XING4_0 ||
        model.arch == LLM_ARCH_DEEPSEEK41 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4 ||
        model.arch == LLM_ARCH_INKLING2) {
        res = std::max<uint32_t>(res, n_tokens * 40);
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_build_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx) {
    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type), sched.get());

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;

    return gf;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    gf_slots_invalidate();

    auto * gf = graph_build_reserve(n_tokens, n_seqs, n_outputs, mctx);

    // LLAMA_GRAPH_DUMP_BIG=n: the n largest tensors of a reserved graph (what sizes a compute buffer; a prompt ubatch's
    // superlinear growth with n_tokens shows here)
    if (gf != nullptr) {
        static const int n_big = getenv("LLAMA_GRAPH_DUMP_BIG") != nullptr ? atoi(getenv("LLAMA_GRAPH_DUMP_BIG")) : 0;
        if (n_big > 0) {
            std::vector<std::pair<size_t, const ggml_tensor *>> big;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * t = ggml_graph_node(gf, i);
                if (t->view_src == nullptr) {
                    big.push_back({ ggml_nbytes(t), t });
                }
            }
            std::sort(big.begin(), big.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
            LLAMA_LOG_WARN("%s: reserve graph n_tokens = %u, %d nodes, the %d largest non-view tensors:\n", __func__, n_tokens, ggml_graph_n_nodes(gf), n_big);
            for (int i = 0; i < (int) big.size() && i < n_big; ++i) {
                const ggml_tensor * t = big[i].second;
                LLAMA_LOG_WARN("%s:   %9.1f MiB  %-14s %-28s [%lld, %lld, %lld, %lld] %s\n", __func__, big[i].first/1048576.0,
                        ggml_op_name(t->op), t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                        ggml_type_name(t->type));
            }
        }
    }
    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            ggml_backend_meta_graph_preprocess(backend.get(), gf);
            continue;
        }
        auto * graph_preprocess_fn = (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess");
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

ggml_backend_sched_t llama_context::sched_active() const {
    return gf_slot_cur < 0 ? sched.get() : gf_slots[gf_slot_cur].sched.get();
}

void llama_context::gf_slots_invalidate() {
    for (auto & slot : gf_slots) {
        if (slot.res) {
            slot.res->reset();
        }
        slot.valid     = false;
        slot.n_compute = 0;
    }

    gf_slot_cur = -1;
}

void llama_context::gf_slots_recreate_one(graph_slot & slot) {
    const size_t max_nodes = this->graph_max_nodes();
    slot.valid     = false;
    slot.last_use  = 0;
    slot.n_compute = 0;
    slot.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    ggml_backend_sched_set_copy_callback(slot.sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(slot.sched.get(), sched_graph_realloc, this);
    slot.res.reset(new llm_graph_result(max_nodes));
}

size_t llama_context::gf_slots_compute_size() const {
    size_t res = 0;
    for (const auto & slot : gf_slots) {
        if (!slot.valid || !slot.sched) {
            continue;
        }
        for (const auto & backend : backend_ptrs) {
            res += ggml_backend_sched_get_buffer_size(slot.sched.get(), backend);
        }
    }

    return res;
}

void llama_context::gf_main_sched_recreate() {
    if (sched_child || !ctx_children.empty()) {
        return;
    }
    synchronize();
    const size_t max_nodes = this->graph_max_nodes();
    for (auto & r : gf_res_prev) {
        r->reset();
    }
    gf_res_prev_active = nullptr;
    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
    gf_slot_cur = -1;
    LLAMA_LOG_INFO("%s: recreated main scheduler to free prefill compute buffers\n", __func__);
}

void llama_context::gf_slots_release_compute(bool force) {
    if (gf_slots.empty()) {
        return;
    }

    size_t n_held = 0;
    for (const auto & slot : gf_slots) {
        if (slot.valid) {
            ++n_held;
        }
    }
    if (!force && n_held == 0) {
        return;
    }

    synchronize();

    LLAMA_LOG_INFO("%s: releasing %zu graph-slot scheduler(s) (%zu cached%s)\n",
            __func__, gf_slots.size(), n_held, force ? ", force" : "");

    for (auto & slot : gf_slots) {
        gf_slots_recreate_one(slot);
    }
    gf_slot_cur = -1;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                    ggml_backend_sched_t   sched) const {
    llm_graph_params params = {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.hc_in         =*/ &hc_in,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.sampler_keys=*/ sampling.sampler_keys,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(sched),
        /*.res         =*/ res,
        /*.chain       =*/ {},
        /*.dflash2_gather =*/ {},
        /*.prompt_skip =*/ prompt_skip_for(ubatch, n_outputs, gtype),
    };
    params.hc_in          = &hc_in;
    params.chain.in       = draft_chain.cur_in;
    params.chain.out      = draft_chain.cur_out;
    params.chain.tok_in   = draft_chain.tok[draft_chain.cur_in_idx];
    params.chain.h_in     = draft_chain.h[draft_chain.cur_in_idx];
    params.chain.tok_out  = draft_chain.tok[draft_chain.cur_out_idx];
    params.chain.h_out    = draft_chain.h[draft_chain.cur_out_idx];
    params.chain.tok_embd = draft_chain.tok_embd;
    params.chain.eye      = draft_chain.eye;
    params.chain.off      = draft_chain.off;
    params.dflash2_gather.eye = dflash2_gather.eye;
    params.dflash2_gather.off = dflash2_gather.off;
    return params;
}

llm_graph_params & llama_context::graph_params_reuse(
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) {
    auto & gp = gf_params_scratch;
    if (gf_params_scratch_dirty || gp.model != &model) {
        gp.model       = &model;
        gp.cparams     = cparams;
        gp.backend_cpu = backend_cpu;
        gp.cross       = &cross;
        gp.hc_in       = &hc_in;
        gp.w_scales    = &model.w_scales;
        gp.samplers     = sampling.samplers;
        gp.sampler_keys = sampling.sampler_keys;
        gp.cb           = nullptr;
        gf_params_scratch_dirty = false;
    }
    gp.cparams.embeddings              = cparams.embeddings;
    gp.cparams.embeddings_nextn        = cparams.embeddings_nextn;
    gp.cparams.embeddings_nextn_masked = cparams.embeddings_nextn_masked;
    gp.cparams.embeddings_nextn_dev    = cparams.embeddings_nextn_dev;
    gp.cparams.embeddings_layer_inp_source = cparams.embeddings_layer_inp_source;
    gp.cparams.causal_attn             = cparams.causal_attn;
    gp.cparams.nextn_layer_offset      = cparams.nextn_layer_offset;
    gp.cparams.layer_begin             = cparams.layer_begin;
    gp.cparams.layer_end               = cparams.layer_end;
    gp.ubatch        = ubatch;
    gp.gtype         = gtype;
    gp.sched         = nullptr;
    gp.cvec          = cvec.get();
    gp.loras         = loras.get();
    gp.mctx          = mctx;
    gp.moe_cache     = moe_cache.get();
    gp.layer_inp_dev = layer_inp_dev;
    gp.layer_inp_src = supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    gp.h_nextn_dev   = cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr;
    gp.h_nextn_src   = supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    gp.n_outputs     = n_outputs;
    gp.res           = nullptr;
    gp.chain.in       = draft_chain.cur_in;
    gp.chain.out      = draft_chain.cur_out;
    gp.chain.tok_in   = draft_chain.tok[draft_chain.cur_in_idx];
    gp.chain.h_in     = draft_chain.h[draft_chain.cur_in_idx];
    gp.chain.tok_out  = draft_chain.tok[draft_chain.cur_out_idx];
    gp.chain.h_out    = draft_chain.h[draft_chain.cur_out_idx];
    gp.chain.tok_embd = draft_chain.tok_embd;
    gp.chain.eye      = draft_chain.eye;
    gp.chain.off      = draft_chain.off;
    gp.dflash2_gather.eye = dflash2_gather.eye;
    gp.dflash2_gather.off = dflash2_gather.off;
    gp.prompt_skip    = prompt_skip_for(ubatch, n_outputs, gtype);
    return gp;
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr && cpu_set_threadpool_fn != nullptr && (!last_graph_tp_set || last_graph_tp != tp)) {
        cpu_set_threadpool_fn(backend_cpu, tp);
        last_graph_tp     = tp;
        last_graph_tp_set = true;
    }

    // set the number of threads for all the backends
    if (last_graph_n_threads != n_threads) {
        for (const auto & set_n_threads_fn : set_n_threads_fns) {
            set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
        }
        last_graph_n_threads = n_threads;
    }

    copy_experts.reset();

    ggml_backend_sched_t sch = sched_active();
    is_synced = false;
    auto status = ggml_backend_sched_graph_compute_async(sch, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && cpu_threadpool_pause_fn != nullptr && ggml_backend_sched_get_n_splits(sch) > 1) {
        cpu_threadpool_pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched_active()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t sched) const {
    return [this, sched](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    bool is_dummy() const override { return true; }

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void skip_tensor(size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    void skip_tensor(size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void skip_tensor(size_t size) override {
        GGML_UNUSED(size);
        throw std::runtime_error("ghost cells are not supported by a device-side state");
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        const int64_t t0 = ggml_time_us();
        const size_t  n  = state_seq_read_data(*io, seq_id, flags);
        const int64_t t1 = ggml_time_us();
        io.reset(); // the queued tensor copies run here
        static const bool timing = getenv("LLAMA_STATE_TIMING") != nullptr && atoi(getenv("LLAMA_STATE_TIMING")) != 0;
        if (timing) {
            LLAMA_LOG_WARN("%s: seq %d: parse %.1f ms, copies %.1f ms (%.1f MiB)\n", __func__, seq_id, (t1 - t0)/1e3, (ggml_time_us() - t1)/1e3, n/1048576.0);
        }
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        if (io) {
            io->discard();
        }
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
    mtp_trace   = {};

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // training keeps F32 activations, set before the reserve below
    if (cparams.act_type_req != GGML_TYPE_F32) {
        LLAMA_LOG_WARN("%s: act_type = %s is not used, training is not supported - using f32\n", __func__, ggml_type_name(cparams.act_type_req));
        cparams.act_type_req = GGML_TYPE_F32;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            is_synced = false;
            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type), sched.get());

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            gf_slots_invalidate();
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            if (!is_synced && ctx_needs_host_input_sync) {
                ggml_backend_sched_synchronize(sched.get());
                is_synced = true;
            }
            maybe_zero_rs_z(mctx.get(), sched.get(), model.hparams.n_layer(), false);
            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_graph_slots               =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_act                    =*/ GGML_TYPE_F32,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.type_act != GGML_TYPE_F32 && params.type_act != GGML_TYPE_BF16) {
        LLAMA_LOG_ERROR("%s: activation type %d is not supported, use f32 or bf16\n", __func__, (int) params.type_act);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_raw_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_logits_ith(i);
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

int32_t llama_set_prompt_end(llama_context * ctx, llama_seq_id seq_id, llama_pos pos_end) {
    return ctx->set_prompt_end(seq_id, pos_end);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

void llama_set_layer_range(llama_context * ctx, int32_t il_begin, int32_t il_end) {
    ctx->set_layer_range(il_begin, il_end);
}

void llama_set_hc_input(llama_context * ctx, const float * data, llama_pos pos0, int64_t n_rows) {
    ctx->set_hc_input(data, pos0, n_rows);
}

void llama_set_embeddings_nextn_slot(llama_context * ctx, int32_t slot) {
    ctx->set_embeddings_nextn_slot(slot);
}

int32_t llama_get_embeddings_nextn_slots(const llama_context * ctx) {
    return ctx->get_embeddings_nextn_slots();
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

void llama_context::set_tp_gpu_topk(int32_t k, float min_p_floor) {
    tp_topk.configured  = true;
    tp_topk.req_k       = std::max<int32_t>(0, std::min<int32_t>(64, k));
    tp_topk.min_p_floor = (min_p_floor > 0.0f && min_p_floor <= 1.0f) ? min_p_floor : 0.0f;
    std::fill(tp_topk.counts.begin(), tp_topk.counts.end(), 0u);
}

bool llama_context::tp_topk_active() const {
    return tp_topk.configured && tp_topk.req_k > 0;
}

int32_t llama_context::tp_topk_k_effective() const {
    if (tp_topk.configured) {
        return tp_topk.req_k;
    }
    static const int32_t env_k = []() {
        const char * e = getenv("LLAMA_TP_GPU_TOPK_K");
        const int v = e ? atoi(e) : 64;
        return (int32_t) std::max(1, std::min(64, v));
    }();
    return env_k;
}

void llama_set_tp_gpu_topk(llama_context * ctx, int32_t k, float min_p_floor) {
    if (ctx) {
        ctx->set_tp_gpu_topk(k, min_p_floor);
    }
}

void llama_set_kv_pad_hint(llama_context * ctx, uint32_t n_kv_hint) {
    if (ctx) {
        if (auto * memory = ctx->get_memory()) {
            memory->set_kv_pad_hint(n_kv_hint);
        }
    }
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

llama_pos llama_memory_seq_pos_gap(llama_context * ctx, llama_seq_id seq_id, llama_pos p0) {
    llama_memory_i * mem = ctx ? ctx->get_memory() : nullptr;
    const llama_kv_cache * kv = dynamic_cast<const llama_kv_cache *>(mem);
    if (kv == nullptr) {
        if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
            kv = hyb->get_mem_attn();
        }
    }
    if (kv == nullptr || seq_id < 0) {
        return -1;
    }
    const auto & sp = kv->get_cells(seq_id).seq_pos_get(seq_id);
    llama_pos expect = p0;
    for (auto it = sp.lower_bound({p0, 0u}); it != sp.end(); ++it) {
        if (it->first > expect) {
            break;
        }
        expect = it->first + 1;
    }
    return expect;
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

// LLAMA_STATE_TIMING=1: every sequence state save/restore logs its phases (M2)
static bool state_timing_on() {
    static const bool v = getenv("LLAMA_STATE_TIMING") != nullptr && atoi(getenv("LLAMA_STATE_TIMING")) != 0;
    return v;
}

// a sequence state above 64 MiB (a long prompt's save or restore) logs its time: the cost of a conversation switch
size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    const int64_t t0 = ggml_time_us();
    const size_t  n  = ctx->state_seq_get_data(seq_id, dst, size, flags);
    if (size > (64u << 20)) {
        LLAMA_LOG_WARN("%s: seq %d: %.1f MiB saved in %.1f ms\n", __func__, seq_id, n/1048576.0, (ggml_time_us() - t0)/1000.0);
    }
    return n;
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    const int64_t t0 = ggml_time_us();
    const size_t  n  = ctx->state_seq_set_data(seq_id, src, size, flags);
    if (size > (64u << 20)) {
        LLAMA_LOG_WARN("%s: seq %d: %.1f MiB restored in %.1f ms\n", __func__, seq_id, n/1048576.0, (ggml_time_us() - t0)/1000.0);
    }
    return n;
}

namespace {
struct state_layer_filter_scope {
    state_layer_filter_scope(int32_t il_lo, int32_t il_hi, bool data_only, bool adopt_pos = false) {
        g_state_layer_filter.active    = true;
        g_state_layer_filter.il_lo     = il_lo;
        g_state_layer_filter.il_hi     = il_hi < 0 ? INT32_MAX : il_hi;
        g_state_layer_filter.data_only = data_only;
        g_state_layer_filter.adopt_pos = adopt_pos;
    }
    ~state_layer_filter_scope() {
        g_state_layer_filter = llama_state_layer_filter{};
    }
};

// the fork-private flag stays in the filter, the memories see the standard ones
llama_state_seq_flags state_mem_flags(llama_state_seq_flags flags) {
    return flags & ~(llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_ADOPT_POS;
}
}

size_t llama_state_seq_get_size_layers_ext(llama_context * ctx, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi, llama_state_seq_flags flags) {
    state_layer_filter_scope scope(il_lo, il_hi, false);
    return ctx->state_seq_get_size(seq_id, state_mem_flags(flags));
}

size_t llama_state_seq_get_data_layers_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi, llama_state_seq_flags flags) {
    ctx->synchronize();
    state_layer_filter_scope scope(il_lo, il_hi, false);
    const int64_t t0 = ggml_time_us();
    const size_t  n  = ctx->state_seq_get_data(seq_id, dst, size, state_mem_flags(flags));
    LLAMA_LOG_WARN("%s: seq %d layers [%d, %d)%s: %.1f MiB saved in %.1f ms\n", __func__, seq_id, il_lo, il_hi,
            (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ? " partial" : "", n/1048576.0, (ggml_time_us() - t0)/1000.0);
    return n;
}

size_t llama_state_seq_set_data_layers_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi, llama_state_seq_flags flags) {
    ctx->synchronize();
    state_layer_filter_scope scope(il_lo, il_hi, true, (flags & LLAMA_STATE_SEQ_FLAGS_ADOPT_POS) != 0);
    const int64_t t0 = ggml_time_us();
    const size_t  n  = ctx->state_seq_set_data(seq_id, src, size, state_mem_flags(flags));
    LLAMA_LOG_WARN("%s: seq %d layers [%d, %d)%s: %.1f MiB restored in %.1f ms\n", __func__, seq_id, il_lo, il_hi,
            (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ? " partial" : "", n/1048576.0, (ggml_time_us() - t0)/1000.0);
    return n;
}

namespace {
struct state_range_scope {
    state_range_scope(llama_pos pos_lo, llama_pos pos_hi) {
        g_state_layer_filter.range_active = true;
        g_state_layer_filter.pos_lo       = pos_lo;
        g_state_layer_filter.pos_hi       = pos_hi;
    }
    ~state_range_scope() {
        g_state_layer_filter = llama_state_layer_filter{};
    }
};
}

size_t llama_state_seq_get_size_range(llama_context * ctx, llama_seq_id seq_id, llama_pos pos_lo, llama_pos pos_hi) {
    state_range_scope scope(pos_lo, pos_hi);
    return ctx->state_seq_get_size(seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
}

size_t llama_state_seq_get_data_range(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos pos_lo, llama_pos pos_hi) {
    ctx->synchronize();
    state_range_scope scope(pos_lo, pos_hi);
    const int64_t t0 = ggml_time_us();
    const size_t  n  = ctx->state_seq_get_data(seq_id, dst, size, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (size > (64u << 20) || state_timing_on()) {
        LLAMA_LOG_WARN("%s: seq %d [%d, %d): %.1f MiB saved in %.1f ms\n", __func__, seq_id, pos_lo, pos_hi, n/1048576.0, (ggml_time_us() - t0)/1000.0);
    }
    return n;
}

size_t llama_state_seq_set_data_range(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    ctx->synchronize();
    state_range_scope scope(0, INT32_MAX);
    const int64_t t0 = ggml_time_us();
    const size_t  n  = ctx->state_seq_set_data(seq_id, src, size, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (size > (64u << 20) || state_timing_on()) {
        LLAMA_LOG_WARN("%s: seq %d: %.1f MiB restored in %.1f ms\n", __func__, seq_id, n/1048576.0, (ggml_time_us() - t0)/1000.0);
    }
    return n;
}

size_t llama_state_seq_get_size_layers(llama_context * ctx, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi) {
    return llama_state_seq_get_size_layers_ext(ctx, seq_id, il_lo, il_hi, LLAMA_STATE_SEQ_FLAGS_NONE);
}

size_t llama_state_seq_get_data_layers(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi) {
    return llama_state_seq_get_data_layers_ext(ctx, dst, size, seq_id, il_lo, il_hi, LLAMA_STATE_SEQ_FLAGS_NONE);
}

size_t llama_state_seq_set_data_layers(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi) {
    return llama_state_seq_set_data_layers_ext(ctx, src, size, seq_id, il_lo, il_hi, LLAMA_STATE_SEQ_FLAGS_NONE);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

int32_t llama_decode_prepare(llama_context * ctx, llama_batch_ext * batch) {
    return ctx->decode_prepare(*batch);
}

int32_t llama_decode_commit(llama_context * ctx, const llama_token * tokens, size_t n_tokens) {
    return ctx->decode_commit(tokens, n_tokens);
}

bool llama_draft_chain_supported(const llama_context * ctx) {
    return ctx->draft_chain_available();
}

void llama_set_draft_chain(llama_context * ctx, int32_t n_chain) {
    ctx->set_draft_chain(n_chain);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

bool llama_context::has_warm_draft_slot(llama_seq_id seq_id, llama_pos pos_next) const {
    if (graph_reuse_disable || gf_slots.empty() || pos_next < 4) {
        return false;
    }
    if (const auto * hyb_idx = dynamic_cast<const llama_memory_hybrid_idx *>(memory.get())) {
        if (seq_id >= 0 && seq_id < LLAMA_MAX_SEQ &&
                hyb_idx->mem_idx_stale_get()[seq_id] != llama_memory_hybrid_idx::POS_CLEAN) {
            return false;
        }
    }
    // Decline on geometric KV (2^k > 256) or k-pool (2^k > 64) bucket crossings so step 1 never misses while gated.
    const uint32_t n_cells = (uint32_t) (pos_next + 1);
    if (n_cells > 256 && ((n_cells - 1) & (n_cells - 2)) == 0) {
        return false;
    }
    const uint32_t kpool = std::max<uint32_t>(1, model.hparams.indexer_kpool);
    const uint32_t n_pools = (n_cells + kpool - 1) / kpool;
    if (n_pools > 64 && ((n_pools - 1) & (n_pools - 2)) == 0) {
        return false;
    }
    const llm_graph_type gtype = ctx_type_to_graph_type(cparams.ctx_type);
    for (const auto & slot : gf_slots) {
        if (!slot.valid || slot.n_compute < 2) {
            continue;
        }
        const auto & p = slot.res->get_params();
        if (p.ubatch.n_tokens == 1 && p.n_outputs == 1 && p.gtype == gtype &&
                !p.chain.in && !p.chain.out && !p.ubatch.is_mixed() && p.ubatch.token != nullptr) {
            return true;
        }
    }
    return false;
}

void llama_set_disallow_graph_alloc(struct llama_context * ctx, bool value) {
    if (ctx) {
        ctx->set_disallow_graph_alloc(value);
    }
}

bool llama_has_warm_draft_slot(const struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos_next) {
    return ctx != nullptr && ctx->has_warm_draft_slot(seq_id, pos_next);
}

void llama_set_embeddings_layer_inp_source(struct llama_context * ctx, int32_t source) {
    if (ctx) {
        ctx->set_embeddings_layer_inp_source(source);
    }
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

bool llama_model_tok_embd_is_host(const struct llama_model * model) {
    if (model == nullptr || model->tok_embd == nullptr || model->tok_embd->buffer == nullptr || model->tok_embd->data == nullptr) {
        return false;
    }
    if (!model->hdmd.inv.empty()) {
        return false;
    }
    if (model->hparams.f_embedding_scale != 0.0f && model->hparams.f_embedding_scale != 1.0f) {
        return false;
    }
    for (uint32_t il = model->hparams.n_layer(); il < model->hparams.n_layer_all && il < model->layers.size(); ++il) {
        if (model->layers[il].nextn.embed_tokens != nullptr) {
            return false;
        }
    }
    if (!ggml_backend_buffer_is_host(model->tok_embd->buffer)) {
        return false;
    }
    const ggml_type t = model->tok_embd->type;
    if (t == GGML_TYPE_F32) {
        return true;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(t);
    return traits != nullptr && traits->to_float != nullptr;
}

bool llama_model_get_tok_embd_host_row(const struct llama_model * model, llama_token token, float * out, int32_t n_embd) {
    if (model == nullptr || out == nullptr || model->tok_embd == nullptr) {
        return false;
    }
    const ggml_tensor * tensor = model->tok_embd;
    if (tensor->buffer == nullptr || tensor->data == nullptr || !ggml_backend_buffer_is_host(tensor->buffer)) {
        return false;
    }
    if (token < 0 || token >= tensor->ne[1] || n_embd <= 0 || (int64_t) n_embd != tensor->ne[0]) {
        return false;
    }
    const uint8_t * row_ptr = (const uint8_t *) tensor->data + (size_t) token * tensor->nb[1];
    if (tensor->type == GGML_TYPE_F32) {
        std::memcpy(out, row_ptr, (size_t) n_embd * sizeof(float));
        return true;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (traits != nullptr && traits->to_float != nullptr) {
        traits->to_float(row_ptr, out, n_embd);
        return true;
    }
    return false;
}
