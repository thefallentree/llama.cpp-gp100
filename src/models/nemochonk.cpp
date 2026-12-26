#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

// 3-Tap Zero-Init Residual EAGLE-3 input for NemoChonk MTP (spark.cu v7):
// reads packed F32 rows [tap0(L3_inp), tap1(L21_inp), h2(L40_out)] of width 3 * n_embd
// passed via llama_set_hc_input(ctx_dft, data, pos0, n_rows) on trunk-fed calls only.
class llm_graph_input_nemochonk_3tap : public llm_graph_input_i {
public:
    llm_graph_input_nemochonk_3tap(int64_t n_embd, const llama_hc_input * src) :
        src(src), n_embd(n_embd) {}
    virtual ~llm_graph_input_nemochonk_3tap() = default;

    void set_input(const llama_ubatch * ubatch) override {
        ASSERT_EMBD_OR_TOKEN(*ubatch);
        GGML_ASSERT(src != nullptr && taps != nullptr);
        GGML_ASSERT(src->data != nullptr && src->n_rows > 0 && src->width == 3 * n_embd);

        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t width    = 3 * n_embd;

        if (ubatch->token) {
            GGML_ASSERT(tokens != nullptr);
            ggml_backend_tensor_set(tokens, ubatch->token, 0, (size_t) n_tokens * ggml_element_size(tokens));
        } else {
            GGML_ASSERT(ubatch->has_embd() && embd != nullptr && n_embd == embd->ne[0]);
            ubatch->set_input_embd(embd);
        }

        const bool by_idx = ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens;
        const auto row_of = [&](int64_t i) -> int64_t {
            return by_idx ? (int64_t) ubatch->data->batch_idxs[i] : (int64_t) ubatch->pos[i] - src->pos0;
        };

        const int64_t r0 = row_of(0);
        bool contiguous = r0 >= 0 && r0 + n_tokens <= src->n_rows;
        for (int64_t i = 1; contiguous && i < n_tokens; ++i) {
            contiguous = row_of(i) == r0 + i;
        }
        if (contiguous) {
            ggml_backend_tensor_set(taps, src->data + r0 * width, 0, (size_t) n_tokens * (size_t) width * sizeof(float));
            return;
        }

        buf.resize((size_t) n_tokens * (size_t) width);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t r = row_of(i);
            GGML_ASSERT(r >= 0 && r < src->n_rows && "llama_set_hc_input holds no 3-tap row for this batch entry");
            std::memcpy(buf.data() + (size_t) i * (size_t) width, src->data + (size_t) r * (size_t) width, (size_t) width * sizeof(float));
        }
        ggml_backend_tensor_set(taps, buf.data(), 0, buf.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        const bool want_3tap = params.hc_in == src && params.hc_in != nullptr &&
                               params.hc_in->data != nullptr && params.hc_in->n_rows > 0;
        if (!want_3tap) {
            return false;
        }
        bool res = true;
        res &= (params.ubatch.token != nullptr) == (tokens != nullptr);
        res &= params.ubatch.has_embd()         == (embd   != nullptr);
        res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
        res &= (!params.ubatch.has_embd()) || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
        res &= (taps && taps->ne[1] == params.ubatch.n_tokens);
        return res;
    }

    const llama_hc_input * src    = nullptr;
    ggml_tensor *          tokens = nullptr; // I32 [n_tokens]
    ggml_tensor *          embd   = nullptr; // F32 [n_embd, n_tokens]
    ggml_tensor *          taps   = nullptr; // F32 [3 * n_embd, n_tokens]
    std::vector<float>     buf;
    const int64_t          n_embd = 0;
};

// Ensures a cached 1-tap (step 1+ self-fed) MTP graph is never reused for a 3-tap trunk-fed call.
class llm_graph_input_nemochonk_3tap_guard : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return !(params.hc_in != nullptr && params.hc_in->data != nullptr && params.hc_in->n_rows > 0);
    }
};

} // namespace

static int nemochonk_trim_l39_mode() {
    static const int mode = []() {
        const char * v = getenv("LLAMA_NEMOCHONK_TRIM_L39");
        if (v == nullptr || v[0] == '\0') {
            return 1;
        }
        return atoi(v);
    }();
    return mode;
}

static bool nemochonk_trim_mtp_enabled() {
    static const bool enabled = getenv("LLAMA_NEMOCHONK_TRIM_MTP") == nullptr ||
                                atoi(getenv("LLAMA_NEMOCHONK_TRIM_MTP")) != 0;
    return enabled;
}

static bool nemochonk_is_k3_spmd() {
    static const bool spmd = []() {
        const char * k3_env = getenv("GGML_CUDA_K3_RANK");
        return k3_env != nullptr && k3_env[0] != '\0' && atoi(k3_env) >= 0 && atoi(k3_env) < 3;
    }();
    return spmd;
}

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    const int lb = nf.trunk ? 0 : layer_begin;
    const int le = nf.trunk ? n_layer : (layer_end < 0 ? n_layer : std::min<int>(layer_end, n_layer));
    const bool load_embed = nf.trunk || lb == 0;
    const bool load_head  = nf.trunk || le >= n_layer;
    if (load_embed) {
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    }
    if (load_head) {
        const int64_t n_vocab_out = (nf.trunk && hparams.n_vocab_out_impl > 0)
            ? (int64_t) hparams.n_vocab_out_impl
            : n_vocab;
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab_out}, 0);
        if (nf.trunk && hparams.n_vocab_out_impl > 0) {
            (void) create_tensor(tn(LLM_TENSOR_D2T), {n_vocab_out}, TENSOR_NOT_REQUIRED);
        }
    }
    if (!nf.trunk && load_head) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    const int i_begin = nf.trunk ? n_layer : lb;
    const int i_end   = nf.trunk ? n_layer_all : (layer_end < 0 ? n_layer_all : le);
    for (int i = i_begin; i < i_end; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
            nextn_proj_pre           = create_tensor(tn(LLM_TENSOR_NEXTN_PROJ_PRE,         "weight", i), {3*n_embd, n_embd}, flags | TENSOR_NOT_REQUIRED);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    } else {
        const bool c_ranged = cparams.layer_begin > 0 || cparams.layer_end >= 0;
        const int32_t lb_raw = c_ranged ? cparams.layer_begin : layer_begin;
        const int32_t le_raw = c_ranged ? cparams.layer_end   : layer_end;
        const uint32_t lb = (uint32_t) std::max<int32_t>(0, lb_raw);
        const uint32_t le = le_raw < 0 ? hparams.n_layer() : std::min<uint32_t>((uint32_t) le_raw, hparams.n_layer());
        if (lb > 0 || le < hparams.n_layer()) {
            auto orig_attn = res.attn;
            auto orig_recr = res.recr;
            auto orig_idx  = res.idx;
            res.attn = [orig_attn, lb, le](uint32_t il) { return il >= lb && il < le && orig_attn(il); };
            res.recr = [orig_recr, lb, le](uint32_t il) { return il >= lb && il < le && orig_recr(il); };
            if (orig_idx) {
                res.idx = [orig_idx, lb, le](uint32_t il) { return il >= lb && il < le && orig_idx(il); };
            }
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    const int il_begin = draft ? 0 : std::max(0, cparams.layer_begin);
    const int il_end   = draft ? (int) n_layer : (cparams.layer_end < 0 ? (int) n_layer : std::min<int>(cparams.layer_end, (int) n_layer));
    const bool has_head = draft || il_end >= n_layer;
    if (draft) {
        if (!hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj) {
            throw std::runtime_error("missing NemoChonk MTP weights for the requested context");
        }
    } else {
        GGML_ASSERT(il_begin < il_end);
        if (il_begin == 0 && !model.tok_embd) {
            throw std::runtime_error("missing NemoChonk token_embd weights for layer_begin == 0");
        }
        if (has_head && (!model.output_norm || !model.hc_head_read || !model.output)) {
            throw std::runtime_error("missing NemoChonk head weights for the requested layer range");
        }
    }
    auto * inp = build_inp_mem_hybrid();
    if (!draft && !has_head) {
        auto * streams = build_trunk(inp);
        // [n_stream, n_embd * n_tokens] -> [n_stream * n_embd, n_tokens] (zero-copy)
        res->t_h_nextn = ggml_reshape_2d(ctx0, streams, hparams.dsv4_hc_mult * n_embd, n_tokens);
        cb(res->t_h_nextn, "h_nextn", il_end - 1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        res->t_embd   = nullptr;
        res->t_logits = nullptr;
        return;
    }
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (res->t_h_nextn == nullptr) {
        if (crop_before_nextn(ids)) {
            x = ggml_get_rows(ctx0, x, ids);
        }
        res->t_h_nextn = x;
        if (crop_after_nextn(ids)) {
            x = ggml_get_rows(ctx0, x, ids);
        }
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    const int il_begin = std::max(0, cparams.layer_begin);
    const int il_end   = cparams.layer_end < 0 ? (int) n_layer : std::min<int>(cparams.layer_end, (int) n_layer);
    GGML_ASSERT(il_begin < il_end);

    static const bool prefill_ab_enabled = getenv("LLAMA_NEMOCHONK_PREFILL_AB") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_PREFILL_AB")) != 0;
    static const int64_t min_ab_tokens   = getenv("LLAMA_NEMOCHONK_PREFILL_AB_MIN") ? (int64_t) atoi(getenv("LLAMA_NEMOCHONK_PREFILL_AB_MIN")) : 512;
    static const bool rect_gdp           = getenv("LLAMA_NEMOCHONK_RECT_GDP") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_RECT_GDP")) != 0;
    const int64_t n_A = n_tokens / 2;
    const int64_t n_B = n_tokens - n_A;
    bool ab_ok = prefill_ab_enabled && rect_gdp && il_begin == 0 && il_end == (int) n_layer &&
        ubatch.n_seqs == 1 && ubatch.equal_seqs() && !cparams.training && cparams.causal_attn &&
        n_tokens >= min_ab_tokens && n_tokens > (int64_t) cparams.n_rs_seq + 1 &&
        n_A >= 64 && n_B >= 64 && n_B >= hparams.ssm_d_conv + (int64_t) cparams.n_rs_seq + 1;
    if (ab_ok) {
        const auto * attn = inp->get_attn();
        ab_ok = attn != nullptr &&
            attn->get_k_idxs() != nullptr && attn->get_v_idxs() != nullptr &&
            attn->get_k_idxs()->ne[0] == n_tokens && attn->get_v_idxs()->ne[0] == n_tokens &&
            attn->self_attn_mask.raw != nullptr &&
            attn->self_attn_mask.raw->ne[1] == n_tokens &&
            attn->self_attn_mask.raw->ne[2] == 1 &&
            attn->self_attn_mask.raw->ne[3] == 1;
        for (int il = il_begin; ab_ok && il < il_end; ++il) {
            if (!hparams.is_recr(il) && (attn->self_k_rot[il] || attn->self_v_rot[il])) {
                ab_ok = false;
            }
        }
    }
    if (ab_ok) {
        return build_trunk_ab(inp);
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;
    ggml_tensor * streams = nullptr;
    if (il_begin == 0) {
        auto * x = build_inp_embd(model.tok_embd);
        streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    } else {
        GGML_ASSERT(hc_in != nullptr && "llama_set_layer_range past layer 0 needs llama_set_hc_input");
        auto inp_hc = std::make_unique<llm_graph_input_hc_rows>(hc_in);
        inp_hc->rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_stream * n_embd, n_tokens);
        ggml_set_input(inp_hc->rows);
        ggml_set_name(inp_hc->rows, "hc_rows_input");
        streams = ggml_reshape_2d(ctx0, inp_hc->rows, n_stream, n_embd * n_tokens);
        res->add_input(std::move(inp_hc));
    }
    cb(streams, "hc_init", -1);
    // keep hc_init in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, streams);

    const int  trim_mode         = nemochonk_trim_l39_mode();
    const bool extract_final_inp = (size_t) n_layer < cparams.embeddings_layer_inp.size() &&
                                   cparams.embeddings_layer_inp[n_layer];
    ggml_tensor * out_ids = ggml_get_tensor(ctx0, "out_ids");
    // In 3-node K3 SPMD, Rank 0 may hold unmasked embeddings_nextn (MTP) while Ranks 1/2 do not.
    // All ranks must make the exact same L39 trim decision to keep K3 AllReduces in lockstep;
    // mode=1 only auto-enables outside K3 SPMD, while mode=2 opts into K3 SPMD when symmetric.
    const bool k3_spmd = nemochonk_is_k3_spmd();
    if (k3_spmd && trim_mode >= 2 && il_end == (int) n_layer && !cparams.embeddings &&
            n_tokens >= 32 && n_outputs < n_tokens &&
            (!crop_before_nextn(out_ids) || extract_final_inp)) {
        GGML_ABORT("LLAMA_NEMOCHONK_TRIM_L39=2 requires symmetric crop_before_nextn across all K3 SPMD ranks");
    }
    const bool can_trim_l39 = trim_mode > 0 && (!k3_spmd || trim_mode >= 2) &&
                              il_end == (int) n_layer &&
                              !cparams.embeddings &&
                              !extract_final_inp &&
                              crop_before_nextn(out_ids) &&
                              n_tokens >= 32 &&
                              n_outputs < n_tokens;

    int64_t n_tok_cur   = n_tokens;
    bool    trimmed_l39 = false;

    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tok_cur), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd * n_tok_cur);
        streams = ggml_add(ctx0, build_lora_mm(w, u), build_lora_mm(mix, streams));
    };

    for (int il = il_begin; il < il_end; ++il) {
        const auto & l = model.layers[il];
        GGML_ASSERT(l.attn_norm != nullptr);
        auto * cur_in   = read(l.hc_attn_read, l.attn_norm, il);
        auto * cur      = cur_in;
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
            cb(cur, "layer_inp", il);
        }
        ggml_build_forward_expand(gf, cur);
        if (shortcut) {
            ggml_build_forward_expand(gf, shortcut);
        }
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        if (can_trim_l39 && il == (int) n_layer - 1) {
            if (n_outputs == 0) {
                // L39 GDN/attn state is already expanded into gf; skip L39 wo + MoE + HC + output_norm.
                auto * empty_out = ggml_get_rows(ctx0, cur_in, out_ids);
                res->t_h_nextn = empty_out;
                return empty_out;
            }
            cur = ggml_get_rows(ctx0, cur, out_ids);
            if (shortcut) {
                shortcut = ggml_get_rows(ctx0, shortcut, out_ids);
            }
            auto * st_rows = ggml_reshape_2d(ctx0, streams, n_stream * n_embd, n_tokens);
            st_rows = ggml_get_rows(ctx0, st_rows, out_ids);
            streams = ggml_reshape_2d(ctx0, st_rows, n_stream, n_embd * n_outputs);
            n_tok_cur   = n_outputs;
            trimmed_l39 = true;
        }
        static const bool moe_reorder = getenv("LLAMA_NEMOCHONK_MOE_REORDER") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_MOE_REORDER")) != 0;
        static const bool concat_moe_ar = getenv("LLAMA_NEMOCHONK_CONCAT_MOE_AR") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_CONCAT_MOE_AR")) != 0;
        static const bool shard_latent_up = getenv("LLAMA_NEMOCHONK_SHARD_LATENT_UP") != nullptr && atoi(getenv("LLAMA_NEMOCHONK_SHARD_LATENT_UP")) != 0;
        static const int split_shexp_env = getenv("LLAMA_NEMOCHONK_SPLIT_SHEXP") != nullptr
            ? (atoi(getenv("LLAMA_NEMOCHONK_SPLIT_SHEXP")) != 0 ? 1 : 0)
            : -1;
        const size_t n_tp_devs = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ? model.get_split_state_ud.n_devices : 0;
        const bool split_shexp = n_tp_devs > 1 && (split_shexp_env >= 0 ? (split_shexp_env != 0) : (n_tp_devs <= 2));
        if (moe_reorder && l.ffn_norm && shortcut) {
            // Emit routed MoE (depends only on shortcut) immediately after attention so K3 large ARs overlap in prefill.
            ggml_build_forward_expand(gf, cur);
            auto * logits = build_lora_mm(l.ffn_gate_inp, shortcut);
            auto * latent = build_lora_mm(l.ffn_latent_down, shortcut);
            ggml_build_forward_expand(gf, logits);
            ggml_build_forward_expand(gf, latent);
            latent = build_moe_ffn(latent,
                    l.ffn_gate_inp,
                    l.ffn_up_exps,
                    nullptr,
                    l.ffn_down_exps,
                    l.ffn_exp_probs_b,
                    hparams.n_expert, hparams.n_expert_used(il),
                    LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il, logits);
            if (concat_moe_ar && n_tok_cur <= 16 && split_shexp && !shard_latent_up) {
                // Keep HC_WRITE(attn) and HC_READ(ffn) adjacent for HC_WRITE_READ fusion,
                // and merge PARTIAL latent [768, T] + shared [3072, T] into one [3840, T] AR (<= 122,880 B FP16 for T <= 16; fits K3_SMALL_SLOT_MAX_BYTES = 131,072 B).
                write(l.hc_attn_mix, l.hc_attn_write, cur);
                auto * ffn_in = read(l.hc_ffn_read, l.ffn_norm, il);
                auto * shared = build_ffn(ffn_in,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                auto * comb = ggml_concat(ctx0, latent, shared, 0);
                ggml_build_forward_expand(gf, comb);
                auto * latent_m = ggml_view_2d(ctx0, comb, latent->ne[0], n_tok_cur, comb->nb[1], 0);
                auto * shared_m = ggml_view_2d(ctx0, comb, shared->ne[0], n_tok_cur, comb->nb[1], (size_t) latent->ne[0] * comb->nb[0]);
                latent_m = build_norm(latent_m, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
                cur = ggml_add(ctx0, shared_m, build_lora_mm(l.ffn_latent_up, latent_m));
                write(l.hc_ffn_mix, l.hc_ffn_write, cur);
            } else {
                ggml_build_forward_expand(gf, latent);
                write(l.hc_attn_mix, l.hc_attn_write, cur);
                auto * ffn_in = read(l.hc_ffn_read, l.ffn_norm, il);
                auto * shared = build_ffn(ffn_in,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
                cur = ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
                write(l.hc_ffn_mix, l.hc_ffn_write, cur);
            }
        } else {
            write(l.hc_attn_mix, l.hc_attn_write, cur);
            if (l.ffn_norm) {
                cur = read(l.hc_ffn_read, l.ffn_norm, il);
                if (shortcut) {
                    cur = build_moe(cur, shortcut, il);
                } else {
                    cur = build_ffn(cur,
                            l.ffn_up,   nullptr,
                            nullptr,    nullptr,
                            l.ffn_down, nullptr,
                            nullptr,
                            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                }
                write(l.hc_ffn_mix, l.hc_ffn_write, cur);
            }
        }
        cb(streams, "l_out", il);
    }
    if (il_end < n_layer) {
        return streams;
    }
    auto * out = read(model.hc_head_read, model.output_norm, -1);
    if (trimmed_l39) {
        res->t_h_nextn = out;
    } else if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = out;
        cb(out, "layer_inp", n_layer);
        ggml_build_forward_expand(gf, out);
    }
    return out;
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk_ab(llm_graph_input_mem_hybrid * inp) {
    const int il_begin = 0;
    const int il_end   = (int) n_layer;
    const int64_t n_stream = hparams.dsv4_hc_mult;
    const int64_t n_A = n_tokens / 2;
    const int64_t n_B = n_tokens - n_A;

    GGML_ASSERT(ubatch.n_seqs == 1 && ubatch.equal_seqs() && !cparams.training && cparams.causal_attn);
    GGML_ASSERT(n_A >= 64 && n_B >= 64 && n_B >= hparams.ssm_d_conv + (int64_t) cparams.n_rs_seq + 1);
    GGML_ASSERT(!(n_tokens >= 2 && n_tokens <= (int64_t) cparams.n_rs_seq + 1));

    auto * x = build_inp_embd(model.tok_embd);
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd * n_tokens), n_stream, n_embd * n_tokens, 1, 1);
    cb(streams, "hc_init", -1);
    // Keep hc_init in the first graph split (-sm tensor).
    ggml_build_forward_expand(gf, streams);

    ggml_tensor * streams_A = ggml_view_2d(ctx0, streams, n_stream, n_embd * n_A, streams->nb[1], 0);
    ggml_tensor * streams_B = ggml_view_2d(ctx0, streams, n_stream, n_embd * n_B, streams->nb[1], (size_t) n_A * n_embd * streams->nb[1]);

    auto read_s = [&](ggml_tensor * st, ggml_tensor * weights, ggml_tensor * norm, int64_t tok_cnt, int il) {
        auto * sum = build_lora_mm(weights, st);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, tok_cnt), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write_s = [&](ggml_tensor * st, ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update, int64_t tok_cnt) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd * tok_cnt);
        return ggml_add(ctx0, build_lora_mm(w, u), build_lora_mm(mix, st));
    };

    // Pending residual writes deferred across the opposite microbatch so each K3 large AR overlaps compute.
    ggml_tensor * pending_ffn_A            = nullptr;
    ggml_tensor * pending_ffn_B            = nullptr;
    ggml_tensor * pending_latent_up_A      = nullptr;
    ggml_tensor * pending_latent_up_B      = nullptr;
    ggml_tensor * pending_latent_B_norm_in = nullptr;
    ggml_tensor * pending_routed_norm_B    = nullptr;
    ggml_tensor * pending_latent_up_w_B    = nullptr;
    ggml_tensor * pending_mix_A            = nullptr;
    ggml_tensor * pending_write_A          = nullptr;
    ggml_tensor * pending_mix_B            = nullptr;
    ggml_tensor * pending_write_B          = nullptr;
    int           pending_il_A             = -1;
    int           pending_il_B             = -1;

    static const bool prefill_ab_full = getenv("LLAMA_NEMOCHONK_PREFILL_AB_FULL") == nullptr ||
        atoi(getenv("LLAMA_NEMOCHONK_PREFILL_AB_FULL")) != 0;
    static const bool prefill_moe_ab = getenv("LLAMA_NEMOCHONK_PREFILL_MOE_AB") != nullptr &&
        atoi(getenv("LLAMA_NEMOCHONK_PREFILL_MOE_AB")) != 0;
    static const bool moe_reorder = getenv("LLAMA_NEMOCHONK_MOE_REORDER") == nullptr ||
        atoi(getenv("LLAMA_NEMOCHONK_MOE_REORDER")) != 0;
    static const bool shard_latent_up = getenv("LLAMA_NEMOCHONK_SHARD_LATENT_UP") != nullptr &&
        atoi(getenv("LLAMA_NEMOCHONK_SHARD_LATENT_UP")) != 0;
    static const int split_shexp_env = getenv("LLAMA_NEMOCHONK_SPLIT_SHEXP") != nullptr
        ? (atoi(getenv("LLAMA_NEMOCHONK_SPLIT_SHEXP")) != 0 ? 1 : 0)
        : -1;
    const size_t n_tp_devs      = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ? model.get_split_state_ud.n_devices : 0;
    const bool   split_shexp    = n_tp_devs > 1 && (split_shexp_env >= 0 ? (split_shexp_env != 0) : (n_tp_devs <= 2));
    const bool   comb_b_fits    = (size_t)(hparams.moe_latent_size + n_embd) * (size_t) n_B * 2u <= 30ULL * 1024ULL * 1024ULL;
    const bool   latent_ab_fits = (size_t) hparams.moe_latent_size * (size_t) (n_A + n_B) * 2u <= 30ULL * 1024ULL * 1024ULL;
    const bool   use_moe_ab     = prefill_moe_ab && moe_reorder && split_shexp && !shard_latent_up && latent_ab_fits;
    const bool   use_ab_full    = prefill_ab_full && split_shexp && !shard_latent_up && comb_b_fits;

    auto flush_A = [&]() {
        if (pending_ffn_A) {
            ggml_tensor * upd = pending_latent_up_A ? ggml_add(ctx0, pending_ffn_A, pending_latent_up_A) : pending_ffn_A;
            streams_A = write_s(streams_A, pending_mix_A, pending_write_A, upd, n_A);
            cb(streams_A, "l_out_a", pending_il_A);
            pending_ffn_A       = nullptr;
            pending_latent_up_A = nullptr;
            pending_mix_A       = nullptr;
            pending_write_A     = nullptr;
            pending_il_A        = -1;
        }
    };
    auto flush_B = [&]() {
        if (pending_ffn_B) {
            ggml_tensor * lu_B = pending_latent_up_B;
            if (!lu_B && pending_latent_B_norm_in) {
                lu_B = build_lora_mm(pending_latent_up_w_B,
                        build_norm(pending_latent_B_norm_in, pending_routed_norm_B, nullptr, LLM_NORM_RMS, pending_il_B));
            }
            ggml_tensor * upd = lu_B ? ggml_add(ctx0, pending_ffn_B, lu_B) : pending_ffn_B;
            streams_B = write_s(streams_B, pending_mix_B, pending_write_B, upd, n_B);
            cb(streams_B, "l_out_b", pending_il_B);
            pending_ffn_B            = nullptr;
            pending_latent_up_B      = nullptr;
            pending_latent_B_norm_in = nullptr;
            pending_routed_norm_B    = nullptr;
            pending_latent_up_w_B    = nullptr;
            pending_mix_B            = nullptr;
            pending_write_B          = nullptr;
            pending_il_B             = -1;
        }
    };

    const int  trim_mode         = nemochonk_trim_l39_mode();
    const bool extract_final_inp = (size_t) n_layer < cparams.embeddings_layer_inp.size() &&
                                   cparams.embeddings_layer_inp[n_layer];
    ggml_tensor * out_ids = ggml_get_tensor(ctx0, "out_ids");
    const bool k3_spmd    = nemochonk_is_k3_spmd();
    if (k3_spmd && trim_mode >= 2 && !cparams.embeddings &&
            n_tokens >= 32 && n_outputs < n_tokens &&
            (!crop_before_nextn(out_ids) || extract_final_inp)) {
        GGML_ABORT("LLAMA_NEMOCHONK_TRIM_L39=2 requires symmetric crop_before_nextn across all K3 SPMD ranks");
    }
    const bool can_trim_l39 = trim_mode > 0 && (!k3_spmd || trim_mode >= 2) &&
                              !cparams.embeddings &&
                              !extract_final_inp &&
                              crop_before_nextn(out_ids) &&
                              n_tokens >= 32 &&
                              n_outputs < n_tokens;

    for (int il = il_begin; il < il_end; ++il) {
        const auto & l = model.layers[il];
        GGML_ASSERT(l.attn_norm != nullptr);
        const bool skip_last_wo = can_trim_l39 && il == il_end - 1 && n_outputs == 0;

        // Subgraph 1 (attn_A): flush il-1 A, run attention A, submit AR(wo_A) overlapping SG2.
        flush_A();
        auto * cur_A      = read_s(streams_A, l.hc_attn_read, l.attn_norm, n_A, il);
        auto * shortcut_A = l.hc_moe_read ? read_s(streams_A, l.hc_moe_read, l.ffn_pre_exp_norm, n_A, il) : nullptr;
        cb(cur_A, "attn_norm", il);
        ggml_build_forward_expand(gf, cur_A);
        if (shortcut_A && !skip_last_wo) {
            ggml_build_forward_expand(gf, shortcut_A);
        }
        ggml_tensor * qkv_tail  = nullptr;
        ggml_tensor * state_mid = nullptr;
        ggml_tensor * wo_A = hparams.is_recr(il)
            ? build_gdp_slice(inp->get_recr(), cur_A, il, n_A, true, false, nullptr, nullptr, &qkv_tail, &state_mid)
            : build_mqa_slice(inp, cur_A, il, 0, n_A);
        if (!skip_last_wo) {
            ggml_build_forward_expand(gf, wo_A);
        }

        // Subgraph 2 (attn_B): flush il-1 B, run attention B, submit AR(wo_B) overlapping SG3 (or next SG1).
        flush_B();
        auto * cur_B      = read_s(streams_B, l.hc_attn_read, l.attn_norm, n_B, il);
        auto * shortcut_B = l.hc_moe_read ? read_s(streams_B, l.hc_moe_read, l.ffn_pre_exp_norm, n_B, il) : nullptr;
        ggml_build_forward_expand(gf, cur_B);
        if (shortcut_B && !skip_last_wo) {
            ggml_build_forward_expand(gf, shortcut_B);
        }
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = ggml_concat(ctx0, cur_A, cur_B, 1);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }
        ggml_tensor * wo_B = hparams.is_recr(il)
            ? build_gdp_slice(inp->get_recr(), cur_B, il, n_B, false, true, qkv_tail, state_mid, nullptr, nullptr)
            : build_mqa_slice(inp, cur_B, il, n_A, n_B);
        if (!skip_last_wo) {
            ggml_build_forward_expand(gf, wo_B);
        }

        if (can_trim_l39 && il == il_end - 1) {
            if (n_outputs == 0) {
                // L39 GDN/attn state across both A and B is already expanded into gf; skip wo + MoE + HC + output_norm.
                auto * empty_out = ggml_get_rows(ctx0, cur_B, out_ids);
                res->t_h_nextn = empty_out;
                return empty_out;
            }
            auto * wo_out = ggml_get_rows(ctx0, ggml_concat(ctx0, wo_A, wo_B, 1), out_ids);
            auto * st_all = ggml_concat(ctx0,
                    ggml_reshape_2d(ctx0, streams_A, n_stream * n_embd, n_A),
                    ggml_reshape_2d(ctx0, streams_B, n_stream * n_embd, n_B), 1);
            auto * st_out = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, st_all, out_ids), n_stream, n_embd * n_outputs);
            st_out = write_s(st_out, l.hc_attn_mix, l.hc_attn_write, wo_out, n_outputs);
            if (l.ffn_norm) {
                auto * ffn_in = read_s(st_out, l.hc_ffn_read, l.ffn_norm, n_outputs, il);
                ggml_tensor * ffn_out = nullptr;
                if (shortcut_A) {
                    auto * sc_out = ggml_get_rows(ctx0, ggml_concat(ctx0, shortcut_A, shortcut_B, 1), out_ids);
                    ffn_out = build_moe(ffn_in, sc_out, il);
                } else {
                    ffn_out = build_ffn(ffn_in,
                            l.ffn_up,   nullptr,
                            nullptr,    nullptr,
                            l.ffn_down, nullptr,
                            nullptr,
                            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                }
                st_out = write_s(st_out, l.hc_ffn_mix, l.hc_ffn_write, ffn_out, n_outputs);
            }
            cb(st_out, "l_out", il);
            auto * out = read_s(st_out, model.hc_head_read, model.output_norm, n_outputs, -1);
            res->t_h_nextn = out;
            return out;
        }

        if (!l.ffn_norm) {
            // Attn-only: defer both residual writes to next layer's SG1/SG2.
            pending_ffn_A   = wo_A;
            pending_mix_A   = l.hc_attn_mix;
            pending_write_A = l.hc_attn_write;
            pending_il_A    = il;
            pending_ffn_B   = wo_B;
            pending_mix_B   = l.hc_attn_mix;
            pending_write_B = l.hc_attn_write;
            pending_il_B    = il;
        } else if (!shortcut_A) {
            // Subgraph 3 (dense_A): update streams_A with wo_A, run dense FFN A, submit AR(ffn_A).
            streams_A = write_s(streams_A, l.hc_attn_mix, l.hc_attn_write, wo_A, n_A);
            auto * ffn_in_A = read_s(streams_A, l.hc_ffn_read, l.ffn_norm, n_A, il);
            auto * ffn_A = build_ffn(ffn_in_A,
                    l.ffn_up,   nullptr,
                    nullptr,    nullptr,
                    l.ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            ggml_build_forward_expand(gf, ffn_A);

            // Subgraph 4 (dense_B): update streams_B with wo_B, run dense FFN B, submit AR(ffn_B).
            streams_B = write_s(streams_B, l.hc_attn_mix, l.hc_attn_write, wo_B, n_B);
            auto * ffn_in_B = read_s(streams_B, l.hc_ffn_read, l.ffn_norm, n_B, il);
            auto * ffn_B = build_ffn(ffn_in_B,
                    l.ffn_up,   nullptr,
                    nullptr,    nullptr,
                    l.ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            ggml_build_forward_expand(gf, ffn_B);

            pending_ffn_A   = ffn_A;
            pending_mix_A   = l.hc_ffn_mix;
            pending_write_A = l.hc_ffn_write;
            pending_il_A    = il;
            pending_ffn_B   = ffn_B;
            pending_mix_B   = l.hc_ffn_mix;
            pending_write_B = l.hc_ffn_write;
            pending_il_B    = il;
        } else {
            if (use_moe_ab) {
                // Subgraph 3 (MoE_AB): update streams_A with wo_A, keep ffn_in_A adjacent for HC_WRITE_READ fusion,
                // concat shortcut_AB, emit adjacent logits_AB/latent_AB for FUSED_MULTI_MM, run routed MoE AB,
                // submit AR(latent_AB) (3.0 MiB FP16 at n_tokens=2048) overlapping SG4.
                streams_A = write_s(streams_A, l.hc_attn_mix, l.hc_attn_write, wo_A, n_A);
                ggml_build_forward_expand(gf, streams_A);
                auto * ffn_in_A = read_s(streams_A, l.hc_ffn_read, l.ffn_norm, n_A, il);
                ggml_build_forward_expand(gf, ffn_in_A);
                auto * shortcut_AB = ggml_concat(ctx0, shortcut_A, shortcut_B, 1);
                ggml_build_forward_expand(gf, shortcut_AB);
                auto * logits_AB = build_lora_mm(l.ffn_gate_inp, shortcut_AB);
                auto * latent_AB = build_lora_mm(l.ffn_latent_down, shortcut_AB);
                ggml_build_forward_expand(gf, logits_AB);
                ggml_build_forward_expand(gf, latent_AB);
                latent_AB = build_moe_ffn(latent_AB,
                        l.ffn_gate_inp,
                        l.ffn_up_exps,
                        nullptr,
                        l.ffn_down_exps,
                        l.ffn_exp_probs_b,
                        hparams.n_expert, hparams.n_expert_used(il),
                        LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                        hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func,
                        il, logits_AB);
                ggml_build_forward_expand(gf, latent_AB);

                // Subgraph 4 (write/read B + shared_A): overlaps SG3's AR(latent_AB);
                // submits AR(shared_A) (6.0 MiB FP16 at n_tokens=2048).
                streams_B = write_s(streams_B, l.hc_attn_mix, l.hc_attn_write, wo_B, n_B);
                ggml_build_forward_expand(gf, streams_B);
                auto * ffn_in_B = read_s(streams_B, l.hc_ffn_read, l.ffn_norm, n_B, il);
                ggml_build_forward_expand(gf, ffn_in_B);
                auto * shared_A = build_ffn(ffn_in_A,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                ggml_build_forward_expand(gf, shared_A);

                // Subgraph 5 (latent_up_AB + shared_B): latent_up_AB reads MIRRORED latent_AB and hides SG4's AR(shared_A);
                // shared_B ends SG5 so AR(shared_B) (6.0 MiB FP16 at n_tokens=2048) overlaps next layer's SG1 (flush_A + attn_A).
                auto * latent_up_AB = build_lora_mm(l.ffn_latent_up,
                        build_norm(latent_AB, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il));
                ggml_build_forward_expand(gf, latent_up_AB);
                auto * shared_B = build_ffn(ffn_in_B,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                ggml_build_forward_expand(gf, shared_B);
                auto * latent_up_A = ggml_view_2d(ctx0, latent_up_AB, n_embd, n_A, latent_up_AB->nb[1], 0);
                auto * latent_up_B = ggml_view_2d(ctx0, latent_up_AB, n_embd, n_B, latent_up_AB->nb[1], (size_t) n_A * latent_up_AB->nb[1]);

                pending_ffn_A            = shared_A;
                pending_latent_up_A      = latent_up_A;
                pending_mix_A            = l.hc_ffn_mix;
                pending_write_A          = l.hc_ffn_write;
                pending_il_A             = il;
                pending_ffn_B            = shared_B;
                pending_latent_up_B      = latent_up_B;
                pending_latent_B_norm_in = nullptr;
                pending_routed_norm_B    = nullptr;
                pending_latent_up_w_B    = nullptr;
                pending_mix_B            = l.hc_ffn_mix;
                pending_write_B          = l.hc_ffn_write;
                pending_il_B             = il;
                continue;
            }

            // Subgraph 3 (MoE_A): update streams_A with wo_A, keep ffn_in_A adjacent for HC_WRITE_READ fusion, run routed MoE A, submit AR(latent_A).
            streams_A = write_s(streams_A, l.hc_attn_mix, l.hc_attn_write, wo_A, n_A);
            ggml_build_forward_expand(gf, streams_A);
            auto * ffn_in_A = read_s(streams_A, l.hc_ffn_read, l.ffn_norm, n_A, il);
            ggml_build_forward_expand(gf, ffn_in_A);
            auto * logits_A = build_lora_mm(l.ffn_gate_inp, shortcut_A);
            auto * latent_A = build_lora_mm(l.ffn_latent_down, shortcut_A);
            ggml_build_forward_expand(gf, logits_A);
            ggml_build_forward_expand(gf, latent_A);
            latent_A = build_moe_ffn(latent_A,
                    l.ffn_gate_inp,
                    l.ffn_up_exps,
                    nullptr,
                    l.ffn_down_exps,
                    l.ffn_exp_probs_b,
                    hparams.n_expert, hparams.n_expert_used(il),
                    LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il, logits_A);
            ggml_build_forward_expand(gf, latent_A);

            if (use_ab_full) {
                // Subgraph 4 (shared_A): overlaps SG3's AR(latent_A), submits AR(shared_A).
                auto * shared_A = build_ffn(ffn_in_A,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                ggml_build_forward_expand(gf, shared_A);

                // Subgraph 5 (latent_up_A + MoE_B + shared_B + concat comb_B):
                // latent_up_A reads MIRRORED latent_A; together with MoE_B + shared_B hides SG4's AR(shared_A).
                // One merged AR(comb_B) overlaps the next layer's SG1 (attn_A); latent_up_B is deferred to flush_B().
                streams_B = write_s(streams_B, l.hc_attn_mix, l.hc_attn_write, wo_B, n_B);
                ggml_build_forward_expand(gf, streams_B);
                auto * ffn_in_B = read_s(streams_B, l.hc_ffn_read, l.ffn_norm, n_B, il);
                ggml_build_forward_expand(gf, ffn_in_B);
                auto * latent_up_A = build_lora_mm(l.ffn_latent_up, build_norm(latent_A, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il));
                ggml_build_forward_expand(gf, latent_up_A);
                auto * logits_B = build_lora_mm(l.ffn_gate_inp, shortcut_B);
                auto * latent_B = build_lora_mm(l.ffn_latent_down, shortcut_B);
                ggml_build_forward_expand(gf, logits_B);
                ggml_build_forward_expand(gf, latent_B);
                latent_B = build_moe_ffn(latent_B,
                        l.ffn_gate_inp,
                        l.ffn_up_exps,
                        nullptr,
                        l.ffn_down_exps,
                        l.ffn_exp_probs_b,
                        hparams.n_expert, hparams.n_expert_used(il),
                        LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                        hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func,
                        il, logits_B);
                auto * shared_B = build_ffn(ffn_in_B,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                auto * comb_B = ggml_concat(ctx0, latent_B, shared_B, 0);
                ggml_build_forward_expand(gf, comb_B);

                auto * latent_B_m = ggml_view_2d(ctx0, comb_B, latent_B->ne[0], n_B, comb_B->nb[1], 0);
                auto * shared_B_m = ggml_view_2d(ctx0, comb_B, shared_B->ne[0], n_B, comb_B->nb[1], (size_t) latent_B->ne[0] * comb_B->nb[0]);
                pending_ffn_A            = shared_A;
                pending_latent_up_A      = latent_up_A;
                pending_mix_A            = l.hc_ffn_mix;
                pending_write_A          = l.hc_ffn_write;
                pending_il_A             = il;
                pending_ffn_B            = shared_B_m;
                pending_latent_up_B      = nullptr;
                pending_latent_B_norm_in = latent_B_m;
                pending_routed_norm_B    = l.ffn_routed_norm;
                pending_latent_up_w_B    = l.ffn_latent_up;
                pending_mix_B            = l.hc_ffn_mix;
                pending_write_B          = l.hc_ffn_write;
                pending_il_B             = il;
                continue;
            }

            // Subgraph 4 (MoE_B): update streams_B with wo_B, keep ffn_in_B adjacent for HC_WRITE_READ fusion, run routed MoE B, submit AR(latent_B).
            streams_B = write_s(streams_B, l.hc_attn_mix, l.hc_attn_write, wo_B, n_B);
            ggml_build_forward_expand(gf, streams_B);
            auto * ffn_in_B = read_s(streams_B, l.hc_ffn_read, l.ffn_norm, n_B, il);
            ggml_build_forward_expand(gf, ffn_in_B);
            auto * logits_B = build_lora_mm(l.ffn_gate_inp, shortcut_B);
            auto * latent_B = build_lora_mm(l.ffn_latent_down, shortcut_B);
            ggml_build_forward_expand(gf, logits_B);
            ggml_build_forward_expand(gf, latent_B);
            latent_B = build_moe_ffn(latent_B,
                    l.ffn_gate_inp,
                    l.ffn_up_exps,
                    nullptr,
                    l.ffn_down_exps,
                    l.ffn_exp_probs_b,
                    hparams.n_expert, hparams.n_expert_used(il),
                    LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il, logits_B);
            ggml_build_forward_expand(gf, latent_B);

            if (shard_latent_up) {
                // Subgraph 5 (shared_A + latent_up_A): no intervening PARTIAL op so get_i_delayed merges into AR(ffn_A).
                auto * shared_A = build_ffn(ffn_in_A,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                auto * latent_up_A = build_lora_mm(l.ffn_latent_up, build_norm(latent_A, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il));
                auto * ffn_A = ggml_add(ctx0, shared_A, latent_up_A);
                ggml_build_forward_expand(gf, ffn_A);

                // Subgraph 6 (shared_B + latent_up_B): no intervening PARTIAL op so get_i_delayed merges into AR(ffn_B).
                auto * shared_B = build_ffn(ffn_in_B,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                auto * latent_up_B = build_lora_mm(l.ffn_latent_up, build_norm(latent_B, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il));
                auto * ffn_B = ggml_add(ctx0, shared_B, latent_up_B);
                ggml_build_forward_expand(gf, ffn_B);

                pending_ffn_A       = ffn_A;
                pending_latent_up_A = nullptr;
                pending_mix_A       = l.hc_ffn_mix;
                pending_write_A     = l.hc_ffn_write;
                pending_il_A        = il;
                pending_ffn_B       = ffn_B;
                pending_latent_up_B = nullptr;
                pending_mix_B       = l.hc_ffn_mix;
                pending_write_B     = l.hc_ffn_write;
                pending_il_B        = il;
            } else {
                // Subgraph 5 (shared_A): run shared expert A, submit AR(shared_A) overlapping SG6.
                auto * shared_A = build_ffn(ffn_in_A,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                ggml_build_forward_expand(gf, shared_A);

                // Subgraph 6 (latent_up_A + latent_up_B + shared_B): expand latent_up first so shared_B ends SG6.
                auto * latent_up_A = build_lora_mm(l.ffn_latent_up, build_norm(latent_A, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il));
                auto * latent_up_B = build_lora_mm(l.ffn_latent_up, build_norm(latent_B, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il));
                ggml_build_forward_expand(gf, latent_up_A);
                ggml_build_forward_expand(gf, latent_up_B);
                auto * shared_B = build_ffn(ffn_in_B,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                ggml_build_forward_expand(gf, shared_B);

                pending_ffn_A       = shared_A;
                pending_latent_up_A = latent_up_A;
                pending_mix_A       = l.hc_ffn_mix;
                pending_write_A     = l.hc_ffn_write;
                pending_il_A        = il;
                pending_ffn_B       = shared_B;
                pending_latent_up_B = latent_up_B;
                pending_mix_B       = l.hc_ffn_mix;
                pending_write_B     = l.hc_ffn_write;
                pending_il_B        = il;
            }
        }
    }

    flush_A();
    auto * out_A = read_s(streams_A, model.hc_head_read, model.output_norm, n_A, -1);
    ggml_build_forward_expand(gf, out_A);
    flush_B();
    auto * out_B = read_s(streams_B, model.hc_head_read, model.output_norm, n_B, -1);
    auto * out = ggml_concat(ctx0, out_A, out_B, 1);
    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = out;
        cb(out, "layer_inp", n_layer);
        ggml_build_forward_expand(gf, out);
    }
    return out;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    const bool has_3tap = model.nextn_proj_pre != nullptr;
    const bool use_3tap = has_3tap && hc_in != nullptr && hc_in->data != nullptr && hc_in->n_rows > 0;

    ggml_tensor * e = nullptr;
    ggml_tensor * h = nullptr;
    if (use_3tap) {
        auto input = std::make_unique<llm_graph_input_nemochonk_3tap>(n_embd, hc_in);
        if (ubatch.token) {
            input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            ggml_set_input(input->tokens);
        } else {
            input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(input->embd);
        }
        input->taps = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 3 * n_embd, n_tokens);
        ggml_set_input(input->taps);
        ggml_set_name(input->taps, "mtp_3tap_input");
        e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;

        // Exact spark.cu v7 3-Tap Zero-Init Residual EAGLE-3 fusion (step 0 / trunk-fed only):
        //   taps = [tap0(L3_inp), tap1(L21_inp), h2(L40_out)]  ([3 * n_embd, n_tokens])
        //   h_cat = concat(rms_norm_unit(tap0), rms_norm_unit(tap1), rms_norm_unit(h2))
        //   h_fused = h2 + nextn_proj_pre @ h_cat
        auto * taps_3d   = ggml_reshape_3d(ctx0, input->taps, n_embd, 3, n_tokens);
        auto * taps_unit = ggml_rms_norm(ctx0, taps_3d, hparams.f_norm_rms_eps);
        auto * h_cat     = ggml_reshape_2d(ctx0, taps_unit, 3 * n_embd, n_tokens);
        auto * delta     = build_lora_mm(model.nextn_proj_pre, h_cat);
        auto * h2        = ggml_cont_2d(ctx0,
                ggml_view_2d(ctx0, input->taps, n_embd, n_tokens, input->taps->nb[1], (size_t) (2 * n_embd) * input->taps->nb[0]),
                n_embd, n_tokens);
        h = ggml_add(ctx0, h2, delta);
        cb(h, "mtp_h_3tap", il);
        res->add_input(std::move(input));
    } else {
        auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        if (ubatch.token) {
            input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            ggml_set_input(input->tokens);
        } else {
            input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(input->embd);
            input->embd_in = true;
        }
        input->h = build_inp_embd_state(input.get(), n_embd);
        e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
        h = input->h;
        res->add_input(std::move(input));
        if (has_3tap) {
            res->add_input(std::make_unique<llm_graph_input_nemochonk_3tap_guard>());
        }
    }

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);

    const bool trim_mtp = nemochonk_trim_mtp_enabled() &&
                          !cparams.embeddings &&
                          !cparams.training;
    ggml_tensor * out_ids = ggml_get_tensor(ctx0, "out_ids");
    if (trim_mtp && out_ids != nullptr && n_outputs == 0) {
        const auto * attn      = inp->get_attn();
        const auto * mctx_cur  = attn ? attn->mctx : nullptr;
        const auto * idx_cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
        if (attn != nullptr && mctx_cur != nullptr && idx_cache != nullptr &&
                attn->get_k_idxs() != nullptr && attn->get_v_idxs() != nullptr &&
                !attn->self_k_rot[il] && !attn->self_v_rot[il]) {
            // MTP catch-up prefill (n_outputs == 0): populate KV + indexer K cache only; skip Q/FA/wo/MoE/head.
            auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
            auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
            if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
                k = ggml_div(ctx0, k, scale);
            }
            if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
                v = ggml_div(ctx0, v, scale);
            }
            ggml_build_forward_expand(gf, v);
            ggml_build_forward_expand(gf, k);
            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, attn->get_k_idxs(), il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, attn->get_v_idxs(), il));

            const int64_t dim = hparams.indexer_head_size;
            auto * ik = build_lora_mm(l.indexer_attn_k, cur);
            ik = build_norm(ik, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
            ik = ggml_reshape_3d(ctx0, ik, dim, 1, n_tokens);
            ggml_build_forward_expand(gf, idx_cache->cpy_k(ctx0, ik, attn->get_k_idxs(), il));

            auto * empty_out = ggml_get_rows(ctx0, x, out_ids);
            res->t_h_nextn = crop_after_nextn(out_ids) ? x : empty_out;
            return empty_out;
        }
    }

    auto * attn_out = build_mqa(inp, cur, il);
    if (trim_mtp && out_ids != nullptr && n_outputs > 0 && n_outputs < n_tokens) {
        // MTP deferred-merge / partial-output step: KV + indexer cache already updated for all n_tokens;
        // run residual + MoE + shared_head_norm only on the output row(s).
        auto * x_out    = ggml_get_rows(ctx0, x, out_ids);
        auto * a_out    = ggml_get_rows(ctx0, attn_out, out_ids);
        auto * residual = ggml_add(ctx0, x_out, a_out);
        cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * routed = l.ffn_pre_exp_norm ? build_norm(x_out, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
        cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
        cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
        if (crop_after_nextn(out_ids)) {
            // dft_dev_h_chain expects [n_embd, n_tokens] with output rows populated at out_ids.
            auto * full_h = ggml_set_rows(ctx0, ggml_dup(ctx0, x), cur, out_ids);
            ggml_build_forward_expand(gf, full_h);
            res->t_h_nextn = full_h;
        } else {
            res->t_h_nextn = cur;
        }
        return cur;
    }
    auto * residual = ggml_add(ctx0, x, attn_out);
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * top_k = build_indexer_top_k(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, nullptr, top_k, top_k ? hparams.indexer_top_k : 0);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa_slice(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor * x,
        int il,
        int64_t tok_off,
        int64_t tok_count) {
    const auto & l = model.layers[il];
    const auto * attn = inp->get_attn();
    const auto * mctx_cur = attn->mctx;

    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, tok_count);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), tok_count);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), tok_count);

    ggml_tensor * k_idxs_s = ggml_view_1d(ctx0, attn->get_k_idxs(), tok_count, (size_t) tok_off * attn->get_k_idxs()->nb[0]);
    ggml_tensor * v_idxs_s = ggml_view_1d(ctx0, attn->get_v_idxs(), tok_count, (size_t) tok_off * attn->get_v_idxs()->nb[0]);

    auto * mask = build_indexer_mask_slice(inp, x, il, tok_off, tok_count, k_idxs_s);

    if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
        k = ggml_div(ctx0, k, scale);
    }
    if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
        v = ggml_div(ctx0, v, scale);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, k_idxs_s, il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, v_idxs_s, il));

    ggml_tensor * k_all = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v_all = mctx_cur->get_v(ctx0, il);

    ggml_tensor * mask_raw = attn->self_attn_mask.raw;
    ggml_tensor * mask_s = ggml_view_2d(ctx0, mask_raw, mask_raw->ne[0], tok_count, mask_raw->nb[1], (size_t) tok_off * mask_raw->nb[1]);
    ggml_tensor * kq_mask = mask ? mask : mask_s;

    ggml_tensor * cur = build_attn_mha(q, k_all, v_all, kq_mask, attn->self_attn_mask.rows, nullptr, nullptr, nullptr, nullptr,
            mask ? hparams.indexer_top_k : 0, 1.0f/sqrtf(n_embd_head_k), il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cb(cur, "kqv_out", il);

    return build_lora_mm(l.wo, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, latent);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    // Finalize routed MoE PARTIAL before shared so shared and latent_up merge into one AR.
    ggml_build_forward_expand(gf, latent);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    ggml_tensor * weights_mm = nullptr;
    if (cache->get_n_kv() > hparams.indexer_top_k) {
        weights_mm = build_lora_mm(l.indexer_proj, x);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, weights_mm);
    }
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, weights_mm, 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask_slice(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor * x,
        int il,
        int64_t tok_off,
        int64_t tok_count,
        ggml_tensor * k_idxs_s) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, tok_count);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, k_idxs_s, il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    GGML_ASSERT(streams == 1);
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tok_count, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tok_count, 1, streams);

    auto * mask_raw = attn->self_attn_mask.raw;
    auto * mask_s = ggml_view_2d(ctx0, mask_raw, mask_raw->ne[0], tok_count, mask_raw->nb[1], (size_t) tok_off * mask_raw->nb[1]);
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask_s->type == GGML_TYPE_F16 ? mask_s : ggml_cast(ctx0, mask_s, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask_s, indices, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    static const bool rect_gdp = getenv("LLAMA_NEMOCHONK_RECT_GDP") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_RECT_GDP")) != 0;
    static const bool gdn_r3   = getenv("LLAMA_NEMOCHONK_GDN_R3")   == nullptr || atoi(getenv("LLAMA_NEMOCHONK_GDN_R3"))   != 0;

    auto * q_mm     = build_lora_mm(l.wq, x);
    auto * k_mm     = build_lora_mm(l.wk, x);
    auto * v_mm     = build_lora_mm(l.wv, x);
    auto * wg       = build_lora_mm(l.wg, x);
    auto * beta_mm  = build_lora_mm(l.ssm_beta,  x);
    auto * alpha_mm = build_lora_mm(l.ssm_alpha, x);
    ggml_build_forward_expand(gf, q_mm);
    ggml_build_forward_expand(gf, k_mm);
    ggml_build_forward_expand(gf, v_mm);
    ggml_build_forward_expand(gf, wg);
    ggml_build_forward_expand(gf, beta_mm);
    ggml_build_forward_expand(gf, alpha_mm);
    auto * qkv = ggml_concat(ctx0, q_mm, k_mm, 0);
    qkv = ggml_concat(ctx0, qkv, v_mm, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);

    // Emit rs_replay pending-input gathers before conv so GDN_REPLAY_GATHER can piggyback onto ssm_conv_state.
    int64_t n_pend = 0;
    ggml_tensor * ck  = nullptr;
    ggml_tensor * cv  = nullptr;
    ggml_tensor * cgb = nullptr;
    ggml_tensor * pk  = nullptr;
    ggml_tensor * pv  = nullptr;
    ggml_tensor * pgb = nullptr;
    if (rect_gdp && cparams.rs_replay) {
        n_pend = (cparams.n_rs_seq + 1) * r;
        ggml_tensor * spk  = inp->mctx->get_spk_l(il);
        ggml_tensor * spv  = inp->mctx->get_spv_l(il);
        ggml_tensor * spgb = inp->mctx->get_spgb_l(il);
        ck  = ggml_reshape_4d(ctx0, spk,  d, h, n_pend,   spk->ne[1]);
        cv  = ggml_reshape_4d(ctx0, spv,  v, h, n_pend,   spv->ne[1]);
        cgb = ggml_reshape_4d(ctx0, spgb, 1, h, 2*n_pend, spgb->ne[1]);
        const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
            return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], s, nullptr, true), c->ne[0], c->ne[1], c->ne[2], s);
        };
        pk  = gather(spk,  ck);
        pv  = gather(spv,  cv);
        pgb = gather(spgb, cgb);
        ggml_build_forward_expand(gf, pk);
        ggml_build_forward_expand(gf, pv);
        ggml_build_forward_expand(gf, pgb);
    }

    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    ggml_build_forward_expand(gf, mixed);

    // Build per-step [width, h, 1, n_tokens] views and concat along dim 2 so -sm tensor
    // unambiguously keeps dim 1 (head dimension h) as the split axis.
    auto part = [&](int64_t offset, int64_t width, int64_t steps) -> ggml_tensor * {
        ggml_tensor * acc = ggml_view_4d(ctx0, mixed, width, h, 1, n_tokens,
                width*mixed->nb[0], mixed->nb[1], mixed->nb[1], offset*mixed->nb[0]);
        for (int64_t ri = 1; ri < steps; ++ri) {
            auto * slice = ggml_view_4d(ctx0, mixed, width, h, 1, n_tokens,
                    width*mixed->nb[0], mixed->nb[1], mixed->nb[1], (offset + ri*width*h)*mixed->nb[0]);
            acc = ggml_concat(ctx0, acc, slice, 2);
        }
        return acc;
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, alpha_mm, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);
    auto * beta_raw = ggml_sigmoid(ctx0, beta_mm);
    ggml_tensor * beta = ggml_view_4d(ctx0, beta_raw, 1, h, 1, n_tokens,
            beta_raw->nb[0], beta_raw->nb[1], beta_raw->nb[1], 0);
    for (int64_t ri = 1; ri < r; ++ri) {
        auto * slice = ggml_view_4d(ctx0, beta_raw, 1, h, 1, n_tokens,
                beta_raw->nb[0], beta_raw->nb[1], beta_raw->nb[1], ri*h*beta_raw->nb[0]);
        beta = ggml_concat(ctx0, beta, slice, 2);
    }

    auto * states = inp->mctx->get_s_l(il);
    ggml_tensor * out = nullptr;
    if (rect_gdp) {
        auto * q4 = ggml_reshape_4d(ctx0, q,     d, h, t*r, s);
        auto * k4 = ggml_reshape_4d(ctx0, k,     d, h, t*r, s);
        auto * v4 = ggml_reshape_4d(ctx0, value, v, h, t*r, s);
        auto * g4 = ggml_reshape_4d(ctx0, g,     1, h, t*r, s);
        auto * b4 = ggml_reshape_4d(ctx0, beta,  1, h, t*r, s);
        auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, v, h, s);
        const auto kv_head = inp->mctx->get_head();
        const int64_t n_tokens_gdn = t * r;
        const size_t row_size = ggml_row_size(states->type, hparams.n_embd_s());
        ggml_tensor * state_dst = ggml_view_2d(ctx0, states, hparams.n_embd_s(), s, states->nb[1], kv_head * row_size);
        if (cparams.rs_replay) {
            const bool keep = t >= 2 && t <= (int64_t) cparams.n_rs_seq + 1;
            ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q4, k4, v4, g4, b4, state, pk, pv, pgb, inp->rep_n, keep);
            if (gdn_r3 && r == 3) {
                ((int32_t *) result->op_params)[3] = (int32_t) r;
            }
            out = ggml_view_4d(ctx0, result,
                    v, h, n_tokens_gdn, s,
                    ggml_row_size(result->type, v),
                    ggml_row_size(result->type, v * h),
                    ggml_row_size(result->type, v * h * n_tokens_gdn), 0);
            cb(out, "attn_output", il);
            ggml_tensor * new_state = ggml_view_2d(ctx0, result,
                    hparams.n_embd_s(), s,
                    ggml_row_size(result->type, hparams.n_embd_s()),
                    ggml_row_size(result->type, v * h * n_tokens_gdn * s));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));
            const int64_t n_st = std::min(n_tokens_gdn, n_pend);
            const auto store = [&](ggml_tensor * x_src, ggml_tensor * c, int64_t t0) {
                ggml_tensor * x_st = ggml_view_4d(ctx0, x_src, x_src->ne[0], x_src->ne[1], n_st, s, x_src->nb[1], x_src->nb[2], x_src->nb[3], 0);
                ggml_tensor * dst  = ggml_view_4d(ctx0, c,     x_src->ne[0], x_src->ne[1], n_st, s, c->nb[1],     c->nb[2],     c->nb[3],
                        kv_head * c->nb[3] + t0 * c->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
            };
            store(k4, ck,  0);
            store(v4, cv,  0);
            store(g4, cgb, 0);
            store(b4, cgb, n_pend);
        } else {
            GGML_ASSERT(cparams.n_rs_seq == 0);
            ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q4, k4, v4, g4, b4, state, nullptr, nullptr, nullptr, nullptr, false);
            if (gdn_r3 && r == 3) {
                ((int32_t *) result->op_params)[3] = (int32_t) r;
            }
            out = ggml_view_4d(ctx0, result,
                    v, h, n_tokens_gdn, s,
                    ggml_row_size(result->type, v),
                    ggml_row_size(result->type, v * h),
                    ggml_row_size(result->type, v * h * n_tokens_gdn), 0);
            ggml_tensor * new_state = ggml_view_2d(ctx0, result,
                    hparams.n_embd_s(), s,
                    ggml_row_size(result->type, hparams.n_embd_s()),
                    ggml_row_size(result->type, v * h * n_tokens_gdn * s));
            cb(out, "attn_output", il);
            cb(new_state, "new_state", il);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));
        }
    } else {
        // fallback square state (LLAMA_NEMOCHONK_RECT_GDP=0)
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
        auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
        out = build_recurrent_attn(inp, states,
                ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, value, d, h, t*r, s),
                ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
                ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    }
    // wg was already emitted alongside q_mm/k_mm/v_mm for FUSED_MULTI_MUL_MAT; CONT -> SILU -> MUL -> RMS_NORM -> MUL stay adjacent.
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, wg));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp_slice(
        llm_graph_input_rs * inp,
        ggml_tensor * x,
        int il,
        int64_t tok_count,
        bool is_A,
        bool is_B,
        ggml_tensor * qkv_tail_in,
        ggml_tensor * state_in,
        ggml_tensor ** qkv_tail_out,
        ggml_tensor ** state_out) {
    GGML_ASSERT(is_A != is_B);
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner / h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t s = ubatch.n_seqs;
    const int64_t n_conv = hparams.ssm_d_conv - 1;
    const int64_t channels = h * (d + r * (d + v));
    GGML_ASSERT(s == 1 && ubatch.equal_seqs() && tok_count >= n_conv);

    static const bool gdn_r3 = getenv("LLAMA_NEMOCHONK_GDN_R3") == nullptr || atoi(getenv("LLAMA_NEMOCHONK_GDN_R3")) != 0;

    auto * q_mm = build_lora_mm(l.wq, x);
    auto * k_mm = build_lora_mm(l.wk, x);
    auto * v_mm = build_lora_mm(l.wv, x);
    auto * wg   = build_lora_mm(l.wg, x);
    ggml_build_forward_expand(gf, q_mm);
    ggml_build_forward_expand(gf, k_mm);
    ggml_build_forward_expand(gf, v_mm);
    ggml_build_forward_expand(gf, wg);
    auto * qkv = ggml_concat(ctx0, q_mm, k_mm, 0);
    qkv = ggml_concat(ctx0, qkv, v_mm, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, tok_count, s);

    int64_t n_pend = 0;
    ggml_tensor * ck  = nullptr;
    ggml_tensor * cv  = nullptr;
    ggml_tensor * cgb = nullptr;
    ggml_tensor * pk  = nullptr;
    ggml_tensor * pv  = nullptr;
    ggml_tensor * pgb = nullptr;
    if (cparams.rs_replay) {
        n_pend = (cparams.n_rs_seq + 1) * r;
        ggml_tensor * spk  = inp->mctx->get_spk_l(il);
        ggml_tensor * spv  = inp->mctx->get_spv_l(il);
        ggml_tensor * spgb = inp->mctx->get_spgb_l(il);
        ck  = ggml_reshape_4d(ctx0, spk,  d, h, n_pend,   spk->ne[1]);
        cv  = ggml_reshape_4d(ctx0, spv,  v, h, n_pend,   spv->ne[1]);
        cgb = ggml_reshape_4d(ctx0, spgb, 1, h, 2*n_pend, spgb->ne[1]);
        if (is_A) {
            const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
                return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], s, nullptr, true), c->ne[0], c->ne[1], c->ne[2], s);
            };
            pk  = gather(spk,  ck);
            pv  = gather(spv,  cv);
            pgb = gather(spgb, cgb);
            ggml_build_forward_expand(gf, pk);
            ggml_build_forward_expand(gf, pv);
            ggml_build_forward_expand(gf, pgb);
        }
    }

    ggml_tensor * conv_states_all = inp->mctx->get_r_l(il);
    const auto kv_head = inp->mctx->get_head();
    ggml_tensor * conv = nullptr;
    if (is_A) {
        GGML_ASSERT(qkv_tail_out != nullptr);
        if (cparams.rs_replay) {
            const int64_t n_hist = n_conv + cparams.n_rs_seq + 1;
            GGML_ASSERT(conv_states_all->ne[0] == channels * n_hist);
            ggml_tensor * hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], s);
            ggml_tensor * hist = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, s);
            cb(hist, "conv_hist", il);
            ggml_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
            GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);
            ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, win_cols), qkv, 1);
            conv = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
        } else {
            GGML_ASSERT(cparams.n_rs_seq == 0);
            ggml_tensor * conv_states = ggml_reshape_3d(ctx0, build_rs(inp, conv_states_all, hparams.n_embd_r(), s), n_conv, channels, s);
            conv = ggml_concat(ctx0, conv_states, ggml_transpose(ctx0, qkv), 0);
        }
        cb(conv, "conv_input", il);
    } else {
        GGML_ASSERT(qkv_tail_in != nullptr && state_in != nullptr);
        ggml_tensor * cols = ggml_concat(ctx0, qkv_tail_in, qkv, 1);
        conv = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
        cb(conv, "conv_input", il);
        if (cparams.rs_replay) {
            const int64_t n_hist = n_conv + cparams.n_rs_seq + 1;
            GGML_ASSERT(conv_states_all->ne[0] == channels * n_hist);
            ggml_tensor * tail = ggml_view_3d(ctx0, cols, channels, n_conv, s, cols->nb[1], cols->nb[2],
                    (size_t) tok_count * cols->nb[1]);
            ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_hist, conv_states_all->ne[1]);
            ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, n_conv, s, hist_all->nb[1], hist_all->nb[2],
                    (size_t) kv_head * hist_all->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));
        } else {
            GGML_ASSERT(cparams.n_rs_seq == 0);
            build_conv_state_store(inp, conv_states_all, conv, n_conv, 0);
        }
    }
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    ggml_build_forward_expand(gf, mixed);
    if (is_A) {
        // Materialize contiguous [channels, n_conv, s] tail so qkv can be freed before SG2.
        ggml_tensor * qkv_tail_view = ggml_view_3d(ctx0, qkv, channels, n_conv, s,
                qkv->nb[1], qkv->nb[2], (size_t) (tok_count - n_conv) * qkv->nb[1]);
        *qkv_tail_out = ggml_cont(ctx0, qkv_tail_view);
        ggml_build_forward_expand(gf, *qkv_tail_out);
    }

    auto * beta_mm  = build_lora_mm(l.ssm_beta,  x);
    auto * alpha_mm = build_lora_mm(l.ssm_alpha, x);
    ggml_build_forward_expand(gf, beta_mm);
    ggml_build_forward_expand(gf, alpha_mm);

    auto part = [&](int64_t offset, int64_t width, int64_t steps) -> ggml_tensor * {
        ggml_tensor * acc = ggml_view_4d(ctx0, mixed, width, h, 1, tok_count,
                width*mixed->nb[0], mixed->nb[1], mixed->nb[1], offset*mixed->nb[0]);
        for (int64_t ri = 1; ri < steps; ++ri) {
            auto * slice = ggml_view_4d(ctx0, mixed, width, h, 1, tok_count,
                    width*mixed->nb[0], mixed->nb[1], mixed->nb[1], (offset + ri*width*h)*mixed->nb[0]);
            acc = ggml_concat(ctx0, acc, slice, 2);
        }
        return acc;
    };
    auto * q = build_gdn_l2_norm(ctx0, part(0, d, 1), 1e-6f);
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, alpha_mm, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, tok_count), 0, r - 1, 0, 0);
    auto * beta_raw = ggml_sigmoid(ctx0, beta_mm);
    ggml_tensor * beta = ggml_view_4d(ctx0, beta_raw, 1, h, 1, tok_count,
            beta_raw->nb[0], beta_raw->nb[1], beta_raw->nb[1], 0);
    for (int64_t ri = 1; ri < r; ++ri) {
        auto * slice = ggml_view_4d(ctx0, beta_raw, 1, h, 1, tok_count,
                beta_raw->nb[0], beta_raw->nb[1], beta_raw->nb[1], ri*h*beta_raw->nb[0]);
        beta = ggml_concat(ctx0, beta, slice, 2);
    }

    auto * q4 = ggml_reshape_4d(ctx0, q,     d, h, tok_count*r, s);
    auto * k4 = ggml_reshape_4d(ctx0, k,     d, h, tok_count*r, s);
    auto * v4 = ggml_reshape_4d(ctx0, value, v, h, tok_count*r, s);
    auto * g4 = ggml_reshape_4d(ctx0, g,     1, h, tok_count*r, s);
    auto * b4 = ggml_reshape_4d(ctx0, beta,  1, h, tok_count*r, s);

    auto * states = inp->mctx->get_s_l(il);
    const int64_t n_tokens_gdn = tok_count * r;
    const size_t row_size = ggml_row_size(states->type, hparams.n_embd_s());
    ggml_tensor * state_dst = ggml_view_2d(ctx0, states, hparams.n_embd_s(), s, states->nb[1], kv_head * row_size);

    ggml_tensor * state = is_A
        ? ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, v, h, s)
        : state_in;
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q4, k4, v4, g4, b4, state,
            is_A && cparams.rs_replay ? pk : nullptr,
            is_A && cparams.rs_replay ? pv : nullptr,
            is_A && cparams.rs_replay ? pgb : nullptr,
            is_A && cparams.rs_replay ? inp->rep_n : nullptr,
            false);
    if (gdn_r3 && r == 3) {
        ((int32_t *) result->op_params)[3] = (int32_t) r;
    }
    ggml_tensor * out = ggml_view_4d(ctx0, result,
            v, h, n_tokens_gdn, s,
            ggml_row_size(result->type, v),
            ggml_row_size(result->type, v * h),
            ggml_row_size(result->type, v * h * n_tokens_gdn), 0);
    ggml_tensor * new_state = ggml_view_2d(ctx0, result,
            hparams.n_embd_s(), s,
            ggml_row_size(result->type, hparams.n_embd_s()),
            ggml_row_size(result->type, v * h * n_tokens_gdn * s));
    cb(out, "attn_output", il);
    if (is_B && !cparams.rs_replay) {
        cb(new_state, "new_state", il);
    }
    // Commit mid-state to state_dst in SG1 so SG2 reads a clean nr=1 [d,v,h,s] view (avoiding new_state's nr=d reshape assert).
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));
    if (is_A && state_out != nullptr) {
        *state_out = ggml_reshape_4d(ctx0, state_dst, d, v, h, s);
    }
    if (is_B && cparams.rs_replay) {
        const int64_t n_st = std::min(n_tokens_gdn, n_pend);
        const auto store = [&](ggml_tensor * x_src, ggml_tensor * c, int64_t t0) {
            ggml_tensor * x_st = ggml_view_4d(ctx0, x_src, x_src->ne[0], x_src->ne[1], n_st, s, x_src->nb[1], x_src->nb[2], x_src->nb[3], 0);
            ggml_tensor * dst  = ggml_view_4d(ctx0, c,     x_src->ne[0], x_src->ne[1], n_st, s, c->nb[1],     c->nb[2],     c->nb[3],
                    kv_head * c->nb[3] + t0 * c->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
        };
        store(k4, ck,  0);
        store(v4, cv,  0);
        store(g4, cgb, 0);
        store(b4, cgb, n_pend);
    }

    out = ggml_view_3d(ctx0, out, v, h, tok_count, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, tok_count);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, wg));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, tok_count), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, tok_count), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
