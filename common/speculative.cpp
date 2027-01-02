#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <iomanip>
#include <map>
#include <random>
#include <regex>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// the backend candidates of a draft row have a NaN or +inf logit: a NaN hidden state, the sampler chain cannot order such a row
static bool spec_row_finite(llama_context * ctx, int32_t idx) {
    const float * logits = llama_get_sampled_logits_ith(ctx, idx);
    if (logits == nullptr) {
        return true; // no backend candidates: the full row is not scanned
    }

    const uint32_t n = llama_get_sampled_logits_count_ith(ctx, idx);
    for (uint32_t k = 0; k < n; ++k) {
        if (std::isnan(logits[k]) || logits[k] == INFINITY) {
            return false;
        }
    }

    return true;
}


static int32_t spec_mtp_top_k() {
    static const int32_t k = []() -> int32_t {
        const char * v = getenv("LLAMA_MTP_TOP_K");
        if (v == nullptr || v[0] == '\0') {
            return 16;
        }
        return std::max<int32_t>(10, std::min<int32_t>(64, atoi(v)));
    }();
    return k;
}

static bool spec_mtp_tp6_enabled() {
    static const bool enabled = []() -> bool {
        const char * k3_env = getenv("GGML_CUDA_K3_RANK");
        if (k3_env == nullptr || k3_env[0] == '\0') {
            return false;
        }
        const int r = atoi(k3_env);
        if (r < 0 || r >= 3) {
            return false;
        }
        const char * v = getenv("LLAMA_MTP_TP6");
        return v != nullptr && atoi(v) != 0;
    }();
    return enabled;
}

static common_speculative_spmd_dft_hooks g_spmd_dft_hooks{};
static std::atomic<bool>                 g_spmd_dft_hooks_set{false};

void common_speculative_set_spmd_dft_hooks(const common_speculative_spmd_dft_hooks * hooks) {
    if (hooks != nullptr) {
        g_spmd_dft_hooks = *hooks;
        g_spmd_dft_hooks_set.store(true, std::memory_order_release);
    } else {
        g_spmd_dft_hooks_set.store(false, std::memory_order_release);
        g_spmd_dft_hooks = {};
    }
}

static bool spec_mtp_ctx_copy_enabled() {
    static const bool enabled = []() -> bool {
        const char * v = getenv("LLAMA_MTP_CTX_COPY");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

static int32_t spec_mtp_ctx_copy_max_draft() {
    static const int32_t max_d = []() -> int32_t {
        if (!spec_mtp_ctx_copy_enabled()) {
            return 0;
        }
        const char * v = getenv("LLAMA_MTP_CTX_COPY_MAX");
        // Default 8 (verify T <= 8 -> at most 7 drafted tokens, staying inside LLAMA_GRAPH_SLOT_MAX_TOKENS=8 and K3_SMALL).
        const int32_t raw = (v != nullptr && v[0] != '\0') ? atoi(v) : 8;
        if (raw <= 0) {
            return 0;
        }
        return std::min<int32_t>(raw, 7);
    }();
    return max_d;
}

static int32_t spec_mtp_ctx_copy_min_ngram() {
    static const int32_t min_k = []() -> int32_t {
        const char * v = getenv("LLAMA_MTP_CTX_COPY_MIN_NGRAM");
        if (v == nullptr || v[0] == '\0') {
            return 6;
        }
        return std::max<int32_t>(3, std::min<int32_t>(12, atoi(v)));
    }();
    return min_k;
}

static int32_t spec_mtp_ctx_copy_t2_ngram() {
    static const int32_t k = []() -> int32_t {
        const char * v = getenv("LLAMA_MTP_CTX_COPY_T2_NGRAM");
        if (v == nullptr || v[0] == '\0') {
            return 4;
        }
        const int32_t raw = atoi(v);
        if (raw <= 0) {
            return 0;
        }
        return std::max<int32_t>(3, std::min<int32_t>(12, raw));
    }();
    return k;
}

static int32_t spec_mtp_ctx_copy_t2_max_draft() {
    static const int32_t max_d = []() -> int32_t {
        const char * v = getenv("LLAMA_MTP_CTX_COPY_T2_MAX_DRAFT");
        // Default 3 drafted tokens (d0 + 2 copied -> verify T=4 bucket, avoiding T=8 verify penalty).
        const int32_t raw = (v != nullptr && v[0] != '\0') ? atoi(v) : 3;
        if (raw <= 1) {
            return 0;
        }
        return std::min<int32_t>(raw, 7);
    }();
    return max_d;
}

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed,
        int32_t top_k = 10) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed && cur.top_k == top_k) {
        return;
    }

    cur.temp  = temp;
    cur.seed  = seed;
    cur.top_k = top_k;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = cur.top_k;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    // common_speculative_process_async: the target's nextn rows of the batch being processed, given by the caller
    // (the MTP drafter reads them instead of ctx_tgt's accessors, which would synchronize a context another thread
    // computes with); null = the accessors
    const float * h_tgt_rows = nullptr;

    virtual bool sync_pending_h(const common_batch & batch) { (void) batch; return true; }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // common_speculative_set_launch_hook: called once per draft() by the drafters that decode, after the first
    // decode is launched and before its result is read
    std::function<void()> launch_hook;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // positive when an all-SWA drafter only needs the trailing window of target features
    virtual int32_t get_swa_bound() const { return 0; }

    // (optional) TP=6 SPMD MTP draft config query & post-activation warmup.
    virtual bool get_mtp_tp6_config(
            bool * /*out_dev_h_chain*/, int32_t * /*out_top_k*/, bool * /*out_host_embd*/,
            bool * /*out_mtp_3tap*/, int32_t * /*out_tap0*/, int32_t * /*out_tap1*/) const { return false; }
    virtual bool get_dspark_tp6_config(
            std::vector<int32_t> * /*out_target_layers*/, bool * /*out_use_dev_features*/,
            bool * /*out_causal_attn*/, bool * /*out_nextn_masked*/) const { return false; }
    virtual void warm_dft() {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.empty()) {
            // no deferred boundary in the restored state: drop the one left by the previous prompt
            pending_pos_last[seq_id] = -1;
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg; // the temperature and seed of a retuned smpls entry (spec_retune)

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;
    bool nextn_masked     = true;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    // LLAMA_DSPARK_PROF=1 step timing breakdown
    bool    dspark_prof      = false;
    int64_t prof_t_draft_end = 0;
    int64_t prof_steps       = 0;
    double  prof_verify_ms   = 0.0;
    double  prof_inject_ms   = 0.0;
    double  prof_draft_ms    = 0.0;
    int64_t prof_draft_toks  = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    // LLAMA_SPEC_TRACE_SYNC=1: log every call on the draft context and wait for it, so that a device fault is reported by the call that caused it
    static bool trace_sync() {
        static const bool on = getenv("LLAMA_SPEC_TRACE_SYNC") != nullptr && atoi(getenv("LLAMA_SPEC_TRACE_SYNC")) != 0;
        return on;
    }

    // LLAMA_SPEC_INJECT_ROWS=n: at most n rows in a feature injection call. On sm_60 the matmuls of up to 32 columns run on the mat-vec kernels, wider ones on cuBLAS in F16
    static int32_t inject_rows_max() {
        static const int32_t n = getenv("LLAMA_SPEC_INJECT_ROWS") != nullptr ? std::max(1, atoi(getenv("LLAMA_SPEC_INJECT_ROWS"))) : INT32_MAX;
        return n;
    }

    // LLAMA_SPEC_TRACE_FEATURES=x: log the injection calls whose largest target feature is above x
    static float trace_features() {
        static const float x = getenv("LLAMA_SPEC_TRACE_FEATURES") != nullptr ? (float) atof(getenv("LLAMA_SPEC_TRACE_FEATURES")) : -1.0f;
        return x;
    }

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));
        if (mask_token_id == LLAMA_TOKEN_NULL) {
            // a draft without a vocab keeps its noise token in the metadata
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.mask_token_id", buf, sizeof(buf)) >= 0) {
                mask_token_id = std::atoi(buf);
            }
        }
        if (mask_token_id < 0) {
            throw std::runtime_error("DFlash draft has no mask token");
        }

        {
            const char * pe = getenv("LLAMA_DSPARK_PROF");
            dspark_prof = pe != nullptr && atoi(pe) != 0;
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f, p_cum=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min, this->params.p_cum);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            // Enable SWA tail bound for all all-SWA DFlash models (e.g. Qwen4 DFlash2 with 2048-token SWA ring),
            // skipping redundant prefill injection outside the SWA window and allowing 3-node RoCE prefill to run
            // only the trailing <= swa_bound tokens locally. Kill-switch: LLAMA_DFLASH_SWA_BOUND=0.
            static const bool swa_bound_env = getenv("LLAMA_DFLASH_SWA_BOUND") == nullptr || atoi(getenv("LLAMA_DFLASH_SWA_BOUND")) != 0;
            const bool is_all_swa = n_swa_dft > 1 && llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft);
            const bool is_swa_bounded = swa_bound_env && is_all_swa;
            if (is_swa_bounded) {
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        {
            // Optional GGUF metadata override for hyper-connection target feature source (e.g. "mean" vs "attn_mix")
            int32_t feat_src = 0; // auto (defaults to attn_mix on qwen4exp)
            char src_buf[64] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target.feature_source", src_buf, sizeof(src_buf)) >= 0) {
                if (std::strcmp(src_buf, "mean") == 0) {
                    feat_src = 2;
                } else if (std::strcmp(src_buf, "attn_mix") == 0 || std::strcmp(src_buf, "attn_in_next") == 0) {
                    feat_src = 1;
                } else if (std::strcmp(src_buf, "ple_mean") == 0) {
                    feat_src = 3;
                } else if (std::strcmp(src_buf, "stream0") == 0) {
                    feat_src = 4;
                }
            }
            llama_set_embeddings_layer_inp_source(ctx_tgt, feat_src);
        }

        // the hidden state the draft was trained on: the layer input (default) or the attention input
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
                if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        nextn_masked = opt.nextn_masked;
        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    bool get_dspark_tp6_config(
            std::vector<int32_t> * out_target_layers, bool * out_use_dev_features,
            bool * out_causal_attn, bool * out_nextn_masked) const override {
        if (target_layer_ids == nullptr || target_layer_ids_n == 0) {
            return false;
        }
        if (out_target_layers != nullptr) {
            out_target_layers->assign(target_layer_ids, target_layer_ids + target_layer_ids_n);
        }
        if (out_use_dev_features != nullptr) {
            *out_use_dev_features = use_dev_features;
        }
        if (out_causal_attn != nullptr) {
            *out_causal_attn = causal_attn;
        }
        if (out_nextn_masked != nullptr) {
            *out_nextn_masked = nextn_masked;
        }
        return true;
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        const int64_t t_inj0 = (dspark_prof && n_tokens <= 16) ? ggml_time_us() : 0;
        if (t_inj0 > 0 && prof_t_draft_end > 0) {
            prof_verify_ms += (double) (t_inj0 - prof_t_draft_end) / 1000.0;
        }

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = std::min((int32_t) llama_n_ubatch(ctx_dft), inject_rows_max());

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            static const int32_t dflash_pf_win = getenv("LLAMA_DFLASH_PREFILL_WINDOW") ? atoi(getenv("LLAMA_DFLASH_PREFILL_WINDOW")) : 0;
            const int32_t eff_bound = swa_bound > 0 ? swa_bound : dflash_pf_win;
            if (eff_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < eff_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                        if (g_spmd_dft_hooks_set.load(std::memory_order_acquire) && g_spmd_dft_hooks.mem_seq_rm) {
                            g_spmd_dft_hooks.mem_seq_rm(seq_id, -1, -1);
                        }
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    std::vector<int32_t> spmd_rows;
                    std::vector<llama_pos> spmd_poses;
                    const bool spmd_inj = g_spmd_dft_hooks_set.load(std::memory_order_acquire) && g_spmd_dft_hooks.dspark_inject != nullptr;
                    if (spmd_inj) {
                        spmd_rows.reserve(n_chunk);
                        spmd_poses.reserve(n_chunk);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                        if (spmd_inj) {
                            spmd_rows.push_back(row);
                            spmd_poses.push_back(p);
                        }
                    }
                    if (spmd_inj && !g_spmd_dft_hooks.dspark_inject(seq_id, spmd_rows.data(), spmd_poses.data(), n_chunk, true)) {
                        LOG_ERR("%s: spmd dspark_inject failed (dev)\n", __func__);
                        return false;
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                // a NaN or inf feature poisons the keys the draft keeps for a window of positions: zero it and say so
                float  max_abs = 0.0f;
                size_t i_max   = 0;
                for (size_t k = 0; k < features_buf.size(); ++k) {
                    float & v = features_buf[k];
                    if (!std::isfinite(v)) {
                        static int n_warned = 0;
                        if (n_warned++ < 8) {
                            LOG_WRN("%s: non-finite target feature in the rows at pos %d (%d rows), replaced by zero\n", __func__,
                                    (int) batch_in.tokens[i_batch_beg[seq_id] + offset].pos[0], (int) n_chunk);
                        }
                        v = 0.0f;
                    }
                    if (std::fabs(v) > max_abs) {
                        max_abs = std::fabs(v);
                        i_max   = k;
                    }
                }
                if (trace_features() >= 0.0f && max_abs > trace_features()) {
                    const size_t row = i_max / (size_t) n_embd_enc;
                    const auto & tk  = batch_in.tokens[i_batch_beg[seq_id] + offset + row];
                    LOG_WRN("%s: seq %d, %d rows from pos %d: largest feature %g at pos %d (token %d), extract layer %d, column %d\n", __func__,
                            (int) seq_id, (int) n_chunk, (int) batch_in.tokens[i_batch_beg[seq_id] + offset].pos[0], (double) max_abs,
                            (int) tk.pos[0], (int) tk.id, (int) (i_max % (size_t) n_embd_enc) / n_embd_tgt, (int) (i_max % (size_t) n_embd_tgt));
                }

                batch_inject.clear();
                std::vector<int32_t> spmd_rows;
                std::vector<llama_pos> spmd_poses;
                const bool spmd_inj = g_spmd_dft_hooks_set.load(std::memory_order_acquire) && g_spmd_dft_hooks.dspark_inject != nullptr;
                if (spmd_inj) {
                    spmd_rows.reserve(n_chunk);
                    spmd_poses.reserve(n_chunk);
                }
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t row = i_batch_beg[seq_id] + offset + i;
                    const llama_pos p = batch_in.tokens[row].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                    if (spmd_inj) {
                        spmd_rows.push_back(row);
                        spmd_poses.push_back(p);
                    }
                }
                if (spmd_inj && !g_spmd_dft_hooks.dspark_inject(seq_id, spmd_rows.data(), spmd_poses.data(), n_chunk, false)) {
                    LOG_ERR("%s: spmd dspark_inject failed (host)\n", __func__);
                    return false;
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
                if (trace_sync()) {
                    LOG_WRN("%s: inject seq %d, %d rows at pos %d\n", __func__, (int) seq_id, (int) n_chunk,
                            (int) batch_in.tokens[i_batch_beg[seq_id] + offset].pos[0]);
                    llama_synchronize(ctx_dft);
                }
            }
        }

        if (t_inj0 > 0) {
            prof_inject_ms += (double) (ggml_time_us() - t_inj0) / 1000.0;
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection (temp > 0), so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        if (g_spmd_dft_hooks_set.load(std::memory_order_acquire) && g_spmd_dft_hooks.dspark_draft) {
            if (!g_spmd_dft_hooks.dspark_draft(batch)) {
                LOG_WRN("%s: spmd dspark_draft failed\n", __func__);
                return;
            }
        }
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }
        if (trace_sync()) {
            LOG_WRN("%s: block of %d rows, first at pos %d, anchor %d\n", __func__, (int) batch.size(),
                    (int) batch.tokens[0].pos[0], (int) batch.tokens[0].id);
            llama_synchronize(ctx_dft);
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                if (!spec_row_finite(ctx_dft, beg + i)) {
                    static int n_warned = 0;
                    if (n_warned++ < 8 || n_warned % 64 == 0) {
                        LOG_WRN("%s: non-finite draft logits at block row %d (pos %d, anchor %d), no draft (%d so far)\n", __func__, (int) i,
                                (int) batch.tokens[beg].pos[0] + (int) i, (int) batch.tokens[beg].id, n_warned);
                    }
                    result.clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                    break;
                }

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(params.ctx_tgt, cur_p->data[k].id).c_str());
                }

                const llama_token id = dp.result_q ? id_sampled : cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    int32_t get_swa_bound() const override {
        return swa_bound;
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    // TP=6 in-graph GPU argmax + confidence packing into h_nextn (avoids 2.59 MB D2H logits + CPU partial_sort)
    bool gpu_argmax_tp = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f || this->params.p_cum > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0 and --spec-draft-p-cum 0");
            }
        }

        {
            static const bool allow_gpu_argmax = getenv("LLAMA_DSPARK_GPU_ARGMAX") == nullptr || atoi(getenv("LLAMA_DSPARK_GPU_ARGMAX")) != 0;
            gpu_argmax_tp = allow_gpu_argmax && !has_markov_context && spec_mtp_tp6_enabled();
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s, gpu_argmax_tp=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false",
                gpu_argmax_tp ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head and gpu_argmax_tp return their draft tokens in h_nextn, so block logits are skipped
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context && !gpu_argmax_tp,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context && !gpu_argmax_tp,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;
        const int64_t t_dft0 = dspark_prof ? ggml_time_us() : 0;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id]) {
                if (draw_seed[seq_id] != dp.seed) {
                    draw_seed[seq_id] = dp.seed;
                    // the default seed means random; mixed so it differs from the target's, as in spec_retune
                    draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }
                common_sampler_reset(smpls[seq_id].get());
            } else if (dp.result_q) {
                // result_q is only set when the caller wants rejection (temp > 0), so it also gates the retune
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            } else {
                // a reset reseeds the chain, which breaks probabilistic drafting
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            const bool need_logits = !has_markov_context && !gpu_argmax_tp;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, need_logits);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        if (g_spmd_dft_hooks_set.load(std::memory_order_acquire) && g_spmd_dft_hooks.dspark_draft) {
            if (!g_spmd_dft_hooks.dspark_draft(batch)) {
                LOG_WRN("%s: spmd dspark_draft failed\n", __func__);
                return;
            }
        }
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }
        if (trace_sync()) {
            LOG_WRN("%s: block of %d rows, first at pos %d, anchor %d\n", __func__, (int) batch.size(),
                    (int) batch.tokens[0].pos[0], (int) batch.tokens[0].id);
            llama_synchronize(ctx_dft);
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            } else if (gpu_argmax_tp) {
                // TP=6 in-graph argmax + confidence packed in h_nextn: [tok_id, conf, 0...]
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark gpu_argmax_tp missing from h_nextn");
                float prod = 1.0f;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const llama_token id   = (llama_token) row[0];
                    const float       conf = row[1];
                    if (params.p_min > 0.0f && conf < params.p_min) {
                        break;
                    }
                    prod *= conf;
                    if (params.p_cum > 0.0f && prod < params.p_cum) {
                        break;
                    }
                    result.push_back(id);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = (params.p_min > 0.0f || params.p_cum > 0.0f) ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            // the floor on each draft and the cut on the running product (p_cum) end the block
            const int32_t i_draft_end = conf
                ? i_draft_beg + (int32_t) common_speculative_dspark_keep(conf + (size_t) (beg + i_draft_beg) * n_embd_dec,
                        (size_t) n_embd_dec, (size_t) (n_block_tokens - i_draft_beg), params.p_min, params.p_cum)
                : n_block_tokens;
            for (int32_t i = i_draft_beg; i < i_draft_end; ++i) {
                const int32_t idx = beg + i;

                if (!spec_row_finite(ctx_dft, idx)) {
                    // the first reports, then every 64th
                    static int n_warned = 0;
                    if (n_warned++ < 8 || n_warned % 64 == 0) {
                        LOG_WRN("%s: non-finite draft logits at block row %d (pos %d, anchor %d), no draft (%d so far)\n", __func__, (int) i,
                                (int) batch.tokens[beg].pos[0] + (int) i, (int) batch.tokens[beg].id, n_warned);
                    }
                    result.clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                    break;
                }

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(params.ctx_tgt, cur_p->data[k].id).c_str());
                }

                // probabilistic drafting samples the token and hands the candidates it was drawn from to the verifier
                const llama_token id = dp.result_q ? id_sampled : cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }
        }

        if (t_dft0 > 0) {
            const int64_t t_dft1 = ggml_time_us();
            prof_draft_ms += (double) (t_dft1 - t_dft0) / 1000.0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0 && dparams[seq_id].result) {
                    prof_draft_toks += (int64_t) dparams[seq_id].result->size();
                }
            }
            prof_t_draft_end = t_dft1;
            prof_steps++;
            if (prof_steps >= 20) {
                const double inv = 1.0 / (double) prof_steps;
                const double v_ms = prof_verify_ms * inv;
                const double i_ms = prof_inject_ms * inv;
                const double d_ms = prof_draft_ms  * inv;
                LOG_INF("[DSPARK_PROF] step=%lld verify=%.2fms inject=%.2fms draft=%.2fms total=%.2fms mean_draft=%.2f\n",
                        (long long) prof_steps, v_ms, i_ms, d_ms, v_ms + i_ms + d_ms, (double) prof_draft_toks * inv);
                prof_steps = 0;
                prof_verify_ms = 0.0;
                prof_inject_ms = 0.0;
                prof_draft_ms  = 0.0;
                prof_draft_toks = 0;
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        // Launch-ahead (LLAMA_SPEC_AHEAD=1, kill-switch LLAMA_SPEC_AHEAD_DFLASH=0):
        // ctx_dft's single-pass block decode is already in flight on the GPU and makes no further
        // graph allocations in this draft() call, so firing launch_hook() here overlaps ctx_tgt's
        // decode_prepare (CPU batch/mctx/cudaGraphLaunch behind k_in_gate) with DFlash2's GPU pass
        // with zero deadlock risk. When adaptive p_cum truncation is active (params.p_cum > 0), skip
        // fixed-width launch-ahead by default (unless LLAMA_SPEC_AHEAD_DFLASH=2) so truncated buckets
        // verify at their smaller T rather than padding up to n_max+1.
        static const int dflash_ahead = getenv("LLAMA_SPEC_AHEAD_DFLASH") == nullptr ? 1 : atoi(getenv("LLAMA_SPEC_AHEAD_DFLASH"));
        if (launch_hook && (dflash_ahead >= 2 || (dflash_ahead == 1 && params.p_cum <= 0.0f))) {
            launch_hook();
        }

        static const bool len_buckets_env = getenv("LLAMA_DFLASH2_LEN_BUCKETS") == nullptr || atoi(getenv("LLAMA_DFLASH2_LEN_BUCKETS")) != 0;
        static const float dflash2_p_cum = []() -> float {
            const char * env = getenv("LLAMA_DFLASH2_P_CUM");
            if (env == nullptr || env[0] == '\0') {
                return 0.0f;
            }
            return strtof(env, nullptr);
        }();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];
            const int32_t n_draft        = n_block_tokens - 1;

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q && dp.temp > 0.0f;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            double  cum_p       = 1.0;
            const bool    use_buckets = params.p_cum > 0.0f && len_buckets_env;
            const int32_t min_floor   = std::min(n_draft, std::max(params.n_min, use_buckets ? 2 : 1));
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || dflash2_p_cum > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (params.p_min > 0.0f && 1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }
                }
                if (dflash2_p_cum > 0.0f) {
                    cum_p *= (double) probs[predecessor];
                    if ((int32_t) result.size() >= min_floor && cum_p < (double) dflash2_p_cum) {
                        break;
                    }
                }
                if (sample) {
                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (use_buckets && !result.empty()) {
                const int32_t sz = (int32_t) result.size();
                const int32_t lo = std::min(n_draft, std::max(0, params.n_min));
                int32_t bucket = lo;
                if (n_draft >= 12) {
                    const int32_t bs[4] = { 2, 4, 8, n_draft };
                    for (int32_t b : bs) {
                        if (b <= sz && b >= lo) {
                            bucket = b;
                        }
                    }
                } else if (n_draft >= 6) {
                    const int32_t bs[3] = { 2, 4, n_draft };
                    for (int32_t b : bs) {
                        if (b <= sz && b >= lo) {
                            bucket = b;
                        }
                    }
                } else if (n_draft >= 3) {
                    const int32_t bs[2] = { 2, n_draft };
                    for (int32_t b : bs) {
                        if (b <= sz && b >= lo) {
                            bucket = b;
                        }
                    }
                } else {
                    bucket = sz >= n_draft ? n_draft : lo;
                }
                if (bucket < sz) {
                    result.resize((size_t) bucket);
                    if (sample && dp.result_q->size() > (size_t) bucket) {
                        dp.result_q->resize((size_t) bucket);
                    }
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;
        const int64_t t_dft0 = dspark_prof ? ggml_time_us() : 0;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }

        if (t_dft0 > 0) {
            const int64_t t_dft1 = ggml_time_us();
            prof_draft_ms += (double) (t_dft1 - t_dft0) / 1000.0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0 && dparams[seq_id].result) {
                    prof_draft_toks += (int64_t) dparams[seq_id].result->size();
                }
            }
            prof_t_draft_end = t_dft1;
            prof_steps++;
            if (prof_steps >= 20) {
                const double inv = 1.0 / (double) prof_steps;
                const double v_ms = prof_verify_ms * inv;
                const double i_ms = prof_inject_ms * inv;
                const double d_ms = prof_draft_ms  * inv;
                LOG_INF("[DSPARK_PROF] step=%lld verify=%.2fms inject=%.2fms draft=%.2fms total=%.2fms mean_draft=%.2f\n",
                        (long long) prof_steps, v_ms, i_ms, d_ms, v_ms + i_ms + d_ms, (double) prof_draft_toks * inv);
                prof_steps = 0;
                prof_verify_ms = 0.0;
                prof_inject_ms = 0.0;
                prof_draft_ms  = 0.0;
                prof_draft_toks = 0;
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // a reduced draft vocabulary: with sampling on the backend the draft logits stay in it, the ids map through d2t
    const int64_t * d2t     = nullptr;
    int32_t         n_vocab_draft = 0;

    // the draft chain (llama_set_draft_chain): the draft steps after the first run as chain rows of the first
    // step's decode, their tokens and hidden states stay on the device; one call per draft instead of n_max
    bool chain_ok = false;

    // LLAMA_SPEC_MTP_EVAL=1: the teacher-forced accuracy of the draft head over the prompt batches (its argmax at
    // row k against the token of row k + 1), printed when the drafter is freed
    const bool eval    = getenv("LLAMA_SPEC_MTP_EVAL") != nullptr && atoi(getenv("LLAMA_SPEC_MTP_EVAL")) != 0;
    int64_t    eval_n  = 0;
    int64_t    eval_ok = 0;

    // The catch-up rows of a verification batch are not decoded by process(): they wait for the decode of the
    // first draft step, which follows right after, and run in its batch. A decode costs a few milliseconds
    // whatever its size, so this removes one of the three decodes of a round with two draft tokens.
    // A row is dropped if its draft token was rejected: accept() cuts the rows of its sequence, and a row at or
    // past the position of the next token of its sequence is not decoded.
    struct deferred_row {
        llama_token  id;
        llama_pos    pos;
        llama_seq_id seq_id;
    };
    static constexpr int32_t n_defer_max = 8;   // larger batches (prompts) are decoded by process()
    const bool                defer = getenv("LLAMA_SPEC_MTP_DEFER") == nullptr || atoi(getenv("LLAMA_SPEC_MTP_DEFER")) != 0;
    std::vector<deferred_row> deferred;
    std::vector<float>        deferred_h;       // [deferred.size()][n_embd]
    std::vector<float>        batch_h;          // the rows handed to the batch, which points into them
    std::vector<llama_pos>    deferred_first;   // [n_seq]: the position of the first row of the last batch, -1 if none

    // drops the rows of seq_id from pos_from on
    void deferred_drop(llama_seq_id seq_id, llama_pos pos_from) {
        size_t n_keep = 0;
        for (size_t i = 0; i < deferred.size(); ++i) {
            const deferred_row r = deferred[i];
            if (r.seq_id == seq_id && r.pos >= pos_from) {
                continue;
            }
            if (n_keep != i) {
                deferred[n_keep] = r;
                std::memmove(deferred_h.data() + n_keep * n_embd, deferred_h.data() + i * n_embd, (size_t) n_embd * sizeof(float));
            }
            n_keep++;
        }
        deferred.resize(n_keep);
        deferred_h.resize(n_keep * n_embd);
    }

    // call before building a batch that takes deferred rows: batch_h must not move while the batch points into it
    void deferred_begin_batch() {
        batch_h.clear();
        batch_h.reserve(deferred_h.size());
    }

    // moves the rows of seq_id before pos_next to the batch, as rows without output, and drops its other rows
    void deferred_take(llama_seq_id seq_id, llama_pos pos_next) {
        for (size_t i = 0; i < deferred.size(); ++i) {
            const deferred_row & r = deferred[i];
            if (r.seq_id != seq_id || r.pos >= pos_next) {
                continue;
            }
            const size_t off = batch_h.size();
            GGML_ASSERT(off + n_embd <= batch_h.capacity());
            batch_h.insert(batch_h.end(), deferred_h.begin() + i * n_embd, deferred_h.begin() + (i + 1) * n_embd);
            const int32_t idx = batch.add(r.id, r.pos, r.seq_id, false);
            batch.set_embd_state(idx, { batch_h.data() + off, 1, (size_t) n_embd });
        }
        deferred_drop(seq_id, std::numeric_limits<llama_pos>::min());
    }

    // Deferred-process merge (LLAMA_MTP_MERGE_PROC=1, default ON):
    // When a small output-all verify batch arrives in process(), skip llama_process(ctx_dft)
    // and cache the tokens + target h rows on host. accept() trims tokens to n_accepted + 1
    // and updates pending_h purely on host (zero GPU calls). draft() prepends the accepted
    // prefix (output=false) ahead of dp.id_last (output=true) in ONE llama_process(ctx_dft).
    //
    // Note on Task 2 (on-device h_row chaining across draft steps i = 0 -> 1 -> 2):
    // ctx_dft uses masked nextn extraction (embeddings_nextn_masked=true), which
    // llama_context::set_embeddings_nextn_dev() explicitly rejects (src/llama-context.cpp:2032),
    // and ctx_dft only has a single ctx_state_src pointing at ctx_tgt (switching to ctx_dft
    // triggers sched_need_reserve=true at src/llama-context.cpp:2075). Because host sampling
    // already syncs each draft step and a single h_row is only 12 KiB (n_embd=3072 F32),
    // keeping the host h_row copy avoids invasive src/llama-context.cpp changes for <0.05 ms.
    bool merge_proc = false;
    struct deferred_token {
        llama_token id;
        llama_pos   pos;
    };
    struct deferred_proc_state {
        bool                                       active      = false;
        bool                                       accepted    = false;
        int32_t                                    n_committed = 0; // accepted prefix tokens already in tokens[0..n_committed-1]
        int32_t                                    n_rows_orig = 0; // rows from the latest verify batch
        std::vector<float>                         old_pending_h;
        common_speculative_spmd_h_tag              old_pending_h_tag;
        std::vector<float>                         old_pending_taps3;
        std::vector<deferred_token>                tokens;
        std::vector<float>                         h_rows;   // [tokens.size() * n_embd]
        std::vector<common_speculative_spmd_h_tag> h_row_tags;
        std::vector<float>                         h_packed; // [(m + 1) * n_embd] kept alive during llama_process(ctx_dft)
        std::vector<float>                         taps3_rows;   // [tokens.size() * 3 * n_embd] (mtp_3tap)
        std::vector<float>                         taps3_packed; // [(m + 1) * 3 * n_embd] kept alive during llama_process(ctx_dft)
    };
    std::vector<deferred_proc_state> deferred_proc;

    bool                 dev_rows    = false;
    int32_t              n_batch_tgt = 0;
    std::vector<int32_t> verify_row0;

    // Hybrid draft-mtp + 3-Tier Context-Copy (LLAMA_MTP_CTX_COPY=1, default ON):
    // - Tier 1: Zero-cost direct suffix copy (K-gram match, K=LLAMA_MTP_CTX_COPY_MIN_NGRAM, default 6)
    //           proposes up to 5 tokens (verify T <= 6) on 6-7-gram matches, or up to
    //           min(LLAMA_MTP_CTX_COPY_MAX, 7) tokens (verify T <= 8) on >= 8-gram matches at 0.0 ms draft time.
    // - Tier 2: MTP-guided short match — after ctx_dft step0 predicts d0, requires a full
    //           LLAMA_MTP_CTX_COPY_T2_NGRAM-gram match (default 4: (prompt[N-2], prompt[N-1], id_last, d0);
    //           0 disables Tier 2) and caps total draft length at LLAMA_MTP_CTX_COPY_T2_MAX_DRAFT
    //           (default 3 -> verify T=4 bucket) to skip step1..step4 without T=8 verify penalty.
    // - Tier 3: Standard MTP drafting.
    struct ctx_copy_index {
        static constexpr uint32_t kWinBits  = 16;
        static constexpr uint32_t kWinSize  = 1u << kWinBits;  // 65536-token sliding window
        static constexpr uint32_t kWinMask  = kWinSize - 1u;
        static constexpr uint32_t kHashBits = 17;
        static constexpr uint32_t kHashSize = 1u << kHashBits; // 131072 buckets
        static constexpr uint32_t kHashMask = kHashSize - 1u;
        static constexpr int      kMaxProbe = 8;

        struct slot_entry {
            int32_t  pos = -1;
            uint32_t gen = 0;
        };

        std::vector<slot_entry> head3;
        std::vector<int32_t>    prev3;
        std::vector<slot_entry> headK;
        std::vector<int32_t>    prevK;
        uint32_t                gen         = 0;
        int32_t                 indexed_len = 0;
        llama_token             last_tok    = LLAMA_TOKEN_NULL;
        llama_token             prev_tok    = LLAMA_TOKEN_NULL;
        uint8_t                 last_tier   = 0; // 0 = MTP, 1 = Tier1 copy, 2 = Tier2 MTP+copy
        uint32_t                last_prop   = 0; // Tier1: copied len; Tier2: extension len beyond d0

        static inline uint32_t mix_tok(uint32_t h, llama_token tok) {
            uint32_t x = (uint32_t) tok + 0x9e3779b9u;
            x ^= x >> 16;
            x *= 0x85ebca6bu;
            x ^= x >> 13;
            h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }

        static inline uint32_t hash_3(llama_token t0, llama_token t1, llama_token t2) {
            uint32_t h = mix_tok(0x27d4eb2du, t0);
            h = mix_tok(h, t1);
            h = mix_tok(h, t2);
            return h & kHashMask;
        }

        static inline uint32_t hash_k(const llama_token * ptr, int32_t k) {
            uint32_t h = 0x165667b1u ^ (uint32_t) k;
            for (int32_t i = 0; i < k; ++i) {
                h = mix_tok(h, ptr[i]);
            }
            return h & kHashMask;
        }

        static inline uint32_t hash_k_plus1(const llama_token * ptr, int32_t k_minus_1, llama_token last) {
            uint32_t h = 0x165667b1u ^ (uint32_t) (k_minus_1 + 1);
            for (int32_t i = 0; i < k_minus_1; ++i) {
                h = mix_tok(h, ptr[i]);
            }
            h = mix_tok(h, last);
            return h & kHashMask;
        }

        void ensure_alloc(bool index_t2) {
            if (headK.empty()) {
                headK.resize(kHashSize);
                prevK.assign(kWinSize, -1);
                gen = 1;
            }
            if (index_t2 && head3.empty()) {
                head3.resize(kHashSize);
                prev3.assign(kWinSize, -1);
            }
        }

        void reset_index(bool index_t2 = false) {
            ensure_alloc(index_t2);
            if (++gen == 0) {
                if (!head3.empty()) {
                    std::fill(head3.begin(), head3.end(), slot_entry{ -1, 0 });
                }
                std::fill(headK.begin(), headK.end(), slot_entry{ -1, 0 });
                gen = 1;
            }
            indexed_len = 0;
            last_tok    = LLAMA_TOKEN_NULL;
            prev_tok    = LLAMA_TOKEN_NULL;
        }

        void insert_pos(const llama_tokens & prompt, int32_t p, int32_t min_k, bool index_t2, int32_t n_vocab_tgt) {
            const llama_token tp = prompt[p];
            if (tp < 0 || tp >= n_vocab_tgt) {
                return;
            }
            const uint32_t w = (uint32_t) p & kWinMask;
            if (index_t2 && p >= 2) {
                const llama_token t0 = prompt[p - 2];
                const llama_token t1 = prompt[p - 1];
                if (t0 >= 0 && t0 < n_vocab_tgt && t1 >= 0 && t1 < n_vocab_tgt) {
                    const uint32_t h3 = hash_3(t0, t1, tp);
                    auto & slot = head3[h3];
                    prev3[w] = (slot.gen == gen) ? slot.pos : -1;
                    slot.pos = p;
                    slot.gen = gen;
                }
            }
            if (p >= min_k - 1) {
                bool valid = true;
                const llama_token * base = prompt.data() + (p - (min_k - 1));
                for (int32_t j = 0; j < min_k - 1; ++j) {
                    if (base[j] < 0 || base[j] >= n_vocab_tgt) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    const uint32_t hk = hash_k(base, min_k);
                    auto & slot = headK[hk];
                    prevK[w] = (slot.gen == gen) ? slot.pos : -1;
                    slot.pos = p;
                    slot.gen = gen;
                }
            }
        }

        void sync_prompt(const llama_tokens & prompt, int32_t min_k, bool index_t2, int32_t n_vocab_tgt) {
            ensure_alloc(index_t2);
            const int32_t n = (int32_t) prompt.size();
            if (n <= 0) {
                reset_index(index_t2);
                return;
            }
            const bool need_rebuild = (indexed_len <= 0) || (n < indexed_len) ||
                (prompt[indexed_len - 1] != last_tok) ||
                (indexed_len >= 2 && prompt[indexed_len - 2] != prev_tok);
            int32_t start = indexed_len;
            if (need_rebuild) {
                reset_index(index_t2);
                start = std::max<int32_t>(0, n - (int32_t) kWinSize);
            } else if (n - indexed_len > (int32_t) kWinSize) {
                reset_index(index_t2);
                start = n - (int32_t) kWinSize;
            }
            for (int32_t p = start; p < n; ++p) {
                insert_pos(prompt, p, min_k, index_t2, n_vocab_tgt);
            }
            indexed_len = n;
            last_tok    = prompt[n - 1];
            prev_tok    = n >= 2 ? prompt[n - 2] : LLAMA_TOKEN_NULL;
        }

        int32_t match_tier1(
                const llama_tokens & prompt,
                llama_token          id_last,
                int32_t              min_k,
                int32_t              max_copy,
                int32_t              min_copy,
                bool                 snap_buckets,
                int32_t              n_vocab_tgt,
                llama_token *        out_toks) const {
            const int32_t n = (int32_t) prompt.size();
            if (headK.empty() || n < min_k || max_copy < min_copy || id_last < 0 || id_last >= n_vocab_tgt) {
                return 0;
            }
            const llama_token * tail = prompt.data() + (n - (min_k - 1));
            for (int32_t j = 0; j < min_k - 1; ++j) {
                if (tail[j] < 0 || tail[j] >= n_vocab_tgt) {
                    return 0;
                }
            }
            const uint32_t hk = hash_k_plus1(tail, min_k - 1, id_last);
            const auto & slot = headK[hk];
            if (slot.gen != gen || slot.pos < 0) {
                return 0;
            }
            const int32_t win_lo = std::max<int32_t>(min_k - 1, n - (int32_t) kWinSize);
            int32_t cand = slot.pos;
            for (int probe = 0; probe < kMaxProbe && cand >= win_lo; ++probe) {
                const int32_t next_cand = prevK[(uint32_t) cand & kWinMask];
                if (cand < n - min_copy && prompt[cand] == id_last) {
                    bool eq = true;
                    for (int32_t j = 1; j < min_k; ++j) {
                        if (prompt[cand - j] != prompt[n - j]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        // Cap Tier 1 to 5 drafted tokens (verify T <= 6) unless the suffix match
                        // extends to >= 8-gram, in which case allow up to max_copy (7 -> verify T <= 8).
                        int32_t match_len = min_k;
                        while (match_len < 8 && cand >= match_len) {
                            const llama_token prev_t = prompt[cand - match_len];
                            if (prev_t < 0 || prev_t >= n_vocab_tgt || prev_t != prompt[n - match_len]) {
                                break;
                            }
                            match_len++;
                        }
                        const int32_t tier1_cap = (match_len >= 8) ? max_copy : std::min<int32_t>(max_copy, 5);
                        const int32_t lim = std::min<int32_t>(tier1_cap, n - 1 - cand);
                        int32_t avail = 0;
                        while (avail < lim) {
                            const llama_token ct = prompt[cand + 1 + avail];
                            if (ct < 0 || ct >= n_vocab_tgt) {
                                break;
                            }
                            avail++;
                        }
                        const bool degen = avail >= 2 && prompt[cand + 1] == id_last && prompt[cand + 2] == id_last;
                        if (!degen && avail >= min_copy) {
                            int32_t use_len = avail;
                            if (snap_buckets) {
                                use_len = (avail >= 7) ? 7 : (avail >= 5) ? 5 : (avail >= 3) ? 3 : 0;
                            }
                            if (use_len >= min_copy) {
                                for (int32_t j = 0; j < use_len; ++j) {
                                    out_toks[j] = prompt[cand + 1 + j];
                                }
                                return use_len;
                            }
                        }
                    }
                }
                if (next_cand < win_lo || next_cand >= cand) {
                    break;
                }
                cand = next_cand;
            }
            return 0;
        }

        int32_t match_tier2(
                const llama_tokens & prompt,
                llama_token          id_last,
                llama_token          d0,
                int32_t              t2_ngram,
                int32_t              max_ext,
                int32_t              min_ext,
                bool                 snap_buckets,
                int32_t              n_vocab_tgt,
                llama_token *        out_toks) const {
            const int32_t n = (int32_t) prompt.size();
            if (head3.empty() || t2_ngram < 3 || n < t2_ngram || max_ext < min_ext ||
                id_last < 0 || id_last >= n_vocab_tgt || d0 < 0 || d0 >= n_vocab_tgt) {
                return 0;
            }
            for (int32_t j = 1; j <= t2_ngram - 2; ++j) {
                const llama_token qt = prompt[n - j];
                if (qt < 0 || qt >= n_vocab_tgt) {
                    return 0;
                }
            }
            const llama_token q0 = prompt[n - 2];
            const llama_token q1 = prompt[n - 1];
            const uint32_t h3 = hash_3(q1, id_last, d0);
            const auto & slot = head3[h3];
            if (slot.gen != gen || slot.pos < 0) {
                return 0;
            }
            const int32_t win_lo = std::max<int32_t>(t2_ngram - 1, n - (int32_t) kWinSize);
            int32_t cand       = slot.pos;
            int32_t best_cand3 = -1;
            int32_t best_candN = -1;
            for (int probe = 0; probe < kMaxProbe && cand >= win_lo; ++probe) {
                const int32_t next_cand = prev3[(uint32_t) cand & kWinMask];
                if (cand < n - min_ext &&
                    prompt[cand] == d0 && prompt[cand - 1] == id_last && prompt[cand - 2] == q1) {
                    bool full_match = true;
                    for (int32_t j = 3; j < t2_ngram; ++j) {
                        if (prompt[cand - j] != prompt[n - (j - 1)]) {
                            full_match = false;
                            break;
                        }
                    }
                    if (full_match) {
                        const int32_t lim = std::min<int32_t>(max_ext, n - 1 - cand);
                        int32_t avail = 0;
                        while (avail < lim) {
                            const llama_token ct = prompt[cand + 1 + avail];
                            if (ct < 0 || ct >= n_vocab_tgt) {
                                break;
                            }
                            avail++;
                        }
                        const bool degen = avail >= 2 && prompt[cand + 1] == d0 && prompt[cand + 2] == d0;
                        const int32_t snapped = snap_buckets
                            ? ((1 + avail >= 7) ? 6 : (1 + avail >= 5) ? 4 : (1 + avail >= 3) ? 2 : 0)
                            : avail;
                        if (!degen && snapped >= min_ext) {
                            if (t2_ngram >= 4) {
                                // Strict t2_ngram match required (no noisy 3-gram fallback).
                                best_candN = cand;
                                break;
                            }
                            if (best_cand3 < 0) {
                                best_cand3 = cand;
                            }
                            if (cand >= 3 && q0 >= 0 && q0 < n_vocab_tgt && prompt[cand - 3] == q0) {
                                best_candN = cand;
                                break;
                            }
                        }
                    }
                }
                if (next_cand < win_lo || next_cand >= cand) {
                    break;
                }
                cand = next_cand;
            }
            const int32_t chosen = best_candN >= 0 ? best_candN : best_cand3;
            if (chosen < 0) {
                return 0;
            }
            const int32_t lim = std::min<int32_t>(max_ext, n - 1 - chosen);
            int32_t avail = 0;
            while (avail < lim) {
                const llama_token ct = prompt[chosen + 1 + avail];
                if (ct < 0 || ct >= n_vocab_tgt) {
                    break;
                }
                avail++;
            }
            const int32_t use_ext = snap_buckets
                ? ((1 + avail >= 7) ? 6 : (1 + avail >= 5) ? 4 : (1 + avail >= 3) ? 2 : 0)
                : avail;
            if (use_ext < min_ext) {
                return 0;
            }
            for (int32_t j = 0; j < use_ext; ++j) {
                out_toks[j] = prompt[chosen + 1 + j];
            }
            return use_ext;
        }
    };

    struct mtp_copy_stats_state {
        uint64_t calls       = 0;
        uint64_t t1_hits     = 0;
        uint64_t t2_hits     = 0;
        uint64_t t3_mtp      = 0;
        uint64_t t1_prop     = 0;
        uint64_t t1_acc      = 0;
        uint64_t t2_ext_prop = 0;
        uint64_t t2_ext_acc  = 0;
        uint64_t t2_tot_prop = 0;
        uint64_t t2_tot_acc  = 0;
        uint64_t last_printed_calls = 0;
    };

    bool                        ctx_copy              = false;
    int32_t                     ctx_copy_max_draft    = 0;
    int32_t                     ctx_copy_min_ngram    = 6;
    int32_t                     ctx_copy_t2_ngram     = 4;
    int32_t                     ctx_copy_t2_max_draft = 3;
    int32_t                     n_vocab_tgt_cached    = 0;
    int32_t                     ctx_tgt_rs_cap     = 0;
    std::vector<ctx_copy_index> ctx_copy_seq;
    std::vector<uint8_t>        tier1_done_buf;
    std::vector<uint8_t>        append_deferred_buf;
    mtp_copy_stats_state        copy_stats;

    void print_copy_stats() {
        const uint64_t c = copy_stats.calls;
        if (c == 0) {
            return;
        }
        const double inv_c = 100.0 / (double) c;
        const double t1_acc_pct = copy_stats.t1_prop > 0 ? 100.0 * (double) copy_stats.t1_acc / (double) copy_stats.t1_prop : 0.0;
        const double t2_acc_pct = copy_stats.t2_ext_prop > 0 ? 100.0 * (double) copy_stats.t2_ext_acc / (double) copy_stats.t2_ext_prop : 0.0;
        SPC_INF("[MTP_COPY_STATS] calls=%" PRIu64
                " t1=%" PRIu64 "(%.1f%%) t2=%" PRIu64 "(%.1f%%) t3_mtp=%" PRIu64 "(%.1f%%)"
                " | t1_tok=%" PRIu64 "/%" PRIu64 "(%.1f%%) t2_ext=%" PRIu64 "/%" PRIu64 "(%.1f%%) t2_tot=%" PRIu64 "/%" PRIu64 "\n",
                c,
                copy_stats.t1_hits, (double) copy_stats.t1_hits * inv_c,
                copy_stats.t2_hits, (double) copy_stats.t2_hits * inv_c,
                copy_stats.t3_mtp,  (double) copy_stats.t3_mtp  * inv_c,
                copy_stats.t1_acc, copy_stats.t1_prop, t1_acc_pct,
                copy_stats.t2_ext_acc, copy_stats.t2_ext_prop, t2_acc_pct,
                copy_stats.t2_tot_acc, copy_stats.t2_tot_prop);
        copy_stats.last_printed_calls = c;
    }

    // Optional compact shortlist LM-head remapping (mtp-nm7-*.gguf):
    // When ctx_dft's output.weight has K < n_vocab rows and emits compact logits in [0, K),
    // sampling & sampler accept stay in [0, K) while emitted/chained token ids and result_q
    // are remapped back to full target token ids via shortlist[id_short].
    std::vector<llama_token> shortlist;
    bool                     shortlist_remap = false;

    // Track 4 fast single-backend CUDA1 MTP optimizations:
    // 1) host_embd_lookup (LLAMA_MTP_GPU_SHORTLIST_EMBD / LLAMA_MTP_HOST_EMBD_LOOKUP, default 1):
    //    When LLAMA_MTP_CPU_EMBD=1 keeps tok_embd on host, pre-dequantize the 1..64 needed rows
    //    on CPU (~0.4 us/row, 0 MiB extra VRAM) and feed ubatch.embd so ctx_dft runs 100% on CUDA1
    //    with zero CPU backend splits and zero threadpool wake/pause overhead.
    // 2) dft_dev_h_chain (LLAMA_MTP_DEV_H_CHAIN, default 1):
    //    Keep ctx_dft's h_nextn on CUDA1 across draft steps 0 -> 1 -> ... -> n_max-1 via
    //    self-referencing h_nextn_dev (zero 12 KiB D2H + zero 12 KiB H2D per step).
    // 3) fast_step (LLAMA_MTP_FAST_STEP, default 1):
    //    Direct zero-alloc top-64 probabilistic sampler over backend top-k candidates with a single sync.
    bool               host_embd_lookup = false;
    int32_t            n_vocab_dft      = 0;
    std::vector<float> host_embd_buf;

    // 64-entry direct-mapped host token-embedding row cache to avoid double-dequantizing
    // accepted draft tokens across step 1+ -> next-cycle step 0 and frequent tokens.
    static constexpr size_t kHostEmbdCacheSize = 64;
    std::array<llama_token, kHostEmbdCacheSize> host_embd_cache_ids;
    std::vector<float>                          host_embd_cache_vals;

    // Pre-allocated per-call scratch buffers (zero heap allocation on the hot MTP path).
    std::vector<llama_seq_id> to_flush_buf;
    std::vector<int32_t>      seq_count_buf;
    std::vector<uint8_t>      drafting_buf;
    std::vector<double>       cum_p_buf;

    bool dft_dev_h_chain = false;
    bool mtp_tp6         = false;
    bool mtp_3tap        = false;
    int32_t mtp_3tap_ids[2] = { -1, -1 }; // target layer_inp IDs {3, 21} (tap 2 is h_nextn = L40)
    int32_t active_tp_topk = 0;
    std::vector<common_speculative_spmd_h_tag> pending_h_tag;
    std::vector<common_speculative_spmd_h_tag> verify_h_tag;
    std::vector<std::vector<float>>            pending_taps3;   // [n_seq][3 * n_embd]
    std::vector<std::vector<float>>            verify_taps3;    // [n_seq][h_rows * 3 * n_embd]
    std::vector<float>                         step0_taps3_buf; // scratch for llama_set_hc_input(ctx_dft, ...)
    std::vector<llama_token>                   spmd_tok_ids_buf;
    std::vector<common_speculative_spmd_h_tag> spmd_h_tags_buf;

    void pack_3tap_row(float * dst, const float * t0, const float * t1, const float * h2) const {
        const size_t rb = (size_t) n_embd * sizeof(float);
        std::memcpy(dst,                t0, rb);
        std::memcpy(dst + n_embd,       t1, rb);
        std::memcpy(dst + 2 * n_embd,   h2, rb);
    }

    bool spmd_dft_active() const {
        return mtp_tp6 && g_spmd_dft_hooks_set.load(std::memory_order_acquire);
    }

    bool get_mtp_tp6_config(
            bool * out_dev_h_chain, int32_t * out_top_k, bool * out_host_embd,
            bool * out_mtp_3tap, int32_t * out_tap0, int32_t * out_tap1) const override {
        if (out_dev_h_chain) {
            *out_dev_h_chain = dft_dev_h_chain;
        }
        if (out_top_k) {
            *out_top_k = active_tp_topk;
        }
        if (out_host_embd) {
            *out_host_embd = host_embd_lookup;
        }
        if (out_mtp_3tap) {
            *out_mtp_3tap = mtp_3tap;
        }
        if (out_tap0) {
            *out_tap0 = mtp_3tap_ids[0];
        }
        if (out_tap1) {
            *out_tap1 = mtp_3tap_ids[1];
        }
        return true;
    }

    void warm_dft() override {
        if (!is_mem_shared && !chain_heads && n_mtp_layers == 1) {
            warm_dft_fast();
        }
    }

    bool    fast_step     = false;
    int32_t mtp_top_k_val = 16;
    struct fast_smpl_state {
        float        temp     = NAN;
        uint32_t     seed     = 0;
        uint32_t     seed_eff = 0;
        bool         init     = false;
        std::mt19937 rng;
    };
    std::vector<fast_smpl_state> fast_smpls;

    bool lookup_host_embd_row(const llama_model * model_dft, llama_token tok, float * dst) {
        if (tok < 0 || tok >= n_vocab_dft) {
            return false;
        }
        const size_t slot = ((uint32_t) tok * 2654435761u) & (kHostEmbdCacheSize - 1);
        float * cached = host_embd_cache_vals.data() + slot * (size_t) n_embd;
        if (host_embd_cache_ids[slot] == tok) {
            std::memcpy(dst, cached, (size_t) n_embd * sizeof(float));
            return true;
        }
        if (!llama_model_get_tok_embd_host_row(model_dft, tok, cached, n_embd)) {
            return false;
        }
        host_embd_cache_ids[slot] = tok;
        std::memcpy(dst, cached, (size_t) n_embd * sizeof(float));
        return true;
    }

    int32_t add_dft_embd_slot(size_t embd_slot, llama_pos pos, llama_seq_id seq_id, bool output) {
        llama_pos pos_arr[GGML_MROPE_SECTIONS] = { pos, pos, pos, 0 };
        return batch.add_embd(
                { host_embd_buf.data() + embd_slot * (size_t) n_embd, 1, (size_t) n_embd },
                pos_arr, seq_id, output);
    }

    // Warm exact Track 4 graph slots (embd+host_state for tok=1..k_max, plus embd+dev_state_row for tok=1)
    // so calls=1..100 hit pre-captured CUDA graphs with zero cold captures.
    void warm_dft_fast() {
        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = ctx_dft != nullptr ? llama_get_memory(ctx_dft) : nullptr;
        const auto * model_dft = ctx_dft != nullptr ? llama_get_model(ctx_dft) : nullptr;
        if (ctx_dft == nullptr || mem_dft == nullptr || model_dft == nullptr || n_embd <= 0) {
            return;
        }

        const int32_t  n_max_tok_dft = std::min<int32_t>((int32_t) llama_n_ubatch(ctx_dft), (int32_t) llama_n_batch(ctx_dft));
        const uint32_t n_ctx_dft     = llama_n_ctx_seq(ctx_dft);
        const int32_t  k_max         = std::min<int32_t>(
                std::min<int32_t>(6, this->params.n_max > 0 ? this->params.n_max + 1 : 6),
                n_max_tok_dft);
        if (k_max < 1) {
            return;
        }

        const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);
        llama_token warm_tok = vocab_dft != nullptr ? llama_vocab_bos(vocab_dft) : 0;
        if (warm_tok < 0 || warm_tok >= n_vocab_dft) {
            warm_tok = 0;
        }

        const int32_t reps = 3; // rep 0 eager, rep 1 CUDA graph capture, rep 2 replay
        const int64_t t0   = ggml_time_us();
        std::vector<float> zero_state((size_t) n_embd, 0.0f);
        std::vector<float> zero_taps3;
        if (mtp_3tap) {
            zero_taps3.assign((size_t) k_max * 3 * (size_t) n_embd, 0.0f);
        }

        if (host_embd_lookup) {
            if (host_embd_buf.size() < (size_t) k_max * (size_t) n_embd) {
                host_embd_buf.resize((size_t) k_max * (size_t) n_embd);
            }
            for (int32_t i = 0; i < k_max; ++i) {
                if (!lookup_host_embd_row(model_dft, warm_tok, host_embd_buf.data() + (size_t) i * (size_t) n_embd)) {
                    return;
                }
            }
        }

        const char * env_dft = getenv("LLAMA_DFT_GRAPH_SLOTS");
        const char * env_gs  = getenv("LLAMA_GRAPH_SLOTS");
        const int32_t eff_slots = env_dft != nullptr ? atoi(env_dft) : (env_gs != nullptr ? atoi(env_gs) : 24);
        const bool warm_kv512   = eff_slots >= 20 && n_ctx_dft >= 512;

        uint32_t kv_hints[2] = { 0u, 512u };
        const int n_hints    = warm_kv512 ? 2 : 1;

        int32_t warmed_host_max = 0;
        bool    warmed_dev      = false;

        for (int hi = 0; hi < n_hints; ++hi) {
            const uint32_t kv_hint = kv_hints[hi];
            llama_set_kv_pad_hint(ctx_dft, kv_hint);
            if (spmd_dft_active() && g_spmd_dft_hooks.mem_seq_rm) {
                g_spmd_dft_hooks.mem_seq_rm(0, -1, -1);
            }
            llama_memory_seq_rm(mem_dft, 0, -1, -1);

            for (int32_t tok = 1; tok <= k_max; ++tok) {
                if ((uint32_t) (tok * reps) > n_ctx_dft) {
                    break;
                }
                bool ok = true;
                for (int32_t rep = 0; rep < reps; ++rep) {
                    batch.clear();
                    spmd_tok_ids_buf.clear();
                    spmd_h_tags_buf.clear();
                    const llama_pos pos0 = (llama_pos) (rep * tok);
                    for (int32_t i = 0; i < tok; ++i) {
                        const int32_t idx = host_embd_lookup
                            ? add_dft_embd_slot((size_t) i, pos0 + (llama_pos) i, 0, i == tok - 1)
                            : batch.add(warm_tok, pos0 + (llama_pos) i, 0, i == tok - 1);
                        batch.set_embd_state(idx, { zero_state.data(), 1, (size_t) n_embd });
                        if (spmd_dft_active()) {
                            spmd_tok_ids_buf.push_back(warm_tok);
                            spmd_h_tags_buf.push_back({ 0, -1, 1 });
                        }
                    }
                    if (spmd_dft_active() && g_spmd_dft_hooks.process) {
                        if (!g_spmd_dft_hooks.process(
                                ctx_dft, batch,
                                host_embd_lookup ? spmd_tok_ids_buf.data() : nullptr,
                                spmd_h_tags_buf.data(),
                                active_tp_topk, kv_hint,
                                mtp_3tap ? zero_taps3.data() : nullptr)) {
                            ok = false;
                            break;
                        }
                    }
                    if (mtp_3tap) {
                        llama_set_hc_input(ctx_dft, zero_taps3.data(), 0, tok);
                    }
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (mtp_3tap) {
                        llama_set_hc_input(ctx_dft, nullptr, 0, 0);
                    }
                    llama_synchronize(ctx_dft);
                    if (rc != 0) {
                        SPC_WRN("[MTP_WARM_DFT_FAST] kv_hint=%u host-state tok=%d rep=%d/%d failed rc=%d\n",
                                (unsigned) kv_hint, (int) tok, (int) rep + 1, (int) reps, (int) rc);
                        ok = false;
                        break;
                    }
                }
                if (spmd_dft_active() && g_spmd_dft_hooks.mem_seq_rm) {
                    g_spmd_dft_hooks.mem_seq_rm(0, -1, -1);
                }
                llama_memory_seq_rm(mem_dft, 0, -1, -1);
                if (!ok) {
                    break;
                }
                if (hi == 0) {
                    warmed_host_max = tok;
                }
            }

            if (dft_dev_h_chain && n_ctx_dft >= (uint32_t) (reps + 2)) {
                // Seed row 0 of h_nextn_dev via a host-state decode at pos 0.
                batch.clear();
                spmd_tok_ids_buf.clear();
                spmd_h_tags_buf.clear();
                const int32_t idx_seed = host_embd_lookup
                    ? add_dft_embd_slot(0, 0, 0, true)
                    : batch.add(warm_tok, 0, 0, true);
                batch.set_embd_state(idx_seed, { zero_state.data(), 1, (size_t) n_embd });
                bool seed_ok = true;
                if (spmd_dft_active() && g_spmd_dft_hooks.process) {
                    spmd_tok_ids_buf.push_back(warm_tok);
                    spmd_h_tags_buf.push_back({ 0, -1, 1 });
                    seed_ok = g_spmd_dft_hooks.process(
                        ctx_dft, batch,
                        host_embd_lookup ? spmd_tok_ids_buf.data() : nullptr,
                        spmd_h_tags_buf.data(),
                        active_tp_topk, kv_hint,
                        mtp_3tap ? zero_taps3.data() : nullptr);
                }
                if (mtp_3tap) {
                    llama_set_hc_input(ctx_dft, zero_taps3.data(), 0, 1);
                }
                int32_t rc = seed_ok ? llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) : -1;
                if (mtp_3tap) {
                    llama_set_hc_input(ctx_dft, nullptr, 0, 0);
                }
                llama_synchronize(ctx_dft);
                if (rc == 0) {
                    bool ok_dev = true;
                    for (int32_t rep = 0; rep < reps; ++rep) {
                        batch.clear();
                        const llama_pos pos_rep = (llama_pos) (rep + 1);
                        const int32_t idx = host_embd_lookup
                            ? add_dft_embd_slot(0, pos_rep, 0, true)
                            : batch.add(warm_tok, pos_rep, 0, true);
                        batch.set_embd_state_row(idx, 0);
                        if (spmd_dft_active()) {
                            bool bcast_ok = false;
                            if (kv_hint == 0 && g_spmd_dft_hooks.step1) {
                                bcast_ok = g_spmd_dft_hooks.step1(warm_tok, pos_rep, 0, 0, active_tp_topk, host_embd_lookup);
                            } else if (g_spmd_dft_hooks.process) {
                                spmd_tok_ids_buf.assign(1, warm_tok);
                                bcast_ok = g_spmd_dft_hooks.process(
                                    ctx_dft, batch,
                                    host_embd_lookup ? spmd_tok_ids_buf.data() : nullptr,
                                    nullptr, active_tp_topk, kv_hint, nullptr);
                            }
                            if (!bcast_ok) {
                                ok_dev = false;
                                break;
                            }
                        }
                        rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                        llama_synchronize(ctx_dft);
                        if (rc != 0) {
                            SPC_WRN("[MTP_WARM_DFT_FAST] kv_hint=%u dev-state tok=1 rep=%d/%d failed rc=%d\n",
                                    (unsigned) kv_hint, (int) rep + 1, (int) reps, (int) rc);
                            ok_dev = false;
                            break;
                        }
                    }
                    if (hi == 0) {
                        warmed_dev = ok_dev;
                    }
                }
                if (spmd_dft_active() && g_spmd_dft_hooks.mem_seq_rm) {
                    g_spmd_dft_hooks.mem_seq_rm(0, -1, -1);
                }
                llama_memory_seq_rm(mem_dft, 0, -1, -1);
            }
        }

        llama_set_kv_pad_hint(ctx_dft, 0);
        batch.clear();
        llama_perf_context_reset(ctx_dft);
        SPC_INF("[MTP_WARM_DFT_FAST] warmed host_embd=%d host_tok=[1..%d] dev_h_tok1=%s kv_buckets=%s reps=%d in %.1f ms\n",
                (int) host_embd_lookup, (int) warmed_host_max, warmed_dev ? "yes" : "no",
                warm_kv512 ? "256,512" : "256", (int) reps, (ggml_time_us() - t0) / 1000.0);
    }

    // Optional lightweight draft/verify acceptance & rejection-rank probe (LLAMA_MTP_TREE_PROBE=1).
    struct mtp_tree_probe_state {
        unsigned long long cycles              = 0;
        unsigned long long sum_emit            = 0;
        unsigned long long acc[8]              = {};
        unsigned long long att[8]              = {};
        double             sum_q_mass[8]       = {};
        unsigned long long cnt_q[8]            = {};
        unsigned long long rej                 = 0;
        unsigned long long in_top2             = 0;
        unsigned long long in_top4             = 0;
        unsigned long long in_top8             = 0;
        unsigned long long in_top16            = 0;
        unsigned long long in_all              = 0;
        unsigned long long last_printed_cycles = 0;

        bool                                       has_last  = false;
        llama_pos                                  last_pos0 = -1;
        size_t                                     last_m    = 0;
        std::vector<std::vector<llama_token_data>> last_result_q;

        bool                          has_pending_rej  = false;
        llama_pos                     expected_rej_pos = -1;
        std::vector<llama_token_data> pending_rej_q;
    };
    bool                              tree_probe = false;
    std::vector<mtp_tree_probe_state> probe;

    // Optional offline EAGLE-2 tree simulator (LLAMA_MTP_TREE_SIM=1, default 0).
    // Records up to 600 verified (pos, tok, target_h_prev) tokens for seq_id=0 and replays a
    // real batched W=4, D=6 tree search over ctx_dft on pos==0 reset or destructor.
    static constexpr size_t kSimMaxTokens = 600;
    static constexpr size_t kSimMinTokens = 128;
    struct mtp_sim_entry {
        llama_pos          pos = -1;
        llama_token        tok = LLAMA_TOKEN_NULL;
        std::vector<float> h_prev; // [n_embd]
    };
    struct mtp_sim_pending {
        bool                        active = false;
        std::vector<deferred_token> tokens;
        std::vector<float>          old_pending_h;
        std::vector<float>          h_rows;
        void clear() {
            active = false;
            tokens.clear();
        }
    };
    bool                       tree_sim    = false;
    bool                       sim_aborted = false;
    std::vector<mtp_sim_entry> sim_trace;
    mtp_sim_pending            sim_pending;

    void append_sim_trace(
            const std::vector<deferred_token> & tokens,
            const float *                       old_h,
            const float *                       h_rows,
            int32_t                             keep_m) {
        if (!tree_sim || keep_m <= 0 || old_h == nullptr || sim_trace.size() >= kSimMaxTokens) {
            return;
        }
        const int32_t m = std::min<int32_t>(keep_m, (int32_t) tokens.size());
        if (m <= 0) {
            return;
        }
        if (m > 1 && h_rows == nullptr) {
            return;
        }
        if (!sim_trace.empty() && tokens[0].pos != sim_trace.back().pos + 1) {
            sim_trace.clear();
        }
        for (int32_t k = 0; k < m && sim_trace.size() < kSimMaxTokens; ++k) {
            if (k > 0 && tokens[k].pos != tokens[k - 1].pos + 1) {
                break;
            }
            const float * hp = (k == 0) ? old_h : (h_rows + (size_t) (k - 1) * n_embd);
            mtp_sim_entry e;
            e.pos = tokens[k].pos;
            e.tok = tokens[k].id;
            e.h_prev.assign(hp, hp + n_embd);
            sim_trace.push_back(std::move(e));
        }
    }

    bool extract_sim_top_w(
            llama_context *            ctx_dft,
            int32_t                    idx,
            int                        w_max,
            std::vector<llama_token> & out_toks,
            std::vector<double> &      out_probs) const {
        out_toks.clear();
        out_probs.clear();

        struct cand {
            llama_token id;
            float       logit;
        };
        std::vector<cand> top;
        top.reserve((size_t) w_max + 1);

        auto insert_top = [&](llama_token id_short, float logit) {
            if (!std::isfinite(logit)) {
                return;
            }
            if (shortlist_remap && (id_short < 0 || (size_t) id_short >= shortlist.size())) {
                return;
            }
            if ((int) top.size() == w_max && logit <= top.back().logit) {
                return;
            }
            const cand c { id_short, logit };
            auto pos = std::find_if(top.begin(), top.end(), [&](const cand & x) { return logit > x.logit; });
            top.insert(pos, c);
            if ((int) top.size() > w_max) {
                top.pop_back();
            }
        };

        const uint32_t      s_cnt = llama_get_sampled_logits_count_ith(ctx_dft, idx);
        const llama_token * s_ids = s_cnt > 0 ? llama_get_sampled_candidates_ith(ctx_dft, idx) : nullptr;
        const float *       s_val = s_cnt > 0 ? llama_get_sampled_logits_ith(ctx_dft, idx) : nullptr;

        double sum_exp = 0.0;
        float  max_l   = -INFINITY;

        if (s_cnt > 0 && s_ids != nullptr && s_val != nullptr) {
            for (uint32_t j = 0; j < s_cnt; ++j) {
                if (std::isfinite(s_val[j]) && s_val[j] > max_l) {
                    max_l = s_val[j];
                }
                insert_top(s_ids[j], s_val[j]);
            }
            if (top.empty() || !std::isfinite(max_l)) {
                return false;
            }
            for (uint32_t j = 0; j < s_cnt; ++j) {
                if (std::isfinite(s_val[j]) && s_val[j] - max_l > -20.0f) {
                    sum_exp += std::exp((double) s_val[j] - (double) max_l);
                }
            }
        } else {
            const float * logits = llama_get_logits_ith(ctx_dft, idx);
            const llama_vocab * vocab_dft = llama_model_get_vocab(llama_get_model(ctx_dft));
            const int32_t n_v = shortlist_remap
                ? (int32_t) shortlist.size()
                : (vocab_dft != nullptr ? llama_vocab_n_tokens(vocab_dft) : 0);
            if (logits == nullptr || n_v <= 0) {
                return false;
            }
            for (int32_t j = 0; j < n_v; ++j) {
                const float l = logits[j];
                if (std::isfinite(l) && l > max_l) {
                    max_l = l;
                }
                insert_top((llama_token) j, l);
            }
            if (top.empty() || !std::isfinite(max_l)) {
                return false;
            }
            for (int32_t j = 0; j < n_v; ++j) {
                const float l = logits[j];
                if (std::isfinite(l) && l - max_l > -20.0f) {
                    sum_exp += std::exp((double) l - (double) max_l);
                }
            }
        }

        if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
            return false;
        }
        for (const auto & c : top) {
            const llama_token tok = shortlist_remap ? shortlist[c.id] : c.id;
            const double p = std::exp((double) c.logit - (double) max_l) / sum_exp;
            out_toks.push_back(tok);
            out_probs.push_back(p);
        }
        return !out_toks.empty();
    }

    void run_tree_sim() {
        if (!tree_sim || sim_aborted || is_mem_shared || chain_heads || sim_trace.size() < kSimMinTokens) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = ctx_dft != nullptr ? llama_get_memory(ctx_dft) : nullptr;
        if (ctx_dft == nullptr || mem_dft == nullptr) {
            fprintf(stderr, "[MTP_TREE_SIM] ABORT: ctx_dft or mem_dft is null\n");
            fflush(stderr);
            sim_aborted = true;
            return;
        }

        static constexpr int kW         = 4;
        static constexpr int kD         = 6;
        static constexpr int kMaxCycles = 80;
        static constexpr int kBudgets[] = { 4, 8, 12, 16, 24 };
        static constexpr int kNBudgets  = (int) (sizeof(kBudgets) / sizeof(kBudgets[0]));

        const uint32_t n_seq_max_dft = llama_n_seq_max(ctx_dft);
        if (n_seq_max_dft < (uint32_t) (1 + kW)) {
            fprintf(stderr, "[MTP_TREE_SIM] ABORT: ctx_dft n_seq_max=%u < %d\n", n_seq_max_dft, 1 + kW);
            fflush(stderr);
            sim_aborted = true;
            return;
        }
        const int max_slot = std::min<int>((int) n_seq_max_dft - 1, 7);
        if ((int) sim_trace.size() <= 8 + kD) {
            return;
        }

        const int64_t t_sim0 = ggml_time_us();
        llama_memory_clear(mem_dft, true);

        const int32_t n_batch_dft = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_dft));
        common_batch sim_batch(ctx_dft);

        auto feed_prefix = [&](int beg, int end_excl) -> bool {
            int p = beg;
            while (p < end_excl) {
                const int chunk_end = std::min(end_excl, p + n_batch_dft);
                sim_batch.clear();
                for (int k = p; k < chunk_end; ++k) {
                    const int32_t idx = sim_batch.add(sim_trace[k].tok, sim_trace[k].pos, 0, false);
                    sim_batch.set_embd_state(idx, { sim_trace[k].h_prev.data(), 1, (size_t) n_embd });
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, sim_batch.get());
                if (rc != 0) {
                    fprintf(stderr, "[MTP_TREE_SIM] ABORT: prefix llama_process([%d,%d)) rc=%d\n", p, chunk_end, (int) rc);
                    fflush(stderr);
                    return false;
                }
                p = chunk_end;
            }
            return true;
        };

        const int t_start = 8;
        const int t_end   = (int) sim_trace.size() - 1 - kD;
        if (!feed_prefix(0, t_start)) {
            llama_memory_clear(mem_dft, true);
            sim_aborted = true;
            return;
        }

        struct sim_node {
            int          parent = -1;
            llama_token  tok    = LLAMA_TOKEN_NULL;
            double       p_cum  = 0.0;
            int          depth  = 0;
            llama_seq_id slot   = -1;
            int          h_idx  = -1;
        };

        std::vector<sim_node>    all_nodes;
        std::vector<int>         frontier;
        std::vector<int>         next_frontier;
        std::vector<int>         expand_ids;
        std::vector<int32_t>     batch_idx;
        std::vector<float>       h_pool;
        std::vector<llama_token> top_toks;
        std::vector<double>      top_probs;
        std::vector<uint8_t>     selected;

        all_nodes.reserve(128);
        h_pool.reserve((size_t) (1 + kD * kW) * n_embd);

        int    cycles          = 0;
        int    count_step0     = 0;
        int    count_w4        = 0;
        int64_t sum_step0_us   = 0;
        int64_t sum_w4_us      = 0;
        int64_t sum_tree_us    = 0;
        double sum_emit[kNBudgets] = {};
        double sum_ngram_bonus = 0.0;

        int t = t_start;
        while (t <= t_end && cycles < kMaxCycles) {
            const int64_t t_cyc0 = ggml_time_us();

            // Step 0: advance seq_id=0 with (trace[t].tok, trace[t].h_prev) to predict trace[t+1].
            sim_batch.clear();
            const int32_t idx0 = sim_batch.add(sim_trace[t].tok, sim_trace[t].pos, 0, true);
            sim_batch.set_embd_state(idx0, { sim_trace[t].h_prev.data(), 1, (size_t) n_embd });

            const int64_t ts0 = ggml_time_us();
            const int32_t rc0 = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, sim_batch.get());
            llama_synchronize(ctx_dft);
            const int64_t dt0 = ggml_time_us() - ts0;
            if (rc0 != 0) {
                fprintf(stderr, "[MTP_TREE_SIM] ABORT: step0 llama_process(t=%d) rc=%d\n", t, (int) rc0);
                fflush(stderr);
                llama_memory_clear(mem_dft, true);
                sim_aborted = true;
                return;
            }
            sum_step0_us += dt0;
            count_step0++;

            const float * h0 = llama_get_embeddings_nextn_ith(ctx_dft, idx0);
            if (h0 == nullptr || !extract_sim_top_w(ctx_dft, idx0, kW, top_toks, top_probs)) {
                fprintf(stderr, "[MTP_TREE_SIM] ABORT: step0 missing h_nextn or logits at t=%d\n", t);
                fflush(stderr);
                llama_memory_clear(mem_dft, true);
                sim_aborted = true;
                return;
            }

            all_nodes.clear();
            frontier.clear();
            h_pool.assign(h0, h0 + n_embd);

            for (size_t c = 0; c < top_toks.size(); ++c) {
                sim_node node;
                node.parent = -1;
                node.tok    = top_toks[c];
                node.p_cum  = top_probs[c];
                node.depth  = 0;
                node.slot   = -1;
                node.h_idx  = 0;
                frontier.push_back((int) all_nodes.size());
                all_nodes.push_back(node);
            }

            // Expand dynamic EAGLE-2 frontier layer by layer: width W=4, depth D=6.
            for (int d = 1; d < kD && !frontier.empty(); ++d) {
                expand_ids = frontier;
                std::sort(expand_ids.begin(), expand_ids.end(), [&](int a, int b) {
                    return all_nodes[a].p_cum > all_nodes[b].p_cum;
                });
                if ((int) expand_ids.size() > kW) {
                    expand_ids.resize(kW);
                }

                // Assign worker slots in [1..max_slot] safely without clobbering any live parent.
                int parent_uses[8] = {};
                bool claimed[8]    = {};
                for (int nid : expand_ids) {
                    const llama_seq_id ps = all_nodes[nid].parent < 0 ? 0 : all_nodes[all_nodes[nid].parent].slot;
                    if (ps >= 0 && ps <= max_slot) {
                        parent_uses[ps]++;
                    }
                    all_nodes[nid].slot = -1;
                }
                // Pass 1: reuse parent's worker slot in-place when available.
                for (int nid : expand_ids) {
                    const llama_seq_id ps = all_nodes[nid].parent < 0 ? 0 : all_nodes[all_nodes[nid].parent].slot;
                    if (ps >= 1 && ps <= max_slot && !claimed[ps]) {
                        all_nodes[nid].slot = ps;
                        claimed[ps] = true;
                    }
                }
                // Pass 2: allocate free slots and whole-sequence seq_cp (hybrid_idx forbids partial seq_cp).
                for (int nid : expand_ids) {
                    if (all_nodes[nid].slot >= 1) {
                        continue;
                    }
                    const llama_seq_id ps = all_nodes[nid].parent < 0 ? 0 : all_nodes[all_nodes[nid].parent].slot;
                    int dst = -1;
                    for (int s = 1; s <= max_slot; ++s) {
                        if (!claimed[s] && parent_uses[s] == 0) {
                            dst = s;
                            break;
                        }
                    }
                    if (dst < 1) {
                        fprintf(stderr, "[MTP_TREE_SIM] ABORT: exhausted worker slots (max_slot=%d)\n", max_slot);
                        fflush(stderr);
                        llama_memory_clear(mem_dft, true);
                        sim_aborted = true;
                        return;
                    }
                    llama_memory_seq_rm(mem_dft, (llama_seq_id) dst, -1, -1);
                    llama_memory_seq_cp(mem_dft, ps, (llama_seq_id) dst, -1, -1);
                    all_nodes[nid].slot = (llama_seq_id) dst;
                    claimed[dst] = true;
                }
                // Clear unused worker slots so unified KV cells are reclaimed immediately.
                for (int s = 1; s <= max_slot; ++s) {
                    if (!claimed[s]) {
                        llama_memory_seq_rm(mem_dft, (llama_seq_id) s, -1, -1);
                    }
                }

                sim_batch.clear();
                batch_idx.clear();
                for (int nid : expand_ids) {
                    const auto & nd = all_nodes[nid];
                    const int32_t idx = sim_batch.add(nd.tok, sim_trace[t].pos + 1 + nd.depth, nd.slot, true);
                    sim_batch.set_embd_state(idx, { h_pool.data() + (size_t) nd.h_idx * n_embd, 1, (size_t) n_embd });
                    batch_idx.push_back(idx);
                }

                const int64_t tw0 = ggml_time_us();
                const int32_t rcw = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, sim_batch.get());
                llama_synchronize(ctx_dft);
                const int64_t dtw = ggml_time_us() - tw0;
                if (rcw != 0) {
                    fprintf(stderr, "[MTP_TREE_SIM] ABORT: llama_process(depth=%d, m=%d) returned %d\n",
                            d, (int) expand_ids.size(), (int) rcw);
                    fflush(stderr);
                    llama_memory_clear(mem_dft, true);
                    sim_aborted = true;
                    return;
                }
                if ((int) expand_ids.size() == kW) {
                    sum_w4_us += dtw;
                    count_w4++;
                }

                next_frontier.clear();
                for (size_t j = 0; j < expand_ids.size(); ++j) {
                    const int parent_nid = expand_ids[j];
                    const int32_t bidx   = batch_idx[j];
                    const float * h_row  = llama_get_embeddings_nextn_ith(ctx_dft, bidx);
                    if (h_row == nullptr) {
                        continue;
                    }
                    const int new_h_idx = (int) (h_pool.size() / (size_t) n_embd);
                    h_pool.insert(h_pool.end(), h_row, h_row + n_embd);

                    if (!extract_sim_top_w(ctx_dft, bidx, kW, top_toks, top_probs)) {
                        continue;
                    }
                    const double parent_p = all_nodes[parent_nid].p_cum;
                    for (size_t c = 0; c < top_toks.size(); ++c) {
                        sim_node child;
                        child.parent = parent_nid;
                        child.tok    = top_toks[c];
                        child.p_cum  = parent_p * top_probs[c];
                        child.depth  = d;
                        child.slot   = -1;
                        child.h_idx  = new_h_idx;
                        next_frontier.push_back((int) all_nodes.size());
                        all_nodes.push_back(child);
                    }
                }
                frontier.swap(next_frontier);
            }

            // Always remove all worker branch sequences before advancing seq_id=0.
            for (int s = 1; s <= max_slot; ++s) {
                llama_memory_seq_rm(mem_dft, (llama_seq_id) s, -1, -1);
            }

            sum_tree_us += ggml_time_us() - t_cyc0;

            int matched_t16 = 0;
            int emit_t16    = 1;
            for (int bi = 0; bi < kNBudgets; ++bi) {
                const int budget = kBudgets[bi];
                selected.assign(all_nodes.size(), 0);
                for (int picked = 0; picked < budget; ++picked) {
                    int    best_i = -1;
                    double best_p = -1.0;
                    for (size_t i = 0; i < all_nodes.size(); ++i) {
                        if (selected[i]) {
                            continue;
                        }
                        const int pid = all_nodes[i].parent;
                        if (pid >= 0 && !selected[pid]) {
                            continue;
                        }
                        if (all_nodes[i].p_cum > best_p) {
                            best_p = all_nodes[i].p_cum;
                            best_i = (int) i;
                        }
                    }
                    if (best_i < 0) {
                        break;
                    }
                    selected[best_i] = 1;
                }

                int matched    = 0;
                int cur_parent = -1;
                for (int d = 0; d < kD; ++d) {
                    const llama_token target_tok = sim_trace[t + 1 + d].tok;
                    int hit = -1;
                    for (size_t i = 0; i < all_nodes.size(); ++i) {
                        if (selected[i] && all_nodes[i].parent == cur_parent &&
                            all_nodes[i].depth == d && all_nodes[i].tok == target_tok) {
                            hit = (int) i;
                            break;
                        }
                    }
                    if (hit < 0) {
                        break;
                    }
                    matched++;
                    cur_parent = hit;
                }
                const int emit = 1 + matched;
                sum_emit[bi] += (double) emit;
                if (budget == 16) {
                    matched_t16 = matched;
                    emit_t16    = emit;
                }
            }

            // 0-cost suffix/n-gram bonus (3-gram fallback to 2-gram) within T+4=20 tokens beyond t.
            int ngram_match = 0;
            for (int n = 3; n >= 2 && ngram_match == 0; --n) {
                if (t < n - 1) {
                    continue;
                }
                for (int j = t - 1; j >= n - 1; --j) {
                    bool ok = true;
                    for (int k = 0; k < n; ++k) {
                        if (sim_trace[j - k].tok != sim_trace[t - k].tok) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        while (ngram_match < 20 &&
                               j + 1 + ngram_match < (int) sim_trace.size() &&
                               t + 1 + ngram_match < (int) sim_trace.size() &&
                               sim_trace[j + 1 + ngram_match].tok == sim_trace[t + 1 + ngram_match].tok) {
                            ngram_match++;
                        }
                        break;
                    }
                }
            }
            if (ngram_match > matched_t16) {
                sum_ngram_bonus += (double) (ngram_match - matched_t16);
            }

            cycles++;
            const int prev_t = t;
            t += std::max(1, emit_t16);
            if (t <= t_end && cycles < kMaxCycles) {
                if (!feed_prefix(prev_t + 1, t)) {
                    llama_memory_clear(mem_dft, true);
                    sim_aborted = true;
                    return;
                }
            }
        }

        llama_memory_clear(mem_dft, true);

        if (cycles > 0) {
            const double inv_c        = 1.0 / (double) cycles;
            const double avg_step0_ms = count_step0 > 0 ? (double) sum_step0_us / (double) count_step0 / 1000.0 : 0.0;
            const double avg_w4_ms    = count_w4 > 0 ? (double) sum_w4_us / (double) count_w4 / 1000.0 : 0.0;
            const double avg_tree_ms  = (double) sum_tree_us * inv_c / 1000.0;
            const double total_ms     = (double) (ggml_time_us() - t_sim0) / 1000.0;
            fprintf(stderr,
                    "[MTP_TREE_SIM] n_tok=%zu cycles=%d W=%d D=%d avg_step0_ms=%.3f avg_w4_ms=%.3f tree_ms=%.2f tot_ms=%.1f "
                    "| emit(T=4/8/12/16/24)=%.2f/%.2f/%.2f/%.2f/%.2f | ngram_bonus=%.2f\n",
                    sim_trace.size(), cycles, kW, kD, avg_step0_ms, avg_w4_ms, avg_tree_ms, total_ms,
                    sum_emit[0] * inv_c, sum_emit[1] * inv_c, sum_emit[2] * inv_c, sum_emit[3] * inv_c, sum_emit[4] * inv_c,
                    sum_ngram_bonus * inv_c);
            fflush(stderr);
        }
    }

    // Optional per-call timing profiler (LLAMA_MTP_PROF=1, default 0).
    struct mtp_prof_counters {
        uint64_t calls              = 0;
        int64_t  sum_step0_proc_us  = 0;
        int64_t  sum_step0_sync_us  = 0;
        int64_t  sum_step1p_proc_us = 0;
        int64_t  sum_step1p_sync_us = 0;
        int64_t  sum_tot_us         = 0;
        uint64_t sum_steps          = 0;
        uint64_t sum_tok0           = 0;
    };
    mtp_prof_counters mtp_prof_state;

    static void print_tree_probe(mtp_tree_probe_state & p) {
        char pos_buf[128];
        size_t off = 0;
        pos_buf[0] = '\0';
        for (int k = 0; k < 8 && p.att[k] > 0; ++k) {
            if (off < sizeof(pos_buf)) {
                const int n = snprintf(pos_buf + off, sizeof(pos_buf) - off,
                        "%s%.2f", k > 0 ? "," : "", (double) p.acc[k] / (double) p.att[k]);
                if (n > 0) {
                    off += std::min<size_t>((size_t) n, sizeof(pos_buf) - off);
                }
            }
        }
        double total_q = 0.0;
        unsigned long long total_cnt = 0;
        for (int k = 0; k < 8; ++k) {
            total_q   += p.sum_q_mass[k];
            total_cnt += p.cnt_q[k];
        }
        const double mean_q_sum = total_cnt > 0 ? total_q / (double) total_cnt : 0.0;
        const double emit = p.cycles > 0 ? (double) p.sum_emit / (double) p.cycles : 0.0;
        auto pct = [&](unsigned long long n) -> double {
            return p.rej > 0 ? 100.0 * (double) n / (double) p.rej : 0.0;
        };
        fprintf(stderr,
                "[MTP_TREE_PROBE] cycles=%llu emit=%.2f pos_acc=[%s] rej=%llu "
                "in_top2=%llu(%.1f%%) top4=%llu(%.1f%%) top8=%llu(%.1f%%) "
                "top16=%llu(%.1f%%) all=%llu(%.1f%%) mean_q_sum=%.3f\n",
                p.cycles, emit, pos_buf, p.rej,
                p.in_top2,  pct(p.in_top2),
                p.in_top4,  pct(p.in_top4),
                p.in_top8,  pct(p.in_top8),
                p.in_top16, pct(p.in_top16),
                p.in_all,   pct(p.in_all),
                mean_q_sum);
        p.last_printed_cycles = p.cycles;
    }

    static std::vector<llama_token> load_mtp_shortlist(
            const std::string & path,
            const llama_model * model_dft,
            int32_t             n_vocab_tgt) {
        const char * env_remap = getenv("LLAMA_MTP_SHORTLIST_REMAP");
        if (env_remap != nullptr && atoi(env_remap) == 0) {
            return {};
        }
        const bool force_remap = env_remap != nullptr && atoi(env_remap) != 0;

        std::string mode;
        {
            char mode_buf[64] = {};
            const int32_t n = llama_model_meta_val_str(model_dft, "nemochonk.mtp_shortlist_mode", mode_buf, sizeof(mode_buf));
            if (n > 0) {
                mode.assign(mode_buf);
            }
        }
        if (!force_remap) {
            // Only auto-enable remapping for explicitly compact-mode shortlist GGUFs so a
            // scatter-mode (d2t -> full n_vocab) model is never double-remapped.
            if (mode != "compact" && mode != "remap") {
                return {};
            }
        }
        if (path.empty()) {
            SPC_WRN("%s", "shortlist remap requested but draft model path is empty; disabling remap\n");
            return {};
        }

        struct gguf_init_params gguf_params = {
            /* .no_alloc = */ true,
            /* .ctx      = */ nullptr,
        };
        gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
        if (!gguf_ctx) {
            SPC_WRN("failed to open draft GGUF '%s' for shortlist metadata\n", path.c_str());
            return {};
        }

        std::vector<llama_token> ids;

        const int64_t kid = gguf_find_key(gguf_ctx.get(), "nemochonk.mtp_shortlist");
        if (kid >= 0 && gguf_get_kv_type(gguf_ctx.get(), kid) == GGUF_TYPE_ARRAY) {
            const size_t n = gguf_get_arr_n(gguf_ctx.get(), kid);
            const auto atype = gguf_get_arr_type(gguf_ctx.get(), kid);
            const void * data = gguf_get_arr_data(gguf_ctx.get(), kid);
            if (data != nullptr && n > 0) {
                ids.resize(n);
                if (atype == GGUF_TYPE_INT32) {
                    const auto * src = static_cast<const int32_t *>(data);
                    for (size_t i = 0; i < n; ++i) {
                        ids[i] = (llama_token) src[i];
                    }
                } else if (atype == GGUF_TYPE_UINT32) {
                    const auto * src = static_cast<const uint32_t *>(data);
                    for (size_t i = 0; i < n; ++i) {
                        ids[i] = (llama_token) src[i];
                    }
                } else if (atype == GGUF_TYPE_INT64) {
                    const auto * src = static_cast<const int64_t *>(data);
                    for (size_t i = 0; i < n; ++i) {
                        ids[i] = (llama_token) src[i];
                    }
                } else {
                    SPC_WRN("unsupported nemochonk.mtp_shortlist array type=%d in '%s'\n", (int) atype, path.c_str());
                    ids.clear();
                }
            }
        }

        // Fallback: read the standard "d2t" tensor directly from the GGUF file.
        if (ids.empty()) {
            const int64_t tid = gguf_find_tensor(gguf_ctx.get(), "d2t");
            if (tid >= 0 && gguf_get_tensor_offset(gguf_ctx.get(), tid) != SIZE_MAX) {
                const enum ggml_type ttype = gguf_get_tensor_type(gguf_ctx.get(), tid);
                const size_t tsize = gguf_get_tensor_size(gguf_ctx.get(), tid);
                const size_t off = gguf_get_data_offset(gguf_ctx.get()) + gguf_get_tensor_offset(gguf_ctx.get(), tid);
                if ((ttype == GGML_TYPE_I64 || ttype == GGML_TYPE_I32) && tsize > 0) {
                    std::ifstream fin(path, std::ios::binary);
                    if (fin) {
                        fin.seekg((std::streamoff) off, std::ios::beg);
                        if (ttype == GGML_TYPE_I64 && tsize % sizeof(int64_t) == 0) {
                            const size_t n = tsize / sizeof(int64_t);
                            std::vector<int64_t> tmp(n);
                            if (fin.read(reinterpret_cast<char *>(tmp.data()), (std::streamsize) tsize)) {
                                ids.resize(n);
                                for (size_t i = 0; i < n; ++i) {
                                    ids[i] = (llama_token) tmp[i];
                                }
                            }
                        } else if (ttype == GGML_TYPE_I32 && tsize % sizeof(int32_t) == 0) {
                            const size_t n = tsize / sizeof(int32_t);
                            ids.resize(n);
                            if (!fin.read(reinterpret_cast<char *>(ids.data()), (std::streamsize) tsize)) {
                                ids.clear();
                            }
                        }
                    }
                }
            }
        }

        if (ids.empty()) {
            SPC_WRN("no valid shortlist map found in '%s' (mode='%s'); disabling remap\n", path.c_str(), mode.c_str());
            return {};
        }
        if (n_vocab_tgt <= 0 || ids.size() >= (size_t) n_vocab_tgt) {
            SPC_WRN("ignoring shortlist of size %zu >= n_vocab_tgt=%d from '%s'\n", ids.size(), n_vocab_tgt, path.c_str());
            return {};
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= n_vocab_tgt) {
                SPC_WRN("shortlist[%zu]=%d out of range [0, %d) in '%s'; disabling remap\n",
                        i, (int) ids[i], n_vocab_tgt, path.c_str());
                return {};
            }
        }

        SPC_INF("loaded MTP shortlist (%zu / %d tokens, mode='%s') from '%s'\n",
                ids.size(), n_vocab_tgt, mode.empty() ? "forced" : mode.c_str(), path.c_str());
        return ids;
    }

    void clear_deferred(llama_seq_id seq_id) {
        if (seq_id >= 0 && seq_id < (llama_seq_id) deferred_proc.size()) {
            deferred_proc[seq_id].active            = false;
            deferred_proc[seq_id].accepted          = false;
            deferred_proc[seq_id].n_committed       = 0;
            deferred_proc[seq_id].n_rows_orig       = 0;
            deferred_proc[seq_id].old_pending_h_tag = {};
            deferred_proc[seq_id].tokens.clear();
            deferred_proc[seq_id].h_rows.clear();
            deferred_proc[seq_id].h_row_tags.clear();
            deferred_proc[seq_id].taps3_rows.clear();
        }
    }

    bool flush_deferred(const std::vector<llama_seq_id> & seqs) {
        if (seqs.empty()) {
            return true;
        }
        auto * ctx_dft   = this->params.ctx_dft;
        const auto * model_dft = llama_get_model(ctx_dft);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        const int32_t n_batch_dft = (int32_t) llama_n_batch(ctx_dft);

        bool use_host_embd = false;
        auto submit_batch = [&]() -> bool {
            if (batch.size() == 0) {
                return true;
            }
            if (spmd_dft_active() && g_spmd_dft_hooks.process) {
                if (!g_spmd_dft_hooks.process(
                        ctx_dft, batch,
                        use_host_embd ? spmd_tok_ids_buf.data() : nullptr,
                        spmd_h_tags_buf.size() == (size_t) batch.size() ? spmd_h_tags_buf.data() : nullptr,
                        active_tp_topk, 0,
                        mtp_3tap ? step0_taps3_buf.data() : nullptr)) {
                    batch.clear();
                    spmd_tok_ids_buf.clear();
                    spmd_h_tags_buf.clear();
                    return false;
                }
            }
            if (mtp_3tap) {
                llama_set_hc_input(ctx_dft, step0_taps3_buf.data(), 0, batch.size());
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (mtp_3tap) {
                llama_set_hc_input(ctx_dft, nullptr, 0, 0);
            }
            batch.clear();
            spmd_tok_ids_buf.clear();
            spmd_h_tags_buf.clear();
            step0_taps3_buf.clear();
            if (rc != 0) {
                SPC_ERR("flush_deferred llama_process(ctx_dft) failed rc=%d\n", (int) rc);
                return false;
            }
            return true;
        };

        size_t host_embd_slot = 0;
        if (host_embd_lookup) {
            int32_t total_m = 0;
            bool all_ok = true;
            for (llama_seq_id seq_id : seqs) {
                const auto & d = deferred_proc[seq_id];
                if (!d.active || d.tokens.empty()) {
                    continue;
                }
                total_m += (int32_t) d.tokens.size();
                for (const auto & tk : d.tokens) {
                    if (tk.id < 0 || tk.id >= n_vocab_dft) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) {
                    break;
                }
            }
            if (all_ok && total_m > 0 && total_m <= 64 && total_m <= n_batch_dft) {
                if (host_embd_buf.size() < (size_t) total_m * (size_t) n_embd) {
                    host_embd_buf.resize((size_t) total_m * (size_t) n_embd);
                }
                size_t off = 0;
                use_host_embd = true;
                for (llama_seq_id seq_id : seqs) {
                    const auto & d = deferred_proc[seq_id];
                    if (!d.active || d.tokens.empty()) {
                        continue;
                    }
                    for (const auto & tk : d.tokens) {
                        if (!lookup_host_embd_row(model_dft, tk.id, host_embd_buf.data() + off * (size_t) n_embd)) {
                            use_host_embd = false;
                            break;
                        }
                        off++;
                    }
                    if (!use_host_embd) {
                        break;
                    }
                }
            }
        }

        batch.clear();
        spmd_tok_ids_buf.clear();
        spmd_h_tags_buf.clear();
        step0_taps3_buf.clear();
        for (llama_seq_id seq_id : seqs) {
            auto & d = deferred_proc[seq_id];
            if (!d.active || d.tokens.empty()) {
                clear_deferred(seq_id);
                continue;
            }
            const int32_t m = (int32_t) d.tokens.size();
            if (batch.size() > 0 && batch.size() + m > n_batch_dft) {
                if (!submit_batch()) {
                    for (llama_seq_id s : seqs) {
                        clear_deferred(s);
                    }
                    return false;
                }
            }
            d.h_packed.resize((size_t) m * n_embd);
            std::memcpy(d.h_packed.data(), d.old_pending_h.data(), row_bytes);
            if (m > 1) {
                std::memcpy(d.h_packed.data() + n_embd, d.h_rows.data(), (size_t) (m - 1) * row_bytes);
            }
            if (mtp_3tap) {
                const size_t t3_bytes = 3 * row_bytes;
                const size_t cur_off  = step0_taps3_buf.size();
                step0_taps3_buf.resize(cur_off + (size_t) m * 3 * (size_t) n_embd);
                std::memcpy(step0_taps3_buf.data() + cur_off, d.old_pending_taps3.data(), t3_bytes);
                if (m > 1) {
                    std::memcpy(step0_taps3_buf.data() + cur_off + 3 * (size_t) n_embd, d.taps3_rows.data(), (size_t) (m - 1) * t3_bytes);
                }
            }
            for (int32_t k = 0; k < m; ++k) {
                const int32_t idx = use_host_embd
                    ? add_dft_embd_slot(host_embd_slot++, d.tokens[k].pos, seq_id, false)
                    : batch.add(d.tokens[k].id, d.tokens[k].pos, seq_id, false);
                batch.set_embd_state(idx, { d.h_packed.data() + (size_t) k * n_embd, 1, (size_t) n_embd });
                if (mtp_tp6) {
                    spmd_tok_ids_buf.push_back(d.tokens[k].id);
                    const common_speculative_spmd_h_tag tag = (k == 0)
                        ? d.old_pending_h_tag
                        : ((size_t) (k - 1) < d.h_row_tags.size() ? d.h_row_tags[(size_t) (k - 1)] : common_speculative_spmd_h_tag{});
                    spmd_h_tags_buf.push_back(tag);
                }
            }
            d.active            = false;
            d.accepted          = false;
            d.n_committed       = 0;
            d.n_rows_orig       = 0;
            d.old_pending_h_tag = {};
            d.tokens.clear();
            d.h_rows.clear();
            d.h_row_tags.clear();
            d.taps3_rows.clear();
        }
        return submit_batch();
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        const int32_t mtp_top_k = spec_mtp_top_k();
        mtp_top_k_val = mtp_top_k;
        n_vocab_dft   = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
        fast_smpls.resize(n_seq);
        to_flush_buf.reserve(n_seq);
        seq_count_buf.assign(n_seq, 0);
        drafting_buf.assign(n_seq, 0);
        tier1_done_buf.assign(n_seq, 0);
        append_deferred_buf.assign(n_seq, 0);
        cum_p_buf.assign(n_seq, 1.0);
        host_embd_cache_ids.fill(LLAMA_TOKEN_NULL);

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, top_k=%d, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, mtp_top_k, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = mtp_top_k;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        mtp_tp6 = spec_mtp_tp6_enabled();

        // offload draft sampling to the backend (disabled in TP=6 SPMD so k3_gather_topk runs in lockstep)
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !mtp_tp6) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                // greedy drafting that looks at no probability needs the argmax only: no candidates to bring back,
                // and it is the one chain that a tensor-split model runs on the backend
                if (!this->params.probabilistic && this->params.p_min <= 0.0f) {
                    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
                } else {
                    llama_sampler_chain_add(chain, llama_sampler_init_top_k(mtp_top_k));
                }

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        {
            const llama_model * model_dft = llama_get_model(ctx_dft);
            n_vocab_draft = llama_model_n_vocab_draft(model_dft);
            if (n_vocab_draft != llama_vocab_n_tokens(llama_model_get_vocab(model_dft))) {
                bool on_backend = true;
                for (auto * chain : backend_chains) {
                    on_backend = on_backend && chain != nullptr;
                }
                if (on_backend && llama_model_draft_logits_reduced(model_dft)) {
                    d2t = llama_model_d2t(model_dft);
                    SPC_TRC("- draft vocabulary of %d tokens, the sampled ids map through d2t\n", (int) n_vocab_draft);
                } else {
                    // the graph scatters the logits to the full vocabulary itself (one device)
                    n_vocab_draft = llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
                }
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        // Check partial seq_rm support BEFORE configuring tp_topk / dev_rows / masked nextn so
        // ctx_dft's probe runs cleanly. In TP=6 SPMD mode we must NOT run llama_process(ctx_dft)
        // during load_model() before workers enter spmd_serve().
        const bool merge_proc_env = getenv("LLAMA_MTP_MERGE_PROC") == nullptr || atoi(getenv("LLAMA_MTP_MERGE_PROC")) != 0;
        if (merge_proc_env && !is_mem_shared && !chain_heads && n_mtp_layers == 1) {
            if (mtp_tp6) {
                merge_proc = (llama_get_memory(ctx_dft) != nullptr && llama_n_rs_seq(ctx_dft) == 0);
            } else {
                const auto seq_rm_type = common_context_can_seq_rm(ctx_dft);
                merge_proc = (seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART);
                if (!merge_proc) {
                    SPC_WRN("disabling LLAMA_MTP_MERGE_PROC: ctx_dft seq_rm_type=%d != PART\n", (int) seq_rm_type);
                }
            }
        }

        static const bool tp_topk_dft_env = getenv("LLAMA_TP_GPU_TOPK_DFT") == nullptr || atoi(getenv("LLAMA_TP_GPU_TOPK_DFT")) != 0;
        active_tp_topk = tp_topk_dft_env ? mtp_top_k : 0;
        if (active_tp_topk > 0) {
            llama_set_tp_gpu_topk(ctx_dft, active_tp_topk, 0.0f);
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        {
            bool on_backend = true;
            for (auto * chain : backend_chains) {
                on_backend = on_backend && chain != nullptr;
            }
            // greedy drafting on the backend without a probability cutoff: the rows need nothing from the host;
            // ping-ponging tok[2]/h[2] keeps middle steps' reads and writes on disjoint device tensors for n_max >= 2
            chain_ok = on_backend && !this->params.probabilistic && this->params.p_min <= 0.0f && !eval &&
                       !is_mem_shared && n_mtp_layers == 1 && this->params.n_max >= 2 &&
                       llama_draft_chain_supported(ctx_dft) &&
                       (getenv("LLAMA_SPEC_CHAIN") == nullptr || atoi(getenv("LLAMA_SPEC_CHAIN")) != 0);
            SPC_TRC("- draft chain: %s\n", chain_ok ? "on" : "off");
        }

        static const bool mtp_3tap_env = getenv("LLAMA_MTP_3TAP") == nullptr || atoi(getenv("LLAMA_MTP_3TAP")) != 0;
        if (mtp_3tap_env && !is_mem_shared && !chain_heads && n_mtp_layers == 1) {
            char tap_buf[64] = {0};
            const int32_t nt = llama_model_meta_val_str(llama_get_model(ctx_dft), "nemochonk.mtp_3tap_layers", tap_buf, sizeof(tap_buf));
            int l0 = -1, l1 = -1, l2 = -1;
            if (nt > 0 && sscanf(tap_buf, "%d,%d,%d", &l0, &l1, &l2) == 3 && l0 >= 0 && l1 >= 0) {
                mtp_3tap = true;
                mtp_3tap_ids[0] = l0;
                mtp_3tap_ids[1] = l1;
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) l0, true);
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) l1, true);
                pending_taps3.assign(n_seq, std::vector<float>((size_t) 3 * n_embd, 0.0f));
                verify_taps3.assign(n_seq, {});
                SPC_INF("MTP 3-Tap EAGLE-3 enabled: target layer_inp taps={%d,%d} + h_nextn(%d)\n", l0, l1, l2);
            }
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        const int32_t n_vocab_tgt_init = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
        n_vocab_tgt_cached = n_vocab_tgt_init;
        ctx_tgt_rs_cap     = (int32_t) llama_n_rs_seq(ctx_tgt);

        const int32_t copy_max_env = spec_mtp_ctx_copy_max_draft();
        ctx_copy_min_ngram    = spec_mtp_ctx_copy_min_ngram();
        ctx_copy_t2_ngram     = spec_mtp_ctx_copy_t2_ngram();
        ctx_copy_t2_max_draft = spec_mtp_ctx_copy_t2_max_draft();
        const bool tree_sim_check = getenv("LLAMA_MTP_TREE_SIM") != nullptr && atoi(getenv("LLAMA_MTP_TREE_SIM")) != 0;
        if (spec_mtp_ctx_copy_enabled() && copy_max_env > 0 && !is_mem_shared && !chain_heads && n_mtp_layers == 1 && !tree_sim_check) {
            ctx_copy           = true;
            ctx_copy_max_draft = copy_max_env;
            if (ctx_tgt_rs_cap > 0) {
                ctx_copy_max_draft = std::min(ctx_copy_max_draft, ctx_tgt_rs_cap);
            }
            if (ctx_copy_max_draft <= 0) {
                ctx_copy = false;
            } else {
                ctx_copy_seq.resize(n_seq);
            }
        }
        if (!ctx_copy || ctx_copy_t2_ngram <= 0 || ctx_copy_t2_max_draft < 2) {
            ctx_copy_t2_ngram     = 0;
            ctx_copy_t2_max_draft = 0;
        } else {
            ctx_copy_t2_max_draft = std::min(ctx_copy_t2_max_draft, ctx_copy_max_draft);
            if (ctx_copy_t2_max_draft < 2) {
                ctx_copy_t2_ngram     = 0;
                ctx_copy_t2_max_draft = 0;
            }
        }
        this->n_max = std::max(this->params.n_max, ctx_copy ? ctx_copy_max_draft : 0);

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        pending_h_tag.assign(n_seq, {});
        verify_h_tag.assign(n_seq, {});

        deferred_proc.resize(n_seq);
        if (merge_proc) {
            const size_t max_rows = (size_t) std::max<int32_t>(this->params.n_max + 2, 34);
            for (auto & d : deferred_proc) {
                d.old_pending_h.resize(n_embd, 0.0f);
                if (mtp_3tap) {
                    d.old_pending_taps3.resize((size_t) 3 * n_embd, 0.0f);
                    d.taps3_rows.reserve(max_rows * 3 * n_embd);
                    d.taps3_packed.reserve((max_rows + 1) * 3 * n_embd);
                }
                d.tokens.reserve(max_rows);
                d.h_rows.reserve(max_rows * n_embd);
                d.h_row_tags.reserve(max_rows);
                d.h_packed.reserve((max_rows + 1) * n_embd);
            }
        }

        shortlist = load_mtp_shortlist(
                this->params.mparams.path,
                llama_get_model(ctx_dft),
                llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt))));
        shortlist_remap = !shortlist.empty();
        if (shortlist_remap && d2t != nullptr) {
            d2t = nullptr;
        }

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        deferred_first.assign(n_seq, -1);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory, chained heads, and K3 SPMD (6-way target vs 2-way draft) keep the host rows
        const char * k3_env = getenv("GGML_CUDA_K3_RANK");
        const bool k3_spmd = k3_env && k3_env[0] != '\0' && atoi(k3_env) >= 0 && atoi(k3_env) < 3;
        if (!is_mem_shared && !chain_heads && !k3_spmd && !mtp_3tap) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
        SPC_TRC("- deferred-process merge: %s\n", merge_proc ? "yes" : "no");
        SPC_TRC("- shortlist remap: %s (%zu tokens)\n", shortlist_remap ? "yes" : "no", shortlist.size());

        static const bool tree_probe_env = getenv("LLAMA_MTP_TREE_PROBE") != nullptr && atoi(getenv("LLAMA_MTP_TREE_PROBE")) != 0;
        tree_probe = tree_probe_env;
        if (tree_probe) {
            probe.resize(n_seq);
        }

        static const bool tree_sim_env = getenv("LLAMA_MTP_TREE_SIM") != nullptr && atoi(getenv("LLAMA_MTP_TREE_SIM")) != 0;
        tree_sim = tree_sim_env;
        if (tree_sim) {
            sim_trace.reserve(kSimMaxTokens);
        }

        // Track 4 fast single-backend CUDA1 MTP optimizations (each independently kill-switchable).
        const auto * model_dft = llama_get_model(ctx_dft);
        const int32_t n_vocab_tgt = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
        const bool gpu_shortlist_embd_env = getenv("LLAMA_MTP_GPU_SHORTLIST_EMBD") == nullptr || atoi(getenv("LLAMA_MTP_GPU_SHORTLIST_EMBD")) != 0;
        const bool host_embd_lookup_env   = getenv("LLAMA_MTP_HOST_EMBD_LOOKUP")   == nullptr || atoi(getenv("LLAMA_MTP_HOST_EMBD_LOOKUP"))   != 0;
        if (gpu_shortlist_embd_env && host_embd_lookup_env && !is_mem_shared &&
            n_vocab_dft >= n_vocab_tgt &&
            llama_model_tok_embd_is_host(model_dft) &&
            llama_model_n_embd_inp(model_dft) == n_embd) {
            host_embd_lookup = true;
            const size_t n_slots = std::max<size_t>(64, (size_t) (this->params.n_max + 4) * (size_t) n_seq);
            host_embd_buf.resize(n_slots * (size_t) n_embd);
            host_embd_cache_vals.resize(kHostEmbdCacheSize * (size_t) n_embd);
        }

        const bool dev_h_chain_env = getenv("LLAMA_MTP_DEV_H_CHAIN") == nullptr || atoi(getenv("LLAMA_MTP_DEV_H_CHAIN")) != 0;
        if (dev_h_chain_env && !dev_rows && !is_mem_shared && !chain_heads &&
            n_mtp_layers == 1 && !tree_sim && n_seq == 1) {
            llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ false);
            dft_dev_h_chain = llama_set_embeddings_nextn_dev(ctx_dft, true) && llama_set_ctx_state_src(ctx_dft, ctx_dft);
            if (!dft_dev_h_chain) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_dft, false);
                llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
            }
        }

        fast_step = getenv("LLAMA_MTP_FAST_STEP") == nullptr || atoi(getenv("LLAMA_MTP_FAST_STEP")) != 0;

        SPC_INF("MTP fast path: mtp_tp6=%s host_embd_lookup=%s dev_h_chain=%s fast_step=%s ctx_copy=%s(max_draft=%d,min_ngram=%d,t2_ngram=%d,t2_max=%d)\n",
                mtp_tp6          ? "yes" : "no",
                host_embd_lookup ? "yes" : "no",
                dft_dev_h_chain  ? "yes" : "no",
                fast_step        ? "yes" : "no",
                ctx_copy         ? "yes" : "no",
                (int) ctx_copy_max_draft,
                (int) ctx_copy_min_ngram,
                (int) ctx_copy_t2_ngram,
                (int) ctx_copy_t2_max_draft);

        const bool warm_dft_env = getenv("LLAMA_MTP_WARM_DFT") != nullptr && atoi(getenv("LLAMA_MTP_WARM_DFT")) != 0;
        const bool is_k3_worker = k3_env && k3_env[0] != '\0' && atoi(k3_env) > 0;
        if (warm_dft_env && !is_k3_worker && !mtp_tp6 && (host_embd_lookup || dft_dev_h_chain) &&
            !is_mem_shared && !chain_heads && n_mtp_layers == 1) {
            warm_dft_fast();
        }
    }

    // coarse wall-clock accounting of the drafter (LLAMA_SPEC_TIMING=1 prints it when the drafter is freed)
    int64_t t_process_us = 0;
    int64_t t_draft_us   = 0;
    int64_t n_process    = 0;
    int64_t n_draft      = 0;
    int64_t n_draft_step = 0;
    // phases: 0 process: target embeddings, 1 process: decode, 2 process: wait, 3 process: rows,
    //         4 draft: decode, 5 draft: sample (waits for the logits), 6 draft: embeddings
    int64_t t_phase_us[8] = {};
    const bool timing = getenv("LLAMA_SPEC_TIMING") != nullptr;

    ~common_speculative_impl_draft_mtp() override {
        if (timing && n_draft > 0) {
            fprintf(stderr, "spec-timing: per round: process [tgt embd %.2f, decode %.2f, wait %.2f, rows %.2f] draft [decode %.2f, sample %.2f, embd %.2f] ms\n",
                    t_phase_us[0]/1000.0/n_draft, t_phase_us[1]/1000.0/n_draft, t_phase_us[2]/1000.0/n_draft, t_phase_us[3]/1000.0/n_draft,
                    t_phase_us[4]/1000.0/n_draft, t_phase_us[5]/1000.0/n_draft, t_phase_us[6]/1000.0/n_draft);
        }
        if (tree_sim && sim_trace.size() >= kSimMinTokens) {
            run_tree_sim();
            sim_trace.clear();
        }
        if (tree_probe) {
            for (auto & p : probe) {
                if (p.cycles > 0 && p.cycles != p.last_printed_cycles) {
                    print_tree_probe(p);
                }
            }
        }
        if (ctx_copy && copy_stats.calls > 0 && copy_stats.calls != copy_stats.last_printed_calls) {
            const char * env_prof = getenv("LLAMA_MTP_PROF");
            if (env_prof != nullptr && atoi(env_prof) != 0) {
                print_copy_stats();
            }
        }
        auto * ctx_dft = this->params.ctx_dft;
        if (dft_dev_h_chain && ctx_dft) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(ctx_dft, false);
        }
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        if (eval && eval_n > 0) {
            fprintf(stderr, "mtp-eval: top-1 of the draft head over the prompt: %lld of %lld (%.2f%%)\n",
                    (long long) eval_ok, (long long) eval_n, 100.0*eval_ok/eval_n);
        }
        if (getenv("LLAMA_SPEC_TIMING") != nullptr && n_draft > 0) {
            fprintf(stderr, "spec-timing: mtp process %.2f ms/call (%lld calls), draft %.2f ms/call (%lld calls, %.2f steps/call)\n",
                    t_process_us/1000.0/std::max<int64_t>(1, n_process), (long long) n_process,
                    t_draft_us/1000.0/n_draft, (long long) n_draft, (double) n_draft_step/n_draft);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        if (seq_id >= 0 && seq_id < (llama_seq_id) fast_smpls.size()) {
            auto & fs = fast_smpls[seq_id];
            if (fs.init) {
                if (fs.seed == LLAMA_DEFAULT_SEED) {
                    fs.seed_eff = std::random_device{}();
                }
                fs.rng.seed(fs.seed_eff);
            }
        }
        if (tree_probe && seq_id >= 0 && seq_id < (llama_seq_id) probe.size()) {
            auto & p = probe[seq_id];
            p.has_last = false;
            p.last_m   = 0;
            p.last_result_q.clear();
            p.has_pending_rej = false;
            p.pending_rej_q.clear();
        }

        if (ctx_copy && seq_id >= 0 && seq_id < (llama_seq_id) ctx_copy_seq.size()) {
            ctx_copy_seq[seq_id].last_tier = 0;
            ctx_copy_seq[seq_id].last_prop = 0;
            const bool index_t2 = ctx_copy_t2_ngram > 0;
            if (!prompt.empty()) {
                ctx_copy_seq[seq_id].sync_prompt(prompt, ctx_copy_min_ngram, index_t2, n_vocab_tgt_cached);
            } else {
                ctx_copy_seq[seq_id].reset_index(index_t2);
            }
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;

        // rows that still wait for a draft step: the ones the prompt confirms are decoded now
        if (!deferred.empty()) {
            for (llama_pos pos = 0; pos < N; ++pos) {
                for (const deferred_row & r : deferred) {
                    if (r.seq_id == seq_id && r.pos == pos && r.id != prompt[pos]) {
                        deferred_drop(seq_id, pos);
                        pos = N;
                        break;
                    }
                }
            }
            batch.clear();
            deferred_begin_batch();
            deferred_take(seq_id, N);
            if (batch.size() > 0 && llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                SPC_ERR("%s", "llama_process(ctx_dft) failed for the deferred rows\n");
            }
            deferred_first[seq_id] = -1;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        const llama_pos deferred_n = (seq_id >= 0 && seq_id < (llama_seq_id) deferred_proc.size() && deferred_proc[seq_id].active)
            ? (llama_pos) deferred_proc[seq_id].tokens.size()
            : 0;

        if (pos_max + deferred_n < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d (+%d deferred) < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, (int) deferred_n, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        const int64_t t0 = ggml_time_us();
        const bool res = process_impl(batch_in);
        if (timing) {
            const int64_t t1 = ggml_time_us();
            llama_synchronize(this->params.ctx_dft);
            t_phase_us[2] += ggml_time_us() - t1;
        }
        t_process_us += ggml_time_us() - t0;
        n_process++;
        return res;
    }

    bool process_impl(const common_batch & batch_in) {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t  row_bytes = (size_t) n_embd * sizeof(float);
        const int32_t cap_dft   = (int32_t) llama_n_batch(ctx_dft); // rows the draft batch holds (llama_batch_ext_init)

        bool defer_now = false;

        if (tree_sim && !is_mem_shared && !chain_heads && i_batch_beg[0] >= 0) {
            sim_pending.clear();
            if (batch_in.tokens[i_batch_beg[0]].pos[0] == 0) {
                if (sim_trace.size() >= kSimMinTokens) {
                    run_tree_sim();
                }
                sim_trace.clear();
            }
        }

        // Check deferred-process merge eligibility and reconcile any prior deferred batch
        // for sequences present in batch_in (append when contiguous & accepted across Tier-1 skips,
        // flush if contiguous and full/unaccepted, or discard if ctx_dft was cleared/rolled back).
        const int32_t max_verify_tok = std::max(this->params.n_max, ctx_copy ? ctx_copy_max_draft : 0) + 2;
        bool can_defer = merge_proc && !is_mem_shared && !chain_heads && n_mtp_layers == 1 &&
                         !batch_in.has_embd() && n_tokens <= max_verify_tok;
        if (can_defer) {
            seq_count_buf.assign(n_seq, 0);
            int32_t n_active_seqs = 0;
            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];
                if (t.id == LLAMA_TOKEN_NULL || t.embd.data != nullptr || t.embd_row >= 0 ||
                    !t.output || !t.seq_ids_extra.empty() ||
                    t.seq_id < 0 || t.seq_id >= (llama_seq_id) n_seq) {
                    can_defer = false;
                    break;
                }
                const llama_seq_id s = t.seq_id;
                if (k < i_batch_beg[s] || k > i_batch_end[s]) {
                    can_defer = false;
                    break;
                }
                if (seq_count_buf[s] == 0) {
                    n_active_seqs++;
                } else {
                    // Require contiguous indices and strictly sequential positions per sequence.
                    if (batch_in.tokens[k - 1].seq_id != s ||
                        t.pos[0] != batch_in.tokens[k - 1].pos[0] + 1) {
                        can_defer = false;
                        break;
                    }
                }
                seq_count_buf[s]++;
            }
            if (can_defer) {
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (i_batch_beg[s] >= 0 && seq_count_buf[s] != i_batch_end[s] - i_batch_beg[s] + 1) {
                        can_defer = false;
                        break;
                    }
                }
                if (n_tokens + n_active_seqs > (int32_t) llama_n_batch(ctx_dft)) {
                    can_defer = false;
                }
            }
        }

        append_deferred_buf.assign(n_seq, 0);
        if (!deferred_proc.empty()) {
            auto * mem_dft = llama_get_memory(ctx_dft);
            const int32_t max_defer_accum = std::min<int32_t>(32, std::max<int32_t>(max_verify_tok, (int32_t) llama_n_batch(ctx_dft) - 2));
            to_flush_buf.clear();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                auto & d = deferred_proc[seq_id];
                if (!d.active) {
                    continue;
                }
                const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                const llama_pos new_pos0 = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, seq_id);
                if (!d.tokens.empty() &&
                    dft_pos_max + 1 == d.tokens.front().pos &&
                    new_pos0 == d.tokens.back().pos + 1) {
                    if (can_defer && d.accepted &&
                        (int32_t) d.tokens.size() + n_rows + 1 <= max_defer_accum) {
                        append_deferred_buf[seq_id] = 1;
                    } else {
                        to_flush_buf.push_back(seq_id);
                    }
                } else {
                    clear_deferred(seq_id);
                }
            }
            if (!to_flush_buf.empty() && !flush_deferred(to_flush_buf)) {
                return false;
            }
        }

        const uint64_t cur_tgt_gen = (spmd_dft_active() && g_spmd_dft_hooks.get_tgt_gen)
            ? g_spmd_dft_hooks.get_tgt_gen()
            : 0;

        if (can_defer) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_end[seq_id] < 0) {
                    continue;
                }
                const int32_t h_offset = i_batch_beg[seq_id];
                const int32_t n_rows   = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

                auto & d = deferred_proc[seq_id];
                int32_t base_m = 0;
                if (append_deferred_buf[seq_id]) {
                    base_m = (int32_t) d.tokens.size();
                    d.n_committed = base_m;
                } else {
                    d.old_pending_h.resize(n_embd);
                    std::memcpy(d.old_pending_h.data(), pending_h[seq_id].data(), row_bytes);
                    d.old_pending_h_tag = pending_h_tag[seq_id];
                    if (mtp_3tap) {
                        d.old_pending_taps3.resize((size_t) 3 * n_embd);
                        std::memcpy(d.old_pending_taps3.data(), pending_taps3[seq_id].data(), 3 * row_bytes);
                    }
                    d.n_committed = 0;
                }

                d.tokens.resize((size_t) (base_m + n_rows));
                d.h_row_tags.resize((size_t) (base_m + n_rows));
                for (int32_t i = 0; i < n_rows; ++i) {
                    const auto & t = batch_in.tokens[h_offset + i];
                    d.tokens[(size_t) (base_m + i)]     = { t.id, t.pos[0] };
                    d.h_row_tags[(size_t) (base_m + i)] = { cur_tgt_gen, h_offset + i, 0 };
                }

                d.h_rows.resize((size_t) (base_m + n_rows) * (size_t) n_embd);
                float * dst_h = d.h_rows.data() + (size_t) base_m * (size_t) n_embd;
                if (dev_rows) {
                    verify_row0[seq_id] = h_offset;
                    if (!llama_get_embeddings_nextn_rows(ctx_tgt, h_offset, n_rows, dst_h)) {
                        clear_deferred(seq_id);
                        return false;
                    }
                } else {
                    const float * h0 = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset);
                    if (!h0) {
                        clear_deferred(seq_id);
                        return false;
                    }
                    std::memcpy(dst_h, h0, (size_t) n_rows * row_bytes);
                }

                if (mtp_3tap) {
                    const float * tap0_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[0]);
                    const float * tap1_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[1]);
                    d.taps3_rows.resize((size_t) (base_m + n_rows) * 3 * (size_t) n_embd);
                    float * dst_t3 = d.taps3_rows.data() + (size_t) base_m * 3 * (size_t) n_embd;
                    for (int32_t i = 0; i < n_rows; ++i) {
                        pack_3tap_row(
                                dst_t3 + (size_t) i * 3 * (size_t) n_embd,
                                tap0_all + (size_t) (h_offset + i) * (size_t) n_embd,
                                tap1_all + (size_t) (h_offset + i) * (size_t) n_embd,
                                dst_h    + (size_t) i * (size_t) n_embd);
                    }
                    std::memcpy(pending_taps3[seq_id].data(),
                            dst_t3 + (size_t) (n_rows - 1) * 3 * (size_t) n_embd, 3 * row_bytes);
                }

                std::memcpy(pending_h[seq_id].data(),
                        dst_h + (size_t) (n_rows - 1) * n_embd, row_bytes);
                pending_h_tag[seq_id] = { cur_tgt_gen, h_offset + n_rows - 1, 0 };
                verify_h_rows[seq_id] = n_rows;
                d.n_rows_orig = n_rows;
                d.accepted    = false;
                d.active      = true;
            }
            return true;
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            static const int32_t mtp_prefill_crop = []() {
                const char * env = getenv("LLAMA_MTP_PREFILL_CROP");
                return env != nullptr ? std::max(0, atoi(env)) : 256;
            }();

            auto * mem_dft = llama_get_memory(ctx_dft);
            const int32_t n_batch_dft = (int32_t) llama_n_batch(ctx_dft);

            std::vector<int32_t> submit_beg(i_batch_beg.begin(), i_batch_beg.end());
            if (mtp_prefill_crop > 0 && n_tokens > mtp_prefill_crop) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    const int32_t beg = i_batch_beg[seq_id];
                    const int32_t end = i_batch_end[seq_id];
                    if (beg < 0 || end - beg + 1 <= mtp_prefill_crop) {
                        continue;
                    }
                    const bool all_rows_output = std::all_of(
                            batch_in.tokens.begin() + beg,
                            batch_in.tokens.begin() + end + 1,
                            [](const common_batch::token & token) { return token.output; });
                    if (all_rows_output) {
                        continue;
                    }
                    bool contiguous = true;
                    for (int32_t k = beg; k <= end; ++k) {
                        if (batch_in.tokens[k].seq_id != seq_id) {
                            contiguous = false;
                            break;
                        }
                    }
                    if (!contiguous) {
                        continue;
                    }
                    const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, seq_id);
                    if (dft_pos_max >= 0 && batch_in.tokens[beg].pos[0] == dft_pos_max + 1 &&
                            n_tokens <= n_batch_dft) {
                        submit_beg[seq_id] = beg;
                        continue;
                    }
                    submit_beg[seq_id] = end - mtp_prefill_crop + 1;
                }
            }

            batch.clear();
            deferred_begin_batch();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            const int64_t t_e0 = timing ? ggml_time_us() : 0;
            const float * h_tgt = dev_rows ? nullptr : (h_tgt_rows != nullptr ? h_tgt_rows : llama_get_embeddings_nextn(ctx_tgt));
            if (timing) { t_phase_us[0] += ggml_time_us() - t_e0; }

            // rows that still wait are of rejected draft tokens from this batch's position on
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0) {
                    deferred_first[seq_id] = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                    deferred_drop(seq_id, deferred_first[seq_id]);
                }
            }
            // a verification batch waits for the first draft step (see deferred_row)
            bool has_embd_rows = false;
            for (int k = 0; k < n_tokens; ++k) {
                has_embd_rows |= batch_in.tokens[k].id == LLAMA_TOKEN_NULL;
            }
            defer_now = !merge_proc && defer && !chain_heads && !dev_rows && !mtp_tp6 && !mtp_3tap && n_tokens <= n_defer_max && !has_embd_rows;
            if (!defer_now) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    deferred_take(seq_id, std::numeric_limits<llama_pos>::max());
                    deferred_first[seq_id] = -1;
                }
            }
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0 && submit_beg[seq_id] == i_batch_beg[seq_id]) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * tap0_all = mtp_3tap ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[0]) : nullptr;
            const float * tap1_all = mtp_3tap ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[1]) : nullptr;

            bool use_host_embd = false;
            size_t host_embd_slot = 0;
            if (host_embd_lookup && !batch_in.has_embd()) {
                int32_t n_submit = 0;
                bool all_tok_ok = true;
                for (int k = 0; k < n_tokens; ++k) {
                    const auto & t = batch_in.tokens[k];
                    const llama_seq_id seq_id = t.seq_id;
                    if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && k < submit_beg[seq_id]) {
                        continue;
                    }
                    if (t.id == LLAMA_TOKEN_NULL || t.id < 0 || t.id >= n_vocab_dft) {
                        all_tok_ok = false;
                        break;
                    }
                    n_submit++;
                }
                if (all_tok_ok && n_submit > 0 && n_submit <= 64) {
                    if (host_embd_buf.size() < (size_t) n_submit * (size_t) n_embd) {
                        host_embd_buf.resize((size_t) n_submit * (size_t) n_embd);
                    }
                    const auto * model_dft = llama_get_model(ctx_dft);
                    size_t off = 0;
                    use_host_embd = true;
                    for (int k = 0; k < n_tokens; ++k) {
                        const auto & t = batch_in.tokens[k];
                        const llama_seq_id seq_id = t.seq_id;
                        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && k < submit_beg[seq_id]) {
                            continue;
                        }
                        if (!lookup_host_embd_row(model_dft, t.id, host_embd_buf.data() + off * (size_t) n_embd)) {
                            use_host_embd = false;
                            break;
                        }
                        off++;
                    }
                }
            }

            spmd_tok_ids_buf.clear();
            spmd_h_tags_buf.clear();
            step0_taps3_buf.clear();
            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;
                if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && k < submit_beg[seq_id]) {
                    continue;
                }

                const float * h_row = dev_rows ? nullptr : (k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd);

                if (defer_now) {
                    deferred.push_back({ t.id, t.pos[0], seq_id });
                    deferred_h.insert(deferred_h.end(), h_row, h_row + n_embd);
                    continue;
                }

                // The draft batch holds n_batch rows; the deferred rows taken above sit in front of this batch's
                // tokens, so a prompt sub-batch of n_batch tokens overflows it by their number (the server crashed
                // on a 2048-token sub-batch after a generation: 2049 rows). The rows so far are decoded as a batch of
                // their own then (positions are sequential, the decode is the same catch-up).
                // VS1: the draft context does not take a batch that mixes token and embd (image) rows: the rows so far
                // are decoded first when the kind changes (the deferred text rows in front of an image chunk)
                const bool kind_switch = batch.size() > 0 &&
                    (batch.tokens.back().id == LLAMA_TOKEN_NULL) != (t.id == LLAMA_TOKEN_NULL);
                if ((batch.size() >= cap_dft || kind_switch) && !eval && !chain_heads) {
                    const int64_t t_d0 = timing ? ggml_time_us() : 0;
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (timing) { t_phase_us[1] += ggml_time_us() - t_d0; }
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) failed rc=%d on a full catch-up batch (pos=%d)\n", (int) rc, (int) t.pos[0]);
                        return false;
                    }
                    batch.clear();
                }

                // vision tokens carry an embedding instead of an id
                int32_t idx;
                if (use_host_embd) {
                    idx = add_dft_embd_slot(host_embd_slot++, t.pos[0], seq_id, false);
                } else if (t.id != LLAMA_TOKEN_NULL) {
                    idx = batch.add(t.id, t.pos[0], seq_id, false);
                } else if (t.source) {
                    idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                } else {
                    idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                }

                if (mtp_tp6) {
                    spmd_tok_ids_buf.push_back(t.id);
                    const common_speculative_spmd_h_tag tag = (k == i_batch_beg[seq_id])
                        ? pending_h_tag[seq_id]
                        : common_speculative_spmd_h_tag{ cur_tgt_gen, k - 1, 0 };
                    spmd_h_tags_buf.push_back(tag);
                }

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                } else {
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                }
                if (mtp_3tap) {
                    const size_t off = step0_taps3_buf.size();
                    step0_taps3_buf.resize(off + (size_t) 3 * n_embd);
                    if (k == i_batch_beg[seq_id]) {
                        std::memcpy(step0_taps3_buf.data() + off, pending_taps3[seq_id].data(), 3 * row_bytes);
                    } else {
                        pack_3tap_row(
                                step0_taps3_buf.data() + off,
                                tap0_all + (size_t) (k - 1) * (size_t) n_embd,
                                tap1_all + (size_t) (k - 1) * (size_t) n_embd,
                                h_tgt    + (size_t) (k - 1) * (size_t) n_embd);
                    }
                }
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, seq_id);
                if (dft_pos_max >= 0 && batch_in.tokens[submit_beg[seq_id]].pos[0] > dft_pos_max + 1) {
                    if (spmd_dft_active() && g_spmd_dft_hooks.mem_seq_rm) {
                        g_spmd_dft_hooks.mem_seq_rm(seq_id, -1, -1);
                    }
                    llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
                }
            }

            bool ok = true;
            if (eval && !defer_now && !chain_heads && n_tokens > 1) {
                // the prompt in pieces of eval_step rows, the last row of each with its logits: the draft context
                // has one output per decode, and the prompt's rows are what the catch-up decodes anyway
                const int eval_step = std::max(1, (n_tokens + 255)/256);
                const int32_t n_batch_rows = batch.size();
                std::vector<float> h_rows((size_t) n_batch_rows * n_embd);
                std::vector<llama_token> ids(n_batch_rows);
                std::vector<llama_pos>   poss(n_batch_rows);
                std::vector<llama_seq_id> seqs(n_batch_rows);
                for (int32_t r = 0; r < n_batch_rows; ++r) {
                    const auto & t = batch.tokens[r];
                    ids[r] = t.id; poss[r] = t.pos[0]; seqs[r] = t.seq_id;
                    if (t.state.data == nullptr) {
                        fprintf(stderr, "mtp-eval: row %d has no embedding\n", (int) r);
                        ok = false;
                        break;
                    }
                    std::memcpy(h_rows.data() + (size_t) r * n_embd, t.state.data, row_bytes);
                }
                for (int32_t r0 = 0; r0 < n_batch_rows && ok; r0 += eval_step) {
                    const int32_t r1 = std::min(n_batch_rows, r0 + eval_step);
                    const bool    has_next = r1 < n_batch_rows && seqs[r1 - 1] == seqs[r1];
                    batch.clear();
                    for (int32_t r = r0; r < r1; ++r) {
                        const int32_t idx = batch.add(ids[r], poss[r], seqs[r], r == r1 - 1 && has_next);
                        batch.set_embd_state(idx, { h_rows.data() + (size_t) r * n_embd, 1, (size_t) n_embd });
                    }
                    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        SPC_ERR("%s", "llama_process(ctx_dft) failed in the eval decode\n");
                        ok = false;
                        break;
                    }
                    if (has_next) {
                        // the output is the last row of the piece
                        llama_token id = llama_get_sampled_token_ith(ctx_dft, -1);
                        if (id == LLAMA_TOKEN_NULL) {
                            const float * logits = llama_get_logits_ith(ctx_dft, -1);
                            if (logits == nullptr) {
                                SPC_ERR("%s", "mtp-eval: no logits and no backend sampler for the draft\n");
                                ok = false;
                                break;
                            }
                            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                            id = (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
                        } else if (d2t != nullptr) {
                            id = (llama_token) d2t[id];
                        }
                        eval_n  += 1;
                        eval_ok += id == ids[r1];
                    }
                }
                batch.clear();
                if (!ok) {
                    return false;
                }
            } else
            for (int head = 0; head < n_mtp_layers && !defer_now; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        if (spmd_dft_active() && g_spmd_dft_hooks.mem_seq_rm) {
                            g_spmd_dft_hooks.mem_seq_rm(seq_id, batch_in.tokens[submit_beg[seq_id]].pos[0], -1);
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[submit_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                if (spmd_dft_active() && g_spmd_dft_hooks.process) {
                    if (!g_spmd_dft_hooks.process(
                            ctx_dft, batch,
                            use_host_embd ? spmd_tok_ids_buf.data() : nullptr,
                            spmd_h_tags_buf.size() == (size_t) batch.size() ? spmd_h_tags_buf.data() : nullptr,
                            active_tp_topk, 0,
                            mtp_3tap ? step0_taps3_buf.data() : nullptr)) {
                        ok = false;
                        break;
                    }
                }
                if (mtp_3tap && batch.size() > 0) {
                    llama_set_hc_input(ctx_dft, step0_taps3_buf.data(), 0, batch.size());
                }
                const int64_t t_d0 = timing ? ggml_time_us() : 0;
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (mtp_3tap) {
                    llama_set_hc_input(ctx_dft, nullptr, 0, 0);
                }
                if (timing) { t_phase_us[1] += ggml_time_us() - t_d0; }
                if (rc != 0) {
                    const llama_pos err_pos = batch.size() > 0 ? batch.tokens[0].pos[0] : batch_in.tokens[0].pos[0];
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) err_pos);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        const int64_t t_r0 = timing ? ggml_time_us() : 0;
        std::vector<float> sim_old_pending_h0;
        if (tree_sim && !is_mem_shared && !chain_heads && i_batch_beg[0] >= 0 && sim_trace.size() < kSimMaxTokens) {
            sim_old_pending_h0 = pending_h[0];
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const bool    last_only = is_mem_shared && !all_rows_output;
            // accept() reads row min(n_accepted, rows - 1) with n_accepted <= n_max: of a prompt batch (3072 rows of 40 KB)
            // only the first few rows can ever be read, the last one goes to pending_h directly
            const int32_t h_rows    = last_only ? 1 : std::min<int32_t>(n_rows, 16);
            const int32_t h_offset  = last_only ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;
            verify_h_tag[seq_id]  = { cur_tgt_gen, h_offset, 0 };
            pending_h_tag[seq_id] = { cur_tgt_gen, h_offset + h_rows - 1, 0 };

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                if (tree_sim && seq_id == 0 && all_rows_output && !is_mem_shared && !chain_heads &&
                    !batch_in.has_embd() && !sim_old_pending_h0.empty() && sim_trace.size() < kSimMaxTokens) {
                    sim_pending.tokens.resize((size_t) n_rows);
                    for (int32_t i = 0; i < n_rows; ++i) {
                        const auto & t = batch_in.tokens[h_offset + i];
                        sim_pending.tokens[i] = { t.id, t.pos[0] };
                    }
                    sim_pending.old_pending_h = sim_old_pending_h0;
                    sim_pending.h_rows.resize((size_t) n_rows * n_embd);
                    sim_pending.active = llama_get_embeddings_nextn_rows(ctx_tgt, h_offset, n_rows, sim_pending.h_rows.data());
                }
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = h_tgt_rows != nullptr ? h_tgt_rows + (size_t) (h_offset + i) * n_embd
                                                        : llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            if (mtp_3tap) {
                const float * tap0_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[0]);
                const float * tap1_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[1]);
                verify_taps3[seq_id].resize((size_t) h_rows * 3 * (size_t) n_embd);
                for (int32_t i = 0; i < h_rows; ++i) {
                    pack_3tap_row(
                            verify_taps3[seq_id].data() + (size_t) i * 3 * (size_t) n_embd,
                            tap0_all + (size_t) (h_offset + i) * (size_t) n_embd,
                            tap1_all + (size_t) (h_offset + i) * (size_t) n_embd,
                            verify_h[seq_id].data() + (size_t) i * (size_t) n_embd);
                }
                std::memcpy(pending_taps3[seq_id].data(),
                        verify_taps3[seq_id].data() + (size_t) (h_rows - 1) * 3 * (size_t) n_embd, 3 * row_bytes);
            }

            if (tree_sim && seq_id == 0 && all_rows_output && !is_mem_shared && !chain_heads &&
                !batch_in.has_embd() && !sim_old_pending_h0.empty() && sim_trace.size() < kSimMaxTokens) {
                sim_pending.tokens.resize((size_t) n_rows);
                for (int32_t i = 0; i < n_rows; ++i) {
                    const auto & t = batch_in.tokens[h_offset + i];
                    sim_pending.tokens[i] = { t.id, t.pos[0] };
                }
                sim_pending.old_pending_h = sim_old_pending_h0;
                sim_pending.h_rows        = verify_h[0];
                sim_pending.active        = true;
            }
        }

        return true;
    }

    bool sync_pending_h(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        const uint64_t cur_tgt_gen = (spmd_dft_active() && g_spmd_dft_hooks.get_tgt_gen)
            ? g_spmd_dft_hooks.get_tgt_gen()
            : 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            verify_h_rows[seq_id] = 0;
            verify_row0[seq_id]   = -1;
            verify_h_tag[seq_id]  = {};
            clear_deferred(seq_id);

            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                continue;
            }

            const int32_t h_offset = i_batch_end[seq_id];
            if (dev_rows) {
                if (!llama_get_embeddings_nextn_rows(ctx_tgt, h_offset, 1, pending_h[seq_id].data())) {
                    return false;
                }
            } else {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset);
                if (!h) {
                    return false;
                }
                std::memcpy(pending_h[seq_id].data(), h, row_bytes);
                if (mtp_3tap) {
                    const float * tap0_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[0]);
                    const float * tap1_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) mtp_3tap_ids[1]);
                    pack_3tap_row(
                            pending_taps3[seq_id].data(),
                            tap0_all + (size_t) h_offset * (size_t) n_embd,
                            tap1_all + (size_t) h_offset * (size_t) n_embd,
                            h);
                }
            }
            pending_h_tag[seq_id] = { cur_tgt_gen, h_offset, 0 };
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        const int64_t t0 = ggml_time_us();
        draft_impl(dparams);
        t_draft_us += ggml_time_us() - t0;
        n_draft++;
    }

    void draft_impl(common_speculative_draft_params_vec & dparams) {
        static const bool mtp_prof = []() {
            const char * env = getenv("LLAMA_MTP_PROF");
            return env != nullptr && atoi(env) != 0;
        }();
        static const bool mtp_len_buckets = []() -> bool {
            const char * env = getenv("LLAMA_MTP_LEN_BUCKETS");
            return env != nullptr && atoi(env) != 0;
        }();
        const int64_t t_draft0 = mtp_prof ? ggml_time_us() : 0;
        int64_t  call_step0_proc_us  = 0;
        int64_t  call_step0_sync_us  = 0;
        int64_t  call_step1p_proc_us = 0;
        int64_t  call_step1p_sync_us = 0;
        uint64_t call_steps          = 0;
        uint64_t call_tok0           = 0;
        bool     any_tier1_hit       = false;

        auto & ctx_dft = params.ctx_dft;
        const auto * model_dft = llama_get_model(ctx_dft);

        batch.clear();
        deferred_begin_batch();

        // keep track of which sequences are still drafting on ctx_dft
        int n_drafting = 0;
        int active_n_max = params.n_max;
        int n_need_mtp = 0;
        drafting_buf.assign(n_seq, 0);
        tier1_done_buf.assign(n_seq, 0);
        auto & drafting   = drafting_buf;
        auto & tier1_done = tier1_done_buf;

        const size_t reserve_max = (size_t) std::max(params.n_max, ctx_copy ? ctx_copy_max_draft : 0);

        // Tier 1 (Zero-Cost Direct Suffix Copy): update O(1) rolling hash and attempt direct copy
        // before running any ctx_dft step.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result && dp.result->capacity() < reserve_max) {
                dp.result->reserve(reserve_max);
            }
            if (dp.result_q && dp.result_q->capacity() < reserve_max) {
                dp.result_q->reserve(reserve_max);
            }

            if (tree_probe && seq_id >= 0 && seq_id < (llama_seq_id) probe.size()) {
                auto & p = probe[seq_id];
                if (p.has_pending_rej) {
                    if (dp.pos0 == p.expected_rej_pos) {
                        p.rej++;
                        const llama_token actual = dp.id_last;
                        for (size_t rank = 0; rank < p.pending_rej_q.size(); ++rank) {
                            if (p.pending_rej_q[rank].id == actual) {
                                const size_t r1 = rank + 1;
                                if (r1 <= 2)  p.in_top2++;
                                if (r1 <= 4)  p.in_top4++;
                                if (r1 <= 8)  p.in_top8++;
                                if (r1 <= 16) p.in_top16++;
                                p.in_all++;
                                break;
                            }
                        }
                    }
                    p.has_pending_rej = false;
                    p.pending_rej_q.clear();
                }
                p.has_last = false;
                p.last_m   = 0;
                p.last_result_q.clear();
            }

            if (ctx_copy && seq_id < (llama_seq_id) ctx_copy_seq.size()) {
                auto & cc = ctx_copy_seq[seq_id];
                cc.last_tier = 0;
                cc.last_prop = 0;
                if (dp.prompt != nullptr) {
                    cc.sync_prompt(*dp.prompt, ctx_copy_min_ngram, ctx_copy_t2_ngram > 0, n_vocab_tgt_cached);
                    int32_t eff_copy_max = ctx_copy_max_draft;
                    if (dp.n_max > 0) {
                        eff_copy_max = std::min(eff_copy_max, dp.n_max);
                    }
                    if (ctx_tgt_rs_cap > 0) {
                        eff_copy_max = std::min(eff_copy_max, ctx_tgt_rs_cap);
                    }
                    const int32_t min_t1 = mtp_len_buckets ? 3 : 2;
                    llama_token t1_toks[8];
                    const int32_t n_t1 = cc.match_tier1(
                            *dp.prompt, dp.id_last, ctx_copy_min_ngram, eff_copy_max, min_t1,
                            mtp_len_buckets, n_vocab_tgt_cached, t1_toks);
                    if (n_t1 >= min_t1) {
                        dp.result->assign(t1_toks, t1_toks + n_t1);
                        if (dp.result_q) {
                            dp.result_q->clear();
                        }
                        tier1_done[seq_id] = 1;
                        any_tier1_hit      = true;
                        cc.last_tier       = 1;
                        cc.last_prop       = (uint32_t) n_t1;
                        copy_stats.calls++;
                        copy_stats.t1_hits++;
                        copy_stats.t1_prop += (uint64_t) n_t1;
                        continue;
                    }
                }
            }
            n_need_mtp++;
        }

        // If any deferred queue accumulated > 7 accepted tokens across consecutive Tier-1 skips,
        // flush it to ctx_dft first so step0 stays inside LLAMA_GRAPH_SLOT_MAX_TOKENS=8.
        if (n_need_mtp > 0 && !deferred_proc.empty()) {
            auto * mem_dft = llama_get_memory(ctx_dft);
            const int32_t n_batch_dft = (int32_t) llama_n_batch(ctx_dft);
            to_flush_buf.clear();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (!dp.drafting || tier1_done[seq_id]) {
                    continue;
                }
                auto & d = deferred_proc[seq_id];
                if (!d.active) {
                    continue;
                }
                const int32_t m = (int32_t) d.tokens.size();
                if (m + 1 > 8 || m + 1 > n_batch_dft) {
                    const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, seq_id);
                    if (m > 0 && dft_pos_max + 1 == d.tokens.front().pos && d.tokens.back().pos + 1 == dp.pos0) {
                        to_flush_buf.push_back(seq_id);
                    } else {
                        clear_deferred(seq_id);
                    }
                }
            }
            if (!to_flush_buf.empty()) {
                flush_deferred(to_flush_buf);
            }
        }

        // Pre-check whether step 0 can use zero-CPU-split host embedding lookup for every token.
        bool step0_host_embd = n_need_mtp > 0 && host_embd_lookup;
        size_t step0_embd_slot = 0;
        if (step0_host_embd) {
            size_t total_step0 = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (!dp.drafting || tier1_done[seq_id]) {
                    continue;
                }
                if (dp.id_last < 0 || dp.id_last >= n_vocab_dft) {
                    step0_host_embd = false;
                    break;
                }
                const auto & d = deferred_proc[seq_id];
                if (d.active && !d.tokens.empty()) {
                    total_step0 += d.tokens.size();
                    for (const auto & tk : d.tokens) {
                        if (tk.id < 0 || tk.id >= n_vocab_dft) {
                            step0_host_embd = false;
                            break;
                        }
                    }
                    if (!step0_host_embd) {
                        break;
                    }
                }
                total_step0 += 1;
            }
            if (step0_host_embd && total_step0 * (size_t) n_embd > host_embd_buf.size()) {
                host_embd_buf.resize(total_step0 * (size_t) n_embd);
            }
        }

        spmd_tok_ids_buf.clear();
        spmd_h_tags_buf.clear();
        step0_taps3_buf.clear();
        bool batch_use_host_embd = step0_host_embd;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting || tier1_done[seq_id]) {
                continue;
            }

            n_drafting++;
            active_n_max = dp.n_max;
            drafting[seq_id] = 1;

            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            if (fast_step) {
                if (dp.result_q) {
                    auto & fs = fast_smpls[seq_id];
                    if (!fs.init || fs.temp != dp.temp || fs.seed != dp.seed) {
                        fs.temp     = dp.temp;
                        fs.seed     = dp.seed;
                        fs.seed_eff = (dp.seed == LLAMA_DEFAULT_SEED) ? std::random_device{}() : (dp.seed ^ 0x85ebca6bu);
                        fs.rng.seed(fs.seed_eff);
                        fs.init     = true;
                    }
                }
            } else {
                // result_q is only set when the caller wants rejection, so it also gates the retune
                if (dp.result_q) {
                    spec_retune(smpls, smpls_cfg, model_dft, seq_id, dp.temp, dp.seed, mtp_top_k_val);
                }

                // a reset reseeds the chain, which breaks probabilistic drafting
                if (!dp.result_q) {
                    common_sampler_reset(smpls[seq_id].get());
                }
            }

            // the catch-up rows of the accepted tokens run in the batch of the first draft step
            if (!merge_proc) {
                deferred_take(seq_id, dp.pos0);
            }

            auto & d = deferred_proc[seq_id];
            bool used_deferred = false;
            if (d.active) {
                const size_t row_bytes_draft = (size_t) n_embd * sizeof(float);
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                const int32_t m = (int32_t) d.tokens.size();
                if (m > 0 &&
                    d.tokens.back().pos + 1 == dp.pos0 &&
                    dft_pos_max + 1 == d.tokens.front().pos &&
                    batch.size() + m + 1 <= (int32_t) llama_n_batch(ctx_dft)) {
                    d.h_packed.resize((size_t) (m + 1) * n_embd);
                    std::memcpy(d.h_packed.data(), d.old_pending_h.data(), row_bytes_draft);
                    if (m > 1) {
                        std::memcpy(d.h_packed.data() + n_embd, d.h_rows.data(), (size_t) (m - 1) * row_bytes_draft);
                    }
                    std::memcpy(d.h_packed.data() + (size_t) m * n_embd, pending_h[seq_id].data(), row_bytes_draft);
                    if (mtp_3tap) {
                        const size_t t3_bytes = 3 * row_bytes_draft;
                        const size_t cur_off  = step0_taps3_buf.size();
                        step0_taps3_buf.resize(cur_off + (size_t) (m + 1) * 3 * (size_t) n_embd);
                        std::memcpy(step0_taps3_buf.data() + cur_off, d.old_pending_taps3.data(), t3_bytes);
                        if (m > 1) {
                            std::memcpy(step0_taps3_buf.data() + cur_off + 3 * (size_t) n_embd, d.taps3_rows.data(), (size_t) (m - 1) * t3_bytes);
                        }
                        std::memcpy(step0_taps3_buf.data() + cur_off + (size_t) m * 3 * (size_t) n_embd, pending_taps3[seq_id].data(), t3_bytes);
                    }

                    for (int32_t k = 0; k < m; ++k) {
                        int32_t idx_def = -1;
                        if (step0_host_embd) {
                            const size_t slot_k = step0_embd_slot++;
                            const bool ok_row = lookup_host_embd_row(
                                    model_dft, d.tokens[k].id, host_embd_buf.data() + slot_k * (size_t) n_embd);
                            GGML_ASSERT(ok_row);
                            idx_def = add_dft_embd_slot(slot_k, d.tokens[k].pos, seq_id, false);
                        } else {
                            idx_def = batch.add(d.tokens[k].id, d.tokens[k].pos, seq_id, false);
                        }
                        batch.set_embd_state(idx_def, { d.h_packed.data() + (size_t) k * n_embd, 1, (size_t) n_embd });
                        if (mtp_tp6) {
                            spmd_tok_ids_buf.push_back(d.tokens[k].id);
                            const common_speculative_spmd_h_tag tag = (k == 0)
                                ? d.old_pending_h_tag
                                : ((size_t) (k - 1) < d.h_row_tags.size() ? d.h_row_tags[(size_t) (k - 1)] : common_speculative_spmd_h_tag{});
                            spmd_h_tags_buf.push_back(tag);
                        }
                    }
                    int32_t idx = -1;
                    if (step0_host_embd) {
                        const size_t slot_last = step0_embd_slot++;
                        const bool ok_row = lookup_host_embd_row(
                                model_dft, dp.id_last, host_embd_buf.data() + slot_last * (size_t) n_embd);
                        GGML_ASSERT(ok_row);
                        idx = add_dft_embd_slot(slot_last, dp.pos0, seq_id, true);
                    } else {
                        idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
                    }
                    batch.set_embd_state(idx, { d.h_packed.data() + (size_t) m * n_embd, 1, (size_t) n_embd });
                    if (mtp_tp6) {
                        spmd_tok_ids_buf.push_back(dp.id_last);
                        spmd_h_tags_buf.push_back(pending_h_tag[seq_id]);
                    }
                    i_last[seq_id] = idx;
                    used_deferred = true;
                } else {
                    SPC_WRN("discarding stale deferred MTP batch for seq_id=%d (dft_pos_max=%d, def_pos0=%d, def_last=%d, dp_pos0=%d, m=%d)\n",
                            (int) seq_id, (int) dft_pos_max,
                            m > 0 ? (int) d.tokens.front().pos : -1,
                            m > 0 ? (int) d.tokens.back().pos : -1,
                            (int) dp.pos0, m);
                }
                clear_deferred(seq_id);
            }

            if (!used_deferred) {
                int32_t idx = -1;
                if (step0_host_embd) {
                    const size_t slot_last = step0_embd_slot++;
                    const bool ok_row = lookup_host_embd_row(
                            model_dft, dp.id_last, host_embd_buf.data() + slot_last * (size_t) n_embd);
                    GGML_ASSERT(ok_row);
                    idx = add_dft_embd_slot(slot_last, dp.pos0, seq_id, true);
                } else {
                    idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
                }
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
                if (mtp_3tap) {
                    const size_t cur_off = step0_taps3_buf.size();
                    step0_taps3_buf.resize(cur_off + (size_t) 3 * n_embd);
                    std::memcpy(step0_taps3_buf.data() + cur_off, pending_taps3[seq_id].data(), (size_t) 3 * n_embd * sizeof(float));
                }
                if (mtp_tp6) {
                    spmd_tok_ids_buf.push_back(dp.id_last);
                    spmd_h_tags_buf.push_back(pending_h_tag[seq_id]);
                }

                i_last[seq_id] = idx;
            }

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // the draft chain: with one sequence drafting, the rows of the steps after the first follow the row of
        // id_last, their ids and h placeholders the device fills in (llama_set_draft_chain)
        const int n_chain = chain_ok && n_drafting == 1 ? std::max(0, std::min(params.n_max, active_n_max) - 1) : 0;
        if (n_chain > 0) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }
                const auto & dp = dparams[seq_id];
                for (int k = 0; k < n_chain; ++k) {
                    const int32_t idx = batch.add(dp.id_last, dp.pos0 + 1 + k, seq_id, true);
                    batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
                }
            }
            llama_set_draft_chain(ctx_dft, n_chain);
        }


        static const float skip2_pmin = getenv("LLAMA_MTP_SKIP2_PMIN") ? strtof(getenv("LLAMA_MTP_SKIP2_PMIN"), nullptr) : 0.0f;
        static const float mtp_p_cum = []() -> float {
            const char * env = getenv("LLAMA_MTP_P_CUM");
            if (env == nullptr || env[0] == '\0') {
                return 0.0f;
            }
            const float v = strtof(env, nullptr);
            return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
        }();

        if (mtp_p_cum > 0.0f) {
            cum_p_buf.assign(n_seq, 1.0);
        }
        auto & cum_p = cum_p_buf;
        const int32_t min_floor = std::min(params.n_max, std::max(params.n_min, 1));
        auto is_mtp_bucket = [&](int32_t len) -> bool {
            return len == 1 || len == 3 || len == 5 || len == 7 || len == params.n_max;
        };

        int i = 0;
        llama_token step1_tok           = LLAMA_TOKEN_NULL;
        bool        step1_use_host_embd = false;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        if (spmd_dft_active() && g_spmd_dft_hooks.mem_seq_rm) {
                            g_spmd_dft_hooks.mem_seq_rm(seq_id, dparams[seq_id].pos0, -1);
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            const int64_t t_d0 = timing ? ggml_time_us() : 0;
            if (mtp_prof && i == 0) {
                call_tok0 = (uint64_t) batch.size();
            }
            const int64_t t_proc0 = mtp_prof ? ggml_time_us() : 0;
            bool spmd_ok = true;
            if (spmd_dft_active()) {
                if (i >= 1 && batch.size() == 1 && dft_dev_h_chain &&
                    batch.tokens[0].state_row >= 0 && !chain_heads && !is_mem_shared &&
                    step1_tok != LLAMA_TOKEN_NULL && g_spmd_dft_hooks.step1) {
                    spmd_ok = g_spmd_dft_hooks.step1(
                        step1_tok, batch.tokens[0].pos[0], batch.tokens[0].seq_id,
                        batch.tokens[0].state_row, active_tp_topk, step1_use_host_embd);
                } else if (g_spmd_dft_hooks.process) {
                    spmd_ok = g_spmd_dft_hooks.process(
                        ctx_dft, batch,
                        (batch_use_host_embd && spmd_tok_ids_buf.size() == (size_t) batch.size())
                            ? spmd_tok_ids_buf.data() : nullptr,
                        spmd_h_tags_buf.size() == (size_t) batch.size()
                            ? spmd_h_tags_buf.data() : nullptr,
                        active_tp_topk, 0,
                        (i == 0 && mtp_3tap && batch.size() > 0) ? step0_taps3_buf.data() : nullptr);
                }
            }
            if (i == 0 && mtp_3tap && batch.size() > 0) {
                llama_set_hc_input(ctx_dft, step0_taps3_buf.data(), 0, batch.size());
            }
            int ret = spmd_ok ? llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) : -1;
            if (timing) { t_phase_us[4] += ggml_time_us() - t_d0; }
            if (i == 0 && mtp_3tap) {
                llama_set_hc_input(ctx_dft, nullptr, 0, 0);
                step0_taps3_buf.clear();
            }
            if (mtp_prof) {
                const int64_t dt = ggml_time_us() - t_proc0;
                call_steps++;
                if (i == 0) {
                    call_step0_proc_us += dt;
                } else {
                    call_step1p_proc_us += dt;
                }
            }
            if (ret != 0) {
                if (i > 0 && ret == 2) {
                    // declined by launch-ahead disallow_graph_alloc fence: return the tokens drafted so far
                    SPC_DBG("llama_process[%d] declined while target window is gated (ret=%d)\n", i, ret);
                } else {
                    SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                }
                break;
            }
            n_draft_step += 1 + n_chain;
            if (i == 0 && launch_hook) {
                bool can_ahead = true;
                if (n_chain == 0 && std::min(params.n_max, active_n_max) > 1 && !chain_heads) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (drafting[seq_id] && !llama_has_warm_draft_slot(ctx_dft, seq_id, dparams[seq_id].pos0 + 1)) {
                            can_ahead = false;
                            break;
                        }
                    }
                }
                if (can_ahead) {
                    // the first step computes: the caller's own launch goes here (its host side runs alongside)
                    launch_hook();
                }
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();
            spmd_tok_ids_buf.clear();
            spmd_h_tags_buf.clear();
            batch_use_host_embd = true;
            step1_tok           = LLAMA_TOKEN_NULL;
            step1_use_host_embd = false;

            size_t next_embd_slot = 0;

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();
                auto & dp   = dparams.at(seq_id);

              // the rows of this step: one, or with the draft chain the row of id_last and its chain rows after it
              for (int k = 0; k <= n_chain && drafting[seq_id]; ++k) {
                const int32_t i_row = i_last[seq_id] + k;
                const int64_t t_sync0 = mtp_prof ? ggml_time_us() : 0;

                llama_token_data fast_cands[64];
                const llama_token_data * cur_p_data = nullptr;
                size_t                   cur_p_size = 0;
                llama_token              id_sampled = LLAMA_TOKEN_NULL;
                llama_token              id_sampled_short = LLAMA_TOKEN_NULL;
                float                    p_step_fast = 0.0f;
                bool                     used_fast_smpl = false;
                const float *            h_row = nullptr;

                if (fast_step) {
                    llama_synchronize(ctx_dft);
                    const int32_t       row_idx  = i_row;
                    const llama_token   b_tok    = llama_get_sampled_token_ith(ctx_dft, row_idx);
                    const float *       b_probs  = llama_get_sampled_probs_ith(ctx_dft, row_idx);
                    const float *       b_logits = llama_get_sampled_logits_ith(ctx_dft, row_idx);
                    const llama_token * b_ids    = llama_get_sampled_candidates_ith(ctx_dft, row_idx);
                    const uint32_t      b_cnt    = llama_get_sampled_logits_count_ith(ctx_dft, row_idx);

                    if (b_tok == LLAMA_TOKEN_NULL && b_probs == nullptr &&
                        b_logits != nullptr && b_ids != nullptr &&
                        b_cnt > 0 && b_cnt <= 64) {
                        bool all_finite = true;
                        for (uint32_t j = 0; j < b_cnt; ++j) {
                            if (std::isnan(b_logits[j])) {
                                all_finite = false;
                                break;
                            }
                            fast_cands[j] = { b_ids[j], b_logits[j], 0.0f };
                        }
                        if (all_finite) {
                            std::sort(fast_cands, fast_cands + b_cnt, [](const llama_token_data & a, const llama_token_data & b) {
                                return a.logit > b.logit;
                            });
                            if (!std::isfinite(fast_cands[0].logit)) {
                                all_finite = false;
                            }
                        }
                        if (all_finite) {
                            const uint32_t k = std::min<uint32_t>(b_cnt, (uint32_t) mtp_top_k_val);

                            size_t sel_idx = 0;
                            if (dp.result_q) {
                                const float temp = dp.temp;
                                if (temp <= 0.0f) {
                                    for (uint32_t j = 1; j < k; ++j) {
                                        fast_cands[j].logit = -INFINITY;
                                        fast_cands[j].p     = 0.0f;
                                    }
                                    fast_cands[0].p = 1.0f;
                                    std::uniform_real_distribution<double> dist(0.0, 1.0);
                                    (void) dist(fast_smpls[seq_id].rng);
                                    sel_idx = 0;
                                } else {
                                    if (temp != 1.0f) {
                                        for (uint32_t j = 0; j < k; ++j) {
                                            fast_cands[j].logit /= temp;
                                        }
                                    }
                                    if (k == 1) {
                                        std::uniform_real_distribution<double> dist(0.0, 1.0);
                                        (void) dist(fast_smpls[seq_id].rng);
                                        fast_cands[0].p = 1.0f;
                                        sel_idx = 0;
                                    } else {
                                        const float max_l = fast_cands[0].logit;
                                        double sum_cum = 0.0;
                                        for (uint32_t j = 0; j < k; ++j) {
                                            const float p = expf(fast_cands[j].logit - max_l);
                                            fast_cands[j].p = p;
                                            sum_cum += (double) p;
                                        }
                                        std::uniform_real_distribution<double> dist(0.0, 1.0);
                                        const double rnd     = dist(fast_smpls[seq_id].rng);
                                        const double sum_tgt = sum_cum * rnd;
                                        double sum_run = 0.0;
                                        bool   found   = false;
                                        for (uint32_t j = 0; j < k; ++j) {
                                            if (!found) {
                                                sum_run += (double) fast_cands[j].p;
                                                if (sum_run >= sum_tgt) {
                                                    sel_idx = j;
                                                    found   = true;
                                                }
                                            }
                                            fast_cands[j].p = (float) ((double) fast_cands[j].p / sum_cum);
                                        }
                                    }
                                }
                                id_sampled_short = fast_cands[sel_idx].id;
                                p_step_fast      = fast_cands[sel_idx].p;
                            } else {
                                const float max_l = fast_cands[0].logit;
                                double sum_cum = 0.0;
                                for (uint32_t j = 0; j < k; ++j) {
                                    const float p = expf(fast_cands[j].logit - max_l);
                                    fast_cands[j].p = p;
                                    sum_cum += (double) p;
                                }
                                for (uint32_t j = 0; j < k; ++j) {
                                    fast_cands[j].p = (float) ((double) fast_cands[j].p / sum_cum);
                                }
                                id_sampled_short = fast_cands[0].id;
                                p_step_fast      = fast_cands[0].p;
                            }

                            cur_p_data     = fast_cands;
                            cur_p_size     = k;
                            used_fast_smpl = true;
                        }
                    }
                    if (!used_fast_smpl) {
                        static bool logged_fb = false;
                        if (!logged_fb) {
                            logged_fb = true;
                            int32_t bad_j = -1;
                            float   bad_l = 0.0f;
                            float   l0 = 0.0f, l1 = 0.0f;
                            int32_t id0 = -1, id1 = -1;
                            if (b_logits != nullptr && b_ids != nullptr && b_cnt > 0) {
                                l0  = b_logits[0];
                                id0 = (int32_t) b_ids[0];
                                if (b_cnt > 1) {
                                    l1  = b_logits[1];
                                    id1 = (int32_t) b_ids[1];
                                }
                                for (uint32_t j = 0; j < b_cnt; ++j) {
                                    if (!std::isfinite(b_logits[j])) {
                                        bad_j = (int32_t) j;
                                        bad_l = b_logits[j];
                                        break;
                                    }
                                }
                            }
                            SPC_WRN("MTP fast_step fallback: i_row=%d b_tok=%d has_probs=%d has_logits=%d has_ids=%d b_cnt=%u l0=%.4g l1=%.4g id0=%d id1=%d bad_j=%d bad_l=%.4g\n",
                                    (int) i_row, (int) b_tok, b_probs != nullptr ? 1 : 0,
                                    b_logits != nullptr ? 1 : 0, b_ids != nullptr ? 1 : 0, b_cnt,
                                    l0, l1, id0, id1, bad_j, bad_l);
                        }
                    }
                }

                if (!used_fast_smpl) {
                    if (fast_step) {
                        if (dp.result_q) {
                            spec_retune(smpls, smpls_cfg, model_dft, seq_id, dp.temp, dp.seed, mtp_top_k_val);
                            smpl = smpls[seq_id].get();
                        } else {
                            common_sampler_reset(smpl);
                        }
                    }
                    const int64_t t_s0 = timing ? ggml_time_us() : 0;
                    id_sampled = common_sampler_sample(smpl, ctx_dft, i_row, true);
                    id_sampled_short = id_sampled;
                    const int64_t t_s1 = timing ? ggml_time_us() : 0;
                    if (timing) {
                        t_phase_us[5] += t_s1 - t_s0;
                        t_phase_us[6] += ggml_time_us() - t_s1;
                    }
                    auto * cur_p = common_sampler_get_candidates(smpl, true);
                    if (d2t != nullptr) {
                        if (!(id_sampled >= 0 && id_sampled < n_vocab_draft)) {
                            SPC_ERR("draft step %d: sampled id %d outside the draft vocabulary of %d (row %d)\n", i + k, (int) id_sampled, (int) n_vocab_draft, (int) i_row);
                        }
                        GGML_ASSERT(id_sampled >= 0 && id_sampled < n_vocab_draft);
                        id_sampled = (llama_token) d2t[id_sampled];
                        for (size_t c = 0; c < cur_p->size; ++c) {
                            if (cur_p->data[c].id >= 0 && cur_p->data[c].id < n_vocab_draft) {
                                cur_p->data[c].id = (llama_token) d2t[cur_p->data[c].id];
                            }
                        }
                    }
                    cur_p_data = cur_p->data;
                    cur_p_size = cur_p->size;
                } else {
                    id_sampled = id_sampled_short;
                    if (d2t != nullptr) {
                        GGML_ASSERT(id_sampled >= 0 && id_sampled < n_vocab_draft);
                        id_sampled = (llama_token) d2t[id_sampled];
                        for (size_t c = 0; c < cur_p_size; ++c) {
                            if (fast_cands[c].id >= 0 && fast_cands[c].id < n_vocab_draft) {
                                fast_cands[c].id = (llama_token) d2t[fast_cands[c].id];
                            }
                        }
                    }
                }
                h_row = (dft_dev_h_chain || n_chain > 0) ? nullptr : llama_get_embeddings_nextn_ith(ctx_dft, i_row);

                if (mtp_prof) {
                    const int64_t dt = ggml_time_us() - t_sync0;
                    if (i == 0) {
                        call_step0_sync_us += dt;
                    } else {
                        call_step1p_sync_us += dt;
                    }
                }

                for (int c = 0; c < std::min(3, (int) cur_p_size); ++c) {
                    const llama_token dbg_id = (shortlist_remap && cur_p_data[c].id >= 0 && (size_t) cur_p_data[c].id < shortlist.size())
                        ? shortlist[cur_p_data[c].id]
                        : cur_p_data[c].id;
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, c, i + k, dbg_id, cur_p_data[c].p,
                            common_token_to_piece(ctx_dft, dbg_id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id_short = dp.result_q ? id_sampled_short : cur_p_data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p_data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                if (shortlist_remap && (id_short < 0 || (size_t) id_short >= shortlist.size())) {
                    SPC_ERR("shortlist index %d out of bounds [0, %zu) for seq_id=%d; stopping draft\n",
                            (int) id_short, shortlist.size(), (int) seq_id);
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                float p_step = 0.0f;
                if (mtp_p_cum > 0.0f || (i == 0 && skip2_pmin > 0.0f)) {
                    if (used_fast_smpl) {
                        p_step = p_step_fast;
                    } else {
                        p_step = cur_p_data[0].p;
                        if (dp.result_q && id_short != cur_p_data[0].id) {
                            for (size_t k = 0; k < cur_p_size; ++k) {
                                if (cur_p_data[k].id == id_short) {
                                    p_step = cur_p_data[k].p;
                                    break;
                                }
                            }
                        }
                    }
                }

                if (mtp_p_cum > 0.0f) {
                    cum_p[seq_id] *= (double) p_step;
                    const int32_t cur_len = (int32_t) dp.result->size();
                    if (cur_len >= min_floor && cum_p[seq_id] < (double) mtp_p_cum &&
                        (!mtp_len_buckets || is_mtp_bucket(cur_len))) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                // Keep ctx_dft's sampler in shortlist index space [0, K), then remap outward.
                if (!used_fast_smpl) {
                    common_sampler_accept(smpl, id_short, true);
                }
                const llama_token id = shortlist_remap ? shortlist[id_short] : id_short;

                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    if (shortlist_remap) {
                        bool all_valid = true;
                        dp.result_q->emplace_back();
                        auto & q_remapped = dp.result_q->back();
                        q_remapped.resize(cur_p_size);
                        for (size_t k = 0; k < cur_p_size; ++k) {
                            const llama_token cid = cur_p_data[k].id;
                            if (cid < 0 || (size_t) cid >= shortlist.size()) {
                                SPC_ERR("shortlist candidate index %d out of bounds [0, %zu) for seq_id=%d\n",
                                        (int) cid, shortlist.size(), (int) seq_id);
                                all_valid = false;
                                break;
                            }
                            q_remapped[k] = { shortlist[cid], cur_p_data[k].logit, cur_p_data[k].p };
                        }
                        if (!all_valid) {
                            dp.result_q->pop_back();
                            result.pop_back();
                            drafting[seq_id] = false;
                            n_drafting--;
                            continue;
                        }
                    } else {
                        dp.result_q->emplace_back(cur_p_data, cur_p_data + cur_p_size);
                    }
                }

                // Tier 2 (MTP-Guided Short Match): after step0 produces d0, require a full
                // ctx_copy_t2_ngram-gram match (default 4: (prompt[N-2], prompt[N-1], id_last, d0))
                // and cap total draft length at ctx_copy_t2_max_draft (default 3 -> verify T=4)
                // to skip ctx_dft step1..step4 without paying T=8 verify cost. Delta q=1.0 preserves
                // exact lossless verification.
                if (i == 0 && ctx_copy && ctx_copy_t2_ngram > 0 && ctx_copy_t2_max_draft >= 2 &&
                    dp.prompt != nullptr && seq_id < (llama_seq_id) ctx_copy_seq.size() && (int) result.size() == 1) {
                    int32_t eff_t2_max = ctx_copy_t2_max_draft;
                    if (dp.n_max > 0) {
                        eff_t2_max = std::min(eff_t2_max, dp.n_max);
                    }
                    if (ctx_tgt_rs_cap > 0) {
                        eff_t2_max = std::min(eff_t2_max, ctx_tgt_rs_cap);
                    }
                    const int32_t max_ext = eff_t2_max - 1;
                    const int32_t min_ext = mtp_len_buckets ? 2 : 1;
                    llama_token t2_toks[8];
                    const int32_t n_ext = ctx_copy_seq[seq_id].match_tier2(
                            *dp.prompt, dp.id_last, id, ctx_copy_t2_ngram, max_ext, min_ext,
                            mtp_len_buckets, n_vocab_tgt_cached, t2_toks);
                    if (n_ext >= min_ext) {
                        for (int32_t j = 0; j < n_ext; ++j) {
                            result.push_back(t2_toks[j]);
                            if (dp.result_q) {
                                dp.result_q->push_back({ { t2_toks[j], 0.0f, 1.0f } });
                            }
                        }
                        ctx_copy_seq[seq_id].last_tier = 2;
                        ctx_copy_seq[seq_id].last_prop = (uint32_t) n_ext;
                        copy_stats.calls++;
                        copy_stats.t2_hits++;
                        copy_stats.t2_ext_prop += (uint64_t) n_ext;
                        copy_stats.t2_tot_prop += (uint64_t) (1 + n_ext);
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                if (params.n_max <= (int) result.size() || (n_chain > 0 && k == n_chain)) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (n_chain > 0) {
                    // the next rows of the chain are computed
                    continue;
                }

                if (mtp_p_cum > 0.0f) {
                    const int32_t cur_len = (int32_t) result.size();
                    if (cur_len >= min_floor && cum_p[seq_id] < (double) mtp_p_cum &&
                        (!mtp_len_buckets || is_mtp_bucket(cur_len))) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                if (i == 0 && skip2_pmin > 0.0f && p_step < skip2_pmin) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        int32_t idx = -1;
                        if (host_embd_lookup && next_embd_slot * (size_t) n_embd + (size_t) n_embd <= host_embd_buf.size()) {
                            const size_t slot_t = next_embd_slot++;
                            const bool ok_row = lookup_host_embd_row(
                                    model_dft, tok, host_embd_buf.data() + slot_t * (size_t) n_embd);
                            GGML_ASSERT(ok_row);
                            idx = add_dft_embd_slot(slot_t, dp.pos0 + t, seq_id, t == n_rows - 1);
                            if (mtp_tp6) {
                                spmd_tok_ids_buf.push_back(tok);
                            }
                        } else {
                            idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                            batch_use_host_embd = false;
                            if (mtp_tp6) {
                                spmd_tok_ids_buf.push_back(LLAMA_TOKEN_NULL);
                            }
                        }
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    batch_use_host_embd = false;
                    i_last[seq_id] = idx;
                } else {
                    const int32_t prev_row = i_last[seq_id];
                    int32_t idx = -1;
                    bool used_host = false;
                    if (host_embd_lookup && next_embd_slot * (size_t) n_embd + (size_t) n_embd <= host_embd_buf.size()) {
                        const size_t slot_n = next_embd_slot++;
                        const bool ok_row = lookup_host_embd_row(
                                model_dft, id, host_embd_buf.data() + slot_n * (size_t) n_embd);
                        GGML_ASSERT(ok_row);
                        idx = add_dft_embd_slot(slot_n, dp.pos0 + i + 1, seq_id, true);
                        used_host = true;
                    } else {
                        idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                        batch_use_host_embd = false;
                    }
                    if (mtp_tp6) {
                        step1_tok           = id;
                        step1_use_host_embd = used_host;
                        spmd_tok_ids_buf.push_back(used_host ? id : LLAMA_TOKEN_NULL);
                    }
                    if (dft_dev_h_chain) {
                        batch.set_embd_state_row(idx, prev_row);
                    } else {
                        batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    }
                    i_last[seq_id] = idx;
                }
              }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (ctx_copy && !tier1_done[seq_id] && seq_id < (llama_seq_id) ctx_copy_seq.size() &&
                ctx_copy_seq[seq_id].last_tier == 0) {
                copy_stats.calls++;
                copy_stats.t3_mtp++;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }

            if (tree_probe && seq_id >= 0 && seq_id < (llama_seq_id) probe.size()) {
                auto & p = probe[seq_id];
                size_t m = dp.result->size();
                if (dp.n_max > 0 && m > (size_t) dp.n_max) {
                    m = (size_t) dp.n_max;
                }
                if (m > 0) {
                    p.has_last  = true;
                    p.last_pos0 = dp.pos0;
                    p.last_m    = m;
                    if (dp.result_q && !dp.result_q->empty()) {
                        const size_t qn = std::min(m, dp.result_q->size());
                        p.last_result_q.assign(dp.result_q->begin(), dp.result_q->begin() + qn);
                        for (size_t k = 0; k < qn && k < 8; ++k) {
                            double qsum = 0.0;
                            for (const auto & td : p.last_result_q[k]) {
                                qsum += td.p;
                            }
                            p.sum_q_mass[k] += qsum;
                            p.cnt_q[k]++;
                        }
                    }
                }
            }
        }

        if (mtp_prof && (call_steps > 0 || any_tier1_hit)) {
            const int64_t tot_us = ggml_time_us() - t_draft0;
            mtp_prof_state.calls++;
            mtp_prof_state.sum_step0_proc_us  += call_step0_proc_us;
            mtp_prof_state.sum_step0_sync_us  += call_step0_sync_us;
            mtp_prof_state.sum_step1p_proc_us += call_step1p_proc_us;
            mtp_prof_state.sum_step1p_sync_us += call_step1p_sync_us;
            mtp_prof_state.sum_tot_us         += tot_us;
            mtp_prof_state.sum_steps          += call_steps;
            mtp_prof_state.sum_tok0           += call_tok0;
            if (mtp_prof_state.calls % 100 == 0) {
                const double inv_n          = 1.0 / (double) mtp_prof_state.calls;
                const double step0_proc_ms  = (double) mtp_prof_state.sum_step0_proc_us  * inv_n / 1000.0;
                const double step0_sync_ms  = (double) mtp_prof_state.sum_step0_sync_us  * inv_n / 1000.0;
                const double step1p_proc_ms = (double) mtp_prof_state.sum_step1p_proc_us * inv_n / 1000.0;
                const double step1p_sync_ms = (double) mtp_prof_state.sum_step1p_sync_us * inv_n / 1000.0;
                const double tot_ms         = (double) mtp_prof_state.sum_tot_us         * inv_n / 1000.0;
                const double book_ms        = tot_ms - (step0_proc_ms + step0_sync_ms + step1p_proc_ms + step1p_sync_ms);
                const double mean_steps     = (double) mtp_prof_state.sum_steps          * inv_n;
                const double mean_tok0      = (double) mtp_prof_state.sum_tok0           * inv_n;
                SPC_INF("[MTP_PROF] calls=%" PRIu64
                        " step0_proc_ms=%.3f step0_sync_ms=%.3f step1p_proc_ms=%.3f step1p_sync_ms=%.3f"
                        " book_ms=%.3f tot_ms=%.3f mean_steps=%.2f mean_tok0=%.2f\n",
                        mtp_prof_state.calls,
                        step0_proc_ms, step0_sync_ms, step1p_proc_ms, step1p_sync_ms,
                        book_ms, tot_ms, mean_steps, mean_tok0);
                if (ctx_copy && copy_stats.calls > copy_stats.last_printed_calls) {
                    print_copy_stats();
                }
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        // the catch-up rows of the rejected draft tokens
        if (deferred_first[seq_id] >= 0) {
            deferred_drop(seq_id, deferred_first[seq_id] + n_accepted + 1);
        }

        if (tree_probe && !is_other && seq_id < (llama_seq_id) probe.size()) {
            auto & p = probe[seq_id];
            if (p.has_last && p.last_m > 0) {
                p.cycles++;
                p.sum_emit += p.last_m;
                const size_t lim_att = std::min<size_t>(p.last_m, 8);
                const size_t lim_acc = std::min<size_t>(std::min<size_t>(n_accepted, p.last_m), 8);
                for (size_t k = 0; k < lim_att; ++k) {
                    p.att[k]++;
                }
                for (size_t k = 0; k < lim_acc; ++k) {
                    p.acc[k]++;
                }
                if (n_accepted < p.last_m && n_accepted < p.last_result_q.size()) {
                    p.has_pending_rej  = true;
                    p.expected_rej_pos = p.last_pos0 + 1 + (llama_pos) n_accepted;
                    p.pending_rej_q    = std::move(p.last_result_q[n_accepted]);
                } else {
                    p.has_pending_rej = false;
                    p.pending_rej_q.clear();
                }
                p.has_last = false;
                p.last_m   = 0;
                p.last_result_q.clear();
                if (p.cycles % 100 == 0) {
                    print_tree_probe(p);
                }
            }
        }

        if (ctx_copy && !is_other && seq_id < (llama_seq_id) ctx_copy_seq.size()) {
            auto & cc = ctx_copy_seq[seq_id];
            if (cc.last_tier == 1) {
                copy_stats.t1_acc += std::min<uint64_t>(n_accepted, cc.last_prop);
            } else if (cc.last_tier == 2) {
                const uint64_t tot_acc = std::min<uint64_t>(n_accepted, (uint64_t) 1 + cc.last_prop);
                const uint64_t ext_acc = n_accepted > 1 ? std::min<uint64_t>((uint64_t) (n_accepted - 1), cc.last_prop) : 0;
                copy_stats.t2_tot_acc += tot_acc;
                copy_stats.t2_ext_acc += ext_acc;
            }
            cc.last_tier = 0;
            cc.last_prop = 0;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        auto & d = deferred_proc[seq_id];
        if (d.active) {
            const int32_t n_rows = d.n_rows_orig;
            if (n_rows <= 0) {
                return;
            }
            const int32_t i_h    = std::min<int32_t>(n_accepted, n_rows - 1);
            const int32_t keep_m = d.n_committed + i_h + 1;
            if ((size_t) keep_m <= d.tokens.size()) {
                d.tokens.resize((size_t) keep_m);
            }
            if ((size_t) keep_m <= d.h_row_tags.size()) {
                d.h_row_tags.resize((size_t) keep_m);
            }
            if ((size_t) keep_m * (size_t) n_embd <= d.h_rows.size()) {
                d.h_rows.resize((size_t) keep_m * (size_t) n_embd);
            }
            if (mtp_3tap && (size_t) keep_m * 3 * (size_t) n_embd <= d.taps3_rows.size()) {
                d.taps3_rows.resize((size_t) keep_m * 3 * (size_t) n_embd);
                std::memcpy(pending_taps3[seq_id].data(), d.taps3_rows.data() + (size_t) (keep_m - 1) * 3 * (size_t) n_embd, 3 * row_bytes);
            }
            d.n_committed = keep_m;
            d.n_rows_orig = 0;
            d.accepted    = true;
            std::memcpy(pending_h[seq_id].data(), d.h_rows.data() + (size_t) (keep_m - 1) * n_embd, row_bytes);
            pending_h_tag[seq_id] = (keep_m > 0 && (size_t) (keep_m - 1) < d.h_row_tags.size())
                ? d.h_row_tags[(size_t) (keep_m - 1)]
                : common_speculative_spmd_h_tag{};
            if (tree_sim && !is_other && seq_id == 0 && !is_mem_shared && !chain_heads) {
                append_sim_trace(d.tokens, d.old_pending_h.data(), d.h_rows.data(), keep_m);
            }
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (tree_sim && !is_other && seq_id == 0 && !is_mem_shared && !chain_heads && sim_pending.active) {
            append_sim_trace(sim_pending.tokens, sim_pending.old_pending_h.data(), sim_pending.h_rows.data(), i_h + 1);
            sim_pending.clear();
        }
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            pending_h_tag[seq_id] = {};
            return;
        }
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
        if (mtp_3tap && (size_t) (i_h + 1) * 3 * (size_t) n_embd <= verify_taps3[seq_id].size()) {
            std::memcpy(pending_taps3[seq_id].data(), verify_taps3[seq_id].data() + (size_t) i_h * 3 * (size_t) n_embd, 3 * row_bytes);
        }
        pending_h_tag[seq_id] = (verify_h_tag[seq_id].tgt_gen > 0)
            ? common_speculative_spmd_h_tag{ verify_h_tag[seq_id].tgt_gen, verify_h_tag[seq_id].tgt_row + i_h, 0 }
            : common_speculative_spmd_h_tag{};
    }

    // The per-sequence state that the draft context's memory does not hold: the embedding of the next first row and
    // the deferred catch-up rows (their tokens, positions and embeddings). The server saves it with a prompt (the
    // host prompt cache) and with a context checkpoint, and restores it when it restores the contexts; the rows of
    // another prompt must not survive a restore: they would be decoded in front of the restored sequence at
    // positions the draft memory already holds (the position check of the batch then fails: "X < Y").
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || n_embd <= 0) {
            return false;
        }
        int32_t n_rows = 0;
        for (const deferred_row & r : deferred) {
            n_rows += r.seq_id == seq_id;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (mtp_3tap) {
            data.resize(4 * row_bytes);
            std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
            std::memcpy(data.data() + row_bytes, pending_taps3[seq_id].data(), 3 * row_bytes);
            return true;
        }
        data.resize(sizeof(int32_t) + sizeof(llama_pos) + row_bytes + (size_t) n_rows * (sizeof(llama_token) + sizeof(llama_pos) + row_bytes));
        uint8_t * p = data.data();
        std::memcpy(p, &n_rows,                 sizeof(int32_t));   p += sizeof(int32_t);
        std::memcpy(p, &deferred_first[seq_id], sizeof(llama_pos)); p += sizeof(llama_pos);
        std::memcpy(p, pending_h[seq_id].data(), row_bytes);        p += row_bytes;
        for (size_t i = 0; i < deferred.size(); ++i) {
            const deferred_row & r = deferred[i];
            if (r.seq_id != seq_id) {
                continue;
            }
            std::memcpy(p, &r.id,  sizeof(llama_token)); p += sizeof(llama_token);
            std::memcpy(p, &r.pos, sizeof(llama_pos));   p += sizeof(llama_pos);
            std::memcpy(p, deferred_h.data() + i * n_embd, row_bytes); p += row_bytes;
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || n_embd <= 0) {
            return;
        }
        // whatever the previous prompt left for this sequence is stale now
        deferred_drop(seq_id, std::numeric_limits<llama_pos>::min());
        deferred_first[seq_id] = -1;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (mtp_3tap) {
            if (data.size() != 4 * row_bytes) {
                return;
            }
            clear_deferred(seq_id);
            pending_h_tag[seq_id] = {};
            verify_h_tag[seq_id]  = {};
            if (ctx_copy && seq_id < (llama_seq_id) ctx_copy_seq.size()) {
                ctx_copy_seq[seq_id].indexed_len = 0;
                ctx_copy_seq[seq_id].last_tier   = 0;
                ctx_copy_seq[seq_id].last_prop   = 0;
            }
            std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
            std::memcpy(pending_taps3[seq_id].data(), data.data() + row_bytes, 3 * row_bytes);
            return;
        }
        if (data.size() < sizeof(int32_t) + sizeof(llama_pos) + row_bytes) {
            return;
        }
        const uint8_t * p = data.data();
        int32_t n_rows = 0;
        std::memcpy(&n_rows,                 p, sizeof(int32_t));   p += sizeof(int32_t);
        std::memcpy(&deferred_first[seq_id], p, sizeof(llama_pos)); p += sizeof(llama_pos);
        std::memcpy(pending_h[seq_id].data(), p, row_bytes);        p += row_bytes;
        if (data.size() != sizeof(int32_t) + sizeof(llama_pos) + row_bytes + (size_t) n_rows * (sizeof(llama_token) + sizeof(llama_pos) + row_bytes)) {
            deferred_first[seq_id] = -1;
            return;
        }
        for (int32_t i = 0; i < n_rows; ++i) {
            deferred_row r;
            r.seq_id = seq_id;
            std::memcpy(&r.id,  p, sizeof(llama_token)); p += sizeof(llama_token);
            std::memcpy(&r.pos, p, sizeof(llama_pos));   p += sizeof(llama_pos);
            deferred.push_back(r);
            deferred_h.insert(deferred_h.end(), (const float *) p, (const float *) p + n_embd); p += row_bytes;
        }
        pending_h_tag[seq_id] = {};
        verify_h_tag[seq_id]  = {};
        if (ctx_copy && seq_id < (llama_seq_id) ctx_copy_seq.size()) {
            ctx_copy_seq[seq_id].indexed_len = 0;
            ctx_copy_seq[seq_id].last_tier   = 0;
            ctx_copy_seq[seq_id].last_prop   = 0;
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        static const bool ngram_len_buckets = []() -> bool {
            const char * env = getenv("LLAMA_NGRAM_LEN_BUCKETS");
            return env != nullptr && atoi(env) != 0;
        }();
        if (ngram_len_buckets && !result.empty()) {
            const size_t sz = result.size();
            size_t bucket = 0;
            for (const size_t b : { size_t(1), size_t(3), size_t(5), size_t(7) }) {
                if (b <= sz) {
                    bucket = b;
                }
            }
            if (bucket < sz) {
                result.resize(bucket);
            }
        }

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// WP10: the catch-up thread of a speculative context (common_speculative_process_async). One job = one prompt batch
// of the target: its tokens and a pointer to the target's nextn rows of that batch. The thread spins for a while
// after a job before it blocks (a thread woken from a condition variable runs slower for milliseconds on this box;
// the jobs of a prompt come every target batch), the caller's waits spin too (the main thread spins on the GPU
// anyway).
struct common_speculative_catchup {
    struct job {
        int64_t seq;
        std::vector<common_batch::token> tokens;
        int32_t n_pos;
        const float * h;
    };

    llama_context * ctx_dft = nullptr;

    std::thread              thread;
    std::mutex               m;
    std::condition_variable  cv;
    std::deque<job>          q;
    std::atomic<int64_t>     n_submitted { 0 };  // the next job number
    std::atomic<int64_t>     n_done      { -1 }; // every job up to this number is done (its draft context synchronized)
    std::atomic<bool>        failed      { false };
    std::atomic<bool>        stop        { false };
    int64_t                  spin_us     = 50000;
    // statistics
    int64_t n_jobs = 0, t_run_us = 0, t_wait_us = 0; // t_wait_us: the caller's waits (on the caller's thread)
    int64_t n_waits = 0;
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    std::unique_ptr<common_speculative_catchup> catchup;

    // Opt-in per-sequence windowed adaptive speculative gate (auto-reprobe after skip window).
    // Disabled by default when LLAMA_SPEC_ADAPTIVE_WINDOW is unset or 0.
    struct adaptive_gate_seq {
        uint32_t win_steps     = 0;
        uint32_t win_proposed  = 0;
        uint32_t win_accepted  = 0;
        uint32_t skip_rem      = 0;
        uint32_t last_proposed = 0;
    };
    uint32_t adaptive_window  = 0;
    float    adaptive_min_acc = 0.15f;
    uint32_t adaptive_reprobe = 16;
    std::vector<adaptive_gate_seq> adaptive_gates;
};

static void common_speculative_catchup_run(common_speculative * spec, common_speculative_catchup::job & j) {
    common_batch batch;
    batch.tokens = std::move(j.tokens);
    batch.n_pos  = j.n_pos;
    bool ok = true;
    for (auto & impl : spec->impls) {
        impl->h_tgt_rows = j.h;
        ok = ok && impl->process(batch);
        impl->h_tgt_rows = nullptr;
    }
    // the draft context's input copies of the rows must be complete before the caller writes them again
    if (spec->catchup->ctx_dft != nullptr) {
        llama_synchronize(spec->catchup->ctx_dft);
    }
    if (!ok) {
        spec->catchup->failed.store(true, std::memory_order_release);
    }
}

static void common_speculative_catchup_thread(common_speculative * spec) {
    auto & c = *spec->catchup;
    int64_t seq_next = 0;
    while (!c.stop.load(std::memory_order_acquire)) {
        // spin for a job
        const int64_t t0 = ggml_time_us();
        bool have = false;
        while (!c.stop.load(std::memory_order_acquire)) {
            if (c.n_submitted.load(std::memory_order_acquire) > seq_next) {
                have = true;
                break;
            }
            if (ggml_time_us() - t0 > c.spin_us) {
                break;
            }
            std::this_thread::yield();
        }
        if (!have) {
            std::unique_lock<std::mutex> lk(c.m);
            c.cv.wait(lk, [&]() { return c.stop.load(std::memory_order_acquire) || c.n_submitted.load(std::memory_order_acquire) > seq_next; });
            if (c.stop.load(std::memory_order_acquire)) {
                break;
            }
        }
        common_speculative_catchup::job j;
        {
            std::lock_guard<std::mutex> lk(c.m);
            GGML_ASSERT(!c.q.empty());
            j = std::move(c.q.front());
            c.q.pop_front();
        }
        GGML_ASSERT(j.seq == seq_next);
        const int64_t t1 = ggml_time_us();
        if (!c.failed.load(std::memory_order_acquire)) {
            common_speculative_catchup_run(spec, j);
        }
        c.t_run_us += ggml_time_us() - t1;
        c.n_jobs++;
        c.n_done.store(j.seq, std::memory_order_release);
        seq_next++;
    }
}

static void common_speculative_catchup_init(common_speculative * spec, llama_context * ctx_dft) {
    const char * env = getenv("LLAMA_SPEC_CATCHUP_ASYNC");
    const bool k3_spmd = getenv("GGML_CUDA_K3_RANK") != nullptr;
    const bool enabled = env != nullptr ? (atoi(env) != 0) : !k3_spmd;
    if (ctx_dft == nullptr || !enabled) {
        return;
    }
    for (const auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
            return; // only the MTP drafter reads the target's rows through the pointer
        }
    }
    auto c = std::make_unique<common_speculative_catchup>();
    c->ctx_dft = ctx_dft;
    if (getenv("LLAMA_SPEC_CATCHUP_SPIN_US") != nullptr) {
        c->spin_us = atoll(getenv("LLAMA_SPEC_CATCHUP_SPIN_US"));
    }
    spec->catchup = std::move(c);
    spec->catchup->thread = std::thread(common_speculative_catchup_thread, spec);
    SPC_INF("%s", "async drafter catch-up thread started (LLAMA_SPEC_CATCHUP_ASYNC=0 disables it)\n");
}

bool common_speculative_catchup_async(const common_speculative * spec) {
    return spec != nullptr && spec->catchup != nullptr;
}

int64_t common_speculative_catchup_next(const common_speculative * spec) {
    return spec != nullptr && spec->catchup != nullptr ? spec->catchup->n_submitted.load(std::memory_order_acquire) : 0;
}

bool common_speculative_catchup_wait(common_speculative * spec, int64_t k) {
    if (spec == nullptr || spec->catchup == nullptr) {
        return true;
    }
    auto & c = *spec->catchup;
    if (k < 0 || c.n_done.load(std::memory_order_acquire) >= k) {
        return !c.failed.load(std::memory_order_acquire);
    }
    const int64_t t0 = ggml_time_us();
    while (c.n_done.load(std::memory_order_acquire) < k) {
        std::this_thread::yield();
    }
    c.t_wait_us += ggml_time_us() - t0;
    c.n_waits++;
    return !c.failed.load(std::memory_order_acquire);
}

bool common_speculative_catchup_join(common_speculative * spec) {
    if (spec == nullptr || spec->catchup == nullptr) {
        return true;
    }
    return common_speculative_catchup_wait(spec, spec->catchup->n_submitted.load(std::memory_order_acquire) - 1);
}

int64_t common_speculative_process_async(common_speculative * spec, const common_batch & batch, const float * h_tgt) {
    if (spec == nullptr || spec->catchup == nullptr || h_tgt == nullptr || batch.size() <= 0 || batch.has_embd()) {
        return -1;
    }
    auto & c = *spec->catchup;
    if (c.failed.load(std::memory_order_acquire)) {
        return -1;
    }
    common_speculative_catchup::job j;
    const int64_t seq = c.n_submitted.load(std::memory_order_acquire);
    j.seq    = seq;
    j.tokens = batch.tokens;
    j.n_pos  = batch.n_pos;
    j.h      = h_tgt;
    {
        std::lock_guard<std::mutex> lk(c.m);
        c.q.push_back(std::move(j));
        c.n_submitted.store(seq + 1, std::memory_order_release);
    }
    c.cv.notify_one();
    return seq;
}

static void common_speculative_catchup_free(common_speculative * spec) {
    if (spec->catchup == nullptr) {
        return;
    }
    auto & c = *spec->catchup;
    common_speculative_catchup_join(spec);
    {
        std::lock_guard<std::mutex> lk(c.m);
        c.stop.store(true, std::memory_order_release);
    }
    c.cv.notify_all();
    if (c.thread.joinable()) {
        c.thread.join();
    }
    if (c.n_jobs > 0) {
        SPC_INF("async catch-up: %" PRId64 " jobs, %.1f ms each on the thread, %" PRId64 " caller waits of %.1f ms\n",
                c.n_jobs, 1e-3*(double) c.t_run_us/(double) c.n_jobs, c.n_waits,
                c.n_waits > 0 ? 1e-3*(double) c.t_wait_us/(double) c.n_waits : 0.0);
    }
    spec->catchup.reset();
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    // Lucebox drafts have their own arch id and tensor names, the loader reads them as dflash (llama-gguf-compat.cpp)
    const bool lucebox = arch == "deepseek41-dflash-draft";
    if (arch != "dflash" && !lucebox) {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

size_t common_speculative_dspark_keep(const float * conf, size_t stride, size_t n, float p_min, float p_cum) {
    float cum = 1.0f;
    size_t keep = 0;
    while (keep < n) {
        const float c = conf[keep * stride];
        if (p_min > 0.0f && c < p_min) {
            break;
        }
        cum *= c;
        if (p_cum > 0.0f && cum < p_cum) {
            break;
        }
        ++keep;
    }
    return keep;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                if (spec_mtp_ctx_copy_enabled()) {
                    n_max = std::max(n_max, spec_mtp_ctx_copy_max_draft());
                }
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = std::min(result.n_ubatch, params_spec.n_ubatch);
    }
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: every verified draft token plus the anchor. The block drafter contributes
        // n_max, but an ngram drafter configured next to it may propose longer drafts, and those are verified in
        // the same batch, so take the longest draft any configured type can produce.
        const int32_t per_seq = std::max(1, std::max(params_spec.n_max, common_speculative_n_max(&params.speculative)) + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    // the MTP drafter's draft chain decodes every draft step of a call in one go and samples each on the backend
    // (llama_set_draft_chain)
    const bool has_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    if (has_mtp && params_spec.backend_sampling) {
        const int32_t per_seq = std::max(1, params_spec.n_max);
        result.n_outputs_max         = std::max(result.n_outputs_max, params.n_parallel * per_seq);
        result.n_outputs_max_per_seq = std::max(result.n_outputs_max_per_seq, per_seq);
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const bool spec_dspark = std::find(params.speculative.types.begin(),
                                       params.speculative.types.end(),
                                       COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end() ||
                             std::find(params.speculative.types.begin(),
                                       params.speculative.types.end(),
                                       COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params.speculative.types.end();
    const bool spec_dflash2 = std::find(params.speculative.types.begin(),
                                        params.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) != params.speculative.types.end();
    const bool spec_single_gpu_ok = spec_mtp || spec_dflash2;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        static const bool mtp_tree_sim_env = getenv("LLAMA_MTP_TREE_SIM") != nullptr && atoi(getenv("LLAMA_MTP_TREE_SIM")) != 0;
        if (mtp_tree_sim_env) {
            cparams.n_seq_max     = std::max<uint32_t>(cparams.n_seq_max, 8);
            cparams.n_outputs_max = std::max<uint32_t>(cparams.n_outputs_max, 8);
            cparams.kv_unified    = true;
        }
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    // the drafter alternates between injecting target features (embd ubatches) and drafting (token ubatches);
    // with a single cached graph every call would rebuild it, so keep a few
    // the shapes of the catch-up batches (every small-prompt window size the target uses), the draft steps and the
    // short prompts: 8 slots missed 2-3 times per agent turn (65 ms of scheduler allocation each, M1), 16 hold them
    cparams.n_graph_slots = getenv("LLAMA_DFT_GRAPH_SLOTS") != nullptr ? std::max(1, atoi(getenv("LLAMA_DFT_GRAPH_SLOTS"))) : 16;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        std::vector<ggml_backend_dev_t> local_devs;
        std::vector<llama_model_tensor_buft_override> dft_tbo;
        auto apply_mtp_cpu_embd_override = [&]() {
            const char * cpu_embd_env = getenv("LLAMA_MTP_CPU_EMBD");
            const bool mtp_cpu_embd = cpu_embd_env == nullptr || strcmp(cpu_embd_env, "0") != 0;
            if (!mtp_cpu_embd) {
                return;
            }
            bool has_tok_embd_override = false;
            if (mparams.tensor_buft_overrides != nullptr) {
                for (const auto * ov = mparams.tensor_buft_overrides; ov->pattern != nullptr; ++ov) {
                    dft_tbo.push_back(*ov);
                    if (!has_tok_embd_override) {
                        try {
                            std::regex re(ov->pattern);
                            if (std::regex_search(std::string("token_embd.weight"), re)) {
                                has_tok_embd_override = true;
                            }
                        } catch (const std::regex_error &) {
                            if (strstr(ov->pattern, "token_embd") != nullptr) {
                                has_tok_embd_override = true;
                            }
                        }
                    }
                }
            }
            if (!has_tok_embd_override) {
                dft_tbo.push_back({ "token_embd\\.weight", ggml_backend_cpu_buffer_type() });
                dft_tbo.push_back({ nullptr, nullptr });
                mparams.tensor_buft_overrides = dft_tbo.data();
                LOG_INF("%s: K3 SPMD MTP auto-override token_embd\\.weight=CPU (LLAMA_MTP_CPU_EMBD!=0)\n", __func__);
            }
        };
        if (params.devices.empty()) {
            if (const char * k3_env = getenv("GGML_CUDA_K3_RANK"); k3_env && k3_env[0] != '\0') {
                const int k3_r = atoi(k3_env);
                if (k3_r >= 0 && k3_r < 3) {
                    if ((spec_mtp || spec_dspark) && spec_mtp_tp6_enabled()) {
                        // Leave mparams.devices == nullptr so llama_prepare_model_devices() builds
                        // the 6-device K3 SPMD Phantom Meta device sharing the singleton K3 engine.
                        mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
                        LOG_INF("%s: K3 SPMD %s TP=6 active (rank=%d), split_mode=TENSOR (Phantom Meta)\n",
                                __func__, spec_mtp ? "MTP" : "DSpark/DFlash", k3_r);
                        if (spec_mtp) {
                            apply_mtp_cpu_embd_override();
                        }
                    } else {
                        static const int mtp_single_gpu = []() {
                            const char * v = getenv("LLAMA_MTP_SINGLE_GPU");
                            if (v == nullptr || v[0] == '\0') {
                                return 0;
                            }
                            const int x = atoi(v);
                            if (x <= 0) {
                                return 0;
                            }
                            return x == 2 ? 2 : 1;
                        }();
                        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                            if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                                local_devs.push_back(dev);
                            }
                        }
                        if (!local_devs.empty()) {
                            if (spec_single_gpu_ok && mtp_single_gpu > 0) {
                                const int req_gpu = mtp_single_gpu == 2 ? 1 : 0;
                                const int gpu_idx = req_gpu < (int) local_devs.size() ? req_gpu : 0;
                                if (gpu_idx != req_gpu) {
                                    LOG_WRN("%s: LLAMA_MTP_SINGLE_GPU=%d requested device index %d, only %zu GPU(s) available; falling back to %s (main_gpu=0)\n",
                                            __func__, mtp_single_gpu, req_gpu, local_devs.size(), ggml_backend_dev_name(local_devs[gpu_idx]));
                                }
                                mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
                                mparams.main_gpu   = gpu_idx;
                                LOG_INF("%s: K3 SPMD draft (%s) pinned to single GPU (%s, main_gpu=%d), split_mode=NONE\n",
                                        __func__, spec_dflash2 ? "DFlash2" : "MTP",
                                        ggml_backend_dev_name(local_devs[gpu_idx]), gpu_idx);
                                apply_mtp_cpu_embd_override();
                            } else if (spec_mtp && mtp_single_gpu == 0 && local_devs.size() >= 2) {
                                mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
                                LOG_INF("%s: K3 SPMD MTP local TP=2 across %zu GPUs, split_mode=TENSOR\n",
                                        __func__, local_devs.size());
                            }
                            local_devs.push_back(nullptr);
                            mparams.devices = local_devs.data();
                        }
                    }
                }
            }
        }

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .catchup     = */ nullptr,
    });
    {
        const char * env_win = getenv("LLAMA_SPEC_ADAPTIVE_WINDOW");
        const char * env_min = getenv("LLAMA_SPEC_ADAPTIVE_MIN_ACC");
        const char * env_rep = getenv("LLAMA_SPEC_ADAPTIVE_REPROBE");
        if (env_win != nullptr) {
            result->adaptive_window = (uint32_t) std::max(0, atoi(env_win));
        }
        if (env_min != nullptr) {
            result->adaptive_min_acc = std::clamp((float) atof(env_min), 0.0f, 1.0f);
        }
        if (env_rep != nullptr) {
            result->adaptive_reprobe = (uint32_t) std::max(1, atoi(env_rep));
        }
        result->adaptive_gates.resize(n_seq);
        if (result->adaptive_window > 0) {
            LOG_INF("%s: adaptive speculative gate enabled: window=%u min_acc=%.3f reprobe=%u\n",
                    __func__, result->adaptive_window, (double) result->adaptive_min_acc, result->adaptive_reprobe);
        }
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    common_speculative_catchup_init(result.get(), params.draft.ctx_dft);

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_catchup_free(spec);

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_catchup_join(spec);

    if (seq_id >= 0 && (size_t) seq_id < spec->adaptive_gates.size()) {
        spec->adaptive_gates[seq_id] = {};
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    common_speculative_catchup_join(spec);

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

int32_t common_speculative_n_max_ahead(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    // MTP and DFlash2 call the launch hook (after their decode is in flight): the window launched there
    // verifies their draft, so it needs their rows, not those of a longer n-gram draft (which never reaches the hook)
    static const bool dflash_ahead = getenv("LLAMA_SPEC_AHEAD_DFLASH") == nullptr || atoi(getenv("LLAMA_SPEC_AHEAD_DFLASH")) != 0;
    for (const auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                (dflash_ahead && impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)) {
            n_max = std::max(n_max, std::max(0, impl->n_max));
        }
    }

    return n_max > 0 ? n_max : common_speculative_n_max(spec);
}

int32_t common_speculative_swa_bound(const common_speculative * spec) {
    if (spec == nullptr) {
        return 0;
    }

    int32_t bound = 0;
    for (const auto & impl : spec->impls) {
        bound = std::max(bound, impl->get_swa_bound());
    }

    return bound;
}

void common_speculative_set_launch_hook(common_speculative * spec, std::function<void()> hook) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_catchup_join(spec);
    for (auto & impl : spec->impls) {
        impl->launch_hook = hook;
    }
}


bool common_speculative_sync_pending_h(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->sync_pending_h(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_catchup_join(spec);

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting && spec->adaptive_window > 0 && (size_t) seq_id < spec->adaptive_gates.size()) {
                auto & gate = spec->adaptive_gates[seq_id];
                if (gate.skip_rem > 0) {
                    gate.skip_rem--;
                    gate.last_proposed = 0;
                    dp.drafting = false;
                    continue;
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                    if (spec->adaptive_window > 0 && (size_t) seq_id < spec->adaptive_gates.size()) {
                        spec->adaptive_gates[seq_id].last_proposed = (uint32_t) result.size();
                    }
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_catchup_join(spec);

    if (spec != nullptr && spec->adaptive_window > 0 && seq_id >= 0 && (size_t) seq_id < spec->adaptive_gates.size()) {
        auto & gate = spec->adaptive_gates[seq_id];
        if (gate.last_proposed > 0) {
            gate.win_steps++;
            gate.win_proposed += gate.last_proposed;
            gate.win_accepted += std::min<uint32_t>(n_accepted, gate.last_proposed);
            gate.last_proposed = 0;
            if (gate.win_steps >= spec->adaptive_window) {
                const float rate = gate.win_proposed > 0
                    ? (float) gate.win_accepted / (float) gate.win_proposed
                    : 1.0f;
                if (rate < spec->adaptive_min_acc) {
                    gate.skip_rem = spec->adaptive_reprobe;
                }
                gate.win_steps    = 0;
                gate.win_proposed = 0;
                gate.win_accepted = 0;
            }
        }
    }

    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    common_speculative_catchup_join(spec);

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_catchup_join(spec);

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

bool common_speculative_get_mtp_tp6_config(
        const common_speculative * spec,
        bool * out_dev_h_chain,
        int32_t * out_top_k,
        bool * out_host_embd,
        bool * out_mtp_3tap,
        int32_t * out_tap0,
        int32_t * out_tap1) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->get_mtp_tp6_config(out_dev_h_chain, out_top_k, out_host_embd, out_mtp_3tap, out_tap0, out_tap1)) {
            return true;
        }
    }

    return false;
}

bool common_speculative_get_dspark_tp6_config(
        const common_speculative * spec,
        std::vector<int32_t> * out_target_layers,
        bool * out_use_dev_features,
        bool * out_causal_attn,
        bool * out_nextn_masked) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->get_dspark_tp6_config(out_target_layers, out_use_dev_features, out_causal_attn, out_nextn_masked)) {
            return true;
        }
    }

    return false;
}

void common_speculative_warm_dft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->warm_dft();
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
