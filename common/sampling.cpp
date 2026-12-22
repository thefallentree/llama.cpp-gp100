#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    struct fast_lv_info {
        bool    eligible    = false;
        bool    is_greedy   = false;
        bool    has_min_p   = false;
        bool    has_top_k   = false;
        bool    has_temp    = false;
        bool    min_p_first = false;
        bool    top_k_first = false;
        int32_t top_k       = 0;
        float   min_p       = 0.0f;
        float   temp        = 1.0f;
        size_t  min_keep    = 0;
    };

    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    // the grammar over the backend's pre-selected candidates (common_sampler_init): the chain runs on the valid
    // candidates when at least preselect_needed of them are valid, else on the whole row (its raw logits are copied)
    bool    grammar_preselect = false;
    int32_t preselect_needed  = 0;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // k of the chain's top-k when every sampler before it is a no-op, else 0
    int32_t k_first = 0;

    fast_lv_info fast_lv;
    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    // Returns:
    //   0 = fall back to full set_logits + full chain
    //   1 = cur_p pre-filtered (run llama_sampler_apply(chain, &cur_p))
    //   2 = greedy complete (cur_p has 1 sorted entry with selected = 0)
    int try_set_logits_fast(struct llama_context * ctx, int idx) {
        static const bool env_enabled = getenv("LLAMA_FAST_LARGE_VOCAB_SAMPLER") == nullptr ||
            atoi(getenv("LLAMA_FAST_LARGE_VOCAB_SAMPLER")) != 0;
        if (!env_enabled || !fast_lv.eligible) {
            return 0;
        }

        if (llama_get_sampled_probs_ith(ctx, idx) != nullptr || llama_get_sampled_logits_ith(ctx, idx) != nullptr) {
            return 0;
        }

        const int n_vocab = (int) llama_get_sampled_logits_count_ith(ctx, idx);
        if (n_vocab < 32768) {
            return 0;
        }

        const float * logits = llama_get_logits_ith(ctx, idx);
        if (!logits) {
            return 0;
        }

        // Case A: greedy chain (exact match with llama_sampler_greedy_apply / temp_impl(0))
        if (fast_lv.is_greedy) {
            llama_token best_id = 0;
            float best_logit = logits[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > best_logit) {
                    best_logit = logits[i];
                    best_id = i;
                }
            }
            cur.resize(1);
            cur[0] = llama_token_data{ best_id, best_logit, 1.0f };
            cur_p = { cur.data(), 1, 0, true };
            return 2;
        }

        if (fast_lv.has_temp && !(fast_lv.temp > 0.0f)) {
            return 0;
        }

        // Case B: min_p is the first active filter (matches llama_sampler_min_p_apply verbatim)
        if (fast_lv.min_p_first && fast_lv.has_min_p && fast_lv.min_p > 0.0f && fast_lv.min_p <= 1.0f) {
            float max_logit = -FLT_MAX;
            for (int i = 0; i < n_vocab; ++i) {
                max_logit = std::max(max_logit, logits[i]);
            }
            if (!std::isfinite(max_logit)) {
                return 0;
            }
            const float thr = max_logit + logf(fast_lv.min_p);
            if ((int) cur.size() < n_vocab) {
                cur.resize(n_vocab);
            }
            llama_token_data * dst = cur.data();
            size_t cnt = 0;
            for (int i = 0; i < n_vocab; ++i) {
                const float v = logits[i];
                if (v >= thr) {
                    dst[cnt++] = llama_token_data{ (llama_token) i, v, 0.0f };
                }
            }
            const size_t min_req = std::max<size_t>(1, fast_lv.min_keep);
            if (cnt < min_req) {
                return 0;
            }
            cur_p = { dst, cnt, -1, false };
            return 1;
        }

        // Case C: top_k is the first active filter (single-pass exact top-k for k <= 64, 0 allocations)
        if (fast_lv.top_k_first && fast_lv.has_top_k && fast_lv.top_k > 0 && fast_lv.top_k <= 64) {
            const int k = fast_lv.top_k;
            if (n_vocab < k) {
                return 0;
            }
            llama_token_data top[64];
            float min_val = logits[0];
            if (std::isnan(min_val)) {
                return 0;
            }
            top[0] = llama_token_data{ 0, min_val, 0.0f };
            int min_idx = 0;
            for (int i = 1; i < k; ++i) {
                const float v = logits[i];
                if (std::isnan(v)) {
                    return 0;
                }
                top[i] = llama_token_data{ (llama_token) i, v, 0.0f };
                if (v < min_val || (v == min_val && i > top[min_idx].id)) {
                    min_val = v;
                    min_idx = i;
                }
            }
            for (int i = k; i < n_vocab; ++i) {
                const float v = logits[i];
                if (__builtin_expect(!(v <= min_val), 0)) { // catches both v > min_val and NaN in 1 compare
                    if (std::isnan(v)) {
                        return 0;
                    }
                    top[min_idx] = llama_token_data{ (llama_token) i, v, 0.0f };
                    min_val = top[0].logit;
                    min_idx = 0;
                    for (int j = 1; j < k; ++j) {
                        if (top[j].logit < min_val || (top[j].logit == min_val && top[j].id > top[min_idx].id)) {
                            min_val = top[j].logit;
                            min_idx = j;
                        }
                    }
                }
            }
            if ((int) cur.size() < k) {
                cur.resize(k);
            }
            memcpy(cur.data(), top, (size_t) k * sizeof(llama_token_data));
            std::sort(cur.data(), cur.data() + k, [](const llama_token_data & a, const llama_token_data & b) {
                return a.id < b.id;
            });
            cur_p = { cur.data(), (size_t) k, -1, false };
            return 1;
        }

        return 0;
    }

    // top_k > 0: the first sampler that changes the candidates is a top-k with this k, so the logits it drops can be left out
    void set_logits(struct llama_context * ctx, int idx, int32_t top_k = 0) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const int n_vocab = (int) llama_get_sampled_logits_count_ith(ctx, idx);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            if (!common_sampler_top_k_logits(logits, n_vocab, top_k, cur)) {
                cur.resize(n_vocab);
                for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                    cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
                }
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    // the whole row from its raw logits (the grammar's fallback when too few pre-selected candidates are valid).
    // llama_get_raw_logits_ith, not llama_get_logits_ith: the latter returns the backend's sampled logits first (the
    // k_pre candidate logits in candidate order, not a row), and the fallback then ran on a garbage row (r22c).
    void set_logits_raw(struct llama_context * ctx, int idx) {
        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const auto * logits = llama_get_raw_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr && "the grammar's fallback needs the row's raw logits (preselect_raw)");
        cur.resize(n_vocab);
        for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
            cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
        }
        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;
    llama_sampler * smpl_top_k = nullptr;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    int32_t n_bias = 0; // the tokens a bias may lower (the candidate pre-selection below counts them)
    bool has_logit_bias = false;
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            has_logit_bias = true;
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
            n_bias = (int32_t) merged.size();
        }
    }

    // Temperature 0 is an argmax however the chain is spelled.  Spelled as one
    // greedy sampler it is a single terminal op, which lets a backend -- a
    // tensor-split one included -- reduce it without the truncation samplers in
    // between, none of which can move the argmax.  Anything that can move it
    // (penalties, DRY, XTC, adaptive-p) keeps the ordinary chain.
    const bool greedy_only = params.backend_sampling && params.temp <= 0.0f && params.mirostat == 0 &&
        params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f &&
        params.dry_multiplier == 0.0f && params.xtc_probability == 0.0f &&
        std::find(params.samplers.begin(), params.samplers.end(), COMMON_SAMPLER_TYPE_ADAPTIVE_P) == params.samplers.end();

    common_sampler::fast_lv_info fast_lv;
    bool fast_lv_greedy = false;

    if (greedy_only) {
        samplers.push_back(llama_sampler_init_greedy());
    } else if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    smpl_top_k = samplers.back();
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            fast_lv_greedy = greedy;
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    // On a backend that cannot run the chain (a vocabulary sharded over devices) the chain samples on the CPU from
    // the candidates the backend pre-selects, when that is exact: the first truncation is a top-k, and before it
    // only samplers that lower logits (penalties of the usual sign, non-positive biases) or none: a lowered token
    // can leave the top-k but no token outside the top-(k + lowered) can enter it. Otherwise the CPU runs on every
    // logit of the row as before (248K of them: ~1 ms per token).
    static const bool preselect_on = getenv("LLAMA_SAMPLER_PRESELECT") == nullptr || atoi(getenv("LLAMA_SAMPLER_PRESELECT")) != 0;
    // GS1: with a grammar the same pre-selection serves, over a wider set (LLAMA_SAMPLER_GRAMMAR_PRESELECT_K, 64): the
    // grammar masks candidates, the chain runs on the valid ones when enough are left (exact: a valid token outside the
    // set has a logit below every candidate), else on the whole row, whose raw logits are copied too. The host no
    // longer builds and filters a 248K-entry candidate array per sampled row (12-15 ms per round for tool-calling
    // agents, 2026-11-16 finding). LLAMA_SAMPLER_GRAMMAR_PRESELECT=0 keeps the old host path.
    static const bool    grammar_preselect_on = getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT") == nullptr || atoi(getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT")) != 0;
    static const int32_t grammar_preselect_k  = getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT_K") != nullptr ? std::max(1, atoi(getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT_K"))) : 64;
    // fewer valid candidates than the chain's top-k: the valid tokens outside the set are the tail; it is ignored when
    // the best valid candidate stands at least this many logits above the lowest candidate (the tail's mass is then
    // below ~k_pre x e^-margin of the best token's), else the whole row is sampled
    static const float grammar_preselect_margin = getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT_MARGIN") != nullptr ? (float) atof(getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT_MARGIN")) : 8.0f;
    (void) grammar_preselect_margin;
    bool    grammar_preselect = false;
    int32_t preselect_needed  = 0;
    // (a lazy tool-call grammar comes with the reasoning-budget sampler even without a budget: it joins the same path, a
    // forced token outside the candidates leaves none valid and the row falls back to the raw logits)
    if (preselect_on && params.backend_sampling && params.mirostat == 0 && ((!grmr && !rbudget) || grammar_preselect_on)) {
        int32_t k_pre = 0;
        bool    ok    = true;
        for (const auto & b : params.logit_bias) {
            ok = ok && b.bias <= 0.0f;
        }
        int32_t n_lowered = n_bias;
        if (greedy_only) {
            // [logit biases, greedy]: the argmax among the candidates not lowered; a bare greedy runs on the backend,
            // under a grammar or a reasoning budget it needs the candidates (the best valid one)
            if (n_bias > 0 || grmr || rbudget) {
                k_pre = 1 + n_bias;
            }
        } else for (const auto & cnstr : params.samplers) {
            if (cnstr == COMMON_SAMPLER_TYPE_TOP_K) {
                if (params.top_k > 0 && params.top_k <= 1024) {
                    k_pre = params.top_k + n_lowered;
                }
                break;
            }
            if (cnstr == COMMON_SAMPLER_TYPE_PENALTIES) {
                const bool active = params.penalty_last_n != 0 && (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f);
                if (active) {
                    ok = ok && params.penalty_repeat >= 1.0f && params.penalty_freq >= 0.0f && params.penalty_present >= 0.0f && params.penalty_last_n > 0;
                    n_lowered += params.penalty_last_n;
                }
                continue;
            }
            if (cnstr == COMMON_SAMPLER_TYPE_DRY && params.dry_multiplier == 0.0f) {
                continue;
            }
            if (cnstr == COMMON_SAMPLER_TYPE_TOP_N_SIGMA && params.top_n_sigma < 0.0f) {
                continue;
            }
            if (cnstr == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp > 0.0f) {
                continue; // a positive scale keeps the order
            }
            ok = false; // another truncation or an unbounded change of the logits before the top-k
            break;
        }
        if (ok && k_pre > 0 && (grmr || rbudget)) {
            // the chain needs k_pre valid candidates (greedy: the one best, after the biased ones); the set is wider
            // so that the grammar's rejections seldom force the whole row
            preselect_needed  = k_pre;
            k_pre             = std::max(k_pre, grammar_preselect_k);
            grammar_preselect = true;
            llama_sampler_chain_set_preselect_raw(chain, true);
        }
        if (ok && k_pre > 0) {
            llama_sampler_chain_set_preselect_k(chain, k_pre);
        }
    }

    if (grmr && params.backend_sampling && !grammar_preselect) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling && !grammar_preselect) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    // "?"-named samplers come from llama_sampler_init_empty and do not change the candidates
    int32_t k_first = 0;
    if (smpl_top_k && params.top_k > 0 && !params.backend_sampling) {
        for (const auto * smpl : samplers) {
            if (smpl == smpl_top_k) {
                k_first = params.top_k;
                break;
            }
            if (llama_sampler_name(smpl)[0] != '?') {
                break;
            }
        }
    }

    if (!has_logit_bias && params.mirostat == 0 && params.dynatemp_range == 0.0f && params.n_probs == 0 && !params.samplers.empty()) {
        bool ok = true;
        bool seen_active = false;
        fast_lv.top_k    = params.top_k;
        fast_lv.min_p    = params.min_p;
        fast_lv.temp     = params.temp;
        fast_lv.min_keep = (size_t) std::max(0, params.min_keep);
        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    if (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f) {
                        ok = false;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    if (params.min_p > 0.0f) {
                        fast_lv.has_min_p = true;
                        if (!seen_active) {
                            fast_lv.min_p_first = true;
                        }
                        seen_active = true;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    if (params.top_k > 0) {
                        fast_lv.has_top_k = true;
                        if (!seen_active) {
                            fast_lv.top_k_first = true;
                        }
                        seen_active = true;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    if (params.top_p < 1.0f) {
                        seen_active = true;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    if (params.temp != 1.0f) {
                        fast_lv.has_temp = true;
                        seen_active = true;
                    }
                    break;
                default:
                    ok = false;
                    break;
            }
            if (!ok) {
                break;
            }
        }
        if (ok) {
            fast_lv.eligible  = true;
            fast_lv.is_greedy = fast_lv_greedy;
        }
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .grammar_preselect = */ grammar_preselect,
        /* .preselect_needed  = */ preselect_needed,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
        /* .k_first = */ k_first,
        /* .fast_lv = */ fast_lv,
    };

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .grammar_preselect = */ gsmpl->grammar_preselect,
        /* .preselect_needed  = */ gsmpl->preselect_needed,
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
        /* .k_first = */ gsmpl->k_first,
        /* .fast_lv = */ gsmpl->fast_lv,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->k_first    = src->k_first;
    dst->fast_lv    = src->fast_lv;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

static bool common_sampler_is_greedy(const common_params_sampling & params) {
    return params.temp <= 0.0f && params.mirostat == 0 && params.n_probs == 0 && params.typ_p >= 1.0f &&
        params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f &&
        params.dry_multiplier == 0.0f && params.xtc_probability == 0.0f &&
        std::find(params.samplers.begin(), params.samplers.end(), COMMON_SAMPLER_TYPE_ADAPTIVE_P) == params.samplers.end();
}

// GS1: gsmpl->cur_p holds the pre-selected candidates of a row (ids, logits). The grammar masks them; when at least
// preselect_needed stay valid the chain samples among them (exact: every token outside the pre-selection has a logit
// at or below the lowest candidate, so none of them can reach the chain's top-k after the lowering samplers), else
// load_raw() must refill cur_p with the whole row and the grammar and chain run on it. The result is always valid.
llama_token common_sampler_sample_preselected(struct common_sampler * gsmpl, bool * used_fallback, const std::function<void()> & load_raw) {
    static const float margin = getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT_MARGIN") != nullptr ? (float) atof(getenv("LLAMA_SAMPLER_GRAMMAR_PRESELECT_MARGIN")) : 8.0f;
    auto & cur_p = gsmpl->cur_p;
    // the lowest raw logit of the candidates: every token outside the set is at or below it
    float lowest = INFINITY;
    for (size_t i = 0; i < cur_p.size; ++i) {
        lowest = std::min(lowest, cur_p.data[i].logit);
    }
    llama_sampler_apply(gsmpl->rbudget, &cur_p);
    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(gsmpl->grmr, &cur_p);
    }
    int32_t n_valid    = 0;
    float   best_valid = -INFINITY;
    for (size_t i = 0; i < cur_p.size; ++i) {
        if (cur_p.data[i].logit != -INFINITY) {
            n_valid++;
            best_valid = std::max(best_valid, cur_p.data[i].logit);
        }
    }
    // exact with at least `needed` valid candidates (greedy: one); with fewer, the excluded valid tail is ignored
    // only when it cannot matter (best_valid far above every excluded token)
    const int32_t needed   = std::max(1, gsmpl->preselect_needed);
    const bool    fallback = n_valid == 0 || (n_valid < needed && !(needed == 1 || best_valid - lowest >= margin));
    if (fallback) {
        load_raw();
        llama_sampler_apply(gsmpl->rbudget, &cur_p);
        if (grammar_should_apply(gsmpl)) {
            llama_sampler_apply(gsmpl->grmr, &cur_p);
        }
    }
    if (used_fallback) {
        *used_fallback = fallback;
    }
    llama_sampler_apply(gsmpl->chain, &cur_p);
    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");
    return cur_p.data[cur_p.selected].id;
}

void common_sampler_set_candidates(struct common_sampler * gsmpl, const std::vector<llama_token_data> & cands) {
    gsmpl->cur = cands;
    gsmpl->cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, false };
}

void common_sampler_apply_grammar(struct common_sampler * gsmpl, llama_token_data_array * cur_p) {
    if (gsmpl->grmr) {
        llama_sampler_apply(gsmpl->grmr, cur_p);
    }
}

bool common_sampler_grammar_preselect(const struct common_sampler * gsmpl, int32_t * needed) {
    if (needed) {
        *needed = gsmpl->preselect_needed;
    }
    return gsmpl->grammar_preselect;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // A backend sampler may already have produced the token.  Check before
    // set_logits(): without backend candidates that call materializes and scans
    // a full-vocabulary array on the CPU, which is the cost the backend sampler
    // exists to remove -- for greedy speculative verification it is paid once
    // per draft row.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            gsmpl->set_logits(ctx, idx);

            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            // candidates are only needed by callers that inspect probabilities,
            // which disable backend sampling; keep cur_p consistent when present.
            // llama_get_sampled_candidates_ith() falls back to the full vocabulary when the backend
            // produced no candidate list, so check the count: set_logits() would otherwise
            // materialize an n_vocab-sized array for every token (~0.7 ms on a 248k vocabulary)
            if (llama_get_sampled_candidates_count_ith(ctx, idx) > 0) {
                gsmpl->set_logits(ctx, idx);
                for (size_t i = 0; i < cur_p.size; ++i) {
                    if (cur_p.data[i].id == id) {
                        cur_p.selected = i;
                        break;
                    }
                }
            } else {
                // leave a valid one-token candidate array behind for callers
                // that inspect it after sampling
                gsmpl->cur.resize(1);
                gsmpl->cur[0] = llama_token_data{ id, 0.0f, 1.0f };
                cur_p = { gsmpl->cur.data(), 1, 0, true };
            }

            return id;
        }
    }

    // Temperature 0 with nothing in the chain that can move the argmax (the greedy_only condition of
    // common_sampler_init) and no caller interested in probabilities: scan the logits row for its maximum instead
    // of materializing and filtering an n_vocab-sized candidate array (~1.3 ms per token on a 248k vocabulary).
    // Logit biases (e.g. --ignore-eos) and suppressed tokens are applied to the few tokens they name.
    // with the backend's candidates (llama_sampler_chain_set_preselect_k) the chain runs on them below
    // the reasoning budget only changes logits while it forces its close: until then the scan picks the same token
    const bool rbudget_idle = !rbudget || common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING;
    if (!grmr && rbudget_idle && common_sampler_is_greedy(gsmpl->params) && llama_get_sampled_candidates_count_ith(ctx, idx) == 0) {
        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int     n_vocab = llama_vocab_n_tokens(vocab);
        const float * logits  = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);

        int32_t             n_suppress = 0;
        const llama_token * suppress   = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        const auto & bias = gsmpl->params.logit_bias;
        auto special = [&](llama_token t) {
            if (std::find(suppress, suppress + n_suppress, t) != suppress + n_suppress) {
                return true;
            }
            for (const auto & b : bias) {
                if (b.token == t) {
                    return true;
                }
            }
            return false;
        };

        // the max first, with independent partial maxima (a single running max is a dependency chain the
        // compiler may not vectorize without -ffast-math: ~0.8 ms on a 248k vocabulary), then its first index
        float vm[8] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        int t0 = 0;
        for (; t0 + 8 <= n_vocab; t0 += 8) {
            for (int j = 0; j < 8; ++j) {
                vm[j] = logits[t0 + j] > vm[j] ? logits[t0 + j] : vm[j];
            }
        }
        float vmax = -INFINITY;
        for (int j = 0; j < 8; ++j) {
            vmax = std::max(vmax, vm[j]);
        }
        for (int t = t0; t < n_vocab; ++t) {
            vmax = std::max(vmax, logits[t]);
        }
        llama_token best = LLAMA_TOKEN_NULL;
        for (int t = 0; t < n_vocab; ++t) {
            if (logits[t] == vmax) {
                best = t;
                break;
            }
        }
        if (best != LLAMA_TOKEN_NULL && special(best)) {
            // the plain winner is biased or suppressed: take the best of the others ...
            best = LLAMA_TOKEN_NULL;
            vmax = -INFINITY;
            for (llama_token t = 0; t < n_vocab; ++t) {
                if (logits[t] > vmax && !special(t)) {
                    vmax = logits[t];
                    best = t;
                }
            }
        }
        // ... and let the biased tokens compete with their bias applied
        for (const auto & b : bias) {
            if (b.token < 0 || b.token >= n_vocab || std::find(suppress, suppress + n_suppress, b.token) != suppress + n_suppress) {
                continue;
            }
            float v = logits[b.token];
            for (const auto & b2 : bias) {
                if (b2.token == b.token) {
                    v += b2.bias;
                }
            }
            if (v > vmax) {
                vmax = v;
                best = b.token;
            }
        }
        if (best != LLAMA_TOKEN_NULL) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{ best, vmax, 1.0f };
            cur_p = { gsmpl->cur.data(), 1, 0, true };
            return best;
        }
    }

    gsmpl->set_logits(ctx, idx);

    // GS1: the grammar over the backend's pre-selected candidates (common_sampler_init): applied first, on the few
    // candidates; the chain runs on them when enough are valid, else on the whole row
    if (gsmpl->grammar_preselect && llama_get_sampled_candidates_count_ith(ctx, idx) > 0) {
        bool fallback = false;
        const int32_t n_cand = (int32_t) llama_get_sampled_candidates_count_ith(ctx, idx);
        id = common_sampler_sample_preselected(gsmpl, &fallback, [&]() { gsmpl->set_logits_raw(ctx, idx); });
        // LLAMA_SAMPLER_PRESELECT_CHECK=1 (a gate's diagnostic, ~1 ms per token): a greedy chain's result is compared
        // with the host path over the row's raw logits (reasoning budget, grammar, argmax); a mismatch names the row,
        // the tokens and the sampler states (wrong-row candidates, a stale fallback row, a budget/grammar state skew)
        static const bool check = getenv("LLAMA_SAMPLER_PRESELECT_CHECK") != nullptr && atoi(getenv("LLAMA_SAMPLER_PRESELECT_CHECK")) != 0;
        if (check && common_sampler_is_greedy(gsmpl->params)) {
            const llama_model * model = llama_get_model(ctx);
            const llama_vocab * vocab = llama_model_get_vocab(model);
            const int n_vocab = llama_vocab_n_tokens(vocab);
            const float * raw = llama_get_raw_logits_ith(ctx, idx);
            if (raw != nullptr) {
                std::vector<llama_token_data> row(n_vocab);
                for (llama_token t = 0; t < n_vocab; ++t) {
                    row[t] = { t, raw[t], 0.0f };
                }
                llama_token_data_array arr = { row.data(), row.size(), -1, false };
                llama_sampler_apply(rbudget, &arr);
                if (grammar_should_apply(gsmpl)) {
                    llama_sampler_apply(grmr, &arr);
                }
                llama_token ref = LLAMA_TOKEN_NULL;
                float       best = -INFINITY;
                for (size_t k = 0; k < arr.size; ++k) {
                    if (arr.data[k].logit > best) {
                        best = arr.data[k].logit;
                        ref  = arr.data[k].id;
                    }
                }
                static int n_mismatch = 0;
                if (ref != id && n_mismatch < 50) {
                    n_mismatch++;
                    const int state = rbudget ? (int) common_reasoning_budget_get_state(rbudget) : -1;
                    LOG_WRN("%s: PRESELECT MISMATCH #%d row %d: candidate path %d '%s' (%d candidates, fallback %d) vs raw-row path %d '%s' (logit %.3f, candidate logit of %d: %.3f), budget state %d, grammar %d\n",
                            __func__, n_mismatch, idx, id, common_token_to_piece(vocab, id, true).c_str(), n_cand, (int) fallback,
                            ref, common_token_to_piece(vocab, ref, true).c_str(), best, id, id >= 0 && id < n_vocab ? raw[id] : -INFINITY, state, (int) (grmr != nullptr));
                }
            }
        }
        return id;
    }


    const bool rbudget_active = rbudget != nullptr &&
        common_reasoning_budget_get_state(rbudget) == REASONING_BUDGET_FORCING;
    if (!grammar_should_apply(gsmpl) && !rbudget_active) {
        const int fast_rc = gsmpl->try_set_logits_fast(ctx, idx);
        if (fast_rc == 2) {
            return cur_p.data[0].id;
        }
        if (fast_rc == 1) {
            llama_sampler_apply(chain, &cur_p);
            return cur_p.data[cur_p.selected].id;
        }
    }

    // the reasoning budget changes logits only while forcing, the grammar only when applied first
    const bool use_top_k = common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING &&
                           !(grammar_first && grammar_should_apply(gsmpl));
    gsmpl->set_logits(ctx, idx, use_top_k ? gsmpl->k_first : 0);

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    // the grammar changes the logits before the chain, so it needs all of them
    gsmpl->set_logits(ctx, idx, 0);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

common_reasoning_budget_state common_sampler_reasoning_budget_state(const struct common_sampler * gsmpl) {
    if (!gsmpl || !gsmpl->rbudget) {
        return REASONING_BUDGET_IDLE;
    }

    return common_reasoning_budget_get_state(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

bool common_sampler_top_k_logits(const float * logits, int32_t n_vocab, int32_t k, std::vector<llama_token_data> & out) {
    constexpr int32_t k_max = 128;

    // an insertion moves up to k values, so a large k is left to llama_sampler_top_k
    if (k < 1 || k > k_max || k >= n_vocab) {
        return false;
    }

    // the k largest logits so far, in descending order
    float top[k_max];

    out.clear();

    // insert into the sorted top[0, n), top[n] is overwritten
    const auto insert = [&](int32_t n, int32_t id, float v) {
        int32_t j = n;
        for (; j > 0 && top[j - 1] < v; --j) {
            top[j] = top[j - 1];
        }
        top[j] = v;
        out.push_back({ id, v, 0.0f });
    };

    for (int32_t i = 0; i < k; ++i) {
        if (std::isnan(logits[i])) {
            return false;
        }
        insert(i, i, logits[i]);
    }

    // std::partial_sort in llama_sampler_top_k skips each logit that is not above the k-th largest before it, so leave those out
    float thr = top[k - 1];

    // most blocks have no logit above thr: check a whole block before the per-element loop
    constexpr int32_t nb = 64;

    for (int32_t i = k; i < n_vocab; i += nb) {
        const int32_t ie = std::min(i + nb, n_vocab);

        int hit = 0;
        for (int32_t j = i; j < ie; ++j) {
            hit |= !(logits[j] <= thr);
        }
        if (!hit) {
            continue;
        }

        for (int32_t j = i; j < ie; ++j) {
            const float v = logits[j];
            if (std::isnan(v)) {
                return false;
            }
            if (v > thr) {
                insert(k - 1, j, v);
                thr = top[k - 1];
            }
        }
    }

    return true;
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
