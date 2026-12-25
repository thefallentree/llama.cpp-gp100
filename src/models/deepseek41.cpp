#include "llama-hparams.h"
#include "llama-impl.h"
#include "models.h"

#include "llama-kv-cache-dsv4.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// DeepSeek-V4.1.
//
// Shares almost everything with DeepSeek-V4: the hyper-connection stream, the MoE, the latent
// attention and the compressed KV cache. Three things differ.
//
// 1. The hyper-connection coefficients lag by one sublayer. A sublayer computes the mix that the
//    NEXT one consumes, so attention uses what the previous layer's FFN produced. V4 computes and
//    consumes in the same sublayer.
// 2. There is no learned hyper-connection head. Nothing is left to collapse the copies with in V4,
//    which is why it needs one; here the last layer's FFN mix is still unused and does the job.
//    These two facts explain each other, and the file ships no output_hc_* tensors.
// 3. The engram tables: n-gram keyed lookups added into the stream at a few layers.
//
// The sparse attention also differs. V4 compresses KV on every layer at one of two fixed ratios;
// V4.1 compresses on a few source layers and the layers after each source read the same rows, and
// it derives index keys from that shared latent rather than from a second compressor. Only the
// index sources run an indexer, and the layers after a source attend to the rows it picked. See
// build_attention_v41().
//
// Not implemented: the two level candidate mask. Measured against the reference, it selects every
// block until the compressed length passes candidate_topk_blocks * candidate_block_size, so it
// changes nothing below that and the context is capped there instead.

// A/B switches for the indexer, both on by default
static bool dsv41_env_on(const char * name) {
    const char * value = getenv(name);
    return value == nullptr || atoi(value) != 0;
}

// mean over the hyper-connection copies; deepseek4.cpp keeps its own copy of this
static ggml_tensor * dsv41_hc_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t hc = x->ne[1];

    ggml_tensor * acc = ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx, acc, 1.0f/hc);
}

int llama_model_deepseek41::engram_index(int il) const {
    for (uint32_t e = 0; e < engram_n_layer; ++e) {
        if (hparams.engram_layer_ids[e] == (uint32_t) il) {
            return (int) e;
        }
    }
    return -1;
}

// the caches keep one Hadamard matrix per layer that owns rows (upstream #31073); they are all the same matrix, so a
// layer that reads another layer's storage (the V4.1 kv / index-key sources) takes its source's, which lives on the
// same device, and only then any other
static ggml_tensor * dsv41_rot(const std::vector<ggml_tensor *> & rot, int il, int il_src = -1) {
    for (int l : { il, il_src }) {
        if (l >= 0 && l < (int) rot.size() && rot[l]) {
            return rot[l];
        }
    }
    for (ggml_tensor * t : rot) {
        if (t) {
            return t;
        }
    }
    return nullptr;
}

void llama_model_deepseek41::load_arch_hparams(llama_model_loader & ml) {
    llama_model_deepseek4::load_arch_hparams(ml);

    ml.get_key(LLM_KV_EXPERT_HOT_COUNT, hparams.n_expert_hot, false);

    // pipelined prefill (llama_set_layer_range): what passes between two layers is the hc-wide stream plus the pending
    // hc mix of the last FFN (pre_mix, hc floats per token: the next attention collapses the copies with it, and it is
    // computed from a value inside the previous layer), so the residual rows that go from stage to stage are
    // n_embd*hc + hc wide. Without an MTP block nothing else reads this width (DeepSeek-V4.1's drafter, DSpark, reads
    // the layer-input taps of n_embd); a model with one keeps n_embd*hc for its MTP graph.
    if (hparams.n_layer_nextn == 0) {
        hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd + hparams.dsv4_hc_mult;
    }
    hparams.n_embd_nextn_impl = 0; // no hc_head
    if (hparams.indexer_top_k == 0) {
        throw std::runtime_error("DeepSeek-V4.1 indexer top_k must be > 0");
    }

    // Unsloth's DeepSeek-V4.1 GGUFs (their converter, unslothai/llama.cpp#289) spell the engram metadata with the PLE keys of
    // qwen4exp: ple.layers / ngram_size / heads_per_ngram / layer_multipliers / head_vocab_sizes (the primes) / head_offsets,
    // embedding_length_per_layer_input (the key length) and engram.pad_token_id (a token id, not yet through the token map).
    // Their offsets index one table of all engram layers (per_layer_token_embd); load_arch_tensors cuts it per layer.
    engram_ple_dialect = !ml.get_arr_n(LLM_KV_ENGRAM_LAYER_IDS, engram_n_layer, false);
    if (engram_ple_dialect) {
        ml.get_arr_n(LLM_KV_PLE_LAYERS, engram_n_layer);
    }
    if (engram_n_layer == 0 || engram_n_layer > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("DeepSeek-V4.1 engram layer count %u is out of range", engram_n_layer));
    }
    uint32_t pad_token = 0;
    if (engram_ple_dialect) {
        ml.get_arr(LLM_KV_PLE_LAYERS,                 hparams.engram_layer_ids);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.engram_n_head);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.engram_key_length);
        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.engram_max_ngram_size);
        ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        pad_token);
    } else {
        ml.get_arr(LLM_KV_ENGRAM_LAYER_IDS, hparams.engram_layer_ids);
        ml.get_key(LLM_KV_ENGRAM_HEAD_COUNT,     hparams.engram_n_head);
        ml.get_key(LLM_KV_ENGRAM_KEY_LENGTH,     hparams.engram_key_length);
        ml.get_key(LLM_KV_ENGRAM_MAX_NGRAM_SIZE, hparams.engram_max_ngram_size);
        ml.get_key(LLM_KV_ENGRAM_PAD_ID,         engram_pad_id);
    }

    if (hparams.engram_n_head == 0 || hparams.engram_max_ngram_size < 2) {
        throw std::runtime_error("DeepSeek-V4.1 engram needs at least one head and a 2-gram");
    }

    for (uint32_t e = 0; e < engram_n_layer; ++e) {
        if (hparams.engram_layer_ids[e] >= hparams.n_layer()) {
            throw std::runtime_error(format("engram layer %u is out of range", hparams.engram_layer_ids[e]));
        }
    }

    ml.get_arr(engram_ple_dialect ? LLM_KV_PLE_LAYER_MULTIPLIERS : LLM_KV_ENGRAM_MULTIPLIERS, engram_multipliers);
    ml.get_arr(engram_ple_dialect ? LLM_KV_PLE_HEAD_VOCAB_SIZES  : LLM_KV_ENGRAM_PRIMES,      engram_primes);
    ml.get_arr(engram_ple_dialect ? LLM_KV_PLE_HEAD_OFFSETS      : LLM_KV_ENGRAM_OFFSETS,     engram_offsets);
    ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP, engram_token_map);
    if (engram_ple_dialect) {
        if (pad_token >= engram_token_map.size()) {
            throw std::runtime_error(format("engram pad token %u is outside the token map", pad_token));
        }
        engram_pad_id = (uint32_t) engram_token_map[pad_token];
    }

    // the hash indexes straight into these, so a short array would read past the end
    const size_t n_bucket = (size_t) (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;

    if (engram_multipliers.size() != (size_t) engram_n_layer * hparams.engram_max_ngram_size) {
        throw std::runtime_error("engram multiplier count does not match layers * ngram size");
    }
    if (engram_primes.size() != (size_t) engram_n_layer * n_bucket ||
        engram_offsets.size() != engram_primes.size()) {
        throw std::runtime_error("engram prime or offset count does not match layers * buckets");
    }
    for (uint64_t p : engram_primes) {
        if (p == 0) {
            throw std::runtime_error("engram prime of zero would divide by zero in the hash");
        }
    }
}

void llama_model_deepseek41::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const int64_t n_embd_head   = hparams.n_embd_head_k();
    const int64_t o_groups      = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult       = hparams.dsv4_hc_mult;
    const int64_t hc_dim        = hc_mult * n_embd;
    const int64_t hc_mix_dim    = (2 + hc_mult) * hc_mult;
    const int64_t n_embd_indexer = hparams.indexer_head_size;

    if ((size_t) n_vocab > engram_token_map.size()) {
        throw std::runtime_error(format("engram token map has %zu entries, too few for %" PRId64 " tokens",
                                        engram_token_map.size(), n_vocab));
    }

    // Hot/cold routed experts for the engine's expert cache and host tier, as llama_model_glm5_next: the file keeps a
    // layer's experts hot first (scripts/flashnext/fn_permute_inplace.py) as one array per matrix, the hot count comes
    // from the file (expert_hot_count) or LLAMA_EXPERT_HOT / LLAMA_EXPERT_HOT_LAYERS ("il:n,..." or "n,n,..."), and the
    // cold part is cut off at load (split_single; resplit when the file already has the pair).
    std::vector<int64_t> n_hot_layer(n_layer, 0);
    int64_t n_spare = 0;
    {
        int64_t n_hot = hparams.n_expert_hot;
        if (getenv("LLAMA_EXPERT_HOT") != nullptr) {
            n_hot = std::max(0, atoi(getenv("LLAMA_EXPERT_HOT")));   // 0: no split, whatever the file says
        }
        for (int il = 0; il < n_layer; ++il) {
            n_hot_layer[il] = n_hot;
        }
        if (n_hot > 0 && getenv("LLAMA_EXPERT_HOT_LAYERS") != nullptr) {
            std::string spec = getenv("LLAMA_EXPERT_HOT_LAYERS");
            size_t pos = 0;
            int    il_next = 0;
            while (pos < spec.size()) {
                size_t end = spec.find(',', pos);
                if (end == std::string::npos) {
                    end = spec.size();
                }
                const std::string tok = spec.substr(pos, end - pos);
                pos = end + 1;
                if (tok.empty()) {
                    continue;
                }
                const size_t colon = tok.find(':');
                const int il = colon == std::string::npos ? il_next : atoi(tok.substr(0, colon).c_str());
                const int n  = atoi(tok.substr(colon == std::string::npos ? 0 : colon + 1).c_str());
                if (il < 0 || il >= n_layer || n < 1 || n >= (int) n_expert) {
                    throw std::runtime_error(format("LLAMA_EXPERT_HOT_LAYERS: bad entry '%s'", tok.c_str()));
                }
                n_hot_layer[il] = n;
                il_next = il + 1;
            }
        }
        if (n_hot > 0) {
            const bool ec_off = getenv("GGML_CUDA_EXPERT_CACHE") != nullptr && atoi(getenv("GGML_CUDA_EXPERT_CACHE")) == 0;
            n_spare = ec_off ? 0 : (getenv("LLAMA_EXPERT_SPARE") != nullptr ? std::max(0, atoi(getenv("LLAMA_EXPERT_SPARE"))) : 4);
            static const llm_tensor pairs[3][2] = {
                { LLM_TENSOR_FFN_DOWN_EXPS, LLM_TENSOR_FFN_DOWN_EXPS_COLD },
                { LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_GATE_EXPS_COLD },
                { LLM_TENSOR_FFN_UP_EXPS,   LLM_TENSOR_FFN_UP_EXPS_COLD   },
            };
            // LLAMA_EXPERT_ORDER=FILE.json (llama_read_expert_order): a stock file's experts loaded hot first, as
            // fn_permute_inplace.py writes them (runs/fn-m2/ds41_order.json is the order of our permuted Q2_K file); needs -lm none
            std::map<int, std::vector<int64_t>> orders;
            if (getenv("LLAMA_EXPERT_ORDER") != nullptr) {
                orders = llama_read_expert_order(getenv("LLAMA_EXPERT_ORDER"), n_expert);
            }
            int64_t total = 0;
            int n_padded = 0;
            int n_ordered = 0;
            for (int il = 0; il < n_layer; ++il) {
                total += n_hot_layer[il];
                const auto it_order = orders.find(il);
                const std::vector<int64_t> * order = it_order != orders.end() ? &it_order->second : nullptr;
                for (const auto & pair : pairs) {
                    const std::string hot  = tn(pair[0], "weight", il).str();
                    const std::string cold = tn(pair[1], "weight", il).str();
                    bool was_pair = true;
                    if (!ml.resplit(hot, cold, n_hot_layer[il], 2)) {
                        was_pair = false;
                        if (!ml.split_single(hot, cold, n_hot_layer[il], 2)) {
                            throw std::runtime_error(format("LLAMA_EXPERT_HOT: cannot cut the experts of layer %d at %" PRId64, il, n_hot_layer[il]));
                        }
                    }
                    if (order) {
                        // a file that already holds the pair was permuted when it was written: the order applies to one array
                        if (was_pair || !ml.gather_axis(hot, 2, *order) || !ml.gather_axis(cold, 2, *order)) {
                            throw std::runtime_error(format("LLAMA_EXPERT_ORDER: cannot order the experts of %s", hot.c_str()));
                        }
                    }
                    if (n_spare > 0) {
                        n_padded += ml.pad_dim(hot,  2, n_spare) ? 1 : 0;
                        n_padded += ml.pad_dim(cold, 2, n_spare) ? 1 : 0;
                    }
                }
                if (order) {
                    // the router's rows and both routing biases (text, vision) follow the experts
                    const std::string router = tn(LLM_TENSOR_FFN_GATE_INP, "weight", il).str();
                    if (!ml.gather_axis(router, 1, *order)) {
                        throw std::runtime_error(format("LLAMA_EXPERT_ORDER: cannot order the rows of %s", router.c_str()));
                    }
                    for (const llm_tensor b : { LLM_TENSOR_FFN_EXP_PROBS_B, LLM_TENSOR_FFN_EXP_PROBS_B_VL }) {
                        const std::string bias = tn(b, "bias", il).str();
                        if (ml.get_tensor_meta(bias.c_str()) != nullptr && !ml.gather_axis(bias, 0, *order)) {
                            throw std::runtime_error(format("LLAMA_EXPERT_ORDER: cannot order %s", bias.c_str()));
                        }
                    }
                    n_ordered++;
                }
            }
            if (!orders.empty()) {
                LLAMA_LOG_WARN("%s: expert order from %s: %d layers loaded in the hot-first order (%zu layers in the file)\n", __func__,
                        getenv("LLAMA_EXPERT_ORDER"), n_ordered, orders.size());
            }
            if (n_padded == 0) {
                n_spare = 0;
            }
            LLAMA_LOG_WARN("%s: %.1f hot experts per layer on average of %" PRId64 " (file: %u), %" PRId64 " spare slots per side\n", __func__,
                    (double) total/n_layer, (int64_t) n_expert, hparams.n_expert_hot, n_spare);
        }
    }

    // The engram tables as the graph reads them: one table per engram layer (blk.N.engram_embd) whose row offsets start at 0.
    // Files differ: ours have a table per layer and per-layer offsets; Unsloth's have one table of all layers
    // (per_layer_token_embd, the layers' rows one after the other) and offsets into it, engram_kv for engram_wkv and one
    // engram_gate = engram_q * engram_k (their converter folds the product, the only way the graph uses the two). First the
    // offsets go global (a layer whose offsets restart at 0 continues after the previous layer's last bucket), then a single
    // table is cut at the layers' first rows (split_single over the same file bytes) and every layer's offsets are rebased.
    {
        const size_t n_cols = (size_t) (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
        std::vector<uint64_t> start(engram_n_layer), end(engram_n_layer);
        for (uint32_t e = 0; e < engram_n_layer; ++e) {
            uint64_t lo = UINT64_MAX, hi = 0;
            for (size_t b = 0; b < n_cols; ++b) {
                lo = std::min(lo, engram_offsets[e*n_cols + b]);
                hi = std::max(hi, engram_offsets[e*n_cols + b] + engram_primes[e*n_cols + b]);
            }
            const uint64_t shift = e > 0 && lo < end[e - 1] ? end[e - 1] : 0;
            for (size_t b = 0; b < n_cols; ++b) {
                engram_offsets[e*n_cols + b] += shift;
            }
            start[e] = lo + shift;
            end[e]   = hi + shift;
            if (e > 0 && start[e] < end[e - 1]) {
                throw std::runtime_error(format("engram layer %u: its buckets overlap the previous layer's", hparams.engram_layer_ids[e]));
            }
        }
        const std::string single = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const std::string first  = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", (int) hparams.engram_layer_ids[0]).str();
        if (ml.get_weight(first.c_str()) == nullptr && ml.get_weight(single.c_str()) != nullptr) {
            if (!ml.rename_weight(single, first)) {
                throw std::runtime_error(format("cannot take %s as %s", single.c_str(), first.c_str()));
            }
            if (start[0] != 0) {
                throw std::runtime_error(format("%s: the first engram layer's buckets start at row %" PRIu64 ", not 0", single.c_str(), start[0]));
            }
            for (uint32_t e = 0; e + 1 < engram_n_layer; ++e) {
                const std::string cur  = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", (int) hparams.engram_layer_ids[e]).str();
                const std::string next = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", (int) hparams.engram_layer_ids[e + 1]).str();
                if (!ml.split_single(cur, next, (int64_t) (start[e + 1] - start[e]), 1)) {
                    throw std::runtime_error(format("cannot cut %s at row %" PRIu64, single.c_str(), start[e + 1]));
                }
            }
            LLAMA_LOG_WARN("%s: %s cut into %u engram tables (the first rows: %" PRIu64 " ...)\n", __func__, single.c_str(),
                    engram_n_layer, engram_n_layer > 1 ? start[1] : (uint64_t) 0);
        }
        for (uint32_t e = 0; e < engram_n_layer; ++e) {
            for (size_t b = 0; b < n_cols; ++b) {
                engram_offsets[e*n_cols + b] -= start[e];
            }
            const int il = (int) hparams.engram_layer_ids[e];
            ml.rename_weight(format("blk.%d.engram_kv.weight", il), tn(LLM_TENSOR_ENGRAM_WKV, "weight", il).str());
            if (ml.get_weight(tn(LLM_TENSOR_ENGRAM_Q, "weight", il).str().c_str()) == nullptr) {
                ml.rename_weight(format("blk.%d.engram_gate.weight", il), tn(LLM_TENSOR_ENGRAM_Q, "weight", il).str());
            }
        }
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        // the file lays wo_a out as (n_head * n_embd_head / o_groups, o_lora_rank * o_groups),
        // so reshape at load and keep the graph free of it
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        // Only the KV source layers carry a compressor, and only those with a ratio above 1 pool
        // with a gate, so both are optional rather than keyed off the ratio the way V4 does it.
        layer.attn_comp_wkv   = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,   "weight", i), {n_embd, n_embd_head}, TENSOR_NOT_REQUIRED);
        layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, n_embd_head}, TENSOR_NOT_REQUIRED);
        layer.attn_comp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM,  "weight", i), {n_embd_head}, TENSOR_NOT_REQUIRED);

        // An index source scores queries against shared index keys. Only a layer that also
        // compresses its own KV builds those keys; the rest read what an earlier layer published.
        layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, hparams.indexer_n_head * n_embd_indexer}, TENSOR_NOT_REQUIRED);
        layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, TENSOR_NOT_REQUIRED);
        layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd_head, n_embd_indexer}, TENSOR_NOT_REQUIRED);
        layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {n_embd_indexer}, TENSOR_NOT_REQUIRED);

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py#L813
        prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        // vision variant only: routing bias for image tokens
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        {
            const int64_t n_hot    = n_hot_layer[i];
            const int64_t n_s      = n_hot > 0 ? n_spare : 0;
            const int64_t n_exp_ho = n_hot > 0 ? n_hot + n_s : n_expert;

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_exp_ho}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_exp_ho}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_exp_ho}, 0);

            if (n_hot > 0) {
                // the cold experts: host memory of the layer's device (-ot _exps_cold=CUDA_Host), the host tier computes them
                layer.ffn_gate_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS_COLD, "weight", i), {n_embd,   n_ff_exp, n_expert - n_hot + n_s}, 0);
                layer.ffn_down_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_COLD, "weight", i), {n_ff_exp, n_embd,   n_expert - n_hot + n_s}, 0);
                layer.ffn_up_exps_cold   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_COLD,   "weight", i), {n_embd,   n_ff_exp, n_expert - n_hot + n_s}, 0);
                exps_cold[layer.ffn_down_exps] = layer.ffn_down_exps_cold;
                exps_cold[layer.ffn_gate_exps] = layer.ffn_gate_exps_cold;
                exps_cold[layer.ffn_up_exps]   = layer.ffn_up_exps_cold;
            }
        }

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);

        const int eg = engram_index(i);
        if (eg >= 0) {
            const int64_t n_cols = (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
            const int64_t key_len = hparams.engram_key_length;

            // The table has hundreds of millions of rows and is far too large to hold in memory,
            // but each token only touches n_cols of them, so read those rows on demand.
            const std::string embd_name = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i).str();
            const auto * embd_w = ml.get_weight(embd_name.c_str());

            // a row index is a bucket offset plus a hash, so the last bucket has to end inside
            uint64_t max_row = 0;
            for (int64_t b = 0; b < n_cols; ++b) {
                const size_t k = (size_t) eg*n_cols + b;
                max_row = std::max(max_row, engram_offsets[k] + engram_primes[k]);
            }

            // a model made in memory (llama_model_init_from_user) has no file to take the row count from
            if (embd_w == nullptr && !ml.files.empty()) {
                throw std::runtime_error(format("%s is missing", embd_name.c_str()));
            }
            const int64_t n_rows = embd_w != nullptr ? embd_w->tensor->ne[1] : (int64_t) max_row;
            if ((int64_t) max_row > n_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the engram buckets (%" PRIu64 ")",
                                                embd_name.c_str(), n_rows, max_row));
            }

            layer.engram_embd = create_tensor(tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i), {key_len, n_rows}, TENSOR_READ_LAZY);
            layer.engram_wkv  = create_tensor(tn(LLM_TENSOR_ENGRAM_WKV,  "weight", i), {n_cols * key_len, n_embd * (hc_mult + 1)}, 0);
            layer.engram_q    = create_tensor(tn(LLM_TENSOR_ENGRAM_Q,    "weight", i), {n_embd, hc_mult}, 0);
            // absent in Unsloth's files: their engram_gate (taken as engram_q above) is already the product q * k
            layer.engram_k    = create_tensor(tn(LLM_TENSOR_ENGRAM_K,    "weight", i), {n_embd, hc_mult}, TENSOR_NOT_REQUIRED);
        }

    }

    // Work out which layer publishes the stream each layer reads. Only a source carries a
    // compressor, only an index key owner carries indexer_attn_k, and only an index source
    // carries indexer_attn_q_b, so the file itself says which layer plays which role.
    hparams.dsv41_kv_source.fill(-1);
    hparams.dsv41_index_key_source.fill(-1);
    hparams.dsv41_topk_source.fill(-1);

    int32_t last_kv_source    = -1;
    int32_t last_key_owner    = -1;
    int32_t last_index_source = -1;

    for (int i = 0; i < n_layer; ++i) {
        const auto & layer = layers[i];

        if (layer.attn_comp_wkv)    { last_kv_source    = i; }
        if (layer.indexer_attn_k)   { last_key_owner    = i; }
        if (layer.indexer_attn_q_b) { last_index_source = i; }

        if (hparams.dsv4_compress_ratios[i] == 0) {
            // pure sliding window, no compressed stream to read
            continue;
        }

        if (last_kv_source < 0 || last_key_owner < 0 || last_index_source < 0) {
            throw std::runtime_error(format("layer %d reads a compressed stream before any layer publishes one", i));
        }

        // the row layout of a stream follows the ratio it was compressed at, so a reader that
        // disagrees with its source would index into rows that stand for different positions
        if (hparams.dsv4_compress_ratios[i] != hparams.dsv4_compress_ratios[last_kv_source]) {
            throw std::runtime_error(format("layer %d compresses at ratio %u but reads layer %d, compressed at %u",
                                            i, hparams.dsv4_compress_ratios[i],
                                            last_kv_source, hparams.dsv4_compress_ratios[last_kv_source]));
        }

        // the same holds for the picks a reader attends to: they are row numbers of a stream at the source's ratio
        if (hparams.dsv4_compress_ratios[i] != hparams.dsv4_compress_ratios[last_index_source]) {
            throw std::runtime_error(format("layer %d compresses at ratio %u but attends to the picks of layer %d, compressed at %u",
                                            i, hparams.dsv4_compress_ratios[i],
                                            last_index_source, hparams.dsv4_compress_ratios[last_index_source]));
        }

        hparams.dsv41_kv_source[i]        = last_kv_source;
        hparams.dsv41_index_key_source[i] = last_key_owner;
        hparams.dsv41_topk_source[i]      = last_index_source;
    }

    // The exact long-prompt layer skip needs a last stream source with layers after it (see the graph constructor): the
    // layers after it must not publish anything themselves
    hparams.dsv41_skip_src  = -1;
    hparams.dsv41_skip_tail = 0;
    {
        int32_t src = -1;
        for (int i = 0; i < n_layer; ++i) {
            if (hparams.dsv41_is_kv_source(i) || hparams.dsv41_owns_index_k(i)) {
                src = i;
            }
        }
        if (src >= 0 && src < n_layer - 1 && hparams.n_swa > 0) {
            hparams.dsv41_skip_src  = src;
            hparams.dsv41_skip_tail = (uint32_t) (n_layer - src)*(hparams.n_swa - 1) + hparams.n_swa;
        }
        // WARN: the server log drops the loader's INFO lines
        if (getenv("LLAMA_DSV41_LAYER_SKIP") != nullptr && atoi(getenv("LLAMA_DSV41_LAYER_SKIP")) != 0) {
            if (hparams.dsv41_skip_src >= 0) {
                LLAMA_LOG_WARN("%s: long-prompt layer skip: last stream source is layer %d of %d, the layers after it run in full on the last %u rows of a prompt only\n",
                        __func__, hparams.dsv41_skip_src, (int) n_layer, hparams.dsv41_skip_tail);
            } else {
                LLAMA_LOG_WARN("%s: long-prompt layer skip: no layer after the last stream source (layer %d), nothing to skip\n", __func__, src);
            }
        }
    }

    // a compressor with no gate only makes sense where there is nothing to pool
    for (int i = 0; i < n_layer; ++i) {
        if (hparams.dsv41_is_kv_source(i) && !layers[i].attn_comp_wgate && hparams.dsv4_compress_ratios[i] != 1) {
            throw std::runtime_error(format("layer %d compresses %u tokens per row but has no pooling gate",
                                            i, hparams.dsv4_compress_ratios[i]));
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

static bool dsv41_can_use_engram_direct(
        const llama_model_deepseek41 & pmodel,
        const llama_ubatch & ubatch,
        const std::vector<int> & engram_layers) {
    static const bool enabled = getenv("LLAMA_ENGRAM_INPUT_DIRECT") == nullptr ||
                                atoi(getenv("LLAMA_ENGRAM_INPUT_DIRECT")) != 0;
    if (!enabled || ubatch.token == nullptr || engram_layers.empty() || ubatch.n_tokens > 16) {
        return false;
    }
    ggml_type first_type = GGML_TYPE_COUNT;
    for (int il : engram_layers) {
        const ggml_tensor * tbl = pmodel.layers[il].engram_embd;
        if (tbl == nullptr || tbl->data == nullptr || tbl->buffer == nullptr ||
                !ggml_backend_buffer_is_host(tbl->buffer) ||
                ggml_get_type_traits(tbl->type)->to_float == nullptr) {
            return false;
        }
        if (first_type == GGML_TYPE_COUNT) {
            first_type = tbl->type;
        } else if (tbl->type != first_type) {
            return false;
        }
    }
    return true;
}

static void dsv41_engram_hash_layer(
        const llama_model_deepseek41 & pmodel,
        const llama_ubatch & ubatch,
        const std::vector<llama_token> & prev,
        int eg,
        std::vector<int32_t> & idx) {
    const auto & hp = pmodel.hparams;

    const int64_t n_tokens = ubatch.n_tokens;
    const int64_t n_gram   = hp.engram_max_ngram_size;
    const int64_t n_heads  = hp.engram_n_head;
    const int64_t n_cols   = (n_gram - 1) * n_heads;
    const int64_t n_prev   = n_gram - 1;

    const uint64_t * mult   = pmodel.engram_multipliers.data() + (size_t) eg*n_gram;
    const uint64_t * prime  = pmodel.engram_primes.data()      + (size_t) eg*n_cols;
    const uint64_t * offset = pmodel.engram_offsets.data()     + (size_t) eg*n_cols;

    const int32_t pad = (int32_t) pmodel.engram_pad_id;
    auto map_of = [&](llama_token t) -> uint64_t {
        if (t < 0 || (size_t) t >= pmodel.engram_token_map.size()) {
            return (uint64_t) pad;
        }
        return (uint64_t) pmodel.engram_token_map[t];
    };

    idx.resize((size_t) (n_cols * n_tokens));

    for (int64_t i = 0; i < n_tokens; ++i) {
        // look-back stops at the start of the sequence or an embedding position; everything from there on reads as padding
        std::vector<uint64_t> ctx(n_gram);
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        bool blocked = is_embd;
        ctx[0] = blocked ? (uint64_t) pad : map_of(ubatch.token[i]);
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = blocked ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            blocked = blocked || t < 0;
            ctx[s] = blocked ? (uint64_t) pad : map_of(t);
        }

        // compressed ids stay under 2^17 and the multipliers under 2^37, so no product overflows
        uint64_t rolling = ctx[0] * mult[0];
        for (int64_t s = 1; s < n_gram; ++s) {
            rolling ^= ctx[s] * mult[s];

            for (int64_t h = 0; h < n_heads; ++h) {
                const int64_t b = (s - 1)*n_heads + h;
                idx[i*n_cols + b] = (int32_t) (rolling % prime[b] + offset[b]);
            }
        }
    }
}

// Engram n-gram hash: each token gathers n_cols rows of this layer's table.
//   rolling_i = (t[0]*m[0]) ^ ... ^ (t[i]*m[i]);  row = rolling_i % prime[i][h] + offset[i][h]
// The hash runs host-side because ggml has no 64 bit integers and no xor. Look-back stops at the
// start of the sequence, and the compressed token map folds case and accents together first.
class llm_graph_input_engram : public llm_graph_input_i {
public:
    llm_graph_input_engram(const llama_model_deepseek41 & pmodel,
                           const llama_kv_cache_dsv4_raw_context * mctx,
                           int eg) : pmodel(pmodel), mctx(mctx), eg(eg) {}
    virtual ~llm_graph_input_engram() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx)->get_raw();
        const int64_t n_cols = (pmodel.hparams.engram_max_ngram_size - 1) * pmodel.hparams.engram_n_head;
        return params.ubatch.token != nullptr &&
               rows->ne[0] == n_cols * params.ubatch.n_tokens &&
               !dsv41_can_use_engram_direct(pmodel, params.ubatch, { (int) pmodel.hparams.engram_layer_ids[eg] });
    }

    ggml_tensor * rows = nullptr;   // I32 [n_cols * n_tokens]

    const llama_model_deepseek41 & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_dsv4_raw_context * mctx;

    // which engram layer this is, so the right multipliers and buckets are used
    const int eg;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_engram::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_prev   = hp.engram_max_ngram_size - 1;

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "engram n-gram lookups do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    std::vector<int32_t> idx;
    dsv41_engram_hash_layer(pmodel, *ubatch, prev, eg, idx);

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));

    // the table is read lazily from the mapped file (TENSOR_READ_LAZY): ask for all the rows of this ubatch at once, so a
    // cold table is read with many requests in flight instead of one page fault at a time inside the gather. A 128-token
    // prompt ubatch reads ~2K random rows; on a SATA disk the serial faults cost ~18% of the prompt time (2-node DeepSeek)
    static const bool no_prefetch = getenv("LLAMA_ENGRAM_NO_PREFETCH") != nullptr && atoi(getenv("LLAMA_ENGRAM_NO_PREFETCH")) != 0;
    if (!no_prefetch) {
        llama_prefetch_rows(pmodel.layers[pmodel.hparams.engram_layer_ids[eg]].engram_embd, idx.data(), idx.size());
    }
}

struct engram_deq_pool {
    struct job_desc {
        int64_t hd = 0;
        ggml_to_float_t to_float = nullptr;
        const std::pair<const char *, float *> * items = nullptr;
        size_t n_items = 0;
    };

    int n_threads = 1;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    job_desc cur_job;
    std::vector<std::thread> workers;

    static engram_deq_pool & get() {
        static engram_deq_pool pool;
        return pool;
    }

    engram_deq_pool() {
        const char * e = getenv("LLAMA_ENGRAM_DEQ_THREADS");
        int nt = e ? atoi(e) : 4;
        if (nt < 1) {
            nt = 1;
        }
        if (nt > 8) {
            nt = 8;
        }
        n_threads = nt;
        workers.reserve((size_t) (n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~engram_deq_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    void exec_chunk(const job_desc & j, int tid) const {
        const size_t n = j.n_items;
        const size_t chunk = (n + (size_t) n_threads - 1) / (size_t) n_threads;
        const size_t beg = (size_t) tid * chunk;
        const size_t end = std::min(n, beg + chunk);
        for (size_t k = beg; k < end; ++k) {
            const auto & it = j.items[k];
            j.to_float(it.first, it.second, j.hd);
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t ep = epoch.load(std::memory_order_acquire);
            if (ep == seen) {
                for (int s = 0; s < 5000; ++s) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    ep = epoch.load(std::memory_order_acquire);
                    if (ep != seen || stop.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }
            if (ep == seen && !stop.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() {
                    return epoch.load(std::memory_order_acquire) != seen || stop.load(std::memory_order_acquire);
                });
                ep = epoch.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire) && ep == seen) {
                return;
            }
            seen = ep;
            exec_chunk(cur_job, tid);
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void run(int64_t hd, ggml_to_float_t to_float,
             const std::pair<const char *, float *> * items, size_t n_items) {
        if (n_items == 0) {
            return;
        }
        if (n_threads <= 1 || n_items < 16) {
            for (size_t k = 0; k < n_items; ++k) {
                to_float(items[k].first, items[k].second, hd);
            }
            return;
        }
        cur_job = { hd, to_float, items, n_items };
        done.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx);
            epoch.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        exec_chunk(cur_job, 0);
        while (done.load(std::memory_order_acquire) != n_threads - 1) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }
};

static bool dsv41_can_use_tok_direct(
        const llama_model_deepseek41 & pmodel,
        const llama_ubatch & ubatch,
        const llama_adapter_lora_map * loras) {
    static const bool enabled = getenv("LLAMA_TOK_EMBD_DIRECT") == nullptr ||
                                atoi(getenv("LLAMA_TOK_EMBD_DIRECT")) != 0;
    return enabled &&
           ubatch.token != nullptr && !ubatch.has_embd() &&
           ubatch.n_tokens <= 16 &&
           (loras == nullptr || loras->empty()) &&
           pmodel.hdmd.inv.empty() &&
           pmodel.hparams.n_embd_inp() == pmodel.hparams.n_embd &&
           pmodel.tok_embd != nullptr && pmodel.tok_embd->data != nullptr &&
           pmodel.tok_embd->buffer != nullptr &&
           ggml_backend_buffer_is_host(pmodel.tok_embd->buffer) &&
           ggml_get_type_traits(pmodel.tok_embd->type)->to_float != nullptr;
}

class llm_graph_input_tok_direct : public llm_graph_input_i {
public:
    explicit llm_graph_input_tok_direct(const llama_model_deepseek41 & pmodel)
        : pmodel(pmodel) {}
    virtual ~llm_graph_input_tok_direct() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (tok_direct_rows == nullptr || tok_direct_rows->buffer == nullptr || ubatch->token == nullptr) {
            return;
        }
        static const bool w6e_prof = getenv("LLAMA_W6E_PROF") != nullptr && atoi(getenv("LLAMA_W6E_PROF")) != 0;
        static int w6e_tok_logs = 0;
        const bool do_log = w6e_prof && ubatch->n_tokens <= 16 && (w6e_tok_logs < 12);
        const int64_t t0 = do_log ? ggml_time_us() : 0;

        const ggml_tensor * tbl = pmodel.tok_embd;
        const auto to_float = ggml_get_type_traits(tbl->type)->to_float;
        const int64_t ne0 = tbl->ne[0];
        const size_t row_nb = tbl->nb[1];
        const char * base = (const char *) tbl->data;
        static thread_local std::vector<float> tbuf;
        tbuf.resize((size_t) ne0 * ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const llama_token r = ubatch->token[i];
            GGML_ASSERT(r >= 0 && r < tbl->ne[1]);
            to_float(base + (size_t) r * row_nb, tbuf.data() + (size_t) i * ne0, ne0);
        }
        ggml_backend_tensor_set(tok_direct_rows, tbuf.data(), 0, tbuf.size() * sizeof(float));

        if (do_log) {
            ++w6e_tok_logs;
            fprintf(stderr, "[W6E_INP_DS41] nt=%u tok=%.2fms\n",
                    ubatch->n_tokens, (ggml_time_us() - t0) / 1000.0);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return tok_direct_rows != nullptr &&
               tok_direct_rows->ne[1] == (int64_t) params.ubatch.n_tokens &&
               dsv41_can_use_tok_direct(pmodel, params.ubatch, params.loras);
    }

    ggml_tensor * tok_direct_rows = nullptr; // F32 [n_embd, n_tokens]
    const llama_model_deepseek41 & pmodel;
};

class llm_graph_input_engram_direct : public llm_graph_input_i {
public:
    llm_graph_input_engram_direct(const llama_model_deepseek41 & pmodel,
                                  const llama_kv_cache_dsv4_raw_context * mctx,
                                  std::vector<int> engram_layers)
        : pmodel(pmodel), mctx(mctx), engram_layers(std::move(engram_layers)) {}
    virtual ~llm_graph_input_engram_direct() = default;

    void set_input(const llama_ubatch * ubatch) override {
        static const bool w6e_prof = getenv("LLAMA_W6E_PROF") != nullptr && atoi(getenv("LLAMA_W6E_PROF")) != 0;
        static int w6e_eng_logs = 0;
        const bool do_log = w6e_prof && ubatch->n_tokens <= 16 && (w6e_eng_logs < 12);
        const int64_t ti0 = do_log ? ggml_time_us() : 0;

        const auto & hp = pmodel.hparams;
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_gram   = hp.engram_max_ngram_size;
        const int64_t n_heads  = hp.engram_n_head;
        const int64_t n_cols   = (n_gram - 1) * n_heads;
        const int64_t n_prev   = n_gram - 1;
        const int64_t key_len  = hp.engram_key_length;

        GGML_ASSERT(mctx != nullptr);
        GGML_ASSERT(engram_direct_rows != nullptr && engram_direct_rows->buffer != nullptr);

        for (int64_t i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "engram n-gram lookups do not support tokens shared by multiple sequences");
        }

        mctx->get_prev_tokens(*ubatch, n_prev, prev);

        const size_t per_layer = (size_t) n_cols * (size_t) n_tokens;
        static thread_local std::vector<float> buf;
        buf.resize((size_t) key_len * per_layer * engram_layers.size());

        static const bool shard_engram = getenv("LLAMA_DS41_SHARD_ENGRAM_KV") == nullptr ||
                                         atoi(getenv("LLAMA_DS41_SHARD_ENGRAM_KV")) != 0;
        static const int k3_rank = []() -> int {
            const char * e = getenv("GGML_CUDA_K3_RANK");
            return e ? atoi(e) : -1;
        }();
        const bool partial_heads = shard_engram && k3_rank >= 0 && k3_rank < 3 && (n_cols % 6 == 0) &&
                                   (n_cols * key_len == 6144);
        const int64_t h0 = partial_heads ? (int64_t) k3_rank * (n_cols / 3) : 0;
        const int64_t h1 = partial_heads ? (int64_t) (k3_rank + 1) * (n_cols / 3) : n_cols;

        static thread_local std::vector<std::pair<const char *, float *>> work;
        work.clear();
        work.reserve((size_t) (h1 - h0) * (size_t) n_tokens * engram_layers.size());

        std::vector<int32_t> idx;
        ggml_to_float_t to_float = nullptr;
        int64_t hash_us_acc = 0;

        for (size_t e_idx = 0; e_idx < engram_layers.size(); ++e_idx) {
            const int il = engram_layers[e_idx];
            const int eg = pmodel.engram_index(il);
            const int64_t th0 = do_log ? ggml_time_us() : 0;
            dsv41_engram_hash_layer(pmodel, *ubatch, prev, eg, idx);
            if (do_log) {
                hash_us_acc += ggml_time_us() - th0;
            }
            GGML_ASSERT(idx.size() == per_layer);

            const ggml_tensor * tbl = pmodel.layers[il].engram_embd;
            if (to_float == nullptr) {
                to_float = ggml_get_type_traits(tbl->type)->to_float;
            }
            const size_t row_nb = tbl->nb[1];
            const char * base   = (const char *) tbl->data;
            float * dst_e       = buf.data() + e_idx * per_layer * (size_t) key_len;

            for (size_t k = 0; k < idx.size(); ++k) {
                const int64_t b = (int64_t) (k % (size_t) n_cols);
                if (b < h0 || b >= h1) {
                    continue;
                }
                const int32_t r = idx[k];
                GGML_ASSERT(r >= 0 && r < tbl->ne[1]);
                work.emplace_back(base + (size_t) r * row_nb, dst_e + k * (size_t) key_len);
            }
        }

        const int64_t td0 = do_log ? ggml_time_us() : 0;
        if (to_float != nullptr) {
            engram_deq_pool::get().run(key_len, to_float, work.data(), work.size());
        }
        const int64_t td1 = do_log ? ggml_time_us() : 0;

        ggml_backend_tensor_set(engram_direct_rows, buf.data(), 0, buf.size() * sizeof(float));

        if (do_log) {
            const int64_t ti_end = ggml_time_us();
            ++w6e_eng_logs;
            fprintf(stderr, "[W6E_INP_DS41] nt=%u eng_hash=%.2fms eng_deq=%.2fms eng_h2d=%.2fms tot=%.2fms\n",
                    ubatch->n_tokens,
                    hash_us_acc / 1000.0,
                    (td1 - td0) / 1000.0,
                    (ti_end - td1) / 1000.0,
                    (ti_end - ti0) / 1000.0);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx)->get_raw();
        return engram_direct_rows != nullptr &&
               engram_direct_rows->ne[1] == (int64_t) params.ubatch.n_tokens &&
               dsv41_can_use_engram_direct(pmodel, params.ubatch, engram_layers);
    }

    ggml_tensor * engram_direct_rows = nullptr; // F32 [n_cols * key_len, n_tokens, n_engram_layers]
    std::vector<int> engram_layers;
    const llama_model_deepseek41 & pmodel;
    const llama_kv_cache_dsv4_raw_context * mctx;
    std::vector<llama_token> prev;
};

// Per-token mask for mixed batches (tokens + image embeddings): zeros Engram's gate on embedding positions.
class llm_graph_input_engram_keep : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        if (!keep || !keep->buffer) {
            return;
        }
        std::vector<float> vals(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            vals[i] = is_embd ? 0.0f : 1.0f;
        }
        ggml_backend_tensor_set(keep, vals.data(), 0, vals.size()*sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return keep != nullptr &&
               params.ubatch.token != nullptr &&
               params.ubatch.embd != nullptr &&
               keep->ne[2] == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * keep = nullptr; // F32 [1, 1, n_tokens]
};

ggml_tensor * llama_model_deepseek41::graph::build_inp_engram(
        const llama_model & model,
        int il) {
    const auto & pmodel = static_cast<const llama_model_deepseek41 &>(model);

    const int64_t n_cols  = (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
    const int64_t key_len = hparams.engram_key_length;

    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_engram>(pmodel, mctx_cur->get_raw(), pmodel.engram_index(il));

    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols * n_tokens);
    ggml_set_input(inp->rows);
    ggml_tensor * rows = inp->rows;
    res->add_input(std::move(inp));

    // gather then flatten, laying the buckets out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.layers[il].engram_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, key_len * n_cols, n_tokens);
    cb(emb, "engram_embd", il);

    return emb;
}

ggml_tensor * llama_model_deepseek41::graph::build_engram(
        const llama_model & model,
        ggml_tensor * x,
        ggml_tensor * emb,
        ggml_tensor * keep,
        int il) const {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc*n_embd;
    const int64_t nt     = x->ne[2];

    // one projection makes a key per hc copy plus one value they all share
    ggml_tensor * kv = build_lora_mm(model.layers[il].engram_wkv, emb);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, hc_dim, nt, kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, n_embd, nt, kv->nb[1], hc_dim*kv->nb[0]));

    // The gate scales reach ggml_mul, which takes only f32, and a file quantized before
    // llama-quant.cpp learned to skip them carries them quantized. get_rows dequantizes.
    auto as_f32 = [&](ggml_tensor * w) {
        if (w->type == GGML_TYPE_F32) {
            return w;
        }
        ggml_tensor * ids = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) w->ne[1], 1.0f), GGML_TYPE_I32);
        return ggml_get_rows(ctx0, w, ids);
    };

    // normalized per (token, hc copy) over n_embd, not jointly over the copies. The reference
    // keeps engram_q and engram_k apart but only ever uses their product, so applying one to each
    // side of the dot product gives the same result.
    auto grouped_norm = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_reshape_3d(ctx0, t, n_embd, hc, nt);
        t = ggml_rms_norm(ctx0, t, norm_rms_eps);
        t = ggml_reshape_2d(ctx0, t, hc_dim, nt);
        t = ggml_mul(ctx0, t, ggml_reshape_2d(ctx0, w, hc_dim, 1));
        return ggml_reshape_3d(ctx0, t, n_embd, hc, nt);
    };

    ggml_tensor * k = model.layers[il].engram_k ? grouped_norm(key, as_f32(model.layers[il].engram_k))
                                                : ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, key, n_embd, hc, nt), norm_rms_eps);
    ggml_tensor * q = grouped_norm(x,   as_f32(model.layers[il].engram_q));

    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, q));
    s = ggml_scale(ctx0, s, 1.0f/sqrtf((float) n_embd));

    // signed square root before the sigmoid, matching the training kernel.
    // The reference uses copysign, which treats +0 as positive where ggml_sgn gives 0, so a dot
    // product of exactly zero gates 0.5 here against 0.50025 there. qwen4exp's PLE gate is built
    // the same way.
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    if (keep != nullptr) {
        gate = ggml_mul(ctx0, gate, keep);
    }
    cb(gate, "engram_gate", il);

    // the value is shared across the copies, only the gate differs
    ggml_tensor * v = ggml_reshape_3d(ctx0, value, n_embd, 1, nt);
    v = ggml_repeat_4d(ctx0, v, n_embd, hc, nt, 1);

    return ggml_add(ctx0, x, ggml_mul(ctx0, v, gate));
}

// Rope settings for one layer. A layer that reads a compressed stream rotates with the
// compressor's base and YaRN; a plain sliding window layer rotates with the model's.
struct dsv41_rope_cfg {
    float   base;
    float   scale;
    float   ext_factor;
    float   attn_factor;
    float   beta_fast;
    float   beta_slow;
    int32_t n_ctx_orig;
};

dsv41_rope_cfg llama_model_deepseek41::graph::rope_cfg(int il) const {
    if (hparams.dsv4_compress_ratios[il] == 0) {
        return { freq_base, 1.0f, 0.0f, dsv4_rope_attn_factor(1.0f, 0.0f), 0.0f, 0.0f, 0 };
    }

    return {
        hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
        dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow, n_ctx_orig,
    };
}

// Undo the rotation the query carried into attention, then the grouped output projection. wo_a is
// block diagonal over groups, each projecting only its own heads, hence a batched mul_mat.
ggml_tensor * llama_model_deepseek41::graph::build_attention_tail(
        const llama_model & model,
        ggml_tensor * out,
        ggml_tensor * inp_pos,
        int64_t nt,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim      = (n_head/n_groups)*n_embd_head;

    const dsv41_rope_cfg rc = rope_cfg(il);

    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    out = ggml_rope_set_offset(out, n_embd_head_nope);
    cb(out, "attn_derope", il);

    out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, nt);
    out = ggml_permute(ctx0, out, 0, 2, 1, 3);

    ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
    cb(oa, "attn_wo_a", il);

    oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
    oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "attn_out", il);

    return out;
}

// Score this layer's queries against the shared index keys and keep the best compressed positions.
// The keys were published by an earlier layer, so this only builds the query side.
ggml_tensor * llama_model_deepseek41::graph::build_indexer_top_k(
        const llama_model & model,
        llm_graph_input_dsv4 * inp_dsv4,
        const llm_graph_input_dsv4::comp_input & inp_comp,
        ggml_tensor * qr,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il,
        ggml_tensor * iq_mm,
        ggml_tensor * iw_mm) const {
    const auto & layer = model.layers[il];

    const int64_t n_idx_head      = hparams.indexer_n_head;
    const int64_t n_idx_head_dim  = hparams.indexer_head_size;
    const int64_t n_idx_head_rope = hparams.n_rot();
    const int64_t n_idx_head_nope = n_idx_head_dim - n_idx_head_rope;
    const int64_t nt              = cur->ne[1];

    GGML_ASSERT(inp_comp.kq_mask);
    GGML_ASSERT(n_idx_head_dim >= n_idx_head_rope);

    ggml_tensor * idx_q = iq_mm ? iq_mm : build_lora_mm(layer.indexer_attn_q_b, qr);
    idx_q = ggml_reshape_3d(ctx0, idx_q, n_idx_head_dim, n_idx_head, nt);
    idx_q = ggml_rope_ext(ctx0, idx_q, inp_pos, nullptr, n_idx_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    idx_q = ggml_rope_set_offset(idx_q, n_idx_head_nope);
    cb(idx_q, "idx_q", il);

    ggml_tensor * idx_k_rot = dsv41_rot(inp_dsv4->get_lid().k_rot, il, hparams.dsv41_index_key_source[il]);
    if (idx_k_rot) {
        idx_q = llama_mul_mat_hadamard(ctx0, idx_q, idx_k_rot);
        cb(idx_q, "idx_q_rot", il);
    }

    // one weight per head, scaled so the score matches the reference's
    // softmax_scale * n_heads**-0.5
    ggml_tensor * idx_w = iw_mm ? iw_mm : build_lora_mm(layer.indexer_proj, cur);
    idx_w = ggml_scale(ctx0, idx_w, 1.0f/sqrtf(float(n_idx_head_dim*n_idx_head)));
    cb(idx_w, "idx_weights", il);

    const int64_t n_comp = inp_comp.kq_mask->ne[0];
    GGML_ASSERT(n_comp > 0);

    // one view per key owner, shared by every layer that reads its keys (see idx_k_views)
    const int idx_owner = hparams.dsv41_index_key_source[il] >= 0 ? hparams.dsv41_index_key_source[il] : il;
    if (idx_k_views.size() < (size_t) n_layer) {
        idx_k_views.resize(n_layer, nullptr);
    }
    ggml_tensor * idx_k = idx_k_views[idx_owner];
    if (idx_k == nullptr || idx_k->ne[2] != n_comp) {
        idx_k = inp_dsv4->mctx->get_lid()->get_k(ctx0, il);
        GGML_ASSERT(n_comp <= idx_k->ne[2]);

        idx_k = ggml_view_4d(ctx0, idx_k,
                idx_k->ne[0], idx_k->ne[1], n_comp, idx_k->ne[3],
                idx_k->nb[1], idx_k->nb[2], idx_k->nb[3], 0);
        cb(idx_k, "idx_k", idx_owner);
        idx_k_views[idx_owner] = idx_k;
    }

    const int64_t n_stream = idx_k->ne[3];
    idx_q = ggml_view_4d(ctx0, idx_q,
            idx_q->ne[0], idx_q->ne[1], idx_q->ne[2]/n_stream, n_stream,
            idx_q->nb[1], idx_q->nb[2], idx_q->nb[3]/n_stream, 0);
    idx_w = ggml_view_4d(ctx0, idx_w,
            idx_w->ne[0], idx_w->ne[1]/n_stream, idx_w->ne[2], n_stream,
            idx_w->nb[1], idx_w->nb[2]/n_stream, idx_w->nb[3]/n_stream, 0);

    // The fused op needs an F16 mask, which the attention mask is when flash attention is on. It
    // spares the two F32 copies of the per-head scores the chain holds, 256 B per (row, token).
    static const bool allow_fused = dsv41_env_on("LLAMA_DSV41_FUSED_LID");

    ggml_tensor * score = nullptr;

    if (allow_fused && inp_comp.kq_mask->type == GGML_TYPE_F16) {
        score = ggml_lightning_indexer(ctx0, idx_q, idx_k, idx_w, inp_comp.kq_mask);
    } else {
        idx_q = ggml_permute(ctx0, idx_q, 0, 2, 1, 3);
        idx_k = ggml_permute(ctx0, idx_k, 0, 2, 1, 3);

        score = ggml_mul_mat(ctx0, idx_k, idx_q);
        score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3));

        score = ggml_relu(ctx0, score);
        score = ggml_mul(ctx0, score, idx_w);
        score = ggml_sum_rows(ctx0, score);
        score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3));

        // the attention mask is F16 when flash attention is on, and this score is F32. the mask only
        // ever holds 0 or -inf, so widening it is exact.
        ggml_tensor * mask = inp_comp.kq_mask;
        if (mask->type != score->type) {
            mask = ggml_cast(ctx0, mask, score->type);
        }

        score = ggml_add(ctx0, score, mask);
    }
    cb(score, "idx_score", il);

    const uint32_t n_top_k = score->ne[0] < hparams.indexer_top_k ? score->ne[0] : hparams.indexer_top_k;

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
    cb(top_k, "idx_top_k", il);

    return top_k;
}

// DeepSeek-V4.1 attention: a sliding window of raw KV, plus, where the layer uses one, the
// compressed positions the indexer picked, concatenated into a single masked attention.
//
// Only a source layer compresses. The layers after it read the same rows, which the KV cache
// hands them through the reuse callback, so a reader builds no compressor at all.
//
// Only an index source runs the indexer. The layers after it attend to the rows it picked, as the
// reference does (it hands the picks down the stack and never rescores), so a reader builds no
// indexer either and shares the mask its source built.
ggml_tensor * llama_model_deepseek41::graph::build_attention_v41(
        const llama_model & model,
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il,
        bool kv_only) {
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t nt               = cur->ne[1];
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % hparams.dsv4_o_group_count == 0);

    const dsv41_rope_cfg rc = rope_cfg(il);

    // The plan slot follows the ratio, since a plan encodes how many tokens make a row. The rows
    // themselves always live in the CSA cache, and the index keys in the indexer cache, whichever
    // plan produced them.
    const bool use_csa = ratio != 0 && (uint32_t) ratio == inp_dsv4->mctx->get_csa_state()->get_ratio();
    const llm_graph_input_dsv4::comp_input * inp_comp_ptr = ratio != 0
        ? (use_csa ? &inp_dsv4->get_csa() : &inp_dsv4->get_hca())
        : nullptr;
    const llama_dsv4_comp_state * comp_state = ratio != 0
        ? (use_csa ? inp_dsv4->mctx->get_csa_state() : inp_dsv4->mctx->get_hca_state())
        : nullptr;

    static const bool hoist_attn_mm = getenv("LLAMA_DS41_HOIST_ATTN_MM") == nullptr ||
                                      atoi(getenv("LLAMA_DS41_HOIST_ATTN_MM")) != 0;
    const bool has_comp_write = ratio != 0 && hparams.dsv41_is_kv_source(il) && inp_comp_ptr->state_pos != nullptr;
    const bool has_idx_q      = ratio != 0 && !kv_only && hparams.dsv41_is_index_source(il) && inp_comp_ptr->kq_mask != nullptr;

    ggml_tensor * wq_a_mm        = nullptr;
    ggml_tensor * wkv_mm         = nullptr;
    ggml_tensor * state_kv_mm    = nullptr;
    ggml_tensor * state_score_mm = nullptr;
    ggml_tensor * iw_mm          = nullptr;
    ggml_tensor * wq_b_mm        = nullptr;
    ggml_tensor * iq_mm          = nullptr;

    if (hoist_attn_mm) {
        wq_a_mm = build_lora_mm(layer.wq_a, cur);
        wkv_mm  = build_lora_mm(layer.wkv, cur);
        ggml_build_forward_expand(gf, wq_a_mm);
        ggml_build_forward_expand(gf, wkv_mm);
        if (has_comp_write) {
            state_kv_mm = build_lora_mm(layer.attn_comp_wkv, cur);
            ggml_build_forward_expand(gf, state_kv_mm);
            if (layer.attn_comp_wgate) {
                state_score_mm = build_lora_mm(layer.attn_comp_wgate, cur);
                ggml_build_forward_expand(gf, state_score_mm);
            }
        }
        if (has_idx_q) {
            iw_mm = build_lora_mm(layer.indexer_proj, cur);
            ggml_build_forward_expand(gf, iw_mm);
        }
    }

    // Query. V4 normalizes again after wq_b; V4.1 normalizes only the low rank part.
    ggml_tensor * qr = wq_a_mm ? wq_a_mm : build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr", il);

    if (hoist_attn_mm && has_idx_q) {
        wq_b_mm = build_lora_mm(layer.wq_b, qr);
        iq_mm   = build_lora_mm(layer.indexer_attn_q_b, qr);
        ggml_build_forward_expand(gf, wq_b_mm);
        ggml_build_forward_expand(gf, iq_mm);
    }

    ggml_tensor * q = wq_b_mm ? wq_b_mm : build_lora_mm(layer.wq_b, qr);
    q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, nt);
    q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    q = ggml_rope_set_offset(q, n_embd_head - n_embd_head_rope);
    cb(q, "q", il);

    // the sliding window KV, which every layer keeps for itself
    ggml_tensor * kv = wkv_mm ? wkv_mm : build_lora_mm(layer.wkv, cur);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt);
    kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    kv = ggml_rope_set_offset(kv, n_embd_head - n_embd_head_rope);
    cb(kv, "kv", il);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    ggml_tensor * out = nullptr;

    if (ratio == 0) {
        // no compressed stream, so this layer sees only its own window
        out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks, kq_scale, il);

        return build_attention_tail(model, out, inp_pos, nt, il);
    }

    const auto & inp_comp = *inp_comp_ptr;

    GGML_ASSERT(inp_comp.kq_mask && "a compressed layer needs a plan for its ratio");

    if (hparams.dsv41_is_kv_source(il) && inp_comp.state_pos) {
        ggml_tensor * state_kv = state_kv_mm ? state_kv_mm : build_lora_mm(layer.attn_comp_wkv, cur);
        cb(state_kv, "comp_state_kv", il);

        // At ratio 1 there is nothing to pool and the file carries no gate. The softmax below
        // then runs over a single element and returns 1.0 whatever the score holds, so the
        // values reach the cache unweighted, which is what a plain projection means.
        ggml_tensor * state_score = layer.attn_comp_wgate
            ? (state_score_mm ? state_score_mm : build_lora_mm(layer.attn_comp_wgate, cur))
            : state_kv;
        cb(state_score, "comp_state_score", il);

        const dsv4_state_tensors restored = dsv4_build_state_restore(ctx0, inp_comp, comp_state, il);

        ggml_tensor * base_kv = dsv4_view_2d(
                ctx0, restored.kv, restored.kv->ne[0], comp_state->get_n_rows(), 0);
        ggml_tensor * base_score = dsv4_view_2d(
                ctx0, restored.score, restored.score->ne[0], comp_state->get_n_rows(), 0);

        ggml_tensor * source_kv    = ggml_concat(ctx0, base_kv,    state_kv,    1);
        ggml_tensor * source_score = ggml_concat(ctx0, base_score, state_score, 1);

        // the indexer reads the latent before it is rotated, so ask for both forms at once
        ggml_tensor * latent_pre = nullptr;

        ggml_tensor * latent = build_hca_compressed_kv_from_state(
                source_kv,
                source_score,
                inp_comp.state_read_idxs,
                inp_comp.state_write_pos,
                layer.attn_comp_norm,
                ratio,
                n_embd_head,
                "comp_kv",
                il,
                &latent_pre);

        if (hparams.dsv41_owns_index_k(il)) {
            const int64_t n_idx_head_dim  = hparams.indexer_head_size;
            const int64_t n_idx_head_rope = hparams.n_rot();

            ggml_tensor * idx_k = build_lora_mm(layer.indexer_attn_k, latent_pre);
            idx_k = build_norm(idx_k, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
            idx_k = ggml_rope_ext(ctx0, idx_k, inp_comp.state_write_pos, nullptr, n_idx_head_rope,
                    rope_type, n_ctx_orig, hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
                    dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
            idx_k = ggml_rope_set_offset(idx_k, n_idx_head_dim - n_idx_head_rope);
            cb(idx_k, "idx_k_new", il);

            if (dsv41_rot(inp_dsv4->get_lid().k_rot, il, hparams.dsv41_index_key_source[il])) {
                idx_k = llama_mul_mat_hadamard(ctx0, idx_k, dsv41_rot(inp_dsv4->get_lid().k_rot, il, hparams.dsv41_index_key_source[il]));
            }

            ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid()->cpy_k(
                        ctx0, idx_k, inp_comp.state_write_idxs, il));
        }

        if (dsv41_rot(inp_dsv4->get_csa().k_rot, il, hparams.dsv41_kv_source[il])) {
            latent = llama_mul_mat_hadamard(ctx0, latent, dsv41_rot(inp_dsv4->get_csa().k_rot, il, hparams.dsv41_kv_source[il]));
            cb(latent, "comp_kv_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_csa()->cpy_k(
                    ctx0, latent, inp_comp.state_write_idxs, il));

        // carry whatever did not complete a row into the next ubatch
        ggml_tensor * snapshot_kv    = ggml_concat(ctx0, restored.kv,    state_kv,    1);
        ggml_tensor * snapshot_score = ggml_concat(ctx0, restored.score, state_score, 1);

        const dsv4_state_tensors snapshot = dsv4_build_state_snapshot(
                ctx0, inp_comp, comp_state, snapshot_kv, snapshot_score, il);
        if (snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, snapshot.kv);
        }
        if (snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, snapshot.score);
        }

        ggml_tensor * persist_kv = ggml_get_rows(ctx0, state_kv, inp_comp.state_persist_src_idxs);
        ggml_tensor * persist_score = ggml_get_rows(ctx0, state_score, inp_comp.state_persist_src_idxs);

        ggml_build_forward_expand(gf, comp_state->cpy_kv(
                    ctx0, persist_kv, inp_comp.state_persist_dst_idxs, il));
        ggml_build_forward_expand(gf, comp_state->cpy_score(
                    ctx0, persist_score, inp_comp.state_persist_dst_idxs, il));
    }

    if (kv_only) {
        // the layer's published streams (compressed KV, index keys, compressor state) are written, nothing of its
        // attention is: see the layer skip in the graph constructor
        return nullptr;
    }

    // an index source picks the positions; the layers in between attend to the same ones
    ggml_tensor * raw_mask = inp_attn->self_attn_mask.raw;

    if (hparams.dsv41_is_index_source(il)) {
        ggml_tensor * top_k = build_indexer_top_k(model, inp_dsv4, inp_comp, qr, cur, inp_pos, il, iq_mm, iw_mm);

        ggml_tensor * comp_mask = build_top_k_mask(inp_comp.kq_mask, top_k, "comp_top_k_mask", il);

        ggml_tensor * kq_mask = ggml_concat(ctx0, raw_mask, comp_mask, 0);
        cb(kq_mask, "kq_mask", il);

        comp_picks[il] = { kq_mask, std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + top_k->ne[0] };
    }

    ggml_tensor * k_rot = dsv41_rot(inp_attn->self_k_rot, il);
    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);
    cb(raw_k, "raw_k", il);

    const int64_t n_comp = inp_comp.kq_mask->ne[0];
    GGML_ASSERT(n_comp > 0);

    // one view per source layer, shared by its readers (see comp_k_views)
    const int kv_src = hparams.dsv41_kv_source[il] >= 0 ? hparams.dsv41_kv_source[il] : il;
    if (comp_k_views.size() < (size_t) n_layer) {
        comp_k_views.resize(n_layer, nullptr);
    }
    ggml_tensor * comp_k = comp_k_views[kv_src];
    if (comp_k == nullptr || comp_k->ne[2] != n_comp) {
        comp_k = inp_dsv4->mctx->get_csa()->get_k(ctx0, il);
        GGML_ASSERT(n_comp <= comp_k->ne[2]);

        comp_k = ggml_view_4d(ctx0, comp_k,
                comp_k->ne[0], comp_k->ne[1], n_comp, comp_k->ne[3],
                comp_k->nb[1], comp_k->nb[2], comp_k->nb[3], 0);
        cb(comp_k, "comp_k", kv_src);
        comp_k_views[kv_src] = comp_k;
    }

    ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);
    cb(k_all, "k_all", il);

    // LLAMA_DSV41_READER_TOPK=0 lets a reader attend to every visible compressed row instead
    static const bool reader_top_k = dsv41_env_on("LLAMA_DSV41_READER_TOPK");

    ggml_tensor * kq_mask  = nullptr;
    int64_t       n_kv_max = 0;

    if (reader_top_k || hparams.dsv41_is_index_source(il)) {
        const comp_pick & pick = comp_picks[hparams.dsv41_topk_source[il]];
        GGML_ASSERT(pick.kq_mask && "a reader needs the picks of the index source before it");

        kq_mask  = pick.kq_mask;
        n_kv_max = pick.n_kv_max;
    } else {
        kq_mask = ggml_concat(ctx0, raw_mask, inp_comp.kq_mask, 0);
        cb(kq_mask, "kq_mask", il);
    }

    out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks,
            nullptr, n_kv_max, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_out_raw", il);

    return build_attention_tail(model, out, inp_pos, nt, il);
}

llama_model_deepseek41::graph::graph(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    if (!model.exps_cold.empty()) {
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            // a split hot tensor needs a cold tensor that is split the same way
            for (const auto & it : model.exps_cold) {
                if (it.second->buffer != nullptr && !ggml_backend_buffer_is_meta(it.second->buffer)) {
                    throw std::runtime_error(std::string("tensor split: ") + it.second->name +
                        " must be in the host memory of the split device (e.g. -ot _exps_cold=CUDA_Host)");
                }
            }
        }
        exps_cold = &model.exps_cold;
    }

    const auto & pmodel = static_cast<const llama_model_deepseek41 &>(model);

    comp_picks.resize(n_layer);

    ggml_tensor * cur;

    // Exact long-prompt layer skip (LLAMA_DSV41_LAYER_SKIP=1, llama_set_prompt_end). Why it is exact:
    //
    // Let S be the last layer that publishes a shared stream (the compressed KV, the index keys): layer 20 of the
    // released model, which has 40 layers. A layer after S reads what came before the current token only through
    //  (a) the compressed KV and the index keys that S published, which are computed from the hidden state entering S,
    //      so they need no layer after S, and
    //  (b) its own raw sliding window of n_swa rows (the token and the n_swa - 1 before it), whose K/V it computes
    //      from the output of the layer before it on those rows.
    // (b) is the only way a row of a layer after S depends on other rows' work in the layers after S.
    //
    // A prompt has to leave behind the logits of its last row N - 1 and the state the decode reads: the streams of every
    // row, which (a) gives, and the raw rings of the layers from S on, which hold the last n_swa rows. Walk back from
    // the last layer: its K/V on the rows [N - n_swa, N) come from the output of the layer before it on those rows; that
    // layer's output on a row reads the n_swa - 1 rows below it of the layer before it, and so on: the output of layer
    // S + j has to be right from row N - n_swa - (n_layer - 2 - S - j)(n_swa - 1). A ubatch that skips S's attention
    // does not write S's raw K/V either, so the first full row c is wrong at S (it reads cells that were not written),
    // and the wrong rows grow by n_swa - 1 per layer: S + j is wrong up to c + (j + 1)(n_swa - 1) - 1. Equating the two
    // (j = n_layer - 2 - S) gives c <= N - T with T = (n_layer - 1 - S)(n_swa - 1) + n_swa, 2,541 for 40, 20 and 128.
    // The tail used is one window more, as Maya's and Strata's is, to stay clear of an off-by-one in the window:
    //     dsv41_skip_tail = (n_layer - S)(n_swa - 1) + n_swa    (2,668)
    // (the tests measure the bound on a small model: the logits are bit-identical down to the tight tail and differ
    // below it). Rows from N - dsv41_skip_tail on run in full, and a ubatch that lies wholly before them runs layers
    // 0 .. S - 1 and, of S, only what publishes the streams (the hyper-connection pre-norm, the compressor latent and
    // its carried state, the index keys, the compressed KV): no attention, no router, no experts of S, nothing after S,
    // no logits. The ubatch the cut falls in and every later one run all layers. The raw K/V cells of layers S and
    // later that the skipped rows would have written keep their old contents; only rows whose output nothing reads
    // (the first rows of the first full ubatch, whose window reaches into the skipped rows) see them.
    //
    // So the logits of the last row and the rings the decode reads are what the full work gives, up to the rounding of
    // a differently shaped batch (the rows that matter run the same graph). Strata measured KL 0.00029 against the
    // full work after a 4,200 token prompt, Maya 1.5e-4 on the last row. What the skip does not cover: whatever
    // reads the hidden state of a skipped row after S (a drafter's layer-input taps read zeros there), and a context
    // checkpoint or a prompt cache entry taken inside the skipped rows (their rings past S are stale; the server
    // keeps checkpoints out of that range).
    const bool skip = prompt_skip && hparams.dsv41_skip_src >= 0;

    // Pipelined prefill (llama_set_layer_range, server-prefill-peer.h): this graph runs the layers [il_begin, il_end)
    // only. Past layer 0 the stream and the pending hc mix come in through llama_set_hc_input (n_embd*hc + hc floats per
    // token, see load_arch_hparams); up to il_end < n_layer they go out as the nextn embeddings. A stage has to start at
    // a layer from which on every layer reads only streams published inside the stage (compressed KV, index keys, picks:
    // with the released model the sources 2, 8, 14, 20); with the layer skip, a stage that is not the last ends at the
    // last stream source or before it (llama_context::prompt_skip_for), so only the last one meets the skipped layers.
    const int il_begin = std::max(0, cparams.layer_begin);
    const int il_end   = cparams.layer_end < 0 ? n_layer : std::min<int>(cparams.layer_end, n_layer);
    GGML_ASSERT(il_begin < il_end);
    for (int il = il_begin; il < il_end; ++il) {
        if (hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        if (hparams.dsv41_kv_source[il] < il_begin || hparams.dsv41_index_key_source[il] < il_begin ||
            hparams.dsv41_topk_source[il] < il_begin) {
            throw std::runtime_error(format("layer range [%d, %d): layer %d reads a stream of layer %d/%d/%d, before the range",
                    il_begin, il_end, il, hparams.dsv41_kv_source[il], hparams.dsv41_index_key_source[il], hparams.dsv41_topk_source[il]));
        }
    }

    ggml_tensor * inp = nullptr;
    if (il_begin == 0) {
        if (dsv41_can_use_tok_direct(pmodel, ubatch, loras)) {
            auto inp_tok = std::make_unique<llm_graph_input_tok_direct>(pmodel);
            inp_tok->tok_direct_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_name(inp_tok->tok_direct_rows, "tok_embd_direct");
            ggml_set_input(inp_tok->tok_direct_rows);
            inp = inp_tok->tok_direct_rows;
            res->add_input(std::move(inp_tok));
        } else {
            inp = build_inp_embd(model.tok_embd);
        }
    }
    ggml_tensor * inp_pos = build_inp_pos();
    // the first parts of a pipelined prefill have no outputs: an unused input would get no buffer
    ggml_tensor * inp_out_ids = skip || il_end < n_layer ? nullptr : build_inp_out_ids();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    ggml_build_forward_expand(gf, inp_attn->self_attn_mask.raw);
    // a skipped last stage of a pipelined prefill may run nothing that reads the positions: keep the input allocated
    ggml_build_forward_expand(gf, inp_pos);

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL    = nullptr;
    ggml_tensor * pre_mix = nullptr;
    if (il_begin == 0) {
        inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
        inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
        cb(inpL, "hc_init", -1);

        // Layer 0 has no previous sublayer to take a mix from, so the reference hands it a one-hot
        // that selects the first copy.
        pre_mix = ggml_concat(ctx0,
                ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1,      n_tokens), 1.0f),
                ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc - 1, n_tokens), 0.0f), 0);
        cb(pre_mix, "hc_pre_init", -1);
    } else {
        // the stream and the pending mix after layer il_begin - 1, computed elsewhere (llama_set_hc_input)
        GGML_ASSERT(hc_in != nullptr && "llama_set_layer_range past layer 0 needs llama_set_hc_input");
        const int64_t width = n_embd*hc + hc;
        GGML_ASSERT(hparams.n_embd_out() == (uint32_t) width && "DeepSeek-V4.1 pipelined prefill: residual width mismatch");
        auto inp_hc = std::make_unique<llm_graph_input_hc_rows>(hc_in);
        inp_hc->rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(inp_hc->rows);
        ggml_set_name(inp_hc->rows, "hc_rows_input");
        ggml_tensor * rows = inp_hc->rows;
        res->add_input(std::move(inp_hc));

        inpL = ggml_cont(ctx0, ggml_view_3d(ctx0, rows, n_embd, hc, n_tokens,
                    n_embd*sizeof(float), rows->nb[1], 0));
        cb(inpL, "hc_init", -1);
        pre_mix = ggml_cont(ctx0, ggml_view_2d(ctx0, rows, hc, n_tokens, rows->nb[1], n_embd*hc*sizeof(float)));
        cb(pre_mix, "hc_pre_init", -1);
    }
    // make sure the inputs are in the same graph split as the first layer
    ggml_build_forward_expand(gf, inpL);
    ggml_build_forward_expand(gf, pre_mix);

    std::vector<int> engram_layers;
    if (ubatch.token != nullptr) {
        for (int il = il_begin; il < il_end; ++il) {
            if (pmodel.engram_index(il) >= 0) {
                engram_layers.push_back(il);
            }
        }
    }

    ggml_tensor * engram_keep = nullptr;
    if (ubatch.token != nullptr && ubatch.embd != nullptr && !engram_layers.empty()) {
        auto inp_keep = std::make_unique<llm_graph_input_engram_keep>();
        inp_keep->keep = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
        ggml_set_input(inp_keep->keep);
        ggml_set_name(inp_keep->keep, "engram_keep");
        engram_keep = inp_keep->keep;
        res->add_input(std::move(inp_keep));
    }

    ggml_tensor * engram_direct_rows = nullptr;
    int engram_direct_idx = 0;
    if (dsv41_can_use_engram_direct(pmodel, ubatch, engram_layers)) {
        const int64_t n_cols  = (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
        const int64_t key_len = hparams.engram_key_length;
        auto inp_dir = std::make_unique<llm_graph_input_engram_direct>(pmodel, inp_attn->mctx, engram_layers);
        inp_dir->engram_direct_rows = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32,
                n_cols * key_len, n_tokens, (int64_t) engram_layers.size());
        ggml_set_name(inp_dir->engram_direct_rows, "engram_rows_direct");
        ggml_set_input(inp_dir->engram_direct_rows);
        engram_direct_rows = inp_dir->engram_direct_rows;
        res->add_input(std::move(inp_dir));
    }

    for (int il = il_begin; il < il_end; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = dsv41_hc_mean(ctx0, inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        // embedding (image) ubatches have no token ids: skip Engram like the reference's masked positions
        if (ubatch.token != nullptr && pmodel.engram_index(il) >= 0) {
            ggml_tensor * emb = nullptr;
            if (engram_direct_rows != nullptr) {
                emb = ggml_view_2d(ctx0, engram_direct_rows, engram_direct_rows->ne[0], n_tokens,
                        engram_direct_rows->nb[1], (size_t) engram_direct_idx * engram_direct_rows->nb[2]);
                cb(emb, "engram_rows", il);
                ++engram_direct_idx;
            } else {
                emb = build_inp_engram(model, il);
            }
            inpL = build_engram(model, inpL, emb, engram_keep, il);
            cb(inpL, "engram_out", il);
        }

        if (skip && il == hparams.dsv41_skip_src) {
            // the last stream source of a skipped ubatch: only what it publishes for the rows after this one
            cur = build_hc_pre(inpL, pre_mix, il);
            cb(cur, "hc_attn_pre", il);

            cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            build_attention_v41(model, inp_dsv4, cur, inp_pos, il, /*kv_only =*/ true);

            // a layer input tap past this point has no rows to give
            for (size_t t = il + 1; t < cparams.embeddings_layer_inp.size(); ++t) {
                if (cparams.embeddings_layer_inp[t]) {
                    res->t_layer_inp[t] = ggml_scale(ctx0, dsv41_hc_mean(ctx0, inpL), 0.0f);
                    cb(res->t_layer_inp[t], "layer_inp", (int) t);
                    ggml_build_forward_expand(gf, res->t_layer_inp[t]);
                }
            }
            return;
        }

        ggml_tensor * residual = inpL;
        ggml_tensor * attn_pre = nullptr;
        ggml_tensor * post     = nullptr;
        ggml_tensor * comb     = nullptr;

        // this sublayer's mixes are for the next one, so the collapse uses the incoming mix
        build_hc_mixes(inpL,
                model.layers[il].hc_attn_fn,
                model.layers[il].hc_attn_scale,
                model.layers[il].hc_attn_base,
                &attn_pre, &post, &comb, il);

        cur = build_hc_pre(inpL, pre_mix, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention_v41(model, inp_dsv4, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;

        // the FFN mix is what the next layer's attention collapses with
        build_hc_mixes(inpL,
                model.layers[il].hc_ffn_fn,
                model.layers[il].hc_ffn_scale,
                model.layers[il].hc_ffn_base,
                &pre_mix, &post, &comb, il);

        cur = build_hc_pre(inpL, attn_pre, il);
        cb(cur, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, post);
        ggml_build_forward_expand(gf, comb);

        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & layer = model.layers[il];
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;
        if (ubatch.has_embd() && layer.ffn_exp_probs_b_vl) {
            exp_probs_b = layer.ffn_exp_probs_b_vl;
        }

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_last", il);
    }

    if (il_end < n_layer) {
        // a first part of a pipelined prefill: the stream and the pending mix go to the next part as the nextn embeddings
        res->t_h_nextn = ggml_concat(ctx0, ggml_cont_2d(ctx0, inpL, n_embd*hc, n_tokens), ggml_cont(ctx0, pre_mix), 0);
        cb(res->t_h_nextn, "h_nextn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        res->t_embd   = nullptr;
        res->t_logits = nullptr;
        return;
    }

    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = dsv41_hc_mean(ctx0, inpL);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        inpL = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, flat, inp_out_ids), n_embd, hc, n_outputs);
        pre_mix = ggml_get_rows(ctx0, pre_mix, inp_out_ids);
    }

    // The last layer's FFN mix is the one nothing has consumed, and it collapses the copies here.
    // This is what a learned hyper-connection head does in V4, which is why this model has none.
    cur = build_hc_pre(inpL, pre_mix, -1);
    cb(cur, "hc_out", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
