#include "models.h"
#include "llama-impl.h"
#include "fn-prof.h"
FN_PROF_DECL("qwen4exp");
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <fstream>

// BF16 activations: the hc residual, the hc mixers and the blocks run in the activation type
// the gates and the state of the gated delta net, the QSA selection and PLE run in F32
// sets the type of the matmul results for a part of the graph
struct qwen4exp_compute_type {
    ggml_context * ctx;
    ggml_type      prev;

    qwen4exp_compute_type(ggml_context * ctx, ggml_type type) : ctx(ctx), prev(ggml_get_compute_type(ctx)) {
        ggml_set_compute_type(ctx, type);
    }
    ~qwen4exp_compute_type() {
        ggml_set_compute_type(ctx, prev);
    }
};

// the hc ops take one type for all their activation inputs
// ggml_cast could return a view when the type does not change, then this helper is not needed [TAG_GGML_VERSION_MAJOR_UPDATE]
static ggml_tensor * qwen4exp_to_type(ggml_context * ctx, ggml_tensor * x, ggml_type type) {
    return x->type == type ? x : ggml_cast(ctx, x, type);
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_EXPERT_HOT_COUNT,                  hparams.n_expert_hot, false);
    ml.get_key(LLM_KV_NEXTN_EXPERT_COUNT,                hparams.n_expert_nextn, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;
    const bool mtp_only   = (trunk_flags & TENSOR_NOT_REQUIRED) != 0;

    // temporary switch (LLAMA_EXPERT_HOT=N): N experts per layer in the hot tensors (VRAM) instead of the file's split,
    // the others are cold. The file stores a layer's experts hot first and the two tensors one after the other, so the
    // border moves either way. LLAMA_EXPERT_HOT_LAYERS="il:n,..." (or n,n,... by layer) sets layers apart: the
    // routing of the layers differs (at 240 hot per layer the cold pairs of decode windows ranged from 2% to 21% by
    // layer), and a layer's cold pairs are what the host tier makes the window wait for.
    std::vector<int64_t> n_hot_layer(n_layer, hparams.n_expert_hot > 0 ? (int64_t) hparams.n_expert_hot : 0);
    if (hparams.n_expert_hot > 0 && !mtp_only &&
        (getenv("LLAMA_EXPERT_HOT") != nullptr || getenv("LLAMA_EXPERT_HOT_LAYERS") != nullptr || getenv("LLAMA_EXPERT_ORDER") != nullptr)) {
        if (getenv("LLAMA_EXPERT_HOT") != nullptr) {
            std::fill(n_hot_layer.begin(), n_hot_layer.end(), std::max(1, atoi(getenv("LLAMA_EXPERT_HOT"))));
        }
        if (getenv("LLAMA_EXPERT_HOT_LAYERS") != nullptr) {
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
        std::map<int, std::vector<int64_t>> orders;
        if (getenv("LLAMA_EXPERT_ORDER") != nullptr) {
            orders = llama_read_expert_order(getenv("LLAMA_EXPERT_ORDER"), n_expert);
        }
        static const llm_tensor pairs[3][2] = {
            { LLM_TENSOR_FFN_DOWN_EXPS, LLM_TENSOR_FFN_DOWN_EXPS_COLD },
            { LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_GATE_EXPS_COLD },
            { LLM_TENSOR_FFN_UP_EXPS,   LLM_TENSOR_FFN_UP_EXPS_COLD   },
        };
        int64_t total     = 0;
        int     n_ordered = 0;
        for (int il = 0; il < n_layer; ++il) {
            total += n_hot_layer[il];
            const auto it_order = orders.find(il);
            const std::vector<int64_t> * order = it_order != orders.end() ? &it_order->second : nullptr;
            if (n_hot_layer[il] != (int64_t) hparams.n_expert_hot || order != nullptr) {
                for (const auto & pair : pairs) {
                    const std::string hot  = tn(pair[0], "weight", il).str();
                    const std::string cold = tn(pair[1], "weight", il).str();
                    if (!ml.resplit(hot, cold, n_hot_layer[il], 2)) {
                        throw std::runtime_error(format("LLAMA_EXPERT_HOT: the hot and cold expert tensors of layer %d are not one array in the file", il));
                    }
                    if (order && (!ml.gather_axis(hot, 2, *order) || !ml.gather_axis(cold, 2, *order))) {
                        throw std::runtime_error(format("LLAMA_EXPERT_ORDER: cannot order the experts of %s", hot.c_str()));
                    }
                }
                if (order) {
                    const std::string router = tn(LLM_TENSOR_FFN_GATE_INP, "weight", il).str();
                    if (!ml.gather_axis(router, 1, *order)) {
                        throw std::runtime_error(format("LLAMA_EXPERT_ORDER: cannot order the rows of %s", router.c_str()));
                    }
                    n_ordered++;
                }
            }
        }
        if (!orders.empty()) {
            LLAMA_LOG_WARN("%s: expert order from %s: %d layers loaded in the hot-first order (%zu layers in the file)\n",
                    __func__, getenv("LLAMA_EXPERT_ORDER"), n_ordered, orders.size());
        }
        LLAMA_LOG_INFO("%s: %.1f hot experts per layer on average (the file's split: %u)\n", __func__, (double) total/n_layer, hparams.n_expert_hot);
    }
    // Spare expert slots (LLAMA_EXPERT_SPARE=N, default 4) on both sides of every hot/cold layer: an exchange of the
    // expert cache copies into spares and remaps, so that a running graph never waits for the copies (the slots it
    // reads stay what they are). The tensors are N slices longer than the file holds (ggml-cuda/expert-cache.cu).
    int64_t n_spare = 0;
    if (hparams.n_expert_hot > 0 && !mtp_only) {
        const bool ec_off = getenv("GGML_CUDA_EXPERT_CACHE") != nullptr && atoi(getenv("GGML_CUDA_EXPERT_CACHE")) == 0;
        n_spare = ec_off ? 0 : (getenv("LLAMA_EXPERT_SPARE") != nullptr ? std::max(0, atoi(getenv("LLAMA_EXPERT_SPARE"))) : 4);
        static const llm_tensor exps[3][2] = {
            { LLM_TENSOR_FFN_DOWN_EXPS, LLM_TENSOR_FFN_DOWN_EXPS_COLD },
            { LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_GATE_EXPS_COLD },
            { LLM_TENSOR_FFN_UP_EXPS,   LLM_TENSOR_FFN_UP_EXPS_COLD   },
        };
        int n_padded = 0;
        for (int il = 0; il < n_layer && n_spare > 0; ++il) {
            for (const auto & pair : exps) {
                n_padded += ml.pad_dim(tn(pair[0], "weight", il).str(), 2, n_spare) ? 1 : 0;
                n_padded += ml.pad_dim(tn(pair[1], "weight", il).str(), 2, n_spare) ? 1 : 0;
            }
        }
        if (n_padded > 0) {
            LLAMA_LOG_INFO("%s: %" PRId64 " spare expert slots per layer on each side (%d tensors padded)\n", __func__, n_spare, n_padded);
        } else {
            n_spare = 0;
        }
    }

    // Opt-in reduced MTP draft vocabulary (LLAMA_MTP_DRAFT_VOCAB=<ids.bin>, raw little-endian int32 token ids):
    // synthesizes d2t and blk.<il>.nextn.shared_head_head.weight from the selected rows of output.weight at load time
    // without mutating the GGUF, preserving output.weight's quantization (e.g. Q6_K) for planar repacking.
    if (n_layer_all > n_layer && !(mtp_flags & (TENSOR_SKIP | TENSOR_NOT_REQUIRED))) {
        const char * vocab_path = getenv("LLAMA_MTP_DRAFT_VOCAB");
        if (vocab_path != nullptr && vocab_path[0] != '\0' && ml.get_tensor_meta("d2t") == nullptr) {
            bool has_native_head = false;
            for (int il = n_layer; il < n_layer_all; ++il) {
                has_native_head |= ml.get_tensor_meta(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il).str().c_str()) != nullptr;
            }
            if (!has_native_head) {
                std::ifstream fin(vocab_path, std::ios::binary | std::ios::ate);
                if (!fin) {
                    throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: cannot open '%s'", vocab_path));
                }
                const std::streamsize fbytes = fin.tellg();
                if (fbytes <= 0 || (fbytes % (std::streamsize) sizeof(int32_t)) != 0) {
                    throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: '%s' size (%lld bytes) is not a non-empty int32 array",
                            vocab_path, (long long) fbytes));
                }
                const size_t n_raw = (size_t) fbytes / sizeof(int32_t);
                std::vector<int32_t> raw_ids(n_raw);
                fin.seekg(0, std::ios::beg);
                if (!fin.read((char *) raw_ids.data(), fbytes)) {
                    throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: failed reading '%s'", vocab_path));
                }
                std::sort(raw_ids.begin(), raw_ids.end());
                raw_ids.erase(std::unique(raw_ids.begin(), raw_ids.end()), raw_ids.end());
                if (raw_ids.size() < 16 || (int64_t) raw_ids.size() > n_vocab) {
                    throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: '%s' has %zu unique tokens (valid range 16..%" PRId64 ")",
                            vocab_path, raw_ids.size(), n_vocab));
                }
                if (raw_ids.front() < 0 || (int64_t) raw_ids.back() >= n_vocab) {
                    throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: token id out of range [0, %" PRId64 ") in '%s' (min=%d, max=%d)",
                            n_vocab, vocab_path, (int) raw_ids.front(), (int) raw_ids.back()));
                }
                std::vector<int64_t> order(raw_ids.begin(), raw_ids.end());
                const std::string out_name = tn(LLM_TENSOR_OUTPUT, "weight").str();
                const std::string emb_name = tn(LLM_TENSOR_TOKEN_EMBD, "weight").str();
                const std::string & src_head = ml.get_weight(out_name.c_str()) != nullptr ? out_name : emb_name;
                const std::string d2t_name = tn(LLM_TENSOR_D2T).str();
                if (!ml.add_host_tensor(d2t_name, GGML_TYPE_I64, { (int64_t) order.size() }, order.data(), order.size()*sizeof(int64_t))) {
                    throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: failed to synthesize '%s'", d2t_name.c_str()));
                }
                for (int il = n_layer; il < n_layer_all; ++il) {
                    const std::string dst_head = tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il).str();
                    if (!ml.derive_gather_axis(src_head, dst_head, 1, order)) {
                        throw std::runtime_error(format("LLAMA_MTP_DRAFT_VOCAB: failed to derive '%s' from '%s'",
                                dst_head.c_str(), src_head.c_str()));
                    }
                }
                LLAMA_LOG_INFO("%s: synthesized MTP draft head (%zu / %" PRId64 " tokens) from '%s' using '%s'\n",
                        __func__, order.size(), n_vocab, src_head.c_str(), vocab_path);
            }
        }
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        // with expert_hot_count the routed experts are ordered hot-first and split into two tensors per weight
        // (trunk layers only: an MTP block merged into the file keeps its experts in one tensor)
        // with nextn.expert_count the MTP block has its own expert count (an expert-pruned trunk, the vendor's draft block)
        const int64_t n_expert_l = il >= n_layer && hparams.n_expert_nextn > 0 ? (int64_t) hparams.n_expert_nextn : n_expert;
        const int64_t n_hot = hparams.n_expert_hot > 0 && !(flags & TENSOR_SKIP) && il < n_layer ? n_hot_layer[il] : n_expert_l;
        // the trunk's hot and cold tensors carry n_spare slots past their experts (padded above)
        const int64_t n_sp  = hparams.n_expert_hot > 0 && !(flags & TENSOR_SKIP) && il < n_layer && n_hot < n_expert_l ? n_spare : 0;
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert_l }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_hot + n_sp }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_hot + n_sp, flags);
        if (n_hot < n_expert_l) {
            layer.ffn_down_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS_COLD, "weight", il), { n_ff_exp, n_embd, n_expert_l - n_hot + n_sp }, flags);
            layer.ffn_gate_exps_cold = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS_COLD, "weight", il), { n_embd, n_ff_exp, n_expert_l - n_hot + n_sp }, flags);
            layer.ffn_up_exps_cold   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS_COLD,   "weight", il), { n_embd, n_ff_exp, n_expert_l - n_hot + n_sp }, flags);
            GGML_ASSERT(layer.ffn_gate_exps && layer.ffn_up_exps && "cold experts need separate gate and up tensors");
            exps_cold[layer.ffn_down_exps] = layer.ffn_down_exps_cold;
            exps_cold[layer.ffn_gate_exps] = layer.ffn_gate_exps_cold;
            exps_cold[layer.ffn_up_exps]   = layer.ffn_up_exps_cold;
        }

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
        // optional LM head of the MTP block (e.g. a smaller quantization than the trunk's output for drafting);
        // with a d2t map it holds the rows of a reduced draft vocabulary (the trunk verifies every draft token)
        int64_t n_vocab_draft = n_vocab;
        if (const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t")) {
            n_vocab_draft = d2t_meta->ne[0];
            d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_draft }, mtp_flags);
            LLAMA_LOG_INFO("%s: MTP draft vocabulary of %lld tokens (d2t)\n", __func__, (long long) n_vocab_draft);
        }
        nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab_draft }, mtp_flags | TENSOR_NOT_REQUIRED);
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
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
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // the mixer writes the type of the streams: F32 once get_rows has cropped the BF16 residual
    qwen4exp_compute_type ct(ctx0, x->type);

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    // F16 and F32 weights write F32 also with BF16 streams
    ggml_tensor * gate = qwen4exp_to_type(ctx0, build_lora_mm(w_up, lo), x->type);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    block_out = qwen4exp_to_type(ctx0, block_out, residual->type);
    inject    = qwen4exp_to_type(ctx0, inject,    residual->type);

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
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
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // pipelined prefill (llama_set_layer_range): this graph runs the layers [il_begin, il_end) only
    const int il_begin = std::max(0, cparams.layer_begin);
    const int il_end   = cparams.layer_end < 0 ? n_layer : std::min<int>(cparams.layer_end, n_layer);
    GGML_ASSERT(il_begin < il_end);

    bool has_ple = false;
    for (int il = il_begin; il < il_end; ++il) {
        has_ple = has_ple || hparams.is_ple(il);
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0 && has_ple) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = nullptr;
    if (il_begin == 0) {
        inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    // the first part of a pipelined prefill has no outputs: an unused input would get no buffer
    ggml_tensor * inp_out_ids = il_end == n_layer ? build_inp_out_ids() : nullptr;

    ggml_tensor * res_hc = nullptr;
    if (il_begin == 0) {
        // the wide residual starts as hc identical copies of the embedding, in the activation type
        res_hc = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, qwen4exp_to_type(ctx0, inpL, cparams.act_type), n_embd, 1, n_tokens),
                n_embd, hc, n_tokens, 1);
        cb(res_hc, "hc_init", -1);
    } else {
        // the residual after layer il_begin - 1, computed elsewhere (llama_set_hc_input)
        GGML_ASSERT(hc_in != nullptr && "llama_set_layer_range past layer 0 needs llama_set_hc_input");
        auto inp_hc = std::make_unique<llm_graph_input_hc_rows>(hc_in);
        inp_hc->rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd*hc, n_tokens);
        ggml_set_input(inp_hc->rows);
        ggml_set_name(inp_hc->rows, "hc_rows_input");
        res_hc = ggml_reshape_3d(ctx0, inp_hc->rows, n_embd, hc, n_tokens);
        res->add_input(std::move(inp_hc));
        cb(res_hc, "hc_init", -1);
    }
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    // Resolve Qwen4Exp DFlash layer_inp tap source:
    // RadixArk/Qwen4-35B-A3B-Dflash2 was trained on attn_mix.cur (the mixed single-stream input entering layer il,
    // after PLE + build_hc_mix, matching vLLM VLLM_QWEN4_AUX_TAP=attn_in_next / llama.cpp PRs #33695/#33879).
    // Override with LLAMA_QWEN4_DFLASH_TAP=auto|attn_mix|mean|ple_mean|stream0 (default auto -> attn_mix, unless
    // the draft GGUF sets dflash.target.feature_source = "mean").
    enum qwen4_layer_inp_tap {
        TAP_ATTN_MIX = 1,
        TAP_MEAN     = 2,
        TAP_PLE_MEAN = 3,
        TAP_STREAM0  = 4,
    };
    const auto resolve_tap = [&]() -> qwen4_layer_inp_tap {
        if (const char * env = getenv("LLAMA_QWEN4_DFLASH_TAP")) {
            const std::string s(env);
            if (s == "mean") {
                return TAP_MEAN;
            }
            if (s == "attn_mix" || s == "attn_in_next") {
                return TAP_ATTN_MIX;
            }
            if (s == "ple_mean") {
                return TAP_PLE_MEAN;
            }
            if (s == "stream0") {
                return TAP_STREAM0;
            }
        }
        switch (cparams.embeddings_layer_inp_source) {
            case TAP_MEAN:     return TAP_MEAN;
            case TAP_PLE_MEAN: return TAP_PLE_MEAN;
            case TAP_STREAM0:  return TAP_STREAM0;
            case TAP_ATTN_MIX:
            default:           return TAP_ATTN_MIX;
        }
    };
    const qwen4_layer_inp_tap layer_inp_tap = resolve_tap();
    {
        bool any_layer_inp = false;
        for (int il = il_begin; il < il_end; ++il) {
            if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                any_layer_inp = true;
                break;
            }
        }
        static int logged_tap = 0;
        if (any_layer_inp && logged_tap != (int) layer_inp_tap) {
            logged_tap = (int) layer_inp_tap;
            const char * tap_name =
                layer_inp_tap == TAP_ATTN_MIX ? "attn_mix" :
                layer_inp_tap == TAP_MEAN     ? "mean"     :
                layer_inp_tap == TAP_PLE_MEAN ? "ple_mean" : "stream0";
            LLAMA_LOG_INFO("%s: qwen4exp DFlash layer_inp tap = %s (cparams=%d, env=%s)\n",
                    __func__, tap_name, (int) cparams.embeddings_layer_inp_source,
                    getenv("LLAMA_QWEN4_DFLASH_TAP") ? getenv("LLAMA_QWEN4_DFLASH_TAP") : "<unset>");
        }
    }

    const bool ranged = cparams.layer_begin > 0 || cparams.layer_end >= 0;
    for (int il = il_begin; il < il_end; ++il) {
        const bool want_layer_inp = !ranged && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        const bool tap_layer_inp = want_layer_inp;
        if (want_layer_inp && layer_inp_tap == TAP_MEAN) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        } else if (want_layer_inp && layer_inp_tap == TAP_STREAM0) {
            res->t_layer_inp[il] = ggml_cont(ctx0, ggml_view_2d(ctx0, res_hc, n_embd, res_hc->ne[2], res_hc->nb[2], 0));
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        if (want_layer_inp && layer_inp_tap == TAP_PLE_MEAN) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (want_layer_inp && (cparams.embeddings_layer_inp_attn || layer_inp_tap == TAP_ATTN_MIX)) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    if (il_end < n_layer) {
        // the first part of a pipelined prefill: the residual goes to the next part as the nextn embeddings
        res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        cb(res->t_h_nextn, "h_nextn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        res->t_embd   = nullptr;
        res->t_logits = nullptr;
        GGML_UNUSED(inp_out_ids);
        return;
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    ggml_tensor * tok_embd = nullptr;
    ggml_tensor * h        = nullptr;

    if (params.chain.in) {
        // a chain row (llama_set_draft_chain): its token is the argmax the ubatch before left on the device, its
        // embedding a row of the draft vocabulary's table there, its h the output row the ubatch before left
        GGML_ASSERT(n_tokens == 1 && params.chain.tok_in != nullptr && params.chain.h_in != nullptr);
        ggml_tensor * table = params.chain.tok_embd != nullptr ? params.chain.tok_embd : model.tok_embd;
        tok_embd = ggml_get_rows(ctx0, table, params.chain.tok_in);
        h        = ggml_reshape_2d(ctx0, params.chain.h_in, hparams.n_embd_nextn(), 1);
    } else {
        auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
        ggml_set_input(inp->embd);

        inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

        if (llm_graph_tok_embd_host(model.tok_embd)) {
            // the rows gathered on the host: no get_rows of the host table, the draft window is one split
            // (image rows of a multimodal prompt are copied in as they are, see llm_graph_input_embd_h::set_input)
            inp->tok_embd_host = model.tok_embd;
            inp->tok_rows      = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, model.tok_embd->ne[0], n_tokens);
            ggml_set_input(inp->tok_rows);
            tok_embd = inp->tok_rows;
        } else if (!ubatch.token) {
            // an embd ubatch (the image rows of a multimodal prompt): the rows are the embeddings, as in the target
            inp->embd_in = true;
            tok_embd = inp->embd;
        } else {
            tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
        }

        h = inp->h;

        res->add_input(std::move(inp));
    }
    cb(tok_embd, "mtp_tok_embd", il);

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    static const bool mtp_crop    = getenv("LLAMA_MTP_CROP")    == nullptr || atoi(getenv("LLAMA_MTP_CROP"))    != 0;
    static const bool mtp_kv_only = getenv("LLAMA_MTP_KV_ONLY") == nullptr || atoi(getenv("LLAMA_MTP_KV_ONLY")) != 0;
    const bool kv_only = mtp_crop && mtp_kv_only &&
                         n_outputs == 0 && !cparams.embeddings && cparams.embeddings_nextn_masked &&
                         params.chain.tok_in == nullptr && !params.chain.out;

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens], contiguous
    ggml_tensor * res_hc = nullptr;
    // a prompt-sized draft ubatch (the drafter's catch-up over a prompt, -ubd 512) multiplies the projection as ONE 2D product
    // [2*n_embd, hc*n_tokens]: as a 3D operand CUDA ran it as a batched GEMM of n_tokens products of 4 columns each (38 ms
    // per 512-token draft ubatch, ~4% of a cold prefill, trace p5). Decode-sized batches keep the 3D form (fused paths);
    // LLAMA_MTP_EH_2D=0: always 3D, as before.
    static const bool eh_2d = getenv("LLAMA_MTP_EH_2D") == nullptr || atoi(getenv("LLAMA_MTP_EH_2D")) != 0;
    if (eh_2d && n_tokens > 8 && ggml_is_contiguous(eh_in)) {
        res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    } else {
        res_hc = build_lora_mm(layer.nextn.eh_proj, eh_in); // [n_embd, hc, n_tokens]
    }
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;

    if (kv_only) {
        build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        return;
    }

    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    // Rows without an output only write their K/V above (the catch-up rows of the accepted tokens, a prompt's rows):
    // what follows reaches nothing but h_nextn and the logits, and h_nextn is masked to the output rows, so the FFN and
    // the head run on the output rows only (as the trunk's last layer does, crop_before_nextn). The rows are taken from
    // the output of the FFN mix: the AllReduce epilogue of attn_output and the HC tail fused with it see the graph as
    // before (their matmuls read the weights once whatever the row count), the MoE, the shared expert and the router
    // run on fewer rows. A window of one row (a draft step) has nothing to drop and keeps its graph.
    // LLAMA_MTP_CROP=0: the FFN on every row, as before.
    const bool crop = mtp_crop && crop_before_nextn(inp_out_ids) && n_outputs < n_tokens;

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur = ffn_mix.cur;
    if (crop) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        if (ffn_mix.inject) {
            ffn_mix.inject = ggml_get_rows(ctx0, ffn_mix.inject, inp_out_ids);
        }
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    ggml_tensor * flat_out = inp_out_ids && !crop ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (layer.nextn.shared_head_head) {
        cur = build_lora_mm(layer.nextn.shared_head_head, cur);
        bool vocab_sharded = false;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i));
            vocab_sharded |= dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META;
        }
        if (params.chain.out) {
            // the next ubatch is a chain row: leave it the argmax of these logits (an id of the draft vocabulary, as
            // its table is) and the output row's h
            GGML_ASSERT(params.chain.tok_out != nullptr && params.chain.h_out != nullptr);
            GGML_ASSERT((!params.chain.in || (params.chain.tok_in != params.chain.tok_out && params.chain.h_in != params.chain.h_out)) &&
                    "ping-pong draft chain requires distinct input and output tensors");
            GGML_ASSERT(cur->ne[1] == 1 && flat_out->ne[1] == 1 && "the ubatch before a chain row has one output");
            ggml_tensor * chain_tok = nullptr;
            if (params.chain.eye != nullptr) {
                // the head is sharded over the vocabulary: every device finds the best of its rows (value, global
                // index), the pairs meet on every device through an AllReduce of their one-hot placement (the
                // identity split by rows: device j's row puts its pair at column j), the best of them is the token
                const int64_t n_dev = params.chain.eye->ne[0];
                ggml_tensor * row  = ggml_reshape_1d(ctx0, cur, cur->ne[0]);
                ggml_tensor * top  = ggml_top_k(ctx0, row, (int) n_dev); // I32 [n_dev]: one per shard, local
                ggml_set_name(top, "preselect_ids_chain");
                ggml_tensor * vals = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, row, 1, row->ne[0]), top); // F32 [1, n_dev]
                ggml_tensor * idx  = ggml_add(ctx0, ggml_cast(ctx0, top, GGML_TYPE_F32), params.chain.off); // F32 [n_dev]: global
                ggml_tensor * pair = ggml_concat(ctx0, ggml_reshape_2d(ctx0, vals, n_dev, 1), ggml_reshape_2d(ctx0, idx, n_dev, 1), 1); // [n_dev, 2]
                ggml_tensor * all  = ggml_mul_mat(ctx0, params.chain.eye, pair); // [n_dev, 2]: every shard's pair
                cb(all, "draft_chain_pairs", il);
                ggml_tensor * best = ggml_argmax(ctx0, ggml_view_2d(ctx0, all, n_dev, 1, all->nb[1], 0)); // I32 [1]
                ggml_tensor * tokf = ggml_get_rows(ctx0, ggml_view_2d(ctx0, all, 1, n_dev, all->nb[0], all->nb[1]), best); // F32 [1, 1]
                chain_tok = ggml_cast(ctx0, ggml_reshape_1d(ctx0, tokf, 1), GGML_TYPE_I32);
            } else {
                chain_tok = ggml_argmax(ctx0, cur);
            }
            cb(chain_tok, "draft_chain_tok", il);
            if (vocab_sharded || !model.d2t) {
                res->t_draft_tok = chain_tok;
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, chain_tok, params.chain.tok_out));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_1d(ctx0, flat_out, flat_out->ne[0]), params.chain.h_out));
        }
        // a reduced draft vocabulary (d2t): on a tensor-split model the logits stay in the draft vocabulary (they are
        // sharded, a scatter cannot be expressed; the backend sampler's argmax is a draft id that the drafter maps);
        // on one device they are scattered to their target token ids, the rest -inf, so that any sampler works
        if (model.d2t && !vocab_sharded) {
            const int64_t n_vocab_draft = cur->ne[0];
            const int64_t n_outputs     = cur->ne[1];
            const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();
            GGML_ASSERT(model.d2t->type == GGML_TYPE_I64 && model.d2t->ne[0] == n_vocab_draft);
            ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
            cur = ggml_set_rows(ctx0, logits,
                    ggml_reshape_3d(ctx0, cur,       1,             n_vocab_draft, n_outputs),
                    ggml_reshape_3d(ctx0, model.d2t, n_vocab_draft, 1,             1));
            cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
        }
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return build_mul_act(normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(nullptr, nullptr, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, new_pool_cells);

        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_rows->buffer));
        memcpy(new_pool_rows->data, new_pool_idxs->data, ggml_nbytes(new_pool_idxs));
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= n_pool            == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  no-mem member indices
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens], or I32 [2, n_tokens]: the visible slots [lo, hi) of each token
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_rows = nullptr; // I32 [kpool*n_new]    the same as the rows of a gather: reshaping an input
                                           //                      in every layer would be a host node and a copy each
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          slot of the pooled table to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    ggml_tensor * new_pool_cells = nullptr; // F32 [kpool, n_new]  the member cells of the new blocks, for the device's
                                            //                     member table (the selection gathers from it)

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_pool = 0; // slots the indexer scores (kpool_pad of the slots in use)
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    // a token sees one contiguous run of its sequence's pool slots, so the mask is two ints per token; the F16
    // [n_pool, n_tokens] rows (192 MiB per 1536-token ubatch at a 262144 context, filled and uploaded per window)
    // stay as LLAMA_QSA_MASK_RANGE=0
    static const bool mask_range = getenv("LLAMA_QSA_MASK_RANGE") == nullptr || atoi(getenv("LLAMA_QSA_MASK_RANGE")) != 0;

    inp->n_pool     = n_pool;
    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_mask  = mask_range ? ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens) : ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    ggml_build_forward_expand(gf, inp->new_pool_idxs);
    inp->new_pool_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, kpool*inp->n_new);
    ggml_set_input(inp->new_pool_rows);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);
    inp->new_pool_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_cells);

    // the member cells of the new blocks into the device's member table, once for all layers (the first indexer
    // layer's access carries it)
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, mctx_hyb->kpool_cells_layer(), hparams.indexer_head_size);
    ggml_build_forward_expand(gf, kpool_cache.scatter_members(inp->new_pool_cells, inp->new_pool_rep));

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->n_pool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // the indexer keys, scores and selection are F32: the top-k block choice is discrete
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    // the cache rows store the raw keys: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens), inp_kpool->k_idxs, il));

    // the raw keys by cell and the persistent pooled keys by slot, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_rows);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);

    // norm, rope and the view of the result are consecutive nodes, so that a backend can fuse them with the cache write
    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_view_2d(ctx0, pooled_new, idx_dim, n_new, pooled_new->nb[2], 0);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their slots, then read all n_pool slots in place:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));

    static const bool mtp_crop    = getenv("LLAMA_MTP_CROP")    == nullptr || atoi(getenv("LLAMA_MTP_CROP"))    != 0;
    static const bool mtp_kv_only = getenv("LLAMA_MTP_KV_ONLY") == nullptr || atoi(getenv("LLAMA_MTP_KV_ONLY")) != 0;
    const auto & gparams = res->get_params();
    if (mtp_crop && mtp_kv_only && gparams.gtype == LLM_GRAPH_TYPE_DECODER_MTP &&
            n_outputs == 0 && !cparams.embeddings && cparams.embeddings_nextn_masked &&
            gparams.chain.tok_in == nullptr && !gparams.chain.out) {
        return nullptr;
    }

    ggml_tensor * pooled = kpool_cache.pooled_rows(n_pool);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, kpool_cache.member_rows(n_pool), il);
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, ggml_cast(ctx0, inp_kpool->pool_idxs, GGML_TYPE_F32), il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor *           member_rows,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled->ne[2];

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    const int64_t n_kv       = inp_kpool->n_kv;

    // The score matrix is [n_pool, n_tokens] F32 (210 MiB per 1024 tokens at a 204800 context, on every device: the
    // selection is mirrored), the biggest tensor of a prompt ubatch. LLAMA_QSA_SEL_CHUNK=n scores and selects n
    // tokens at a time (the chunks' scores share one allocation), the selection is the same; 0 = all at once.
    static const int64_t sel_chunk = [] {
        const char * e = getenv("LLAMA_QSA_SEL_CHUNK");
        return e != nullptr ? std::max<int64_t>(0, atoll(e)) : 0;
    }();
    const int64_t nt_chunk = sel_chunk > 0 ? std::min<int64_t>(sel_chunk, n_tokens) : n_tokens;

    // the incomplete tail's cells, with n_kv for missing cells; a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * tail_f_all   = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32); // [kpool - 1, n_tokens]
    ggml_tensor * live_tail_all = ggml_clamp(ctx0, ggml_scale_bias(ctx0, tail_f_all, -1.0f, (float) n_kv), 0.0f, 1.0f);

    ggml_tensor * idx_all = nullptr; // [n_sel, n_tokens] F32, the chunks concatenated

    for (int64_t t0 = 0; t0 < n_tokens; t0 += nt_chunk) {
        const int64_t nt    = std::min<int64_t>(nt_chunk, n_tokens - t0);
        const bool    whole = nt == n_tokens;

        // token slices of contiguous tensors are contiguous views
        ggml_tensor * q_c    = whole ? q : ggml_view_3d(ctx0, q, idx_dim, n_idx_h, nt, q->nb[1], q->nb[2], t0*q->nb[2]);
        ggml_tensor * mask_c = whole ? inp_kpool->pool_mask :
            ggml_view_2d(ctx0, inp_kpool->pool_mask, inp_kpool->pool_mask->ne[0], nt, inp_kpool->pool_mask->nb[1], t0*inp_kpool->pool_mask->nb[1]);
        ggml_tensor * tail_f = whole ? tail_f_all :
            ggml_view_2d(ctx0, tail_f_all, kpool - 1, nt, tail_f_all->nb[1], t0*tail_f_all->nb[1]);
        ggml_tensor * live_tail = whole ? live_tail_all :
            ggml_view_2d(ctx0, live_tail_all, kpool - 1, nt, live_tail_all->nb[1], t0*live_tail_all->nb[1]);

        // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
        // which is the lightning indexer with every head weight set to that scale
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, nt), 1.0f/sqrtf((float) idx_dim));
        ggml_tensor * score = ggml_lightning_indexer(ctx0, q_c, pooled, weights, mask_c); // [n_pool, nt]
        cb(score, "indexer_score", il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, nt], unordered
        cb(top_k, "indexer_top_k", il);

        // the top blocks' member cells, from the device's member table (as floats: exact up to 2^24), then the
        // incomplete tail with n_kv for missing cells
        ggml_tensor * idx_f = ggml_get_rows(ctx0, member_rows,
                ggml_reshape_1d(ctx0, top_k, n_top_pool*nt)); // [kpool, n_top_pool*nt]
        idx_f = ggml_reshape_2d(ctx0, idx_f, kpool*n_top_pool, nt);
        idx_f = ggml_concat(ctx0, idx_f, tail_f, 0);
        GGML_ASSERT(idx_f->ne[0] == inp_kpool->n_sel);

        ggml_build_forward_expand(gf, idx_f);

        // the attention skips the cells at or beyond n_kv: send every dead slot there, idx = n_kv + live*(idx - n_kv).
        // the missing tail cells carry the n_kv sentinel, but top_k fills a short selection with invisible pools
        // (padded slots among them): a picked pool is live when visible, that is when its rectified score is not
        // -inf (a visible score is a sum >= 0)
        ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, nt), top_k); // [1, n_top_pool, nt]
        ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
        live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, nt, 1), kpool*n_top_pool, nt);
        ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, nt]

        idx_f = ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, idx_f, 1.0f, (float) -n_kv), live), 1.0f, (float) n_kv);
        // not expanded here: the node order of the unchunked graph stays the one the attention's expansion gives
        idx_all = idx_all == nullptr ? idx_f : ggml_concat(ctx0, idx_all, idx_f, 1);
    }
    const int64_t n_sel = idx_all->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel && idx_all->ne[1] == n_tokens);

    ggml_tensor * sel_idx = ggml_cast(ctx0, idx_all, GGML_TYPE_I32);
    cb(sel_idx, "indexer_sel", il);

    return sel_idx;
}

// GQA self-attention over the cells that the QSA selection keeps
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        float                     kq_scale,
        int                       il) {
    // the attention reads Q as F32, as in build_attn
    if (q_cur->type == GGML_TYPE_BF16) {
        q_cur = ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
    }

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // the selection carries the causal mask: a cell is picked only when it is visible to the token
    // [n_embd_head, n_head_kv, n_kv] -> [n_embd_head, n_kv, n_head_kv]
    ggml_tensor * k = ggml_permute(ctx0, mctx_cur->get_k(ctx0, il), 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx0, mctx_cur->get_v(ctx0, il), 0, 2, 1, 3);

    ggml_tensor * cur = ggml_flash_attn_sel(ctx0, q_cur, k, v, sel, kq_scale);
    cb(cur, "kqv_out", il);

    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], n_tokens);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    static const bool mtp_crop    = getenv("LLAMA_MTP_CROP")    == nullptr || atoi(getenv("LLAMA_MTP_CROP"))    != 0;
    static const bool mtp_kv_only = getenv("LLAMA_MTP_KV_ONLY") == nullptr || atoi(getenv("LLAMA_MTP_KV_ONLY")) != 0;
    const auto & gparams = res->get_params();
    const bool kv_only = mtp_crop && mtp_kv_only && gparams.gtype == LLM_GRAPH_TYPE_DECODER_MTP &&
                         n_outputs == 0 && !cparams.embeddings && cparams.embeddings_nextn_masked &&
                         gparams.chain.tok_in == nullptr && !gparams.chain.out;

    ggml_tensor * sel = nullptr;
    if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    if (kv_only) {
        const auto & layer = model.layers[il];
        ggml_tensor * Kcur = nullptr;
        ggml_tensor * Vcur = nullptr;
        if (!layer.wqkv && layer.wk && layer.wv) {
            Kcur = build_lora_mm(layer.wk, cur);
            if (layer.wk_b) {
                Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            }
            Vcur = build_lora_mm(layer.wv, cur);
            if (layer.wv_b) {
                Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            }
        } else {
            auto [Qcur_unused, Ktmp, Vtmp] = build_qkv(layer, cur,
                    n_embd_head * 2, n_head,
                    n_embd_head,     n_head_kv,
                    n_embd_head,     n_head_kv,
                    il, false);
            GGML_UNUSED(Qcur_unused);
            Kcur = Ktmp;
            Vcur = Vtmp;
        }
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "Kcur_normed", il);

        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        if (inp->self_k_rot[il]) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
        }
        if (inp->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
        }

        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, inp->mctx->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp->mctx->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
        return nullptr;
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp == nullptr) {
        // no memory: the selection holds indices over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = inp_kpool->n_kv - Kcur->ne[2];
        Kcur = ggml_permute(ctx0, ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0), 0, 2, 1, 3);
        Vcur = ggml_permute(ctx0, ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0), 0, 2, 1, 3);
        cur = ggml_flash_attn_sel(ctx0, Qcur, Kcur, Vcur, sel, kq_scale);
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], n_tokens);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = build_mul_act(cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // beta and alpha stay F32: the delta net reads F32 gates
    const ggml_type act_type = ggml_get_compute_type(ctx0);
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    // a RESHAPE for a contiguous z (the CUDA fused gated norm fn_gdn_out matches on it), a view for the rows of a merged qkvz
    ggml_tensor * z_2d = ggml_is_contiguous(z) ?
        ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs) :
        ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    ggml_set_compute_type(ctx0, act_type);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // the FFN writes the type of the streams: F32 once get_rows has cropped the BF16 residual
    qwen4exp_compute_type ct(ctx0, cur->type);

    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // the router's rows are the layer's expert count (an MTP block can keep more experts than a pruned trunk)
    const int64_t n_expert_l = model.layers[il].ffn_gate_inp->ne[1];

    // Build shared experts + expand BEFORE build_moe_ffn so all 7 shexp ops stay contiguous (ggml_cuda_fn_shexp)
    // and precede moe_out's AllReduce, letting fn_ar_hc fuse ADD(ffn_shexp, moe_out) + HC write + norm.
    ggml_tensor * ffn_shexp = nullptr;
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        ggml_build_forward_expand(gf, ffn_shexp);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert_l, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    if (ffn_shexp != nullptr) {
        // Put ffn_shexp first so it stays ahead of moe_out's AllReduce for fn_ar_hc fusion.
        // float experts (the BF16 MTP layer of NVFP4 files) and experts in host memory write F32, also with BF16 activations
        cur = build_add_act(ffn_shexp, moe_out);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx      = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        n_threads = params.cparams.n_threads_batch;
        if (emb != nullptr) {
            return emb->ne[1] == (int64_t) params.ubatch.n_tokens;
        }
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    // the rows are hashed from the token ids (launch-ahead: set again when they are known)
    void token_tensors(std::vector<ggml_tensor *> & out) const override {
        out.push_back(emb != nullptr ? emb : rows);
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * emb  = nullptr;   // F32 [ple_head_dim * ple_n_heads, n_tokens], gathered here when the table is in host memory

    int n_threads = 1; // the batch threads, for the gather of a prompt ubatch's rows

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<int32_t>     idx_buf;
    std::vector<float>       emb_buf;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx_buf.resize(n_heads * n_tokens);
    auto & idx = idx_buf;

    FN_PROF_T(t_p1);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        int64_t ctx[LLAMA_MAX_PLE_NGRAM];
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    FN_PROF_ADD("ple.hash", t_p1);
    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        // a madvise per row: ~2.5 us each, 340 us for a decode window of 8 tokens, where the rows of a resident table
        // are read in a tenth of that; LLAMA_PLE_PREFETCH_MIN (default 64) is the ubatch size from which it pays
        static const int64_t prefetch_min = getenv("LLAMA_PLE_PREFETCH_MIN") != nullptr ? atoll(getenv("LLAMA_PLE_PREFETCH_MIN")) : 64;
        const bool prefetch = model.can_prefetch.count(ple) && n_tokens >= prefetch_min;
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    if (emb != nullptr) {
        // the rows are read here: a graph node on the table would be a CPU split of its own in front of every batch
        const ggml_tensor * ple      = model.per_layer_tok_embd;
        const int64_t       head_dim = ple->ne[0];
        const auto *        traits   = ggml_get_type_traits(ple->type);

        FN_PROF_T(t_p2);
        emb_buf.resize(idx.size() * head_dim);
        // the rows are spread over a table of tens of GB: start the cache misses before the rows are read
        const auto gather = [&](size_t k0, size_t k1) {
            for (size_t k = k0; k < k1; ++k) {
                const char * row = (const char *) ple->data + (size_t) idx[k] * ple->nb[1];
                for (size_t o = 0; o < ple->nb[1]; o += 64) {
                    __builtin_prefetch(row + o);
                }
            }
            for (size_t k = k0; k < k1; ++k) {
                const char * row = (const char *) ple->data + (size_t) idx[k] * ple->nb[1];
                if (ple->type == GGML_TYPE_F32) {
                    memcpy(emb_buf.data() + k*head_dim, row, head_dim*sizeof(float));
                } else {
                    traits->to_float(row, emb_buf.data() + k*head_dim, head_dim);
                }
            }
        };
        // A prompt ubatch reads its rows across persistent host-gather workers: one thread waited on the cache misses
        // of the 11.5 GB table for 11.6 ms per 1024-token ubatch, in front of the window. LLAMA_PLE_THREADS=n (1 = one
        // thread), LLAMA_PLE_THREADS_MIN: the ubatch size from which it pays (default 64).
        static const int ple_threads     = getenv("LLAMA_PLE_THREADS") != nullptr ? std::max(1, atoi(getenv("LLAMA_PLE_THREADS"))) : 0;
        static const int ple_threads_min = getenv("LLAMA_PLE_THREADS_MIN") != nullptr ? atoi(getenv("LLAMA_PLE_THREADS_MIN")) : 64;
        const int n_thr_max = ple_threads > 0 ? ple_threads : std::min(8, std::max(1, n_threads));
        if (n_tokens < ple_threads_min || n_thr_max <= 1) {
            gather(0, idx.size());
        } else {
            llm_graph_parallel_for(n_thr_max, idx.size(), 64, gather);
        }
        FN_PROF_ADD("ple.rows", t_p2);
        FN_PROF_T(t_p3);
        ggml_backend_tensor_set(emb, emb_buf.data(), 0, emb_buf.size()*sizeof(float));
        FN_PROF_ADD("ple.tensor_set", t_p3);
        return;
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il,
        bool                 cont_tail) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, x->type, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();
    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    // a BF16 input reads a BF16 copy of the F32 conv state
    if (state->type != x->type) {
        state = ggml_cast(ctx0, state, x->type);
    }

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots = (int64_t) cparams.n_rs_seq + 1;

    for (int64_t slot = 0; slot < n_slots; ++slot) {
        const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, s_idx));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        // the GDN layers' fused input kernel (fn_gdn_pre) matches VIEW, CONT, VIEW, CPY per slot and writes the slots
        // itself; without that kernel (the PLE conv) the strided copy alone is one kernel instead of a copy and a
        // memcpy (the CONT of a strided view is a 2D memcpy of ~20 us for 368 KB on the P100)
        ggml_tensor * src = cont_tail ? ggml_cont(ctx0, tail) : tail;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    // a table in host memory is gathered by set_input()
    const ggml_tensor * ple = model.per_layer_tok_embd;
    if (ple->data != nullptr && ple->buffer != nullptr && ggml_backend_buffer_is_host(ple->buffer) &&
            (ple->type == GGML_TYPE_F32 || ggml_get_type_traits(ple->type)->to_float != nullptr)) {
        ple_inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(ple_inp->emb);
        ple_inp->n_threads = cparams.n_threads_batch;
        ggml_tensor * emb = ple_inp->emb;
        res->add_input(std::move(ple_inp));
        cb(emb, "ple_embd", -1);

        return emb;
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    // PLE runs in F32 (SUM_ROWS, the conv state and the conv take F32), only its residual add reads the stream type
    qwen4exp_compute_type ct(ctx0, GGML_TYPE_F32);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(qwen4exp_to_type(ctx0, hidden, GGML_TYPE_F32), model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il, /*cont_tail =*/ false);

    // the [kern, hc_dim] kernel keeps the file type: cast it once, the taps are then strided views of it (column k:
    // one weight per channel, stride kern). The taps multiply the padded input where it lies (tokens on ne[0]: a
    // tap is a view with the tokens contiguous and the channel stride of padded), so nothing is transposed or made
    // contiguous per tap; one transpose at the end puts the channels first. Per window this is 10 kernels instead
    // of the 21 and 8 copies the per-tap transposes and casts took (~0.4 ms of a 20 ms window).
    ggml_tensor * w_all = model.layers[il].ple_conv1d;
    if (w_all->type != GGML_TYPE_F32) {
        w_all = ggml_cast(ctx0, w_all, GGML_TYPE_F32);
    }

    ggml_tensor * conv_out = nullptr; // [n_seq_tokens, hc_dim, n_seqs]
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                padded->nb[1], padded->nb[2],
                ggml_row_size(padded->type, start));

        ggml_tensor * wk = ggml_view_2d(ctx0, w_all, 1, hc_dim, w_all->nb[1], k * w_all->nb[0]);

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs] -> [n_embd, hc, n_tokens]
    conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, conv_out));
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
