#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// Pipelined prefill over two nodes (qwen4exp): the next decodes run layers [il_begin, il_end) only (il_end < 0: to the
// last layer; 0, -1 = the whole model again). From il_begin > 0 the residual of every token comes from
// llama_set_hc_input instead of the embeddings; up to il_end < n_layer the residual after layer il_end - 1 is the
// nextn embedding output (llama_get_embeddings_nextn, unmasked) and the graph has no head (no logits).
LLAMA_API void llama_set_layer_range(struct llama_context * ctx, int32_t il_begin, int32_t il_end);

// The residual rows for a decode that starts past layer 0: row r (n_embd_out floats) is entry r of the next decode's batch
// (pos0: the index of the batch's first entry in the prompt; not its position once the prompt holds images).
LLAMA_API void llama_set_hc_input(struct llama_context * ctx, const float * data, llama_pos pos0, int64_t n_rows);

// A sequence's state restricted to the layers [il_lo, il_hi) (il_hi < 0: to the last). The set call writes only the
// data of those layers into the cells the sequence already holds (same positions in the same order, as after the
// same tokens were decoded into an empty memory): the other layers and the cell metadata stay as they are.
LLAMA_API size_t llama_state_seq_get_size_layers(struct llama_context * ctx, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi);
LLAMA_API size_t llama_state_seq_get_data_layers(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi);
LLAMA_API size_t llama_state_seq_set_data_layers(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi);

// The same restricted by flags (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY: the recurrent rows of those layers only). A set with
// LLAMA_STATE_SEQ_FLAGS_ADOPT_POS takes the saved recurrent position instead of requiring the sequence's own: the head of
// a pipelined prefill assembles a context checkpoint at an earlier position from the stages' snapshots this way.
#define LLAMA_STATE_SEQ_FLAGS_ADOPT_POS 256
LLAMA_API size_t llama_state_seq_get_size_layers_ext(struct llama_context * ctx, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi, llama_state_seq_flags flags);
LLAMA_API size_t llama_state_seq_get_data_layers_ext(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi, llama_state_seq_flags flags);
LLAMA_API size_t llama_state_seq_set_data_layers_ext(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, int32_t il_lo, int32_t il_hi, llama_state_seq_flags flags);

// M2: a range state: the attention cells of the sequence with a position in [pos_lo, pos_hi) (the indexer cells and
// the pooled rows of the pools inside the range with them), no recurrent state. A set appends the cells to the
// sequence as they are (positions saved), so a conversation is restored as its saved ranges in order, followed by
// its recurrent state (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY). The cells of a saved range stay in the cache as "ghost"
// cells after the sequence is removed: a set of the same data finds them and copies nothing (LLAMA_KV_GHOSTS=0 off).
LLAMA_API size_t llama_state_seq_get_size_range(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos_lo, llama_pos pos_hi);
LLAMA_API size_t llama_state_seq_get_data_range(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_pos pos_lo, llama_pos pos_hi);
LLAMA_API size_t llama_state_seq_set_data_range(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id);

// M3: the first position >= p0 that the sequence's attention cells do not hold (the end of its contiguous run from p0);
// pos_max + 1 when there is no hole, p0 when p0 itself is missing; -1 when the memory has no attention cache
LLAMA_API llama_pos llama_memory_seq_pos_gap(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

// the number of unmasked nextn output slots (llama_set_embeddings_nextn_slot): 1 when the rows are not double-buffered
LLAMA_API int32_t llama_get_embeddings_nextn_slots(const struct llama_context * ctx);

// Launch-ahead safety fence (LLAMA_SPEC_AHEAD=1): while a target context's gated decode window spins on the device,
// disallow graph build/gallocr reallocation on the companion draft context (declines with GGML_STATUS_ABORTED instead
// of calling ggml_gallocr_reserve -> cudaFree or instantiating a new CUDA graph).
LLAMA_API void llama_set_disallow_graph_alloc(struct llama_context * ctx, bool value);

// True when ctx already holds a warm (n_compute >= 2) single-token, single-output unchained graph slot and pos_next
// does not sit on a geometric KV / k-pool bucket boundary.
LLAMA_API bool llama_has_warm_draft_slot(const struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos_next);

// Selects the target layer_inp tap source for architectures with multi-stream hyper-connections (e.g. qwen4exp):
// 0 = auto (attn_mix for qwen4exp), 1 = attn_mix (attn_in_next), 2 = mean (pre-PLE hc_stream_mean),
// 3 = ple_mean (post-PLE hc_stream_mean), 4 = stream0. Overridden by LLAMA_QWEN4_DFLASH_TAP env var.
LLAMA_API void llama_set_embeddings_layer_inp_source(struct llama_context * ctx, int32_t source);

// DeepSeek-V4.1 exact long-prompt layer skip. Tells the context that the prompt of seq_id ends at pos_end (the position
// after its last token): a ubatch of that sequence that has no output and lies wholly before pos_end minus the returned
// number of rows only runs the layers up to the last compressed-stream source (and of that one only what it publishes
// for the later rows), which leaves the logits of the prompt's last row and the state the decode reads as the full
// work leaves them (see llama_model_deepseek41::graph). Only active with LLAMA_DSV41_LAYER_SKIP=1 (2: also with a
// drafter's layer-input taps past the source, which then read zeros for the skipped rows).
// Returns the number of rows before pos_end that run in full, 0 when the model or the env does not skip (the call then
// clears seq_id). A negative pos_end clears the setting. Set it before every batch of a prompt and clear it after, a
// ubatch of a sequence whose setting is stale would be skipped.
LLAMA_API int32_t llama_set_prompt_end(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos_end);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
