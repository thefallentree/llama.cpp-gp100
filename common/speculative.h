#pragma once

#include "llama.h"
#include "common.h"

#include <functional>

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// DSpark: how many of the n leading drafts of a block to keep. conf[i * stride] is the confidence of draft i. The block
// ends at the first draft whose own confidence is below p_min (0: no floor) or where the running product of the
// confidences, this draft's included, drops below p_cum (0: no cut): a long window whose later drafts are likely to be
// rejected is not verified whole. The cut only shortens the block, the kept drafts are the same tokens.
size_t common_speculative_dspark_keep(const float * conf, size_t stride, size_t n, float p_min, float p_cum);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp, draft-dflash2 and draft-dspark sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// WP10: the drafter's catch-up of a prompt batch on a thread of the speculative context, while the caller goes on
// with the target's next batch. h_tgt points at the target's unmasked nextn rows of this batch (row k for batch
// index k): the caller keeps them unchanged until the job is done (llama_set_embeddings_nextn_slot and the wait
// below), the drafter never touches ctx_tgt from the thread. Only the tokens of the batch are kept (no embd rows).
// Every other entry point of the speculative context joins the pending jobs first. Returns the job number (>= 0) or
// -1 when the batch cannot go async (no thread: LLAMA_SPEC_CATCHUP_ASYNC=0, embd rows, a previous job failed).
int64_t common_speculative_process_async(common_speculative * spec, const common_batch & batch, const float * h_tgt);

// waits until the async jobs up to and including number k are done; false when one of them failed
bool common_speculative_catchup_wait(common_speculative * spec, int64_t k);

// waits for every pending async job; false when one failed
bool common_speculative_catchup_join(common_speculative * spec);

// whether the async catch-up thread exists (LLAMA_SPEC_CATCHUP_ASYNC, default on when a draft context exists)
bool common_speculative_catchup_async(const common_speculative * spec);

// the number the next async job gets
int64_t common_speculative_catchup_next(const common_speculative * spec);


// sync only the final target hidden row per sequence into pending state (no draft context compute)
bool common_speculative_sync_pending_h(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// (optional) a hook the drafter calls from inside common_speculative_draft once the first decode of a draft is
// launched and before it waits for it: the caller launches the target's next decode there (llama_decode_prepare),
// so that its host side runs while the draft computes. Drafters that do not decode never call it.
void common_speculative_set_launch_hook(common_speculative * spec, std::function<void()> hook);

// the longest draft of the drafters that call the launch hook (MTP / DFlash2): the rows of the window launched there
int32_t common_speculative_n_max_ahead(const common_speculative * spec);

// positive when an all-SWA drafter (e.g. DFlash2) only needs the trailing window of target features
int32_t common_speculative_swa_bound(const common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// SPMD TP=6 sharded MTP draft hooks (registered by llama-server when LLAMA_MTP_TP6=1).
// Kept behind a callback table so libcommon has no link dependency on tools/server.
struct common_speculative_spmd_h_tag {
    uint64_t tgt_gen = 0; // 0 = inline/zero; >0 = target process generation id
    int32_t  tgt_row = -1;
    uint8_t  is_zero = 0; // 1 = all-zeros (warmup)
};

struct common_speculative_spmd_dft_hooks {
    bool     (*step1)(llama_token tok, llama_pos pos, llama_seq_id seq_id,
                      int32_t state_row, int32_t top_k, bool use_host_embd) = nullptr;
    bool     (*process)(llama_context * ctx_dft, const common_batch & batch,
                        const llama_token * tok_ids_for_host_embd,
                        const common_speculative_spmd_h_tag * h_tags,
                        int32_t top_k, uint32_t kv_hint,
                        const float * taps3_rows) = nullptr;
    void     (*mem_seq_rm)(llama_seq_id seq_id, llama_pos p0, llama_pos p1) = nullptr;
    void     (*mem_clear)(bool data) = nullptr;
    uint64_t (*get_tgt_gen)() = nullptr;
    bool     (*dspark_inject)(llama_seq_id seq_id, const int32_t * rows, const llama_pos * poses,
                              int32_t n_rows, bool use_dev_features) = nullptr;
    bool     (*dspark_draft)(const common_batch & batch) = nullptr;
};

void common_speculative_set_spmd_dft_hooks(const common_speculative_spmd_dft_hooks * hooks);

bool common_speculative_get_mtp_tp6_config(
        const common_speculative * spec,
        bool * out_dev_h_chain,
        int32_t * out_top_k,
        bool * out_host_embd,
        bool * out_mtp_3tap = nullptr,
        int32_t * out_tap0 = nullptr,
        int32_t * out_tap1 = nullptr);

bool common_speculative_get_dspark_tp6_config(
        const common_speculative * spec,
        std::vector<int32_t> * out_target_layers,
        bool * out_use_dev_features,
        bool * out_causal_attn,
        bool * out_nextn_masked);

void common_speculative_warm_dft(common_speculative * spec);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
