#pragma once

#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <string>
#include <unordered_set>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <thread>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "mtmd-helper.h"

struct common_speculative;


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_DECISION,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_TRANSCRIBE_RT,
    SERVER_TASK_TYPE_REALTIME, // a conversation over /v1/realtime, see server-realtime.cpp
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
    SERVER_TASK_TYPE_TTS,
    SERVER_TASK_TYPE_PEER_PREFILL, // a head's prompt for this server's layers (server-prefill-peer.h), fd in slot_action.id_slot
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT_TOKEN,       // Output token budget exhausted.
    STOP_TYPE_LIMIT_CONTEXT,     // Context is full and context shifting is disabled.
    STOP_TYPE_LIMIT_INDENTATION, // A generated line does not meet the minimum indentation.
    STOP_TYPE_LIMIT_TIME,        // Generation time limit reached at a newline.
    STOP_TYPE_LIMIT,             // Generic limit (e.g. loop guard)
    STOP_TYPE_DEADLINE,          // the request's deadline_s passed: finish_reason "deadline"
};

enum server_control_action {
    SERVER_CONTROL_ACTION_NONE,
    SERVER_CONTROL_ACTION_REASONING_END,
    SERVER_CONTROL_ACTION_AUDIO_APPEND, // push control_audio into the slot's audio stream
    SERVER_CONTROL_ACTION_AUDIO_COMMIT, // flush the audio stream, more audio can follow
    SERVER_CONTROL_ACTION_AUDIO_END,    // flush the audio stream and end it
    // realtime conversations (SERVER_TASK_TYPE_REALTIME), applied in order with the audio actions
    SERVER_CONTROL_ACTION_TEXT_APPEND,     // append control_text to the conversation
    SERVER_CONTROL_ACTION_RESPONSE_CREATE, // generate after control_text, see control_response
    SERVER_CONTROL_ACTION_RESPONSE_CANCEL, // stop the response being generated
    SERVER_CONTROL_ACTION_CLEAR,           // drop the conversation
};

// a response of a realtime conversation
struct server_control_response {
    mtmd_helper_gen_audio_out_mode out_mode  = MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    common_params_sampling         sampling;       // of the text tokens: tool call grammar and preserved tokens
    int32_t                        n_predict = -1; // text tokens and audio frames, -1: until the context is full
    std::string                    lang;           // empty: model default
    std::string                    voice;          // empty: model default
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    double  deadline_s    = 0;  // if positive, end the reply this many seconds after the request with finish_reason "deadline"
    int64_t t_deadline_us = -1; // the deadline in ggml_time_us(), -1 = none

    bool loop_guard = false; // cut a degenerate repetition (server_loop_guard)

    // S4: optional RoCE peer cache pull endpoint ("host:port") set by proxy on session move
    std::string peer_cache_from;

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    server_control_action control_action = SERVER_CONTROL_ACTION_NONE;
    std::string           control_cmpl_id;
    std::vector<float>    control_audio; // PCM F32 samples for SERVER_CONTROL_ACTION_AUDIO_APPEND
    std::string           control_text;  // raw text, special tokens are parsed
    server_control_response control_response;

    // reported in generation_settings, parsing itself is owned by the chat session
    common_chat_format      chat_format      = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_session chat_session; // owns all parsing for this generation
    common_chat_msg chat_msg;
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // transcriptions API: true if a non-space char was sent
    bool asr_text_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    task_result_state(common_chat_session session = {});

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false,
        bool truncated = false); // the reply was cut (limit, stop string): drop a closer it began
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct decision {
        std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     label_pos;    // if set, prompt position of each output, else the last token
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;
        // if set, the prompt must be the only sequence of its batch
        bool                     no_batching = false;

        // if set, the outputs are the pooled embeddings of the sequence, one score per class
        bool                     pooled = false;

        // first prompt position that is read, -1 if none
        int32_t pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            for (size_t i = 0; i < span.size(); i++) {
                if (span[i] != 0) {
                    return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
                }
            }
            return pos;
        }

        // joint head: span id of each prompt token, see llama_batch_ext_set_pool_span()
        std::vector<int32_t> span;
        // llama_pool_span_type of span k at index k - 1
        std::vector<int32_t> span_types;

        // one value per prompt token, see llama_batch_ext_set_attn_scope()
        std::vector<int32_t> attn_scope;
    };
    decision decision;

    // used by SERVER_TASK_TYPE_EMBEDDING with pool_groups
    struct pool {
        std::vector<int32_t>              span;   // span id of each prompt token, 0 = none, see llama_batch_ext_set_pool_span()
        std::vector<std::vector<int32_t>> groups; // span ids of each output
    };
    pool pool;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    // used by SERVER_TASK_TYPE_TTS
    mtmd_helper::gen_audio::inp tts_inp;

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.markers.empty() || !decision.span.empty() || decision.pooled;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.labels.empty();
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void apply_chat_session(const common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        params.message_spans = tokens.find_message_spans(session.message_delimiters());
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    common_chat_input content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;
    json      loop_guard; // what the loop guard did, null = nothing (usage.loop_guard)

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        const bool truncated =
            stop == STOP_TYPE_LIMIT ||
            stop == STOP_TYPE_LIMIT_TOKEN ||
            stop == STOP_TYPE_LIMIT_CONTEXT ||
            stop == STOP_TYPE_LIMIT_INDENTATION ||
            stop == STOP_TYPE_LIMIT_TIME ||
            stop == STOP_TYPE_WORD ||
            stop == STOP_TYPE_DEADLINE;
        oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs, false, truncated);

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    common_chat_input content;
    llama_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    bool audio_commit_drained = false; // realtime: non-final commit has fully decoded
    completion_token_output prob_output;
    server_slot_stats stats;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;
    bool asr_text_started       = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

// one event of a realtime conversation: text and audio of the response being generated, or its end
struct server_task_result_realtime : server_task_result {
    common_chat_input  content;             // the text with its token
    std::vector<float> audio;               // PCM F32 at the sample rate of mtmd_gen_audio_get_info()
    bool               response_done = false;
    bool               cancelled     = false;
    int32_t            n_decoded     = 0;

    virtual bool is_stop() override {
        return false; // the session ends when the client leaves, the task is cancelled then
    }

    virtual json to_json() override;
};

struct server_task_result_tts : server_task_result {
    std::string audio; // raw bytes for this chunk (WAV or PCM, per request's out_type)
    int32_t     sample_rate = 0;
    bool        final = false; // true for the last chunk of a request

    virtual bool is_stop() override { return final; }

    virtual json to_json() override;
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_decision : server_task_result {
    std::vector<float> scores; // one raw model output per option

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    server_metrics metrics;

    // all zeros when the disk prompt cache is disabled
    server_prompt_cache_disk_stats cache_disk;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

struct server_prompt {
    server_tokens tokens;

    std::list<common_prompt_checkpoint> checkpoints;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
        };
    }
};

// M2: the host prompt cache keeps a conversation as the segments of its attention cells (position ranges, saved once:
// a later save of the same conversation appends only the new cells) plus its recurrent state (fixed size, refreshed at
// every save) in pinned host memory from a slab pool (a few big cudaMallocHost allocations, first-fit, never freed: the
// one-off pinning of a bigger buffer cost 0.2-2.5 s and happened 39 times in an hour). The llama side keeps the cells
// of a saved segment in the GPU cache as ghost cells, so restoring the conversation that was just switched out copies
// nothing (llama_state_seq_set_data_range).

// pinned (the GPU's host buffer type) or plain slabs with a first-fit free list per slab
struct server_state_pool {
    ggml_backend_buffer_type_t buft = nullptr;
    size_t slab_size = 512ull*1024*1024;
    size_t limit     = 0; // the cache's size limit: no slab is pinned ahead past it (0 = none)

    struct slab {
        ggml_backend_buffer_t buf = nullptr;
        uint8_t * base = nullptr;
        size_t    cap  = 0;
        std::map<size_t, size_t> free_blocks; // offset -> size, coalesced
    };
    std::vector<slab> slabs;
    size_t n_used = 0;

    // a slab pinned on a thread ahead of need (LLAMA_CACHE_SLAB_PREFETCH=0 off)
    std::thread       th;
    std::mutex        mtx;
    std::vector<slab> pending;
    bool              prefetching = false;

    ~server_state_pool();

    // HC3: the pool's capacity cap (0 = the cache limit plus two slabs; no cap without a limit) and whether the last
    // alloc() failed on it (a skipped save, not an out-of-memory)
    size_t cap_max     = 0;
    bool   cap_refused = false;

    // n bytes (rounded up to 256); the slab index in slab_out; nullptr when no memory could be had. Terminates on every
    // path: at most two first-fit passes (before and after a prefetch in flight is joined) and one new slab
    uint8_t * alloc(size_t n, int32_t & slab_out);
    uint8_t * fit(size_t n, int32_t & slab_out);
    void      adopt_pending();
    size_t    max_capacity() const;
    void      free(int32_t slab, uint8_t * p, size_t n);
    size_t    capacity() const;

    // slabs for bytes of state up front (LLAMA_CACHE_PREALLOC_MIB at the server start)
    void prealloc(size_t bytes);
    void prefetch();
    bool new_slab(size_t cap, slab & s);

    static size_t round(size_t n) { return (n + 255) & ~(size_t) 255; }
};

struct server_state_buf {
    server_state_pool * pool = nullptr;
    int32_t   slab = -1;
    uint8_t * p    = nullptr;
    size_t    n    = 0;
    size_t    cap  = 0;

    server_state_buf() = default;
    server_state_buf(const server_state_buf &) = delete;
    server_state_buf & operator=(const server_state_buf &) = delete;
    server_state_buf(server_state_buf && o) noexcept { *this = std::move(o); }
    server_state_buf & operator=(server_state_buf && o) noexcept {
        if (this != &o) {
            release();
            pool = o.pool; slab = o.slab; p = o.p; n = o.n; cap = o.cap;
            o.pool = nullptr; o.slab = -1; o.p = nullptr; o.n = o.cap = 0;
        }
        return *this;
    }
    ~server_state_buf() { release(); }

    uint8_t *       data()           { return p; }
    const uint8_t * data()     const { return p; }
    size_t          size()     const { return n; }
    size_t          capacity() const { return cap; }
    bool            empty()    const { return n == 0; }
    void            clear()          { n = 0; }

    // a buffer of c bytes from the pool (reused in place when the capacity already fits); false when no memory could be had
    bool alloc(server_state_pool & pool, size_t c);
    void resize(size_t m) { GGML_ASSERT(m <= cap); n = m; }
    void release();
};

// the attention cells with positions [p0, p1) of the target (and of the drafter, when there is one)
struct server_state_seg {
    llama_pos p0 = 0;
    llama_pos p1 = 0;

    // M3: the drafter's part starts at d0 <= p0 and held cells up to d1 when it was saved (the MTP drafter lags the target:
    // its cells for the last token(s) of a turn come with the next turn, so a kept segment ends early in the drafter and the
    // next delta must start there, or the restored drafter sequence has a hole and its pools no longer match)
    llama_pos d0 = 0;
    llama_pos d1 = INT32_MAX;

    server_state_buf main;
    server_state_buf drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_data {
    std::vector<server_state_seg> segs; // in position order, tiling [0, n_tokens) (the last one may reach past it)
    server_state_buf recr;              // the target's recurrent state (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
    std::vector<uint8_t> spec;          // the drafter's per-sequence state (e.g. the deferred boundary), empty = none

    size_t size() const {
        size_t res = recr.size() + spec.size();
        for (const auto & seg : segs) {
            res += seg.size();
        }
        return res;
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // the slot whose prompt this entry is (loaded into it, or saved from it and still held): its next save appends
    // the new cells only; an owned entry is neither evicted nor loaded into another slot
    std::atomic<int32_t> owner { -1 };

    // S4: readers pinning this entry while serving a peer cache pull; guarded by server_prompt_cache::mtx
    int32_t pin_count = 0;
    bool    writing   = false;
    bool    broken    = false;

    // L3 SSD persistence tracking: token count last enqueued/loaded from disk (-1 = never persisted)
    int32_t last_disk_n_tokens = -1;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt.size();
        }

        return res;
    }
};

struct server_disk_cache_entry {
    std::string  path;
    llama_tokens tokens;
    size_t       n_bytes  = 0;
    int64_t      mtime_ns = 0;
    uint64_t     prefix_h = 0;
};

struct server_prompt_cache {
    // host_buft: the buffer type of the state buffers (a device's host buffer type for pinned memory; nullptr = plain)
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, ggml_backend_buffer_type_t host_buft = nullptr, uint64_t cache_sig = 0);

    // the pool outlives the entries (declared first: destroyed last), their buffers go back to it
    server_state_pool pool;

    mutable std::mutex mtx;

    std::list<server_prompt_cache_state> states;

    ~server_prompt_cache();

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    bool disk_enabled() const { return !disk_dir.empty(); }

    void flush_disk();

    size_t size() const;

    size_t n_tokens() const;

    size_t count() const;

    // save the slot's prompt: onto the entry it owns (*origin: the new cells only, the recurrent state refreshed), else
    // as a new entry. The slot's checkpoints move into the entry (move_checkpoints) or are copied. Returns the entry
    // (now owned by the slot) or nullptr when nothing was saved (already cached, over the limit, no memory); *origin
    // follows.
    server_prompt_cache_state * save(server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, server_prompt_cache_state ** origin, bool move_checkpoints);

    // restore the cached prompt that best matches tokens_new into the slot (its current cells are removed first), or
    // keep the slot's prompt when none is better: then the checkpoints of saved (the entry save() just made from it)
    // come back. *origin = the entry the slot's prompt is now.
    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, server_prompt_cache_state * saved, server_prompt_cache_state ** origin);

    // the slot no longer holds the entry's cells (prompt_clear)
    void release(server_prompt_cache_state * e);

    // S4: pin the best un-broken entry matching at least min_lcp text tokens for a concurrent peer pull
    server_prompt_cache_state * pin_best_prefix(const llama_tokens & tokens, int min_lcp, int * lcp_out);

    // S4: release a peer-pull pin (and erase broken unowned entries once the last pin drops)
    void unpin(server_prompt_cache_state * e);

    // S4: return checkpoints moved out by load() if a subsequent peer pull replaces the slot's prompt before eviction
    void put_checkpoints(server_prompt_cache_state * e, std::list<common_prompt_checkpoint> & ckpts);

    // HC1: the entry load() would restore for tokens_new instead of the slot's prompt, when its common prefix with
    // tokens_new is at least min_gain tokens longer than the slot's; nullptr = none (the slot keeps its prompt)
    const server_prompt_cache_state * find_better(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int min_gain);

    // L3-aware check: true if either RAM or SSD L3 has a qualifying entry beating the slot by at least min_gain tokens
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int min_gain, int * n_tokens_out = nullptr);

    // HC1: the entry was used now (saved or restored): it becomes the newest, the last to be evicted (LRU;
    // LLAMA_CACHE_LRU=0: the old order, by first save)
    void touch(server_prompt_cache_state * e);

    void update();

private:
    size_t size_locked() const;
    size_t n_tokens_locked() const;
    void   touch_locked(server_prompt_cache_state * e);

    // the oldest entry no slot owns, states.end() when every entry is owned
    std::list<server_prompt_cache_state>::iterator evictable();
    std::list<server_prompt_cache_state>::iterator evictable_locked();

    // the entry load() restores for tokens_new (most similar, keeps the most context), states.end() = the slot's prompt
    std::list<server_prompt_cache_state>::iterator best_entry(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int * lcp_out);
    std::list<server_prompt_cache_state>::iterator best_entry_locked(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int * lcp_out);

    // HC1: an entry no slot owns, oldest first, sheds its older checkpoints down to the newest LLAMA_CACHE_TRIM_CKPTS
    // (default 3; < 0 = never); the bytes freed, 0 = nothing left to trim
    size_t trim_checkpoints_one();
    size_t trim_checkpoints_one_locked();

    // until size() + need fits the limit: trim checkpoints of unowned entries first, then evict the oldest
    void make_room(size_t need, const char * why);
    void make_room_locked(size_t need, const char * why);

    // L3 SATA SSD persistent prompt cache state (disabled when disk_dir is empty)
    struct disk_seg_blob {
        llama_pos p0 = 0, p1 = 0, d0 = 0, d1 = INT32_MAX;
        std::vector<uint8_t> main;
        std::vector<uint8_t> drft;
    };
    struct disk_write_job {
        std::string                         path;
        uint64_t                            sig      = 0;
        uint64_t                            prefix_h = 0;
        llama_tokens                        tokens;
        std::vector<disk_seg_blob>          segs;
        std::vector<uint8_t>                recr;
        std::vector<uint8_t>                spec;
        std::list<common_prompt_checkpoint> ckpts;
    };

    std::string                          disk_dir;
    size_t                               disk_limit_bytes  = 0;
    size_t                               disk_min_tokens   = 4096;
    size_t                               disk_delta_tokens = 256;
    uint64_t                             cache_sig         = 0;
    std::vector<server_disk_cache_entry> disk_entries;

    std::mutex              disk_mtx;
    std::condition_variable disk_cv;
    std::condition_variable disk_done_cv;
    std::deque<disk_write_job> disk_queue;
    bool                    disk_writing = false;
    bool                    disk_stop    = false;
    std::thread             disk_worker;

    void scan_disk_dir();
    void disk_worker_loop();
    void enqueue_disk_save_locked(server_prompt_cache_state & e);
    int  best_disk_entry_locked(const server_prompt & prompt, const server_tokens & tokens_new, int lcp_ram, float f_keep_ram, float f_sim_ram, int * lcp_out) const;
    std::list<server_prompt_cache_state>::iterator promote_disk_entry(const std::string & path, const server_tokens & tokens_new, int32_t id_slot, std::unique_lock<std::mutex> & lk);
};

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};
