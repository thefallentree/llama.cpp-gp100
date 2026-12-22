#include "server-task.h"

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"
#include "../../src/llama-ext.h" // staging API: llama_state_seq_*_range

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

//
// task_params
//

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_format)},
            {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      lora},
        };
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    return json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_format)},
        {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      lora},
    };
}

//
// task_result_state
//
task_result_state::task_result_state(common_chat_session session)
    : chat_session(std::move(session))
    , chat_msg(chat_session.msg())
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
}

common_chat_msg task_result_state::update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls,
        bool truncated) {
    auto msg_prv_copy = chat_msg;
    auto new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added, truncated);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        auto all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static std::string string_lstrip_space(const std::string & str) {
    const size_t start = str.find_first_not_of(" \t\n\r");
    return start == std::string::npos ? std::string() : str.substr(start);
}

// Preserve the documented /completion stop_type values. Responses maps the detailed causes separately.
static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:               return "eos";
        case STOP_TYPE_WORD:              return "word";
        case STOP_TYPE_LIMIT_TOKEN:
        case STOP_TYPE_LIMIT_CONTEXT:
        case STOP_TYPE_LIMIT_INDENTATION:
        case STOP_TYPE_LIMIT_TIME:
        case STOP_TYPE_LIMIT:             return "limit";
        case STOP_TYPE_DEADLINE:          return "deadline";
        default:                          return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? to_json_anthropic_stream() : to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content.text},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    json usage = {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
    if (!loop_guard.is_null()) {
        usage["loop_guard"] = loop_guard;
    }
    return usage;
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = "stop";
    } else if (stop == STOP_TYPE_DEADLINE) {
        finish_reason = "deadline";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    } else if (stop == STOP_TYPE_DEADLINE) {
        finish_reason = "deadline";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    } else if (stop == STOP_TYPE_DEADLINE) {
        finish_reason = "deadline";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (stats.is_set()) {
        deltas.back()["timings"] = stats.to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

struct responses_termination {
    bool incomplete;
    json incomplete_details;

    const char * status() const { return incomplete ? "incomplete" : "completed"; }
    const char * event()  const { return incomplete ? "response.incomplete" : "response.completed"; }
};

static const char * responses_incomplete_reason(stop_type stop) {
    switch (stop) {
        case STOP_TYPE_LIMIT_TOKEN:
        case STOP_TYPE_LIMIT:             return "max_output_tokens";
        case STOP_TYPE_LIMIT_CONTEXT:     return "context_limit";
        case STOP_TYPE_LIMIT_INDENTATION: return "indentation_limit";
        case STOP_TYPE_LIMIT_TIME:
        case STOP_TYPE_DEADLINE:          return "time_limit";
        case STOP_TYPE_NONE:
        case STOP_TYPE_EOS:
        case STOP_TYPE_WORD:              return nullptr;
    }
    GGML_ABORT("invalid stop type");
}

static responses_termination responses_termination_for(stop_type stop) {
    if (const char * reason = responses_incomplete_reason(stop)) {
        return {true, json {{"reason", reason}}};
    }
    return {false, nullptr};
}

static bool responses_tool_call_incomplete(stop_type stop, size_t call_index, size_t call_count) {
    // A cutoff can happen after the final call closes. Without parser boundaries, assume it did not close.
    return responses_incomplete_reason(stop) != nullptr && call_index + 1 == call_count;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    const auto termination = responses_termination_for(stop);

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<json> output;

    const bool message_incomplete   = termination.incomplete && msg.tool_calls.empty();
    const bool reasoning_incomplete = message_incomplete && msg.content.empty();

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            reasoning_incomplete ? "incomplete" : "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", message_incomplete ? "incomplete" : "completed"},
            {"type",   "message"},
        });
    }

    const auto & tool_calls = msg.tool_calls;
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const auto & tool_call = tool_calls[i];
        const bool call_incomplete = responses_tool_call_incomplete(stop, i, tool_calls.size());
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    call_incomplete ? "incomplete" : "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at",       termination.incomplete ? json(nullptr) : json(t)},
        {"created_at",         t},
        {"id",                 oai_resp_id},
        {"model",              oaicompat_model},
        {"object",             "response"},
        {"output",             output},
        {"status",             termination.status()},
        {"incomplete_details", termination.incomplete_details},
        {"usage",              json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    const auto termination = responses_termination_for(stop);
    const bool message_incomplete   = termination.incomplete && oaicompat_msg.tool_calls.empty();
    const bool reasoning_incomplete = message_incomplete && oaicompat_msg.content.empty();

    std::vector<json> server_sent_events;
    std::vector<json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            reasoning_incomplete ? "incomplete" : "completed"},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  message_incomplete ? "incomplete" : "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    const auto & tool_calls = oaicompat_msg.tool_calls;
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const auto & tool_call = tool_calls[i];
        const bool call_incomplete = responses_tool_call_incomplete(stop, i, tool_calls.size());
        const size_t item_output_index = output_index++;
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    call_incomplete ? "incomplete" : "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        if (!call_incomplete) {
            server_sent_events.push_back(json {
                {"event", "response.function_call_arguments.done"},
                {"data", json {
                    {"type",         "response.function_call_arguments.done"},
                    {"item_id",      output_item.at("id")},
                    {"output_index", item_output_index},
                    {"arguments",    tool_call.arguments},
                }}
            });
        }
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", termination.event()},
        {"data", json {
            {"type", termination.event()},
            {"response", json {
                {"id",                 oai_resp_id},
                {"object",             "response"},
                {"created_at",         t},
                {"completed_at",       termination.incomplete ? json(nullptr) : json(t)},
                {"status",             termination.status()},
                {"incomplete_details", termination.incomplete_details},
                {"model",              oaicompat_model},
                {"output",             output},
                {"usage",              json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.is_set()) {
        server_sent_events.back().at("data")["timings"] = stats.to_json();
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  string_lstrip_space(oaicompat_msg.content)},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    if (stats.is_set()) {
        events.back().at("data")["timings"] = stats.to_json();
    }

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;
    asr_text_started       = state.asr_text_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!string_lstrip_space(diff.content_delta).empty()) {
            state.asr_text_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content.text},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.is_set()) {
            last_json["timings"] = stats.to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.to_json();
        }
    }

    return deltas;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", 0},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"output_index", 0},
                    {"content_index", 0},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"item", json {
                            {"content", json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(json {
                    {"event", "response.content_part.added"},
                    {"data", json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"content_index", 0},
                        {"part", json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(json {
                {"event", "response.output_text.delta"},
                {"data", json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"output_index", anthropic_has_reasoning ? 1 : 0},
                    {"content_index", 0},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (stats.is_set()) {
            data["timings"] = stats.to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.to_json();
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    // only the parsed content is the transcript, e.g. the "language XXX" prefix of Qwen3-ASR is reasoning
    json events = json::array();
    bool started = asr_text_started;
    for (const auto & diff : oaicompat_msg_diffs) {
        // no leading space in the transcript
        const std::string delta = started ? diff.content_delta : string_lstrip_space(diff.content_delta);
        if (!delta.empty()) {
            events.push_back({
                {"type", "transcript.text.delta"},
                {"delta", delta},
            });
            started = true;
        }
    }
    return events;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_tts
//
json server_task_result_realtime::to_json() {
    return json {
        {"text",          content.text},
        {"n_samples",     audio.size()},
        {"response_done", response_done},
        {"cancelled",     cancelled},
        {"n_decoded",     n_decoded},
    };
}

json server_task_result_tts::to_json() {
    return json {
        {"sample_rate", sample_rate},
        {"n_bytes",     audio.size()},
        {"final",       final},
    };
}

//
// server_task_result_decision
//
json server_task_result_decision::to_json() {
    return json {
        {"index",            index},
        {"scores",           scores},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_slots::to_json() {
    return slots_data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// whole numbers are printed in full, the default stream precision rounds them to 6 digits
static std::string metric_value_str(double value) {
    if (value == std::floor(value) && std::fabs(value) < 9007199254740992.0) { // 2^53
        return std::to_string((int64_t) value);
    }

    std::ostringstream ss;
    ss << value;
    return ss.str();
}

// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string server_task_result_metrics::to_metrics() {
    const std::vector<metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_tokens_reusable_total",
            "Number of prompt tokens shared with a cached state (cached / reusable = the hit share)",
            (double) metrics.n_prompt_reusable
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "kv_preemptions_total",
            "Requests paused to recompute later because the KV cache was full",
            (double) metrics.n_kv_preempted
        }, {
            "kv_preempted_tokens_total",
            "Tokens whose KV cells were freed by preemption and must be recomputed",
            (double) metrics.n_kv_preempted_tokens
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        }, {
            "prompt_cache_disk_saves_total",
            "Disk prompt cache: Number of prompts saved",
            (double) cache_disk.n_saves
        }, {
            "prompt_cache_disk_save_bytes_total",
            "Disk prompt cache: Number of bytes written",
            (double) cache_disk.size_saved
        }, {
            "prompt_cache_disk_save_seconds_total",
            "Disk prompt cache: Total time spent saving prompts",
            cache_disk.t_save / 1.e6
        }, {
            "prompt_cache_disk_loads_total",
            "Disk prompt cache: Number of prompts loaded",
            (double) cache_disk.n_loads
        }, {
            "prompt_cache_disk_load_bytes_total",
            "Disk prompt cache: Number of bytes read",
            (double) cache_disk.size_loaded
        }, {
            "prompt_cache_disk_load_seconds_total",
            "Disk prompt cache: Total time spent loading prompts",
            cache_disk.t_load / 1.e6
        }, {
            "prompt_cache_disk_evictions_total",
            "Disk prompt cache: Number of files removed to stay under the size limit",
            (double) cache_disk.n_evictions
        },
    };

    const std::vector<metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per llama_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        }, {
            "prompt_cache_disk_files",
            "Disk prompt cache: Number of files in the directory",
            (double) cache_disk.n_files
        }, {
            "prompt_cache_disk_bytes",
            "Disk prompt cache: Size of the directory in bytes",
            (double) cache_disk.size
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << metric_value_str(item.value) << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    prometheus << "# HELP llamacpp:prompt_cache_disk_skips_total Disk prompt cache: Number of saves skipped by reason\n"
               << "# TYPE llamacpp:prompt_cache_disk_skips_total counter\n"
               << "llamacpp:prompt_cache_disk_skips_total{reason=\"lora\"} "       << cache_disk.n_skips_lora       << "\n"
               << "llamacpp:prompt_cache_disk_skips_total{reason=\"min_tokens\"} " << cache_disk.n_skips_min_tokens << "\n"
               << "llamacpp:prompt_cache_disk_skips_total{reason=\"quota\"} "      << cache_disk.n_skips_quota      << "\n";

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//

static bool srv_cache_timing() {
    static const bool v = getenv("LLAMA_SRV_TIMING") != nullptr && atoi(getenv("LLAMA_SRV_TIMING")) != 0;
    return v;
}

server_state_pool::~server_state_pool() {
    if (th.joinable()) {
        th.join();
    }
    for (auto & s : slabs) {
        if (s.buf) {
            ggml_backend_buffer_free(s.buf);
        }
    }
    for (auto & s : pending) {
        if (s.buf) {
            ggml_backend_buffer_free(s.buf);
        }
    }
}

size_t server_state_pool::capacity() const {
    size_t res = 0;
    for (const auto & s : slabs) {
        res += s.cap;
    }
    return res;
}

bool server_state_pool::new_slab(size_t cap, slab & s) {
    ggml_backend_buffer_t buf = nullptr;
    if (buft != nullptr) {
        buf = ggml_backend_buft_alloc_buffer(buft, cap);
    }
    if (buf == nullptr) {
        buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), cap);
    }
    if (buf == nullptr) {
        return false;
    }
    s.buf  = buf;
    s.base = (uint8_t *) ggml_backend_buffer_get_base(buf);
    s.cap  = cap;
    s.free_blocks.clear();
    s.free_blocks[0] = cap;
    return true;
}

void server_state_pool::prealloc(size_t bytes) {
    const int64_t t0 = ggml_time_us();
    size_t n = 0;
    while (capacity() < bytes) {
        slab s;
        if (!new_slab(slab_size, s)) {
            break;
        }
        slabs.push_back(std::move(s));
        n++;
    }
    SRV_INF("prompt cache: %zu state slabs of %.0f MiB allocated up front in %.0f ms\n", n, slab_size / (1024.0*1024.0), (ggml_time_us() - t0) / 1e3);
}

// a slab is pinned on a thread while the pool still has room, so a save seldom waits for cudaMallocHost (0.4 s per 512 MiB)
void server_state_pool::prefetch() {
    static const bool off = getenv("LLAMA_CACHE_SLAB_PREFETCH") != nullptr && atoi(getenv("LLAMA_CACHE_SLAB_PREFETCH")) == 0;
    const size_t cmax = max_capacity();
    if (off || (limit > 0 && capacity() >= limit) || (cmax > 0 && capacity() + slab_size > cmax)) {
        return;
    }
    size_t largest = 0;
    for (const auto & s : slabs) {
        for (const auto & [_, sz] : s.free_blocks) {
            largest = std::max(largest, sz);
        }
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (prefetching || !pending.empty() || largest >= slab_size / 2) {
            return;
        }
        prefetching = true;
    }
    if (th.joinable()) {
        th.join();
    }
    th = std::thread([this]() {
        const int64_t t0 = ggml_time_us();
        slab s;
        const bool ok = new_slab(slab_size, s);
        std::lock_guard<std::mutex> lk(mtx);
        if (ok) {
            pending.push_back(std::move(s));
        }
        prefetching = false;
        SRV_DBG("prompt cache: a %.0f MiB state slab pinned ahead in %.0f ms (%s)\n", slab_size / (1024.0*1024.0), (ggml_time_us() - t0) / 1e3, ok ? "ok" : "failed");
    });
}

// joins the slabs pinned ahead (pending) to the pool; mtx must NOT be held by the caller
void server_state_pool::adopt_pending() {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto & s : pending) {
        slabs.push_back(std::move(s));
    }
    pending.clear();
}

uint8_t * server_state_pool::fit(size_t n, int32_t & slab_out) {
    for (size_t si = 0; si < slabs.size(); ++si) {
        auto & s = slabs[si];
        for (auto it = s.free_blocks.begin(); it != s.free_blocks.end(); ++it) {
            if (it->second >= n) {
                const size_t off  = it->first;
                const size_t rest = it->second - n;
                s.free_blocks.erase(it);
                if (rest > 0) {
                    s.free_blocks[off + n] = rest;
                }
                n_used  += n;
                slab_out = (int32_t) si;
                return s.base + off;
            }
        }
    }
    return nullptr;
}

size_t server_state_pool::max_capacity() const {
    if (cap_max > 0) {
        return cap_max;
    }
    // the cache's limit plus two slabs of fragmentation slack (0 = no limit, no cap)
    return limit > 0 ? limit + 2*slab_size : 0;
}

// HC3: no path loops or recurses. The pre-HC3 code re-entered alloc() while holding mtx after joining a prefetch whose
// slab was still pending; the inner call locked mtx again and the main thread hung for good (node wedge, 2026-11-12: a save
// after a 32K-token answer needed a block bigger than any free one while the prefetch of the previous allocation ran)
uint8_t * server_state_pool::alloc(size_t n, int32_t & slab_out) {
    n = round(n);
    slab_out = -1;
    cap_refused = false;
    if (n == 0) {
        return nullptr;
    }

    // slabs pinned ahead join the pool
    adopt_pending();

    // first fit over the slabs
    if (uint8_t * q = fit(n, slab_out)) {
        prefetch();
        return q;
    }

    // a prefetch in flight is waited for (its slab may fit), then first fit once more
    if (th.joinable()) {
        th.join();
        adopt_pending();
        if (uint8_t * q = fit(n, slab_out)) {
            prefetch();
            return q;
        }
    }

    // a new slab (pinned through the device's host buffer type, plain when there is none or it fails), unless the pool
    // would grow past its cap: free blocks too small for n (fragmentation) must not grow the pinned memory without bound
    const size_t cap = std::max(slab_size, n);
    const size_t cmax = max_capacity();
    if (cmax > 0 && capacity() + cap > cmax) {
        cap_refused = true;
        SRV_WRN("prompt cache: no free block of %.1f MiB and a new %.1f MiB slab would grow the pool past %.1f MiB (%zu slabs, %.1f MiB, %.1f MiB in use)\n",
                n / (1024.0*1024.0), cap / (1024.0*1024.0), cmax / (1024.0*1024.0), slabs.size(), capacity() / (1024.0*1024.0), n_used / (1024.0*1024.0));
        return nullptr;
    }

    const int64_t t0 = ggml_time_us();
    slab s;
    if (!new_slab(cap, s)) {
        return nullptr;
    }
    s.free_blocks.clear();
    if (cap > n) {
        s.free_blocks[n] = cap - n;
    }
    slabs.push_back(std::move(s));
    n_used  += n;
    slab_out = (int32_t) slabs.size() - 1;

    SRV_WRN("prompt cache: allocated a %.1f MiB state slab in %.0f ms (%zu slabs, %.1f MiB, %.1f MiB in use)\n",
            cap / (1024.0*1024.0), (ggml_time_us() - t0) / 1e3, slabs.size(), capacity() / (1024.0*1024.0), n_used / (1024.0*1024.0));

    prefetch();
    return slabs.back().base;
}

void server_state_pool::free(int32_t slab, uint8_t * p, size_t n) {
    n = round(n);
    if (slab < 0 || p == nullptr || n == 0) {
        return;
    }
    GGML_ASSERT((size_t) slab < slabs.size());
    auto & s = slabs[slab];
    GGML_ASSERT(p >= s.base && p + n <= s.base + s.cap);

    size_t off = p - s.base;
    n_used -= n;

    // coalesce with the neighbours
    auto next = s.free_blocks.lower_bound(off);
    if (next != s.free_blocks.end() && next->first == off + n) {
        n += next->second;
        s.free_blocks.erase(next);
    }
    if (!s.free_blocks.empty()) {
        auto prev = s.free_blocks.lower_bound(off);
        if (prev != s.free_blocks.begin()) {
            --prev;
            if (prev->first + prev->second == off) {
                off = prev->first;
                n  += prev->second;
                s.free_blocks.erase(prev);
            }
        }
    }
    s.free_blocks[off] = n;
}

bool server_state_buf::alloc(server_state_pool & pl, size_t c) {
    if (c <= cap && pool == &pl) {
        n = c;
        return true;
    }
    release();
    if (c == 0) {
        return true;
    }
    int32_t si = -1;
    uint8_t * q = pl.alloc(c, si);
    if (q == nullptr) {
        return false;
    }
    pool = &pl;
    slab = si;
    p    = q;
    cap  = c;
    n    = c;
    return true;
}

void server_state_buf::release() {
    if (pool != nullptr && p != nullptr) {
        pool->free(slab, p, cap);
    }
    pool = nullptr;
    slab = -1;
    p    = nullptr;
    n    = cap = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// L3 SATA SSD persistent prompt cache (.lpc)

namespace {

constexpr uint32_t LPC_VERSION = 1;
constexpr char     LPC_MAGIC[4] = { 'L', 'L', 'P', 'C' };

struct lpc_header {
    char     magic[4];
    uint32_t version;
    uint64_t sig;
    uint64_t payload_crc;
    uint32_t n_tokens;
    uint32_t n_segs;
    uint64_t recr_bytes;
    uint64_t spec_bytes;
    uint32_t n_ckpts;
    uint32_t reserved;
};
static_assert(sizeof(lpc_header) == 56, "lpc_header packed size");

struct lpc_seg_hdr {
    llama_pos p0;
    llama_pos p1;
    llama_pos d0;
    llama_pos d1;
    uint64_t  main_bytes;
    uint64_t  drft_bytes;
};
static_assert(sizeof(lpc_seg_hdr) == 32, "lpc_seg_hdr packed size");

struct lpc_ckpt_hdr {
    int64_t   n_tokens;
    llama_pos pos_min;
    llama_pos pos_max;
    uint64_t  tgt_bytes;
    uint64_t  dft_bytes;
    uint64_t  spec_bytes;
};
static_assert(sizeof(lpc_ckpt_hdr) == 40, "lpc_ckpt_hdr packed size");

static uint64_t lpc_fnv1a(const void * data, size_t n, uint64_t h = 14695981039346656037ULL) {
    const auto * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool lpc_ends_with(const std::string & s, const char * suffix) {
    const size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

static bool lpc_write_all(int fd, const void * data, size_t n) {
    const auto * p = (const uint8_t *) data;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (w == 0) {
            return false;
        }
        off += (size_t) w;
    }
    return true;
}

static bool lpc_read_exact(int fd, void * data, size_t n) {
    auto * p = (uint8_t *) data;
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, p + off, n - off);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        off += (size_t) r;
    }
    return true;
}

static int64_t lpc_stat_mtime_ns(const struct stat & st) {
    return (int64_t) st.st_mtim.tv_sec * 1000000000LL + (int64_t) st.st_mtim.tv_nsec;
}

static int lpc_tokens_lcp(const llama_tokens & a, const server_tokens & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i] && b[i] != LLAMA_TOKEN_NULL) {
        ++i;
    }
    return (int) i;
}

static bool lpc_is_prefix(const llama_tokens & shorter, const llama_tokens & longer) {
    if (shorter.size() > longer.size()) {
        return false;
    }
    return memcmp(shorter.data(), longer.data(), shorter.size() * sizeof(llama_token)) == 0;
}

static bool lpc_better_match(
        int lcp_cur, size_t n_cur, size_t n_new,
        int lcp_best, float f_keep_best, float f_sim_best) {
    if (n_cur == 0 || n_new == 0 || lcp_cur <= 0) {
        return false;
    }
    const float f_keep_cur = float(lcp_cur) / float(n_cur);
    const float f_sim_cur  = float(lcp_cur) / float(n_new);
    if (f_keep_cur < 0.25f || f_sim_cur <= f_sim_best) {
        return false;
    }
    return f_keep_cur > f_keep_best || (fabsf(f_keep_cur - f_keep_best) < 1e-6f && lcp_cur > lcp_best);
}

} // namespace

server_prompt_cache::server_prompt_cache(
        int32_t limit_size_mib, size_t limit_tokens, ggml_backend_buffer_type_t host_buft, uint64_t cache_sig) {
    this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
    this->limit_tokens = limit_tokens;
    this->pool.buft    = host_buft;
    this->pool.limit   = this->limit_size;
    this->cache_sig    = cache_sig;
    if (getenv("LLAMA_CACHE_SLAB_MIB") != nullptr) {
        this->pool.slab_size = std::max<size_t>(64, (size_t) atoll(getenv("LLAMA_CACHE_SLAB_MIB"))) << 20;
    }
    // state slabs pinned before the first request: 4 GiB (a 110K-token conversation is ~2 GiB), capped by the limit
    size_t prealloc_mib = getenv("LLAMA_CACHE_PREALLOC_MIB") != nullptr ? (size_t) atoll(getenv("LLAMA_CACHE_PREALLOC_MIB")) : 4096;
    if (this->limit_size > 0) {
        prealloc_mib = std::min<size_t>(prealloc_mib, this->limit_size >> 20);
    }
    if (prealloc_mib > 0) {
        this->pool.prealloc(prealloc_mib << 20);
    }

    const char * dir_env = getenv("LLAMA_CACHE_DISK_DIR");
    if (dir_env != nullptr && dir_env[0] != '\0') {
        this->disk_dir = dir_env;
        while (this->disk_dir.size() > 1 && this->disk_dir.back() == '/') {
            this->disk_dir.pop_back();
        }
        const size_t disk_mib = getenv("LLAMA_CACHE_DISK_MIB") != nullptr
            ? (size_t) std::max<long long>(0, atoll(getenv("LLAMA_CACHE_DISK_MIB")))
            : 32768ull;
        this->disk_limit_bytes = disk_mib << 20;
        this->disk_min_tokens = getenv("LLAMA_CACHE_DISK_MIN_TOK") != nullptr
            ? (size_t) std::max<long long>(1, atoll(getenv("LLAMA_CACHE_DISK_MIN_TOK")))
            : 4096ull;
        this->disk_delta_tokens = getenv("LLAMA_CACHE_DISK_DELTA_TOK") != nullptr
            ? (size_t) std::max<long long>(0, atoll(getenv("LLAMA_CACHE_DISK_DELTA_TOK")))
            : 256ull;

        if (mkdir(this->disk_dir.c_str(), 0755) != 0 && errno != EEXIST) {
            SRV_WRN("L3 disk cache: cannot create '%s' (%s), disabled\n", this->disk_dir.c_str(), strerror(errno));
            this->disk_dir.clear();
        } else {
            scan_disk_dir();
            this->disk_worker = std::thread(&server_prompt_cache::disk_worker_loop, this);
            SRV_INF("L3 disk cache enabled: dir='%s', limit=%zu MiB, min_tokens=%zu, sig=0x%016llx, indexed=%zu\n",
                    this->disk_dir.c_str(), disk_mib, this->disk_min_tokens,
                    (unsigned long long) this->cache_sig, this->disk_entries.size());
        }
    }
}

server_prompt_cache::~server_prompt_cache() {
    if (disk_worker.joinable()) {
        {
            std::lock_guard<std::mutex> dlk(disk_mtx);
            disk_stop = true;
        }
        disk_cv.notify_all();
        disk_worker.join();
    }
    std::lock_guard<std::mutex> lk(mtx);
    states.clear();
}

void server_prompt_cache::flush_disk() {
    if (!disk_enabled()) {
        return;
    }
    std::unique_lock<std::mutex> dlk(disk_mtx);
    disk_done_cv.wait(dlk, [&]() { return disk_queue.empty() && !disk_writing; });
}

void server_prompt_cache::scan_disk_dir() {
    DIR * d = opendir(disk_dir.c_str());
    if (!d) {
        SRV_WRN("L3 disk cache: opendir '%s' failed (%s)\n", disk_dir.c_str(), strerror(errno));
        return;
    }
    struct dirent * ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        const std::string name = ent->d_name;
        if (name == "." || name == "..") {
            continue;
        }
        const std::string full = disk_dir + "/" + name;
        if (name.find(".lpc.tmp.") != std::string::npos) {
            unlink(full.c_str());
            continue;
        }
        if (!lpc_ends_with(name, ".lpc")) {
            continue;
        }
        struct stat st{};
        if (stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t) sizeof(lpc_header)) {
            continue;
        }
        int fd = open(full.c_str(), O_RDONLY);
        if (fd < 0) {
            continue;
        }
        lpc_header hdr{};
        bool ok = lpc_read_exact(fd, &hdr, sizeof(hdr));
        if (ok && memcmp(hdr.magic, LPC_MAGIC, 4) == 0 && hdr.version == LPC_VERSION && hdr.sig == cache_sig &&
                hdr.n_tokens > 0 && hdr.n_tokens <= (1u << 22) &&
                (size_t) st.st_size >= sizeof(lpc_header) + (size_t) hdr.n_tokens * sizeof(llama_token)) {
            server_disk_cache_entry e;
            e.path     = full;
            e.n_bytes  = (size_t) st.st_size;
            e.mtime_ns = lpc_stat_mtime_ns(st);
            e.tokens.resize(hdr.n_tokens);
            if (lpc_read_exact(fd, e.tokens.data(), e.tokens.size() * sizeof(llama_token))) {
                e.prefix_h = lpc_fnv1a(e.tokens.data(), e.tokens.size() * sizeof(llama_token));
                disk_entries.push_back(std::move(e));
            }
        }
        close(fd);
    }
    closedir(d);
}

void server_prompt_cache::enqueue_disk_save_locked(server_prompt_cache_state & e) {
    if (!disk_enabled() || e.prompt.tokens.has_media() || e.data.segs.empty()) {
        return;
    }
    const size_t n_tok = e.prompt.tokens.size();
    if (n_tok < disk_min_tokens) {
        return;
    }

    disk_write_job job;
    job.sig    = cache_sig;
    job.tokens = e.prompt.tokens.get_text_tokens();
    if (job.tokens.empty() || job.tokens.size() != n_tok) {
        return;
    }
    for (llama_token tok : job.tokens) {
        if (tok == LLAMA_TOKEN_NULL) {
            return;
        }
    }
    job.prefix_h = lpc_fnv1a(job.tokens.data(), job.tokens.size() * sizeof(llama_token));
    char fname[96];
    snprintf(fname, sizeof(fname), "%08x_%016llx_%zu.lpc",
             (unsigned int) (job.sig & 0xffffffffu), (unsigned long long) job.prefix_h, n_tok);
    job.path = disk_dir + "/" + fname;

    job.segs.reserve(e.data.segs.size());
    for (const auto & s : e.data.segs) {
        disk_seg_blob ds;
        ds.p0 = s.p0;
        ds.p1 = s.p1;
        ds.d0 = s.d0;
        ds.d1 = s.d1;
        if (!s.main.empty()) {
            ds.main.assign(s.main.data(), s.main.data() + s.main.size());
        }
        if (!s.drft.empty()) {
            ds.drft.assign(s.drft.data(), s.drft.data() + s.drft.size());
        }
        job.segs.push_back(std::move(ds));
    }
    if (!e.data.recr.empty()) {
        job.recr.assign(e.data.recr.data(), e.data.recr.data() + e.data.recr.size());
    }
    job.spec  = e.data.spec;
    job.ckpts = e.prompt.checkpoints;
    e.last_disk_n_tokens = (int32_t) n_tok;

    {
        std::lock_guard<std::mutex> dlk(disk_mtx);
        if (disk_stop) {
            return;
        }
        // Keep queue bounded at 2 pending jobs, dropping the oldest superseded write if overloaded
        while (disk_queue.size() >= 2) {
            disk_queue.pop_front();
        }
        disk_queue.push_back(std::move(job));
    }
    disk_cv.notify_one();
}

void server_prompt_cache::disk_worker_loop() {
    while (true) {
        disk_write_job job;
        {
            std::unique_lock<std::mutex> dlk(disk_mtx);
            disk_cv.wait(dlk, [&]() { return disk_stop || !disk_queue.empty(); });
            if (disk_stop && disk_queue.empty()) {
                disk_writing = false;
                disk_done_cv.notify_all();
                return;
            }
            job = std::move(disk_queue.front());
            disk_queue.pop_front();
            disk_writing = true;
        }

        const int64_t t0 = ggml_time_us();
        const uint64_t hdr_crc_seed = 14695981039346656037ULL;
        uint64_t crc = hdr_crc_seed;
        crc = lpc_fnv1a(job.tokens.data(), job.tokens.size() * sizeof(llama_token), crc);
        for (const auto & s : job.segs) {
            lpc_seg_hdr sh { s.p0, s.p1, s.d0, s.d1, (uint64_t) s.main.size(), (uint64_t) s.drft.size() };
            crc = lpc_fnv1a(&sh, sizeof(sh), crc);
            if (!s.main.empty()) {
                crc = lpc_fnv1a(s.main.data(), s.main.size(), crc);
            }
            if (!s.drft.empty()) {
                crc = lpc_fnv1a(s.drft.data(), s.drft.size(), crc);
            }
        }
        if (!job.recr.empty()) {
            crc = lpc_fnv1a(job.recr.data(), job.recr.size(), crc);
        }
        if (!job.spec.empty()) {
            crc = lpc_fnv1a(job.spec.data(), job.spec.size(), crc);
        }
        for (const auto & c : job.ckpts) {
            lpc_ckpt_hdr ch { c.n_tokens, c.pos_min, c.pos_max,
                              (uint64_t) c.data_tgt.size(), (uint64_t) c.data_dft.size(), (uint64_t) c.data_spec.size() };
            crc = lpc_fnv1a(&ch, sizeof(ch), crc);
            if (!c.data_tgt.empty()) {
                crc = lpc_fnv1a(c.data_tgt.data(), c.data_tgt.size(), crc);
            }
            if (!c.data_dft.empty()) {
                crc = lpc_fnv1a(c.data_dft.data(), c.data_dft.size(), crc);
            }
            if (!c.data_spec.empty()) {
                crc = lpc_fnv1a(c.data_spec.data(), c.data_spec.size(), crc);
            }
        }

        lpc_header hdr{};
        memcpy(hdr.magic, LPC_MAGIC, 4);
        hdr.version     = LPC_VERSION;
        hdr.sig         = job.sig;
        hdr.payload_crc = crc;
        hdr.n_tokens    = (uint32_t) job.tokens.size();
        hdr.n_segs      = (uint32_t) job.segs.size();
        hdr.recr_bytes  = (uint64_t) job.recr.size();
        hdr.spec_bytes  = (uint64_t) job.spec.size();
        hdr.n_ckpts     = (uint32_t) job.ckpts.size();
        hdr.reserved    = 0;

        const std::string tmp_path = job.path + ".tmp." + std::to_string((long long) getpid());
        int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        bool ok = fd >= 0;
        if (ok) {
            ok = lpc_write_all(fd, &hdr, sizeof(hdr)) &&
                 lpc_write_all(fd, job.tokens.data(), job.tokens.size() * sizeof(llama_token));
            for (size_t i = 0; ok && i < job.segs.size(); ++i) {
                const auto & s = job.segs[i];
                lpc_seg_hdr sh { s.p0, s.p1, s.d0, s.d1, (uint64_t) s.main.size(), (uint64_t) s.drft.size() };
                ok = lpc_write_all(fd, &sh, sizeof(sh)) &&
                     (s.main.empty() || lpc_write_all(fd, s.main.data(), s.main.size())) &&
                     (s.drft.empty() || lpc_write_all(fd, s.drft.data(), s.drft.size()));
            }
            if (ok && !job.recr.empty()) {
                ok = lpc_write_all(fd, job.recr.data(), job.recr.size());
            }
            if (ok && !job.spec.empty()) {
                ok = lpc_write_all(fd, job.spec.data(), job.spec.size());
            }
            for (const auto & c : job.ckpts) {
                if (!ok) {
                    break;
                }
                lpc_ckpt_hdr ch { c.n_tokens, c.pos_min, c.pos_max,
                                  (uint64_t) c.data_tgt.size(), (uint64_t) c.data_dft.size(), (uint64_t) c.data_spec.size() };
                ok = lpc_write_all(fd, &ch, sizeof(ch)) &&
                     (c.data_tgt.empty() || lpc_write_all(fd, c.data_tgt.data(), c.data_tgt.size())) &&
                     (c.data_dft.empty() || lpc_write_all(fd, c.data_dft.data(), c.data_dft.size())) &&
                     (c.data_spec.empty() || lpc_write_all(fd, c.data_spec.data(), c.data_spec.size()));
            }
            if (ok && fsync(fd) != 0) {
                ok = false;
            }
            if (close(fd) != 0) {
                ok = false;
            }
            if (ok && rename(tmp_path.c_str(), job.path.c_str()) != 0) {
                ok = false;
            }
        }
        if (!ok) {
            SRV_WRN("L3 disk cache: failed writing '%s' (%s)\n", job.path.c_str(), strerror(errno));
            unlink(tmp_path.c_str());
        } else {
            struct stat st{};
            size_t  fbytes = 0;
            int64_t mtime  = 0;
            if (stat(job.path.c_str(), &st) == 0) {
                fbytes = (size_t) st.st_size;
                mtime  = lpc_stat_mtime_ns(st);
            }

            std::vector<std::string> superseded_paths;
            {
                std::lock_guard<std::mutex> lk(mtx);
                for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
                    if (it->path == job.path) {
                        it = disk_entries.erase(it);
                    } else if (lpc_is_prefix(it->tokens, job.tokens)) {
                        superseded_paths.push_back(it->path);
                        it = disk_entries.erase(it);
                    } else {
                        ++it;
                    }
                }
                server_disk_cache_entry ne;
                ne.path     = job.path;
                ne.tokens   = std::move(job.tokens);
                ne.n_bytes  = fbytes;
                ne.mtime_ns = mtime;
                ne.prefix_h = job.prefix_h;
                disk_entries.push_back(std::move(ne));
            }
            for (const auto & oldp : superseded_paths) {
                unlink(oldp.c_str());
            }

            // Enforce total L3 directory quota across all models in disk_dir (LRU by mtime_ns)
            if (disk_limit_bytes > 0) {
                struct disk_file_stat {
                    std::string path;
                    size_t      bytes;
                    int64_t     mtime;
                };
                std::vector<disk_file_stat> files;
                size_t total_bytes = 0;
                DIR * d = opendir(disk_dir.c_str());
                if (d) {
                    struct dirent * ent = nullptr;
                    while ((ent = readdir(d)) != nullptr) {
                        const std::string nm = ent->d_name;
                        if (!lpc_ends_with(nm, ".lpc")) {
                            continue;
                        }
                        const std::string fp = disk_dir + "/" + nm;
                        struct stat fst{};
                        if (stat(fp.c_str(), &fst) == 0 && S_ISREG(fst.st_mode)) {
                            total_bytes += (size_t) fst.st_size;
                            files.push_back({ fp, (size_t) fst.st_size, lpc_stat_mtime_ns(fst) });
                        }
                    }
                    closedir(d);
                }
                if (total_bytes > disk_limit_bytes) {
                    std::sort(files.begin(), files.end(), [](const disk_file_stat & a, const disk_file_stat & b) {
                        return a.mtime < b.mtime;
                    });
                    std::vector<std::string> evicted;
                    for (const auto & fs : files) {
                        if (total_bytes <= disk_limit_bytes) {
                            break;
                        }
                        if (fs.path == job.path) {
                            continue;
                        }
                        if (unlink(fs.path.c_str()) == 0) {
                            total_bytes -= fs.bytes;
                            evicted.push_back(fs.path);
                        }
                    }
                    if (!evicted.empty()) {
                        std::lock_guard<std::mutex> lk(mtx);
                        for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
                            if (std::find(evicted.begin(), evicted.end(), it->path) != evicted.end()) {
                                it = disk_entries.erase(it);
                            } else {
                                ++it;
                            }
                        }
                    }
                }
            }
            SRV_INF("L3 disk cache: saved %zu tokens (%.1f MiB) in %.1f ms -> %s\n",
                    (size_t) hdr.n_tokens, fbytes / (1024.0 * 1024.0), (ggml_time_us() - t0) / 1e3, job.path.c_str());
        }

        {
            std::lock_guard<std::mutex> dlk(disk_mtx);
            disk_writing = false;
        }
        disk_done_cv.notify_all();
    }
}

int server_prompt_cache::best_disk_entry_locked(
        const server_prompt & prompt, const server_tokens & tokens_new,
        int lcp_ram, float f_keep_ram, float f_sim_ram, int * lcp_out) const {
    if (!disk_enabled() || tokens_new.has_media() || tokens_new.size() == 0) {
        return -1;
    }
    int best_idx = -1;
    int lcp_best = lcp_ram;
    float f_keep_best = f_keep_ram;
    float f_sim_best  = f_sim_ram;
    const size_t n_new = tokens_new.size();
    const int lcp_slot = (int) prompt.tokens.get_common_prefix(tokens_new);
    if (prompt.tokens.size() == 0 && lcp_best == 0 && lcp_slot == 0) {
        f_keep_best = -1.0f;
    }

    for (size_t i = 0; i < disk_entries.size(); ++i) {
        const auto & de = disk_entries[i];
        const int lcp_cur = lpc_tokens_lcp(de.tokens, tokens_new);
        if (lpc_better_match(lcp_cur, de.tokens.size(), n_new, lcp_best, f_keep_best, f_sim_best) &&
                lcp_cur > lcp_ram) {
            best_idx    = (int) i;
            lcp_best    = lcp_cur;
            f_keep_best = float(lcp_cur) / float(de.tokens.size());
            f_sim_best  = float(lcp_cur) / float(n_new);
        }
    }
    if (lcp_out != nullptr) {
        *lcp_out = best_idx >= 0 ? lcp_best : lcp_ram;
    }
    return best_idx;
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::promote_disk_entry(
        const std::string & path, const server_tokens & tokens_new, int32_t id_slot,
        std::unique_lock<std::mutex> & lk) {
    lk.unlock();

    auto drop_corrupt = [&](const char * why) {
        SRV_WRN("L3 disk cache: corrupt or unusable entry '%s' (%s), removing\n", path.c_str(), why);
        unlink(path.c_str());
        lk.lock();
        for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
            if (it->path == path) {
                it = disk_entries.erase(it);
            } else {
                ++it;
            }
        }
        return states.end();
    };

    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= (off_t) sizeof(lpc_header)) {
        return drop_corrupt("stat failed");
    }
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return drop_corrupt("open failed");
    }
    lpc_header hdr{};
    bool ok = lpc_read_exact(fd, &hdr, sizeof(hdr));
    if (!ok || memcmp(hdr.magic, LPC_MAGIC, 4) != 0 || hdr.version != LPC_VERSION || hdr.sig != cache_sig ||
            hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22) || hdr.n_segs == 0 || hdr.n_segs > 4096 || hdr.n_ckpts > 512) {
        close(fd);
        return drop_corrupt("bad header");
    }
    const size_t body_bytes = (size_t) st.st_size - sizeof(lpc_header);
    std::vector<uint8_t> body(body_bytes);
    ok = lpc_read_exact(fd, body.data(), body_bytes);
    close(fd);
    if (!ok) {
        return drop_corrupt("short read");
    }
    if (lpc_fnv1a(body.data(), body.size()) != hdr.payload_crc) {
        return drop_corrupt("checksum mismatch");
    }

    size_t off = 0;
    auto take = [&](void * dst_ptr, size_t n) -> bool {
        if (n > body.size() - off) {
            return false;
        }
        if (n > 0) {
            memcpy(dst_ptr, body.data() + off, n);
            off += n;
        }
        return true;
    };

    llama_tokens parsed_tokens(hdr.n_tokens);
    if (!take(parsed_tokens.data(), parsed_tokens.size() * sizeof(llama_token))) {
        return drop_corrupt("truncated tokens");
    }
    std::vector<disk_seg_blob> parsed_segs(hdr.n_segs);
    size_t need_bytes = hdr.recr_bytes + hdr.spec_bytes;
    for (uint32_t i = 0; i < hdr.n_segs; ++i) {
        lpc_seg_hdr sh{};
        if (!take(&sh, sizeof(sh))) {
            return drop_corrupt("truncated seg hdr");
        }
        if (sh.main_bytes > body.size() - off || sh.drft_bytes > body.size() - off - sh.main_bytes) {
            return drop_corrupt("truncated seg data");
        }
        parsed_segs[i].p0 = sh.p0;
        parsed_segs[i].p1 = sh.p1;
        parsed_segs[i].d0 = sh.d0;
        parsed_segs[i].d1 = sh.d1;
        parsed_segs[i].main.resize(sh.main_bytes);
        parsed_segs[i].drft.resize(sh.drft_bytes);
        if (!take(parsed_segs[i].main.data(), sh.main_bytes) ||
                !take(parsed_segs[i].drft.data(), sh.drft_bytes)) {
            return drop_corrupt("seg copy failed");
        }
        need_bytes += sh.main_bytes + sh.drft_bytes;
    }
    std::vector<uint8_t> parsed_recr(hdr.recr_bytes);
    if (!take(parsed_recr.data(), hdr.recr_bytes)) {
        return drop_corrupt("truncated recr");
    }
    std::vector<uint8_t> parsed_spec(hdr.spec_bytes);
    if (!take(parsed_spec.data(), hdr.spec_bytes)) {
        return drop_corrupt("truncated spec");
    }
    std::list<common_prompt_checkpoint> parsed_ckpts;
    for (uint32_t i = 0; i < hdr.n_ckpts; ++i) {
        lpc_ckpt_hdr ch{};
        if (!take(&ch, sizeof(ch))) {
            return drop_corrupt("truncated ckpt hdr");
        }
        if (ch.tgt_bytes > body.size() - off || ch.dft_bytes > body.size() - off - ch.tgt_bytes ||
                ch.spec_bytes > body.size() - off - ch.tgt_bytes - ch.dft_bytes) {
            return drop_corrupt("truncated ckpt data");
        }
        common_prompt_checkpoint ck;
        ck.n_tokens = ch.n_tokens;
        ck.id_task  = -1;
        ck.pos_min  = ch.pos_min;
        ck.pos_max  = ch.pos_max;
        ck.data_tgt.resize(ch.tgt_bytes);
        ck.data_dft.resize(ch.dft_bytes);
        ck.data_spec.resize(ch.spec_bytes);
        if (!take(ck.data_tgt.data(), ch.tgt_bytes) ||
                !take(ck.data_dft.data(), ch.dft_bytes) ||
                !take(ck.data_spec.data(), ch.spec_bytes)) {
            return drop_corrupt("ckpt copy failed");
        }
        need_bytes += ck.size();
        parsed_ckpts.push_back(std::move(ck));
    }
    if (off != body.size()) {
        return drop_corrupt("trailing garbage bytes");
    }

    // Release compressed/flat host copy as we only need parsed_segs/parsed_recr/etc.
    body.clear();
    body.shrink_to_fit();

    utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
    struct stat ust{};
    const int64_t new_mtime = stat(path.c_str(), &ust) == 0 ? lpc_stat_mtime_ns(ust) : lpc_stat_mtime_ns(st);

    lk.lock();
    if (limit_size > 0 && need_bytes > limit_size) {
        SRV_WRN("L3 disk cache: entry %.1f MiB exceeds RAM limit %.1f MiB, skipping\n",
                need_bytes / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return states.end();
    }
    for (auto & de : disk_entries) {
        if (de.path == path) {
            de.mtime_ns = new_mtime;
            break;
        }
    }
    make_room_locked(need_bytes, "making room for L3 disk prompt cache entry");
    states.emplace_back();
    auto it = std::prev(states.end());
    it->writing   = true;
    it->pin_count = 1;
    it->owner     = id_slot;
    it->last_disk_n_tokens = (int32_t) hdr.n_tokens;
    lk.unlock();

    auto alloc_buf = [&](server_state_buf & b, size_t sz) -> bool {
        while (!b.alloc(pool, sz)) {
            if (!pool.cap_refused) {
                return false;
            }
            std::lock_guard<std::mutex> g(mtx);
            auto vit = evictable_locked();
            if (vit == states.end()) {
                return false;
            }
            states.erase(vit);
        }
        return true;
    };

    bool alloc_ok = true;
    it->data.segs.reserve(parsed_segs.size());
    for (const auto & ds : parsed_segs) {
        server_state_seg seg;
        seg.p0 = ds.p0;
        seg.p1 = ds.p1;
        seg.d0 = ds.d0;
        seg.d1 = ds.d1;
        if (!alloc_buf(seg.main, ds.main.size()) || !alloc_buf(seg.drft, ds.drft.size())) {
            alloc_ok = false;
            break;
        }
        if (!ds.main.empty()) {
            memcpy(seg.main.data(), ds.main.data(), ds.main.size());
        }
        if (!ds.drft.empty()) {
            memcpy(seg.drft.data(), ds.drft.data(), ds.drft.size());
        }
        it->data.segs.push_back(std::move(seg));
    }
    if (alloc_ok && !alloc_buf(it->data.recr, parsed_recr.size())) {
        alloc_ok = false;
    } else if (alloc_ok && !parsed_recr.empty()) {
        memcpy(it->data.recr.data(), parsed_recr.data(), parsed_recr.size());
    }
    if (!alloc_ok) {
        lk.lock();
        pool.cap_refused = false;
        states.erase(it);
        return states.end();
    }

    it->data.spec = std::move(parsed_spec);
    it->prompt.tokens = server_tokens(parsed_tokens, tokens_new.has_mtmd);
    it->prompt.checkpoints = std::move(parsed_ckpts);

    lk.lock();
    it->writing = false;
    return it;
}

size_t server_prompt_cache::size_locked() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::size() const {
    std::lock_guard<std::mutex> lk(mtx);
    return size_locked();
}

size_t server_prompt_cache::n_tokens_locked() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    std::lock_guard<std::mutex> lk(mtx);
    return n_tokens_locked();
}

size_t server_prompt_cache::count() const {
    std::lock_guard<std::mutex> lk(mtx);
    return states.size();
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::evictable_locked() {
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->broken && it->owner < 0 && it->pin_count == 0 && !it->writing) {
            return it;
        }
    }
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->owner < 0 && it->pin_count == 0 && !it->writing) {
            return it;
        }
    }
    return states.end();
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::evictable() {
    return evictable_locked();
}

void server_prompt_cache::release(server_prompt_cache_state * e) {
    if (e != nullptr) {
        std::lock_guard<std::mutex> lk(mtx);
        e->owner = -1;
    }
}

server_prompt_cache_state * server_prompt_cache::pin_best_prefix(const llama_tokens & tokens, int min_lcp, int * lcp_out) {
    std::lock_guard<std::mutex> lk(mtx);

    int best_lcp = min_lcp - 1;
    server_prompt_cache_state * best = nullptr;

    for (auto & st : states) {
        if (st.writing || st.broken || st.prompt.tokens.has_media() || st.data.segs.empty()) {
            continue;
        }
        const int n = (int) std::min(st.prompt.tokens.size(), tokens.size());
        if (n < min_lcp) {
            continue;
        }
        int lcp = 0;
        while (lcp < n && st.prompt.tokens[lcp] == tokens[lcp]) {
            ++lcp;
        }
        if (lcp >= min_lcp && lcp >= best_lcp) {
            best_lcp = lcp;
            best = &st;
        }
    }

    if (best != nullptr) {
        best->pin_count++;
        if (lcp_out != nullptr) {
            *lcp_out = best_lcp;
        }
    } else if (lcp_out != nullptr) {
        *lcp_out = 0;
    }

    return best;
}

void server_prompt_cache::unpin(server_prompt_cache_state * e) {
    if (e == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx);
    GGML_ASSERT(e->pin_count > 0);
    // Defer any broken-entry erasure to main-thread make_room()/update() so server_state_pool is never freed off-thread.
    e->pin_count--;
}

void server_prompt_cache::put_checkpoints(server_prompt_cache_state * e, std::list<common_prompt_checkpoint> & ckpts) {
    if (e == nullptr || ckpts.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx);
    for (auto & st : states) {
        if (&st == e) {
            if (st.pin_count == 0 && !st.writing && !st.broken && st.prompt.checkpoints.empty()) {
                st.prompt.checkpoints = std::move(ckpts);
                ckpts.clear();
            }
            break;
        }
    }
}

// HC1: LRU order (LLAMA_CACHE_LRU=0: entries keep the position of their first save, the pre-HC1 FIFO eviction)
static bool cache_lru_on() {
    static const bool on = getenv("LLAMA_CACHE_LRU") == nullptr || atoi(getenv("LLAMA_CACHE_LRU")) != 0;
    return on;
}

void server_prompt_cache::touch_locked(server_prompt_cache_state * e) {
    if (e == nullptr || !cache_lru_on()) {
        return;
    }
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == e) {
            // splice keeps every pointer to the entry valid (slots hold them as their origin)
            states.splice(states.end(), states, it);
            return;
        }
    }
}

void server_prompt_cache::touch(server_prompt_cache_state * e) {
    std::lock_guard<std::mutex> lk(mtx);
    touch_locked(e);
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::best_entry_locked(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int * lcp_out) {
    int lcp_best = prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_best) / prompt.tokens.size() : -1.0f; // empty slot: any cache entry wins
    float f_sim_best  = float(lcp_best) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.end();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->writing || it->broken) {
            continue;
        }
        // an entry another slot holds is in use there
        if (it->owner >= 0 && it->owner != id_slot) {
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp_best    = lcp_cur;

            it_best = it;
        }
    }

    if (lcp_out != nullptr) {
        *lcp_out = lcp_best;
    }
    return it_best;
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::best_entry(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int * lcp_out) {
    return best_entry_locked(prompt, tokens_new, id_slot, lcp_out);
}

const server_prompt_cache_state * server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int min_gain) {
    std::lock_guard<std::mutex> lk(mtx);
    int lcp_best = 0;
    auto it = best_entry_locked(prompt, tokens_new, id_slot, &lcp_best);
    if (it == states.end()) {
        return nullptr;
    }
    const int lcp_slot = prompt.tokens.get_common_prefix(tokens_new);
    return lcp_best - lcp_slot >= min_gain ? &*it : nullptr;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, int32_t id_slot, int min_gain, int * n_tokens_out) {
    std::lock_guard<std::mutex> lk(mtx);
    const int lcp_slot = (int) prompt.tokens.get_common_prefix(tokens_new);
    int lcp_ram = 0;
    auto it = best_entry_locked(prompt, tokens_new, id_slot, &lcp_ram);
    float f_keep_ram = prompt.tokens.size() > 0 ? float(lcp_slot) / prompt.tokens.size() : -1.0f;
    float f_sim_ram  = tokens_new.size() > 0 ? float(lcp_slot) / tokens_new.size() : 0.0f;
    if (it != states.end()) {
        f_keep_ram = float(lcp_ram) / it->prompt.tokens.size();
        f_sim_ram  = float(lcp_ram) / tokens_new.size();
    } else {
        lcp_ram = lcp_slot;
    }

    int lcp_disk = lcp_ram;
    const int disk_idx = best_disk_entry_locked(prompt, tokens_new, lcp_ram, f_keep_ram, f_sim_ram, &lcp_disk);
    if (disk_idx >= 0 && lcp_disk - lcp_slot >= min_gain) {
        if (n_tokens_out != nullptr) {
            *n_tokens_out = (int) disk_entries[disk_idx].tokens.size();
        }
        return true;
    }
    if (it != states.end() && lcp_ram - lcp_slot >= min_gain) {
        if (n_tokens_out != nullptr) {
            *n_tokens_out = it->prompt.n_tokens();
        }
        return true;
    }
    return false;
}

size_t server_prompt_cache::trim_checkpoints_one_locked() {
    static const int keep = getenv("LLAMA_CACHE_TRIM_CKPTS") != nullptr ? atoi(getenv("LLAMA_CACHE_TRIM_CKPTS")) : 3;
    if (keep < 0) {
        return 0;
    }
    for (auto & st : states) {
        if (st.owner >= 0 || st.pin_count > 0 || st.writing || st.prompt.checkpoints.size() <= (size_t) keep) {
            continue;
        }
        size_t freed = 0;
        const size_t n0 = st.prompt.checkpoints.size();
        // the newest checkpoints (largest n_tokens) are the restore points of the conversation's next turn (a
        // re-rendered last answer); the older ones only serve an edit far back in the conversation
        while (st.prompt.checkpoints.size() > (size_t) keep) {
            auto victim = st.prompt.checkpoints.begin();
            for (auto it = st.prompt.checkpoints.begin(); it != st.prompt.checkpoints.end(); ++it) {
                if (it->n_tokens < victim->n_tokens) {
                    victim = it;
                }
            }
            freed += victim->size();
            st.prompt.checkpoints.erase(victim);
        }
        SRV_WRN(" - prompt cache: entry of %d tokens trimmed from %zu to %zu checkpoints (%.3f MiB freed)\n",
                st.prompt.n_tokens(), n0, st.prompt.checkpoints.size(), freed / (1024.0 * 1024.0));
        if (freed > 0) {
            return freed;
        }
    }
    return 0;
}

size_t server_prompt_cache::trim_checkpoints_one() {
    std::lock_guard<std::mutex> lk(mtx);
    return trim_checkpoints_one_locked();
}

void server_prompt_cache::make_room_locked(size_t need, const char * why) {
    for (auto it = states.begin(); it != states.end();) {
        if (it->broken && it->owner < 0 && it->pin_count == 0 && !it->writing) {
            it = states.erase(it);
        } else {
            ++it;
        }
    }
    if (limit_size == 0) {
        return;
    }
    while (size_locked() + need > limit_size) {
        if (trim_checkpoints_one_locked() > 0) {
            continue;
        }
        auto it = evictable_locked();
        if (it == states.end()) {
            break;
        }
        SRV_WRN(" - %s, removing oldest entry (size = %.3f MiB, %d tokens)\n", why, it->size() / (1024.0 * 1024.0), it->prompt.n_tokens());
        states.erase(it);
    }
}

void server_prompt_cache::make_room(size_t need, const char * why) {
    std::lock_guard<std::mutex> lk(mtx);
    make_room_locked(need, why);
}

// LLAMA_CACHE_DELTA=0: every save is a new full entry (measurement switch)
static bool cache_delta_on() {
    static const bool on = getenv("LLAMA_CACHE_DELTA") == nullptr || atoi(getenv("LLAMA_CACHE_DELTA")) != 0;
    return on;
}

server_prompt_cache_state * server_prompt_cache::save(server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, server_prompt_cache_state ** origin, bool move_checkpoints) {
    const int64_t t0 = ggml_time_us();
    const int32_t n = (int32_t) prompt.tokens.size();

    // a segment holds at most LLAMA_CACHE_SEG cells; a tail shorter than LLAMA_CACHE_SEG_MIN is re-saved with the next
    // delta instead of starting a new segment (a conversation of a hundred small turns stays a few dozen segments)
    static const int32_t seg_max = getenv("LLAMA_CACHE_SEG")     != nullptr ? std::max(1024, atoi(getenv("LLAMA_CACHE_SEG")))    : 32768;
    static const int32_t seg_min = getenv("LLAMA_CACHE_SEG_MIN") != nullptr ? std::max(0,    atoi(getenv("LLAMA_CACHE_SEG_MIN"))) : 4096;

    std::unique_lock<std::mutex> lk(mtx);

    server_prompt_cache_state * old_origin = *origin;
    const bool origin_pinned = old_origin != nullptr && old_origin->owner == id_slot && old_origin->pin_count > 0;
    server_prompt_cache_state * e = (old_origin != nullptr && old_origin->owner == id_slot && !origin_pinned && !old_origin->broken && !old_origin->writing) ? old_origin : nullptr;
    if (origin_pinned) {
        old_origin->owner = -1;
    }
    if (!cache_delta_on() && e != nullptr) {
        // the old behaviour: the previous entry of the conversation goes, a full one is made
        for (auto it = states.begin(); it != states.end(); ++it) {
            if (&*it == e) {
                states.erase(it);
                break;
            }
        }
        e = nullptr;
        *origin = nullptr;
    }
    if (e == nullptr) {
        *origin = nullptr;
    }

    int lcp = e != nullptr ? e->prompt.tokens.get_common_prefix(prompt.tokens) : 0;

    // Whenever save() detaches an existing origin entry `e` without writing back into it (fork, already-cached,
    // n_keep == 0, or over-limit skip), copy back any shared checkpoints <= orig_lcp that prompt_load() moved out of
    // `e` so `e` never remains in `states` missing its prefix checkpoints.
    auto restore_detached_origin_ckpts = [&](server_prompt_cache_state * orig, int orig_lcp) {
        if (orig == nullptr || orig->pin_count != 0 || orig->broken) {
            return;
        }
        std::list<common_prompt_checkpoint> prefix_ckpts;
        for (const auto & cur : prompt.checkpoints) {
            if (!cur.empty() && cur.n_tokens <= orig_lcp && cur.n_tokens <= orig->prompt.n_tokens()) {
                bool dup = false;
                for (const auto & ex : orig->prompt.checkpoints) {
                    if (ex.n_tokens == cur.n_tokens) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    prefix_ckpts.push_back(cur);
                }
            }
        }
        if (!prefix_ckpts.empty()) {
            auto & dst = orig->prompt.checkpoints;
            for (auto it = prefix_ckpts.begin(); it != prefix_ckpts.end(); ) {
                auto next = std::next(it);
                auto pos = dst.begin();
                while (pos != dst.end() && pos->n_tokens < it->n_tokens) {
                    ++pos;
                }
                dst.splice(pos, prefix_ckpts, it);
                it = next;
            }
        }
    };

    // CL1: the slot's origin entry is the conversation the slot came from; when the slot has since moved on to ANOTHER
    // conversation (prefix reuse without a cache update), the prompt shares only a prefix with the entry and the entry's
    // tail is that other conversation. Saving over it would destroy its cached state (the next request of that
    // conversation re-prefills everything). A stale tail longer than LLAMA_CACHE_FORK_TOL tokens (default 256, more than
    // a re-tokenized answer tail) therefore means a different conversation: the entry stays, this prompt gets its own.
    static const int fork_tol = getenv("LLAMA_CACHE_FORK_TOL") != nullptr ? std::max(0, atoi(getenv("LLAMA_CACHE_FORK_TOL"))) : 256;
    if (e != nullptr && e->prompt.n_tokens() - lcp > fork_tol) {
        SRV_DBG("prompt cache: slot %d holds another conversation than its entry (%d of %d tokens shared): the entry stays, a new one is made\n",
                id_slot, lcp, e->prompt.n_tokens());
        restore_detached_origin_ckpts(e, lcp);
        e->owner = -1;
        e = nullptr;
        *origin = nullptr;
        lcp = 0;
    }

    // nothing new since the entry was saved: the checkpoints go back in, that is all
    if (e != nullptr && lcp == n && e->prompt.n_tokens() == n) {
        if (move_checkpoints) {
            e->prompt.checkpoints = std::move(prompt.checkpoints);
            prompt.checkpoints.clear();
        } else {
            e->prompt.checkpoints = prompt.checkpoints;
        }
        SRV_DBG("prompt cache: entry of slot %d unchanged (%d tokens), checkpoints back\n", id_slot, n);
        touch_locked(e);
        if (disk_enabled() && !e->prompt.tokens.has_media() &&
                (int) e->prompt.tokens.size() >= (int) disk_min_tokens && e->last_disk_n_tokens < 0) {
            enqueue_disk_save_locked(*e);
        }
        return e;
    }

    // first check if the current state is contained fully in another entry of the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == e || it->writing || it->broken) {
            continue;
        }
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == n) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            if (e != nullptr) {
                restore_detached_origin_ckpts(e, lcp);
                e->owner = -1;
                *origin = nullptr;
            }
            return nullptr;
        }
    }

    // VS1: segments are ranges of POSITIONS (the state API's unit); n and lcp count tokens. They are the same for text,
    // but an M-RoPE image of n_tokens cells takes only max(nx, ny) positions: the boundaries below are positions
    const llama_pos n_pos   = prompt.tokens.pos_next();
    const llama_pos lcp_pos = prompt.tokens.pos_next(lcp);

    // the entry's segments that still hold valid cells: [p0, min(p1, lcp)); a segment with too many cells past the
    // common prefix, or a short tail, is re-saved with the new cells
    size_t n_keep = 0;
    // a segment's cells end where the next segment starts (the last one: at the entry's prompt end); its p1 is open-ended
    // (INT32_MAX) for every prompt shorter than a chunk, so the rules below compare against this effective end, never p1
    // (CL1: comparing the drafter's end d1 against an open-ended p1 dropped every later segment and left their cells in no
    // segment: the restored entry then had a hole, which leaked another conversation's cells into the prompt)
    auto seg_end = [&](size_t i) -> llama_pos {
        const auto & segs = e->data.segs;
        const llama_pos n_prev = e->prompt.tokens.pos_next();
        return std::min<llama_pos>(segs[i].p1, i + 1 < segs.size() ? segs[i + 1].p0 : n_prev);
    };
    if (e != nullptr) {
        for (const auto & seg : e->data.segs) {
            if (seg.p0 >= lcp_pos) {
                break;
            }
            n_keep++;
        }
        if (n_keep > 0) {
            const auto & last = e->data.segs[n_keep - 1];
            const llama_pos end = seg_end(n_keep - 1);
            const int64_t n_seg   = (int64_t) end - last.p0;
            const int64_t n_stale = (int64_t) end - lcp_pos;
            if (n_stale > std::max<int64_t>(seg_min, n_seg / 4)) {
                n_keep--;
            } else if (end <= lcp_pos && n_seg < seg_min && n_keep > 1) {
                n_keep--;
            }
        }
        // nothing of the entry survives (the slot kept its cells, the new prompt shares only a short prefix: the
        // other conversation of a --parallel 1 node): the entry stays as it is, this prompt gets one of its own
        if (n_keep == 0) {
            restore_detached_origin_ckpts(e, lcp);
            e->owner = -1;
            e = nullptr;
            *origin = nullptr;
        }
    }
    // M3: the drafter's cells of the last kept segment end where its drafter part ended (d1, it lags the target): a kept
    // segment whose drafter part would not reach its own start goes too (a drafter that lagged a whole segment)
    if (e != nullptr && ctx_dft != nullptr) {
        // an earlier kept segment whose drafter part has a hole becomes the last kept one (the delta re-saves from there).
        // HC2: a hole is a drafter cell in NO segment: this segment's drafter part ends before the next one's starts.
        // A delta save starts the next drafter part where this one ended (d0 = the kept d1, the MTP drafter lags the
        // target by a token or more), so d1 < seg_end(i) alone is no hole: comparing against seg_end re-saved every
        // segment after the first on every switch (O(conversation) bytes per save: 80-100 MiB at 12K, measured)
        static const bool hole_old = getenv("LLAMA_CACHE_HOLE_OLD") != nullptr && atoi(getenv("LLAMA_CACHE_HOLE_OLD")) != 0;
        for (size_t i = 0; i + 1 < n_keep; ++i) {
            const auto & seg = e->data.segs[i];
            if (seg.d1 < (hole_old ? seg_end(i) : e->data.segs[i + 1].d0)) {
                n_keep = i + 1;
                break;
            }
        }
        while (n_keep > 0) {
            const auto & last = e->data.segs[n_keep - 1];
            const llama_pos d_end = std::min<llama_pos>({seg_end(n_keep - 1), lcp_pos, last.d1});
            if (d_end > last.d0) {
                break;
            }
            n_keep--;
        }
        if (n_keep == 0) {
            restore_detached_origin_ckpts(e, lcp);
            e->owner = -1;
            e = nullptr;
            *origin = nullptr;
        }
    }
    // the kept cells end at the last kept segment's effective end: the new segments start there, never past it
    // TF1: the kept segments stay in the entry until the save is sure to go on: the over-limit skip below leaves the
    // entry whole (it used to keep only these segments under the entry's full token list: a hole, which the next
    // restore of the conversation found only after wiping the slot's cells, then dropped the entry)
    const bool has_kept = e != nullptr && n_keep > 0;
    const llama_pos kept_end = has_kept ? seg_end(n_keep - 1) : 0;
    const llama_pos keep_end = has_kept ? std::min<llama_pos>(kept_end, lcp_pos) : 0;
    // where the new drafter part starts: the kept drafter cells reach only d1 of the last kept segment
    const llama_pos keep_end_dft = has_kept ? std::min<llama_pos>(keep_end, e->data.segs[n_keep - 1].d1) : 0;

    size_t size_kept = 0;
    for (size_t i = 0; has_kept && i < n_keep; ++i) {
        size_kept += e->data.segs[i].size();
    }

    if (e != nullptr) {
        e->writing = true;
    }
    lk.unlock();

    // the new segments: [keep_end, n) in chunks of seg_max, the last one open-ended (cells past n go with it)
    struct chunk { llama_pos a, b, ad; size_t sz_tgt, sz_dft; };
    std::vector<chunk> chunks;
    for (llama_pos a = keep_end; a < n_pos; a += seg_max) {
        const llama_pos b = (a + seg_max >= n_pos) ? INT32_MAX : a + seg_max;
        chunks.push_back({a, b, a, 0, 0});
    }
    if (chunks.empty()) {
        // n_pos == keep_end: the tail was trimmed only; one open-ended chunk for whatever cells sit past it
        chunks.push_back({keep_end, INT32_MAX, keep_end, 0, 0});
    }
    chunks.front().ad = keep_end_dft;

    size_t state_size_new = 0;
    for (auto & c : chunks) {
        c.sz_tgt = llama_state_seq_get_size_range(ctx_tgt, id_slot, c.a, c.b);
        c.sz_dft = ctx_dft ? llama_state_seq_get_size_range(ctx_dft, id_slot, c.ad, c.b) : 0;
        state_size_new += c.sz_tgt + c.sz_dft;
    }
    // the drafter's cells now end here (its last position + 1)
    // (a drafter without cells has nothing to lose: no limit then)
    const llama_pos dft_pm  = ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), id_slot) : -1;
    const size_t sz_recr = llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    state_size_new += sz_recr;

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt.size();
    }
    state_size_new += checkpoints_size;

    const int64_t t1 = ggml_time_us();

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new + size_kept > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                (state_size_new + size_kept) / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        if (e != nullptr) {
            std::lock_guard<std::mutex> g(mtx);
            e->writing = false;
            restore_detached_origin_ckpts(e, lcp);
            e->owner = -1;
            *origin = nullptr;
        }
        return nullptr;
    }

    lk.lock();

    // the save goes on: the kept segments leave the entry while it is rebuilt, the stale ones past them go
    std::vector<server_state_seg> kept;
    if (has_kept) {
        for (size_t i = 0; i < n_keep; ++i) {
            kept.push_back(std::move(e->data.segs[i]));
        }
        e->data.segs.clear();
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (&*it != e && it->owner < 0 && it->pin_count == 0 && !it->writing && len == (int) it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    // make room before allocating the new buffers to avoid breaching the limit (HC1: older checkpoints of unowned
    // entries go first, then whole entries, least recently used first)
    // (HC3: the kept segments are out of the entry while it is rebuilt: size() misses them, so they count as needed)
    make_room_locked(state_size_new + size_kept, "making room for prompt cache entry");

    if (e == nullptr) {
        states.emplace_back();
        e = &states.back();
        e->writing = true;
    }
    e->owner = id_slot;
    touch_locked(e);
    e->data.segs = std::move(kept);
    lk.unlock();

    auto fail = [&]() {
        bool do_update = false;
        {
            std::lock_guard<std::mutex> flk(mtx);
            for (auto it = states.begin(); it != states.end(); ++it) {
                if (&*it == e) {
                    states.erase(it);
                    break;
                }
            }
            *origin = nullptr;

            // HC3: the pool refused to grow past its cap (no free block fits, nothing left to evict): this entry is skipped,
            // the cache and its limit stay as they are and serving goes on
            if (pool.cap_refused) {
                SRV_WRN("prompt cache: the state of slot %d (%d tokens, %.1f MiB) does not fit the pool, entry skipped\n",
                        id_slot, n, (state_size_new + size_kept) / (1024.0 * 1024.0));
                pool.cap_refused = false;
                return (server_prompt_cache_state *) nullptr;
            }

            SRV_ERR("%s", "failed to allocate memory for prompt cache state\n");

            limit_size = std::max<size_t>(1, 0.4*size_locked());

            SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));
            do_update = true;
        }
        if (do_update) {
            update();
        }

        return (server_prompt_cache_state *) nullptr;
    };

    // a buffer from the pool; when the pool refuses to grow (fragmentation past its cap) the least recently used unowned
    // entry goes and the allocation is retried: every round removes an entry, so this ends (HC3)
    auto alloc_buf = [&](server_state_buf & b, size_t sz) -> bool {
        while (!b.alloc(pool, sz)) {
            if (!pool.cap_refused) {
                return false;
            }
            std::lock_guard<std::mutex> g(mtx);
            auto it = evictable_locked();
            if (it == states.end()) {
                return false;
            }
            SRV_WRN(" - prompt cache: pool full or fragmented, removing oldest entry (size = %.3f MiB, %d tokens)\n",
                    it->size() / (1024.0 * 1024.0), it->prompt.n_tokens());
            states.erase(it);
        }
        return true;
    };

    const int64_t t2 = ggml_time_us();
    size_t n_saved = 0;
    for (const auto & c : chunks) {
        server_state_seg seg;
        seg.p0 = c.a;
        seg.p1 = c.b;
        seg.d0 = c.ad;
        // the drafter's cells of this chunk end at its first hole (a deferred catch-up can leave one mid-sequence that a
        // later turn fills: the next delta must re-save the drafter from there)
        if (dft_pm < 0) {
            seg.d1 = INT32_MAX;
        } else {
            const llama_pos gap = server_tokens_pos_gap(ctx_dft, id_slot, c.ad, prompt.tokens);
            seg.d1 = gap < 0 ? c.b : std::min<llama_pos>(c.b, gap);
        }
        if (!alloc_buf(seg.main, c.sz_tgt) || !alloc_buf(seg.drft, c.sz_dft)) {
            return fail();
        }
        if (c.sz_tgt > 0 && llama_state_seq_get_data_range(ctx_tgt, seg.main.data(), c.sz_tgt, id_slot, c.a, c.b) != c.sz_tgt) {
            SRV_ERR("%s", "failed to save the target state\n");
            return fail();
        }
        if (c.sz_dft > 0 && llama_state_seq_get_data_range(ctx_dft, seg.drft.data(), c.sz_dft, id_slot, c.ad, c.b) != c.sz_dft) {
            SRV_ERR("%s", "failed to save the draft state\n");
            return fail();
        }
        n_saved += seg.size();
        e->data.segs.push_back(std::move(seg));
    }
    const int64_t t3 = ggml_time_us();

    if (!alloc_buf(e->data.recr, sz_recr)) {
        return fail();
    }
    if (sz_recr > 0 && llama_state_seq_get_data_ext(ctx_tgt, e->data.recr.data(), sz_recr, id_slot, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != sz_recr) {
        SRV_ERR("%s", "failed to save the recurrent state\n");
        return fail();
    }
    const int64_t t4 = ggml_time_us();

    // the drafter's deferred boundary, if it keeps one (restored together with the contexts)
    e->data.spec.clear();
    if (spec) {
        common_speculative_get_state(spec, id_slot, e->data.spec);
    }

    e->prompt.tokens = prompt.tokens.clone();
    if (move_checkpoints) {
        e->prompt.checkpoints = std::move(prompt.checkpoints);
        prompt.checkpoints.clear();
    } else {
        e->prompt.checkpoints = prompt.checkpoints;
    }
    size_t n_states_log = 0;
    size_t n_bytes_log  = 0;
    {
        std::lock_guard<std::mutex> flk(mtx);
        e->writing = false;
        *origin = e;
        if (disk_enabled() && !e->prompt.tokens.has_media() && (int) e->prompt.tokens.size() >= (int) disk_min_tokens) {
            const int cur_n = (int) e->prompt.tokens.size();
            if (e->last_disk_n_tokens < 0 || cur_n - e->last_disk_n_tokens >= (int) disk_delta_tokens) {
                enqueue_disk_save_locked(*e);
            }
        }
        if (srv_cache_timing()) {
            n_states_log = states.size();
            n_bytes_log  = size_locked();
        }
    }

    if (srv_cache_timing()) {
        SRV_WRN("timing cache save: slot %d n_tokens %d lcp %d kept %zu segs (to %d) new %zu segs: sizes %.1f alloc %.1f segs %.1f (%.1f MiB) recr %.1f (%.1f MiB) rest %.1f ms (cache %zu prompts, %.1f MiB, pool %.1f MiB)\n",
                id_slot, n, lcp, e->data.segs.size() - chunks.size(), keep_end, chunks.size(), (t1 - t0) / 1e3, (t2 - t1) / 1e3,
                (t3 - t2) / 1e3, n_saved / (1024.0 * 1024.0), (t4 - t3) / 1e3, sz_recr / (1024.0 * 1024.0), (ggml_time_us() - t4) / 1e3,
                n_states_log, n_bytes_log / (1024.0 * 1024.0), pool.capacity() / (1024.0 * 1024.0));
    }

    return e;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, server_prompt_cache_state * saved, server_prompt_cache_state ** origin) {
    const int64_t t_load = ggml_time_us();
    std::unique_lock<std::mutex> lk(mtx);
    int lcp_best = 0;
    std::list<server_prompt_cache_state>::iterator it_best = states.end();
    bool already_pinned = false;
    std::string promoted_disk_path;

    for (int attempt = 0; attempt < 8; ++attempt) {
        int lcp_ram = 0;
        auto it_ram = best_entry_locked(prompt, tokens_new, id_slot, &lcp_ram);
        float f_keep_ram = prompt.tokens.size() > 0 ? float(lcp_ram) / prompt.tokens.size() : -1.0f;
        float f_sim_ram  = tokens_new.size() > 0 ? float(lcp_ram) / tokens_new.size() : 0.0f;
        if (it_ram != states.end()) {
            f_keep_ram = float(lcp_ram) / it_ram->prompt.tokens.size();
            f_sim_ram  = float(lcp_ram) / tokens_new.size();
        }

        int lcp_disk = lcp_ram;
        const int disk_idx = best_disk_entry_locked(prompt, tokens_new, lcp_ram, f_keep_ram, f_sim_ram, &lcp_disk);
        if (disk_idx < 0) {
            it_best  = it_ram;
            lcp_best = lcp_ram;
            break;
        }
        const std::string disk_path = disk_entries[disk_idx].path;
        auto it_prom = promote_disk_entry(disk_path, tokens_new, id_slot, lk);
        if (it_prom != states.end()) {
            it_best            = it_prom;
            lcp_best           = lcp_disk;
            already_pinned     = true;
            promoted_disk_path = disk_path;
            SRV_INF("L3 disk cache: promoted %zu tokens (lcp=%d) in %.1f ms from %s\n",
                    it_prom->prompt.tokens.size(), lcp_best, (ggml_time_us() - t_load) / 1e3, disk_path.c_str());
            break;
        }
    }

    if (it_best == states.end()) {
        if (saved != nullptr) {
            // the slot keeps its prompt and cells: the checkpoints save() moved into the entry come back (the prompt
            // reuse erases the ones past the common prefix; a recurrent model needs the earlier ones); the entry stays
            // the slot's, so the next save is a delta again
            if (saved->pin_count > 0) {
                prompt.checkpoints = saved->prompt.checkpoints;
            } else {
                prompt.checkpoints = std::move(saved->prompt.checkpoints);
                saved->prompt.checkpoints.clear();
            }
            saved->owner = id_slot;
            *origin = saved;
            touch_locked(saved);
            SRV_DBG("prompt cache: the slot keeps its prompt (%d of %d tokens shared), %zu checkpoints back\n",
                    lcp_best, (int) prompt.tokens.size(), prompt.checkpoints.size());
        }
        return true;
    }

    auto & e = *it_best;
    if (!already_pinned) {
        e.pin_count++;
    }
    const size_t n_e_tokens = e.prompt.tokens.size();
    const size_t n_e_segs   = e.data.segs.size();
    const size_t e_sz_bytes = e.size();
    lk.unlock();

    SRV_TRC(" - found better prompt with lcp = %d\n", lcp_best);

    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

    // the whole cached prompt is a prefix of the new one
    if (lcp_best == (int) n_e_tokens) {
        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
    }

    auto fail = [&](const char * what) {
        SRV_ERR("failed to restore the cached prompt: %s\n", what);
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
        }
        if (!promoted_disk_path.empty()) {
            unlink(promoted_disk_path.c_str());
        }
        std::lock_guard<std::mutex> flk(mtx);
        if (!promoted_disk_path.empty()) {
            for (auto dit = disk_entries.begin(); dit != disk_entries.end(); ) {
                if (dit->path == promoted_disk_path) {
                    dit = disk_entries.erase(dit);
                } else {
                    ++dit;
                }
            }
        }
        if (saved != nullptr && saved != &e) {
            saved->owner = -1;
        }
        GGML_ASSERT(e.pin_count > 0);
        e.pin_count--;
        if (e.pin_count == 0) {
            states.erase(it_best);
        } else {
            e.owner  = -1;
            e.broken = true;
        }
        *origin = nullptr;
        return false;
    };

    const int64_t t_set = ggml_time_us();

    // the slot's cells go (the ones of a just-saved prompt stay as ghost cells for its next restore), the segments
    // come in order: a segment's cells past the next one's start are the stale tail of an earlier turn
    llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
    if (ctx_dft) {
        llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
    }

    const int32_t n_e = e.prompt.tokens.pos_next(); // positions (VS1: an image's tokens take fewer positions)
    for (size_t i = 0; i < e.data.segs.size(); ++i) {
        const auto & seg = e.data.segs[i];

        if (!seg.main.empty() && llama_state_seq_set_data_range(ctx_tgt, seg.main.data(), seg.main.size(), id_slot) != seg.main.size()) {
            return fail("target segment");
        }
        if (!seg.drft.empty()) {
            GGML_ASSERT(ctx_dft);
            if (llama_state_seq_set_data_range(ctx_dft, seg.drft.data(), seg.drft.size(), id_slot) != seg.drft.size()) {
                return fail("draft segment");
            }
        }

        const bool has_next = i + 1 < e.data.segs.size();
        const llama_pos next_p0 = has_next ? e.data.segs[i + 1].p0 : n_e;
        const llama_pos next_d0 = has_next ? e.data.segs[i + 1].d0 : n_e;
        if (seg.p1 > next_p0) {
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, next_p0, -1);
        }
        // the drafter's part of the next segment may start earlier (d0 <= p0: the cells this one lacked)
        if (ctx_dft && seg.p1 > next_d0) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, next_d0, -1);
        }
    }
    // CL1: the restored segments must cover the whole prompt; an entry that lost earlier segments must not be reused
    {
        const llama_pos gap = server_tokens_pos_gap(ctx_tgt, id_slot, 0, e.prompt.tokens);
        if (gap >= 0 && gap < n_e) {
            SRV_WRN("prompt cache: entry of %d tokens restores only up to pos %d (%zu segments): dropped\n", n_e, gap, n_e_segs);
            return fail("segments do not cover the prompt");
        }
    }
    const int64_t t_recr = ggml_time_us();

    if (!e.data.recr.empty() && llama_state_seq_set_data_ext(ctx_tgt, e.data.recr.data(), e.data.recr.size(), id_slot, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != e.data.recr.size()) {
        return fail("recurrent state");
    }

    // the drafter's state belongs to the restored prompt too; an empty state clears what the previous prompt left
    if (spec) {
        common_speculative_set_state(spec, id_slot, e.data.spec);
    }

    prompt.tokens = e.prompt.tokens.clone();

    {
        std::lock_guard<std::mutex> flk(mtx);
        GGML_ASSERT(e.pin_count > 0);
        e.pin_count--;
        if (e.pin_count > 0) {
            prompt.checkpoints = e.prompt.checkpoints;
        } else {
            prompt.checkpoints = std::move(e.prompt.checkpoints);
            e.prompt.checkpoints.clear();
        }

        if (saved != nullptr && saved != &e) {
            saved->owner = -1;
        }
        e.owner = id_slot;
        *origin = &e;
        touch_locked(&e);
    }

    if (srv_cache_timing()) {
        SRV_WRN("timing cache load: slot %d n_tokens %d: lcp search %.1f segs %zu %.1f recr %.1f ms (%.1f MiB)\n", id_slot, n_e,
                (t_set - t_load) / 1e3, n_e_segs, (t_recr - t_set) / 1e3, (ggml_time_us() - t_recr) / 1e3, e_sz_bytes / (1024.0 * 1024.0));
    }

    return true;
}

void server_prompt_cache::update() {
    std::lock_guard<std::mutex> lk(mtx);
    make_room_locked(0, "cache size limit reached");

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size_locked()) / (std::max<size_t>(1, n_tokens_locked())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (n_tokens_locked() > limit_tokens_cur) {
            auto it = evictable_locked();
            if (it == states.end()) {
                break;
            }
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, it->size() / (1024.0 * 1024.0));

            states.erase(it);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size_locked() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}
