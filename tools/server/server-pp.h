#pragma once

// Native 3-node PP=3 x TP=2 pipeline-parallel serving module (NemoChonk-Nano-95B).
//
// Stage layout (LLAMA_PP_STAGE):
//   -1 / unset : disabled (normal single-node server)
//    0         : Head   (HTTP server, layers [0, split0), tok_embd, mmproj-Q8_0)
//    1         : Middle (layers [split0, split1), forwards streams to Stage 2)
//    2         : Tail   (layers [split1, n_layer), output head, local MTP n_max=3)
//
// Network topology:
//   Forward data/control chain (FIFO): Stage 0 -> Stage 1 -> Stage 2
//   Direct commit channel:             Stage 2 -> Stage 0 (separate ctrl socket)
//                                      Stage 2 -> Stage 1 (full-duplex reply on s1->s2 socket)
//
// Both Stage 0 and Stage 1 receive the 64-byte MSG_STEP_COMMIT directly from Stage 2
// with zero daisy-chain latency.
//
// Env vars:
//   LLAMA_PP_STAGE              : -1 (disabled), 0, 1, or 2
//   LLAMA_PP_PEERS              : Stage 0: "host1:port1,host2:port2" (Stage 1, Stage 2)
//   LLAMA_PP_LISTEN             : Stages 1 & 2: listen port (default "9556")
//   LLAMA_PP_NEXT               : Stage 1: "host2:port2" (Stage 2)
//   LLAMA_PP_SPLITS             : "14,26" (split0,split1)
//   LLAMA_PP_FP16_WIRE          : 1 (default, FP16 streams on wire) / 0 (F32)
//   LLAMA_PP_UB_SMALL           : 512 (default, for n_eval <= 4096)
//   LLAMA_PP_UB_LARGE           : 1024 (default, for n_eval > 4096)
//   LLAMA_PP_N_STREAM           : 3 (default for NemoChonk hyper-connections)
//   LLAMA_PP_CONV_THREADS       : 4 (default, FP32<->FP16 conversion threads; 1 = inline)
//   LLAMA_PP_SOCKBUF            : 16777216 (default 16 MiB; 0 = kernel autotune)
//   LLAMA_PP_CONNECT_TIMEOUT_MS : 120000 (default retry timeout on peer connect)
//   LLAMA_PP_RECV_TIMEOUT_MS    : 0 (default blocking)
//   LLAMA_PP_OVERLAP            : 1 (default async double-buffered sender/receiver threads; 0 = sync)
//   LLAMA_PP_SPEC               : 1 (default enable MTP speculative verify/draft on Stage 2; 0 = off)
//   LLAMA_PP_FORCE_CKPT_ROLLBACK: 0 (default use rs_replay seq_rm fast path; 1 = force partial ckpt+replay)

#include "llama.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct common_speculative;

struct pp_peer_addr {
    std::string host;
    int         port = 9556;
};

struct pp_config {
    int stage_id   = -1; // -1 disabled, 0 head, 1 middle, 2 tail
    int split0     = 14;
    int split1     = 26;
    int layer_begin = 0;
    int layer_end   = -1;

    int32_t n_layer  = 0;
    int32_t n_embd   = 0;
    int32_t n_stream = 3; // NemoChonk hyper-connection stream multiplier

    std::vector<pp_peer_addr> peers; // Stage 0: [Stage 1, Stage 2]
    pp_peer_addr              next;  // Stage 1: Stage 2
    int                       listen_port = 9556;

    bool    fp16_wire           = true;
    int32_t ub_small            = 512;
    int32_t ub_large            = 1024;
    int32_t conv_threads        = 4;
    int32_t sockbuf_bytes       = 16 * 1024 * 1024;
    int32_t connect_timeout_ms  = 120000;
    int32_t recv_timeout_ms     = 0;
    bool    overlap             = true;
    bool    spec_enabled        = true;
    bool    force_ckpt_rollback = false;

    static pp_config from_env(const llama_model * model = nullptr);

    bool enabled()   const { return stage_id >= 0 && stage_id <= 2; }
    bool is_head()   const { return stage_id == 0; }
    bool is_middle() const { return stage_id == 1; }
    bool is_tail()   const { return stage_id == 2; }
    bool is_worker() const { return stage_id == 1 || stage_id == 2; }

    bool valid() const;
    int32_t pick_ub_size(int32_t n_eval, int32_t ctx_ubatch, int32_t ctx_batch) const;
};

// Fast environment probe (usable before model load, e.g. in server.cpp / load_model).
int  pp_stage_from_env();
bool pp_is_head_env();
bool pp_is_worker_env();

// Configure layer range and nextn output on ctx_tgt right after model/context load.
void pp_configure_ctx(const pp_config & cfg, llama_context * ctx_tgt);

// Plain sampling descriptor sent once per request in MSG_REQ_INIT.
struct pp_sampling_params {
    uint32_t seed              = LLAMA_DEFAULT_SEED;
    float    temp              = 1.0f;
    float    top_p             = 1.0f;
    int32_t  top_k             = 0;
    float    min_p             = 0.0f;
    float    repeat_penalty    = 1.0f;
    float    presence_penalty  = 0.0f;
    float    frequency_penalty = 0.0f;
    int32_t  penalty_last_n    = 64;
    bool     greedy            = false;
    bool     ignore_eos        = false;
    std::vector<llama_token> eos_tokens;
    uint32_t stop_flags        = 0; // bit 0: ignore_eos, bit 1: disable_spec
};

// Media rows inside a prefill segment [0, n_tokens) (same decoupled contract as server-prefill-peer).
struct pp_media_provider {
    // True when the vision encoder outputs 4D M-RoPE positions (pos has 4 * n_tokens entries).
    bool is_mrope = false;
    std::vector<llama_pos> pos;

    // Row ranges [first, second) of each image chunk inside tokens[0, n_tokens), in ascending order.
    // Rows inside each range carry token LLAMA_TOKEN_NULL.
    std::vector<std::pair<int32_t, int32_t>> images;

    // Encode (or fetch cached) embeddings for the image starting at row `row_start`.
    // Returns n_embd * (second - first) F32 values, or nullptr on error.
    std::function<std::shared_ptr<const std::vector<float>>(int32_t row_start)> encode;
};

// Result of MSG_PREFILL_END or MSG_DECODE_STEP returned directly from Stage 2.
struct pp_step_result {
    uint32_t    req_id            = 0;
    int32_t     seq_id            = 0;
    int32_t     n_emitted         = 0;
    llama_token emitted_tokens[8] = {};
    int32_t     n_draft_sent      = 0; // drafts verified on this step (0 after prefill)
    int32_t     n_draft_next      = 0; // drafts prepared for the next step
    llama_token next_draft[4]     = {};
    llama_pos   rollback_pos      = 0; // pos0 + n_emitted (already trimmed on all 3 stages)
    bool        hit_eos           = false;
    int32_t     err_code          = 0;
    std::string err_msg;
    double      t_step_ms         = 0.0;
};

// Optional callback fired on Stage 0 right after the ubatch ending at save_ckpt_pos completes.
using pp_ckpt_callback_t = std::function<void(int32_t n_tokens_done, llama_pos pos_min, llama_pos pos_max)>;

// Opaque Head (Stage 0) pipeline client.
struct pp_head_client;

pp_head_client * pp_head_create(const pp_config & cfg, llama_context * ctx_tgt);
void pp_head_destroy(pp_head_client * h);

// Connect outbound TCP sockets to Stage 1 (forward) and Stage 2 (direct commit subscriber),
// exchange MSG_HELLO / MSG_HELLO_ACK, and verify identical model geometry.
bool pp_head_connect(pp_head_client & h);
bool pp_head_is_connected(const pp_head_client & h);
void pp_head_disconnect(pp_head_client & h);

// Synchronized memory ops (Stage 0 applies remote ops on Stages 1 & 2; caller manages Stage 0 locally).
bool pp_head_mem_clear(pp_head_client & h, llama_seq_id seq_id);
bool pp_head_mem_seq_rm(pp_head_client & h, llama_seq_id seq_id, llama_pos p0, llama_pos p1);
bool pp_head_mem_seq_cp(pp_head_client & h, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);
bool pp_head_ckpt_save(pp_head_client & h, llama_seq_id seq_id, uint64_t ckpt_id, int64_t n_tokens, llama_pos pos_min, llama_pos pos_max);
bool pp_head_ckpt_restore(pp_head_client & h, llama_seq_id seq_id, uint64_t ckpt_id, llama_pos rm_from_pos);
bool pp_head_ckpt_erase(pp_head_client & h, uint64_t ckpt_id); // UINT64_MAX erases all

// Request lifecycle on Stage 0.
bool pp_head_req_init(pp_head_client & h,
                      uint32_t req_id,
                      llama_seq_id seq_id,
                      const pp_sampling_params & sp,
                      int32_t n_draft_max);

// Prefill tokens[0, n_tokens) starting at pos0 (with optional media chunks and optional mid-stream checkpoint).
// Streams double-buffered FP16 hyper-connection activations to Stage 1 -> Stage 2 and waits for Stage 2's
// direct MSG_STEP_COMMIT containing the first sampled token + initial MTP draft tokens.
bool pp_head_prefill(pp_head_client & h,
                     uint32_t req_id,
                     llama_seq_id seq_id,
                     const llama_token * tokens,
                     int32_t n_tokens,
                     llama_pos pos0,
                     const pp_media_provider * media,
                     llama_pos save_ckpt_pos,
                     uint64_t save_ckpt_id,
                     const pp_ckpt_callback_t & on_stage0_ckpt,
                     pp_step_result & out);

// Execute one pipelined speculative verify step (1 + n_draft tokens) starting from Stage 2's last commit.
// Rolls back Stage 0 KV/GDP state to rollback_pos if any draft token was rejected.
bool pp_head_decode_step(pp_head_client & h,
                         uint32_t req_id,
                         llama_seq_id seq_id,
                         pp_step_result & out);

bool pp_head_req_end(pp_head_client & h,
                     uint32_t req_id,
                     llama_seq_id seq_id,
                     llama_pos final_pos,
                     uint32_t reason = 0);

// Last error string (for HTTP error responses / logging).
std::string pp_head_last_error(const pp_head_client & h);

// Worker (Stage 1 or Stage 2): blocks serving the pipeline until *stop becomes true or a fatal bind error occurs.
void pp_serve(const pp_config & cfg,
              llama_context * ctx_tgt,
              llama_context * ctx_dft,
              common_speculative * spec,
              const std::atomic<bool> * stop = nullptr);
