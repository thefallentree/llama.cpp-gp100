#pragma once

// Lightweight lockstep SPMD coordinator/worker module for 3-node TP=6 serving
// over K3 ibverbs (NemoChonk-Nano-95B).
//
// Rank 0 (GGML_CUDA_K3_RANK=0): HTTP server, tokenizer, sampler, local TP=2 MTP draft,
//   on-demand mmproj-Q8_0. Broadcasts compact batch/memory/checkpoint commands over the
//   dedicated K3 TCP_NODELAY control mesh before each local ctx_tgt call.
// Ranks 1 & 2 (GGML_CUDA_K3_RANK=1|2): Headless lockstep workers running only ctx_tgt.

#include "llama.h"
#include "speculative.h"

#include <atomic>
#include <cstdint>
#include <vector>

struct common_batch;

int  spmd_rank_from_env();
bool spmd_is_leader_env();
bool spmd_is_worker_env();
bool spmd_mtp_tp6_env();

// Enable leader broadcasts only after load_model() completes (when workers enter spmd_serve).
void spmd_leader_set_active(bool active);
void spmd_leader_set_spinning(bool active);
void spmd_leader_shutdown();

void spmd_leader_set_tp_gpu_topk(int32_t k, float min_p);

bool spmd_leader_process(llama_context * ctx_tgt, const common_batch & view, enum llama_process_type ptype, uint32_t kv_hint = 0);

void spmd_leader_mem_clear(bool data);
void spmd_leader_mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
void spmd_leader_mem_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);
void spmd_leader_mem_seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta);

void spmd_leader_ckpt_save(const void * key, llama_seq_id seq_id, llama_state_seq_flags flags);
void spmd_leader_ckpt_load(const void * key, llama_seq_id seq_id, llama_state_seq_flags flags);
void spmd_leader_ckpt_erase(const void * key); // nullptr clears all worker checkpoints

// TP=6 sharded MTP draft lockstep broadcast (active when LLAMA_MTP_TP6=1).
bool     spmd_leader_dft_configure(bool dev_h_chain, int32_t top_k, bool host_embd, int32_t n_embd,
                                   bool mtp_3tap = false, int32_t tap0 = -1, int32_t tap1 = -1);
bool     spmd_leader_dft_step1(llama_token tok, llama_pos pos, llama_seq_id seq_id,
                               int32_t state_row, int32_t top_k, bool use_host_embd);
bool     spmd_leader_dft_process(llama_context * ctx_dft, const common_batch & view,
                                 const llama_token * tok_ids_for_host_embd,
                                 const common_speculative_spmd_h_tag * h_tags,
                                 int32_t top_k, uint32_t kv_hint,
                                 const float * taps3_rows = nullptr);
void     spmd_leader_dft_mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
void     spmd_leader_dft_mem_clear(bool data);
uint64_t spmd_leader_get_tgt_gen();

// TP=6 sharded DSpark/DFlash draft lockstep broadcast (active when LLAMA_MTP_TP6=1).
bool     spmd_leader_dspark_configure(const std::vector<int32_t> & target_layers,
                                      bool use_dev_features, bool causal_attn, bool nextn_masked);
bool     spmd_leader_dspark_inject(llama_seq_id seq_id, const int32_t * rows, const llama_pos * poses,
                                   int32_t n_rows, bool use_dev_features);
bool     spmd_leader_dspark_draft(const common_batch & batch);

// Blocking worker loop for Ranks 1 & 2 (ctx_dft non-null when LLAMA_MTP_TP6=1).
void spmd_serve(llama_context * ctx_tgt, const std::atomic<bool> * stop = nullptr, llama_context * ctx_dft = nullptr);
