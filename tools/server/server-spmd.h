#pragma once

// Lightweight lockstep SPMD coordinator/worker module for 3-node TP=6 serving
// over K3 ibverbs (NemoChonk-Nano-95B).
//
// Rank 0 (GGML_CUDA_K3_RANK=0): HTTP server, tokenizer, sampler, local TP=2 MTP draft,
//   on-demand mmproj-Q8_0. Broadcasts compact batch/memory/checkpoint commands over the
//   dedicated K3 TCP_NODELAY control mesh before each local ctx_tgt call.
// Ranks 1 & 2 (GGML_CUDA_K3_RANK=1|2): Headless lockstep workers running only ctx_tgt.

#include "llama.h"

#include <atomic>
#include <cstdint>

struct common_batch;

int  spmd_rank_from_env();
bool spmd_is_leader_env();
bool spmd_is_worker_env();

// Enable leader broadcasts only after load_model() completes (when workers enter spmd_serve).
void spmd_leader_set_active(bool active);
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

// Blocking worker loop for Ranks 1 & 2.
void spmd_serve(llama_context * ctx_tgt, const std::atomic<bool> * stop = nullptr);
