#pragma once

#include "common-context.cuh"

// Cold experts computed by host threads while the GPU computes the hot ones.
//
// A hot/cold split MoE layer keeps its most-routed experts in VRAM and the rest in pinned host memory
// (ggml_cuda_mmid_cold). For decode-sized batches the GPU reading a cold expert over PCIe costs more than
// the whole layer, so the cold (token, expert) pairs of the gate/up/swiglu/down triple are computed on
// the CPU instead, next to the memory that holds them, at the same time as the GPU computes the hot pairs
// (the design of Strata, github.com/Niko1221/Strata):
//
//   publish (GPU)  : the cold pairs and the input rows -> a mailbox in mapped pinned memory, then a doorbell
//   hot pairs (GPU): the up/gate/down mat-vec kernels skip the cold pairs
//   host threads   : spin on the doorbell, compute gate, up, swiglu and down of the cold pairs, write the rows
//   collect (GPU)  : waits for the host's answer and writes the rows into the down projection's output
//
// Everything is driven from the GPU side through kernels, so it works inside captured CUDA graphs.
// GGML_CUDA_MOE_HOST=0 turns it off (the cold experts are then staged to VRAM and computed on the GPU),
// GGML_CUDA_MOE_HOST_THREADS sets the host threads.

// Called before node i is computed. Opens a host triple at its first node and returns true for every
// node of the open triple: their mat-vec kernels have to skip the cold pairs.
bool ggml_cuda_moe_host_begin(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
// The routing of a decode batch and the publish of its triple as one kernel: the top experts of the router's logits
// with their normalized weights (what ggml_cuda_op_topk_moe computes for a softmax gate with weight normalization),
// as positions of the expert cache, for the triple whose first MUL_MAT_ID node is among the nodes from i_first.
// False: nothing was launched and the caller computes the routing as usual.
bool ggml_cuda_moe_host_route(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i_first, const ggml_tensor * logits,
                              ggml_tensor * weights, ggml_tensor * ids, float clamp_val);
// Called before the MUL_MAT_ID node i is computed, for batches of any size: a hot/cold triple that opens there is
// made known to the expert cache (expert-cache.cuh).
void ggml_cuda_moe_host_register(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// whether batches above MMVQ_MAX_BATCH_SIZE tokens go to the host too (opt-in)
bool ggml_cuda_moe_host_takes_prompts();
// whether the host tier takes a prompt batch of n_tokens (GGML_CUDA_MOE_HOST_PROMPT=1 and n_tokens <= GGML_CUDA_MOE_HOST_PROMPT_MAX_TOK)
bool ggml_cuda_moe_host_takes_prompt(int n_tokens);
// GGML_CUDA_MOE_HOST_PART=h/k or auto (with _PROMPT=1): a prompt batch of more than _PROMPT_MAX_TOK and at most
// _PART_MAX_TOK (default 1024; fixed h/k: 1536) tokens is shared: the host tier computes the cold experts whose cold index c has c % k < h,
// the GPU stages the others (per op, routed only) and computes them with the hot ones; the host's rows land in the
// collect. auto: h/16 from the per-layer cost model GPU stream = _PART_GPU_MS (155) flat vs host = (_PART_HOST_US (600) +
// _PART_HOST_US2 (0.41) * n) per token, the GPU side plus _PART_GPU_US (50) * n of unoverlapped GEMMs: h = argmin, 0 = pure GPU
// unless >= _PART_MIN_GAIN (5 %) under the GPU alone (so shared up to ~600 tokens).
bool ggml_cuda_moe_host_partitions(int n_tokens);
void ggml_cuda_moe_host_part(int n_tokens, int * h, int * k);

// The weight types whose cold experts the host tier computes with its k kernels (moe-host-cpu.cpp, moe-host-iq.inc): Q2_K /
// Q3_K (glm5-next, deepseek41), Q4_0 (glm5-next's NextN block), and the i-quants of Project Maya's files.
static inline bool ggml_cuda_moe_host_ktype(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_MXFP4:   // Unsloth's DeepSeek-V4.1 UD-Q2_K_XL down experts on some layers (host k kernel)
            return true;
        default:
            return false;
    }
}

// Does node belong to the open host triple?
bool ggml_cuda_moe_host_active(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// Called after a node is computed: after the triple's down projection, collects the host's rows.
void ggml_cuda_moe_host_end(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// The same when the triple's down projection was computed as the sum of the token's pairs times their weights
// (ggml_cuda_fn_moe_down): adds the host's rows to that sum.
void ggml_cuda_moe_host_end_weighted(ggml_backend_cuda_context & ctx, const ggml_tensor * node, ggml_tensor * dst);

void ggml_cuda_moe_host_free(ggml_backend_cuda_context & ctx);
void ggml_cuda_moe_host_wait_stats_tick(int dev);

// graph_optimize pass: moves work that only depends on a host triple's input (the shared expert) between the
// triple's first node and its down projection, so the GPU computes it while the host threads compute the cold
// experts instead of waiting for them.
void ggml_cuda_moe_host_reorder(ggml_cgraph * cgraph);

// GGML_CUDA_MOE_HOST_NUMA_POOLS=1 (ggml-cuda.cu): the NUMA node of a device's cold experts and pool, -1 when off; and the
// memory policy around an allocation that is to land on a node
int  ggml_cuda_host_numa_node_of_device(int device);
// GGML_CUDA_MOE_HOST_MIRROR=1 (with the per-socket pools): the cold experts stay next to the GPUs, a pool on the other
// socket reads a copy on its node (moe-host.cu)
bool ggml_cuda_moe_host_mirror();
void ggml_cuda_host_numa_bind_node(bool on, int node);
