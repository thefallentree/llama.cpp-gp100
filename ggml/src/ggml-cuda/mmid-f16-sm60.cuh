#pragma once

#include "common-context.cuh"

// Q2_0 MUL_MAT_ID for batches on sm_60: weights decoded to half in shared memory, HFMA2 tile GEMM per expert.
bool ggml_cuda_mmid_f16_sm60_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

// skip_cold: leave the rows of cold experts untouched (the host computes them, see moe-host.cuh)
// cold_vram: all cold experts already copied to VRAM in the host tensor's layout (the prefetch below)
// expert_scale: optional per-expert F32 multiplier [n_experts] applied to outputs (NVFP4 only)
void ggml_cuda_mmid_f16_sm60(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
                             bool skip_cold = false, const char * cold_vram = nullptr, const float * expert_scale = nullptr);

// LIFO-scoped ctx.pool() reuse of bounds/ids_dst/tile tables and converted activations across consecutive
// prefill MUL_MAT_ID MoE nodes ({up, gate, GLU, down} or {up, gate}, 0 persistent/peak VRAM delta, W3-K5A).
// Returns number of extra nodes consumed (3, 1, or 0 if not matched).
int ggml_cuda_try_mmid16_prefill_group(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Prompt batches of a hot/cold MoE read every cold expert, so all of them are copied to VRAM: by DMA on a second
// stream into a ring of slots (GGML_CUDA_COLD_PREFETCH_SLOTS, default 3) that runs on across the graphs of a ubatch:
// the order of the cold ops repeats every ubatch, so the pieces of the next layer's ops are copied while this layer's
// FFN and the next layer's attention compute (per layer ~20 ms of copies against ~40 ms of kernels; copied per graph
// the three pieces of an FFN graph were serial with its three GEMMs, which waited 6-7 ms per layer).
// prepare: before the graph (and before a CUDA graph capture), collects the graph's prompt-sized cold MUL_MAT_IDs,
//          places them in the learned sequence and sizes the slots; returns whether the graph forks the copy stream
//          (own ops, or pieces of later graphs to issue).
// start:   at the graph start, forks the copy stream from the compute stream and issues the copies the ring has room for.
// run:     computes one of the ops from its slot; returns false when the node is not one of them.
// finish:  at the graph end, joins the copy stream back (a CUDA graph capture must end joined).
// sync:    at the ubatch end (ggml_backend_cuda_synchronize): drops the filled slots after an expert exchange (the
//          cold host data changed), reads the GGML_CUDA_COLD_PREFETCH_CHECK counter.
// The copies only use stream-ordered calls, so a graph with them can be captured as a CUDA graph; a copy issued in
// one graph is consumed in a later one without an event (the graphs of a stream serialize, each joins its copies).
bool ggml_cuda_cold_prefetch_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
void ggml_cuda_cold_prefetch_start(ggml_backend_cuda_context & ctx);
bool ggml_cuda_cold_prefetch_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_cold_prefetch_finish(ggml_backend_cuda_context & ctx);
void ggml_cuda_cold_prefetch_sync(ggml_backend_cuda_context & ctx, bool invalidate);
void ggml_cuda_cold_prefetch_free(ggml_backend_cuda_context & ctx);
// prompt-sized cold MUL_MAT_IDs (computed eagerly: the prefetch issues host-side copies and events)
bool ggml_cuda_mmid_cold_prompt(const ggml_tensor * node);

// the i-quant expert types of the sm_60 HFMA2 GEMM (mmid16_iq_gemm_p)
static inline bool ggml_cuda_mmid_iq_type(const ggml_type t) {
    return t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ1_M;
}
// a prompt-sized hot/cold MUL_MAT_ID of i-quant experts that the sm_60 GEMM takes (instead of the generic dequant path
// of cold-kq.cuh): its cold experts go through the prefetch ring / the per-op staging like Q2_0's
bool ggml_cuda_mmid_iq_prompt(const ggml_tensor * node);

// Q2_0 MUL_MAT_ID mat-vec (up to MMVQ_MAX_BATCH_SIZE tokens) on sm_60, same HFMA2 decode.
bool ggml_cuda_mmid_vec_f16_sm60_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

// skip_cold: leave the rows of cold experts untouched (the host computes them, see moe-host.cuh)
// expert_scale: optional per-expert F32 multiplier [n_experts] applied to outputs (NVFP4 only)
void ggml_cuda_mmid_vec_f16_sm60(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
                                 bool skip_cold = false, const float * expert_scale = nullptr);

// A MUL_MAT_ID whose experts [src0->ne[2], src0->ne[2] + n_cold) live in pinned host memory (read over PCIe via UVA).
// llama sets op_params[12..15] = { magic, n_cold, data pointer } and src[3] = the cold tensor; only the kernels above
// understand it. The data is taken from src[3]: on a tensor-split device it is this device's slice of the cold
// tensor, laid out like its slice of src0.
#define GGML_CUDA_EXPS_COLD_MAGIC 0x434f4c44
#define GGML_CUDA_EXPS_COLD_PARAM 12
#define GGML_CUDA_EXPS_COLD_SRC   3

static inline bool ggml_cuda_mmid_cold(const ggml_tensor * dst, const char ** data = nullptr, int * n_cold = nullptr) {
    if (dst->op != GGML_OP_MUL_MAT_ID || dst->op_params[GGML_CUDA_EXPS_COLD_PARAM] != GGML_CUDA_EXPS_COLD_MAGIC) {
        return false;
    }
    if (n_cold) {
        *n_cold = dst->op_params[GGML_CUDA_EXPS_COLD_PARAM + 1];
    }
    if (data) {
        const ggml_tensor * cold = dst->src[GGML_CUDA_EXPS_COLD_SRC];
        if (cold != nullptr) {
            *data = (const char *) cold->data;
        } else {
            memcpy(data, dst->op_params + GGML_CUDA_EXPS_COLD_PARAM + 2, sizeof(void *));
        }
    }
    return true;
}

