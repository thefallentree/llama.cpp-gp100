#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

static constexpr int GGML_CUDA_FUSE_DEFERRED = -1;

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip (or GGML_CUDA_FUSE_DEFERRED)
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool allow_defer = false);

// fn-engine MoE fusion entry points (hot/cold host triple and all-resident VRAM MoE)
int ggml_cuda_fn_moe(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
int ggml_cuda_fn_moe_hot(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// flush any deferred W4-K2 rs_replay GET_ROWS (spk, spv, spgb) that were not piggybacked onto ssm_conv_state
void ggml_cuda_flush_gdn_rep_gather(ggml_backend_cuda_context & ctx);
