#pragma once

#include "common-context.cuh"

// Sparse flash attention for GPUs without tensor cores (Pascal sm_60): FLASH_ATTN_EXT with the
// n_kv_max hint (op_params[4]) gathers only the mask's visible rows per query, so the cost is
// independent of the K/V length.
// Supported shapes:
//   - D = DV = 256, groups of 16 heads per block (MQA/GQA with gqa % 16 == 0, separate K and V or K == V)
//   - D = DV = 512, groups of 32 heads per block (MQA/GQA with gqa % 32 == 0, K == V or separate K and V)
// K and V f16 or q8_0 are read in place (other types converted to f16).

// Returns true when the shapes and environment allow the sparse kernel on sm_60.
// Env kill-switches:
//   GGML_CUDA_FA_SPARSE_SM60_MIN_Q    (default 1 on sm_60, 0 disables)
//   GGML_CUDA_FA_SPARSE_SM60          (default 1 on sm_60, 0 disables)
//   GGML_CUDA_FA_SPARSE_SM60_MQ_SEQ32 (default 1 on sm_60, 0 disables sequential-tile BQ=16/32 MQA prefill)
//   GGML_CUDA_FA_SPARSE_SM60_MQ_SEQ_BQ (default 0=auto: 32 if n_q>=256 else 16; 16 or 32 forces tile size)
bool ggml_cuda_fattn_sparse_sm60_shall_use(int cc, const ggml_tensor * dst);

// K and V (same type, f16 or q8_0, 16-byte aligned rows) need no f16 conversion.
bool ggml_cuda_fattn_sparse_sm60_kv_native(const ggml_tensor * dst);

void ggml_cuda_fattn_sparse_sm60(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
