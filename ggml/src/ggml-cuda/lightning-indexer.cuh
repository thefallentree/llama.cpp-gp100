#pragma once

#include "common-context.cuh"

#include <cstdint>

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int32_t skip_if_valid_le = 0);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_op_lightning_indexer_slice(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int64_t row_start, int64_t row_count, int32_t skip_if_valid_le = 0);

extern "C" void ggml_cuda_set_kv_valid_hint(int32_t n_kv_valid);
extern "C" int32_t ggml_cuda_get_kv_valid_hint(void);
