#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_top_k_slice(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int64_t row_start, int64_t row_count);
