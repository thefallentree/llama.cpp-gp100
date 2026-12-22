#include "common-context.cuh"

#include <cstddef>
#include <cstdint>

#define CUDA_PAD_BLOCK_SIZE 256

void ggml_cuda_op_pad(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_set_causal_mask_hint(const void * host_ptr, size_t nbytes, int64_t n_kv, int64_t n_tps, int32_t pos0, int32_t n_kv_used);
void ggml_cuda_clear_causal_mask_hint();
bool ggml_cuda_try_fill_causal_mask_f16(int device, void * dst_dev, const void * host_ptr, size_t offset, size_t size, cudaStream_t stream);
