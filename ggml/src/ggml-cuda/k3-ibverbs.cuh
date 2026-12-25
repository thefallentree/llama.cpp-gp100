#pragma once

#include "ggml-backend.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_cuda_k3_ctx;

struct ggml_cuda_k3_large_req {
    uint32_t seq;
    uint32_t is_f32;
    uint32_t converted;
    uint32_t pad; // 1 when converted wire format is block-32 Q8_0, 0 for FP16
    size_t   n_elem;
    void *   d0_out;
    void *   d1_out;
};

// Environment configuration (read at init/query time):
//   GGML_CUDA_K3_RANK            0, 1, or 2 (unset or < 0 disables K3)
//   GGML_CUDA_K3_PEERS           comma-separated IPs (e.g. "192.0.2.1,192.0.2.2,192.0.2.3"; required)
//   GGML_CUDA_K3_PORT            base TCP handshake port (default 9690; control mesh uses PORT+10)
//   GGML_CUDA_K3_CPU             NUMA 0 CPU core for spinning RDMA thread (default 54)
//   GGML_CUDA_K3_FP16_WIRE       1 (default, F32->F16 on wire) or 0 (exact F32 wire)
//   GGML_CUDA_K3_LARGE_Q8_WIRE   0 (default) or 1 (F32->block-32 Q8_0 on large wire)
//   GGML_CUDA_K3_SMALL_MAX_BYTES small/large wire-byte threshold (default 65536, max 524288)
//   GGML_CUDA_K3_SUB_BYTES       large-path subchunk size in bytes (default 262144)
//   GGML_CUDA_K3_DUAL_DMA        1 (default, dedicated H2D streams for full-duplex DMA) or 0 (share comm0/comm1)
//   GGML_CUDA_K3_SMALL_MODE      "auto" (default: direct2), "direct2", "p2p_push", "1blk", or "mblk"
//   GGML_CUDA_K3_SMALL_R3_NT     1 (default, NT stores in AVX-512 small reduce3 when 32B-aligned & n>=2048) or 0
//   GGML_CUDA_K3_MBLK_BLOCKS     blocks for small mblk path (default 6, range 1..16)
//   GGML_CUDA_K3_DIRECT2_MBLK    1 (default, 2-kernel multi-CTA direct2) or 0 (always direct2_1blk)
//   GGML_CUDA_K3_DIRECT2_MBLK_BLOCKS    CTAs for direct2_mblk (default 4, clamped [2, 8])
//   GGML_CUDA_K3_DIRECT2_MBLK_MIN_BYTES minimum wire bytes for direct2_mblk (default 16384)
//   GGML_CUDA_K3_SMALL_DUAL_NUMA 0 (default) or 1 (split-NUMA direct2: TX/r2 on R2_CPU, RX/RDMA/r3 on CPU)
//   GGML_CUDA_K3_R2_CPU          NUMA 1 CPU core for dedicated r2 thread when dual_numa=1 (default 53)
//   GGML_CUDA_K3_DUAL_NUMA_R2_NT 1 (default, NT stores in dual_numa r2) or 0 (normal stores)
//   GGML_CUDA_K3_AUTO_IDLE       1 (default, park spin/r2 threads & block ctrl CQ when idle) or 0 (always spin)

GGML_BACKEND_API bool ggml_cuda_k3_enabled(void);
GGML_BACKEND_API int  ggml_cuda_k3_rank(void);

GGML_BACKEND_API struct ggml_cuda_k3_ctx * ggml_cuda_k3_init(int dev0, int dev1);
GGML_BACKEND_API struct ggml_cuda_k3_ctx * ggml_cuda_k3_get_or_init(int dev0, int dev1);
GGML_BACKEND_API void ggml_cuda_k3_free(struct ggml_cuda_k3_ctx * ctx);

GGML_BACKEND_API size_t ggml_cuda_k3_small_max_bytes(const struct ggml_cuda_k3_ctx * ctx);
GGML_BACKEND_API size_t ggml_cuda_k3_large_max_bytes(const struct ggml_cuda_k3_ctx * ctx);
GGML_BACKEND_API bool   ggml_cuda_k3_fp16_wire(const struct ggml_cuda_k3_ctx * ctx);

// Sum AllReduce across 3 nodes x 2 GPUs (dev0, dev1).
// Supports in-place (d0_out == d0_in, d1_out == d1_in) and arbitrary n_elem.
// Small path (wire_bytes <= small_max_bytes) is CUDA-Graph capture safe.
// Returns false if disabled, failed, or if stream is capturing with wire_bytes > small_max_bytes.
GGML_BACKEND_API bool ggml_cuda_k3_allreduce_launch(
    struct ggml_cuda_k3_ctx * ctx,
    const void * d0_in,
    const void * d1_in,
    void * d0_out,
    void * d1_out,
    size_t n_elem,
    bool is_f32,
    cudaStream_t cs0,
    cudaStream_t cs1);

GGML_BACKEND_API void ggml_cuda_k3_advance_small_seq(struct ggml_cuda_k3_ctx * ctx, uint32_t delta);

// Async large-path submit/wait (zero-SM dual-GPU parallel DMA + interleaved AVX-512 RDMA).
// Callers may enqueue independent compute on cs0/cs1 between submit and wait.
// Never calls cudaDeviceSynchronize().
GGML_BACKEND_API bool ggml_cuda_k3_allreduce_large_submit(
    struct ggml_cuda_k3_ctx * ctx,
    const void * d0_in,
    const void * d1_in,
    void * d0_out,
    void * d1_out,
    size_t n_elem,
    bool is_f32,
    cudaStream_t cs0,
    cudaStream_t cs1,
    struct ggml_cuda_k3_large_req * out_req);

GGML_BACKEND_API bool ggml_cuda_k3_allreduce_large_wait(
    struct ggml_cuda_k3_ctx * ctx,
    struct ggml_cuda_k3_large_req * req,
    cudaStream_t cs0,
    cudaStream_t cs1);

// 6-GPU / 3-rank contiguous-row AllGather for int32_t matrices [row_len, n_rows].
// Each rank owns [r0_off[r], r0_off[r] + r0_cnt[r]) on dev0 and
// [r1_off[r], r1_off[r] + r1_cnt[r]) on dev1, with r1_off[r] == r0_off[r] + r0_cnt[r].
// Exchanges local dev0<->dev1 via P2P and peer-node slices via RDMA (imm prefix 0xC0000000u).
GGML_BACKEND_API bool ggml_cuda_k3_allgather_rows_i32(
    struct ggml_cuda_k3_ctx * ctx,
    int32_t * d0,
    int32_t * d1,
    int64_t row_len,
    int64_t n_rows,
    const int64_t r0_off[3],
    const int64_t r0_cnt[3],
    const int64_t r1_off[3],
    const int64_t r1_cnt[3],
    bool use_u16,
    cudaStream_t cs0,
    cudaStream_t cs1);

// Dedicated TCP_NODELAY control mesh collectives (separate from RDMA QPs).
GGML_BACKEND_API bool ggml_cuda_k3_broadcast_bytes(
    struct ggml_cuda_k3_ctx * ctx,
    void * buf,
    size_t n_bytes,
    int root);

// When root_or_neg1 == -1, all 3 ranks receive [rank0|rank1|rank2] in recv_buf.
// When root_or_neg1 in {0,1,2}, only that root receives the gathered buffer.
GGML_BACKEND_API bool ggml_cuda_k3_allgather_bytes(
    struct ggml_cuda_k3_ctx * ctx,
    const void * send_buf,
    size_t send_bytes,
    void * recv_buf,
    int root_or_neg1);

GGML_BACKEND_API bool ggml_cuda_k3_barrier(struct ggml_cuda_k3_ctx * ctx);

// Hint K3 host spinning threads (k3_spin_main, k3_r2_main) and idle ctrl_rdma wait to enter/exit
// zero-CPU idle parking when GGML_CUDA_K3_AUTO_IDLE=1 (default). Safe to call from any thread.
GGML_BACKEND_API void ggml_cuda_k3_set_spin_active(struct ggml_cuda_k3_ctx * ctx, bool active);
GGML_BACKEND_API void ggml_cuda_k3_set_spin_active_global(bool active);

// Gathers per-rank top-k candidates (ids, vals, optional nan flags) onto rank 0
// and writes the merged descending-value (tie-break ascending-id) top-k on rank 0.
GGML_BACKEND_API bool ggml_cuda_k3_gather_topk(
    struct ggml_cuda_k3_ctx * ctx,
    int n_outputs,
    int k,
    const int32_t * local_ids,
    const float * local_vals,
    const int32_t * local_nan,
    int32_t * out_ids,
    float * out_vals,
    int32_t * out_nan);

// 1-block PCIe P2P row swap for graph-captured 2-GPU local indexer sharding.
// Copies n_elems int32_t from src_my_rows -> peer's dst_peer_rows, signals *d_peer_flag,
// and waits until *d_my_flag reaches the new generation counter.
void ggml_cuda_k3_launch_p2p_swap_rows_i32(
    int32_t * dst_peer_rows,
    const int32_t * src_my_rows,
    int64_t n_elems,
    uint32_t * d_my_gen,
    volatile uint32_t * d_peer_flag,
    volatile uint32_t * d_my_flag,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
