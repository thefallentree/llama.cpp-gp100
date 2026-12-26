#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"
#include "common-reduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "fn-engine.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// Window mode: the reductions of one decode window are part of a captured CUDA graph per device, so their launch
// arguments cannot carry a call number. A device counts the windows it has started in its own memory (the epoch,
// advanced by ggml_cuda_ar_window_tick at the top of each window) and a reduction's token is epoch * MAX_SITES + its
// index in the window: both devices start the same windows and run the same reductions in the same order.
static __global__ void ggml_cuda_ar_window_tick(unsigned int * epoch, unsigned long long * dbg, unsigned int * probe) {
    *epoch = *epoch + 1;
    if (probe != nullptr) {
        probe[0] = *epoch;
        dbg[261] = *epoch;
    }
    if (dbg != nullptr) {
        // temporary: the time since the last fused AllReduce of the window before this one, and this window's start
        const unsigned long long now = (unsigned long long) clock64();
        if (dbg[4] != 0) {
            dbg[6] += now - dbg[4];
            dbg[7] += 1;
        }
        if (dbg[258] != 0) {
            if (now - dbg[258] < 26000000ull) { // since the end of the window before; not the stalls of a rebuild (~20 ms)
                dbg[259] += now - dbg[258];
                dbg[260] += 1;
            }
            dbg[258] = 0;
        }
        dbg[5] = now;
    }
}


static int ggml_cuda_ar_get_small_blocks() {
    static const int blocks = [] {
        const char * env = getenv("GGML_CUDA_AR_SMALL_BLOCKS");
        if (env == nullptr || env[0] == '\0') {
            return 2;
        }
        const int v = atoi(env);
        return v < 1 ? 1 : (v > GGML_CUDA_AR_KERNEL_BLOCKS ? GGML_CUDA_AR_KERNEL_BLOCKS : v);
    }();
    return blocks;
}

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token_arg,
        const unsigned int *        epoch) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    // window mode: token_arg is the index of the reduction in its window (see ggml_cuda_ar_window_allreduce)
    const int token = epoch != nullptr ? ggml_cuda_ar_window_token(epoch, token_arg) : token_arg;

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#endif // GGML_USE_HIP
            // Pascal has no nanosleep instruction; the volatile read is still a
            // valid system-scope poll (local HBM2 in P2P mode), so spin tightly.
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// ---------------------------------------------------------------------------
// AllReduce + residual ADD + RMS_NORM + MUL in one launch.
//
// One 1024-thread block per row.  Phase 1 publishes the row's local partial
// sum as T_wire, the arrival handshake is the one of ggml_cuda_ar_kernel with
// the row index as the ring slot, and the epilogue repeats rms_norm_f32<1024>
// with its fused pre-add and multiply: the same per-thread column stride, the
// same block_reduce, the same (scale * x) * w order.  The reduced value is
// formed exactly as in ggml_cuda_ar_kernel (both sides through T_wire, summed
// in F32), so the ADD input matches the unfused path bit for bit; xi is kept
// in registers instead of being re-read from the ADD output.
template <typename T_wire, int VALUES, bool write_reduced>
static __global__ void __launch_bounds__(1024, 1)
ggml_cuda_ar_add_rms_norm_mul_kernel(
        float        * __restrict__ sendbuf,
        const float  * __restrict__ residual,
        float        * __restrict__ add_output,
        const float  * __restrict__ norm_weight,
        float        * __restrict__ norm_output,
        T_wire       * __restrict__ wire_mine,
        const T_wire * __restrict__ wire_other,
        const int                   ncols,
        const float                 eps,
        int          *              arrival_mine,
        int          *              arrival_other,
        const int                   token) {
    constexpr int BLOCK_SIZE    = 1024;
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int row_off = row * ncols;

    // Phase 1: publish this row's contribution (vector stores like the plain kernel).
    {
        const int count_vec = ncols / ELEMS_PER_VEC;
        const int tail      = count_vec * ELEMS_PER_VEC;
        for (int i = tid; i < count_vec; i += BLOCK_SIZE) {
            const int off = row_off + i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
#pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&wire_mine[off], wire);
        }
        if (tid < ncols - tail) {
            wire_mine[row_off + tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[row_off + tail + tid]);
        }
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        int       * my_slot    = arrival_mine  + row * ARRIVAL_INTS;
        const int * other_slot = arrival_other + row * ARRIVAL_INTS;
        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system();
        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#endif
            // Pascal has no nanosleep instruction. The volatile mapped-host
            // read is still a valid system-scope poll, so spin tightly.
        }
    }
    __syncthreads();
    __threadfence_system();

    // Phase 3 + epilogue.
    float xv[VALUES];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < VALUES; ++k) {
        const int col = tid + k * BLOCK_SIZE;
        float xi = 0.0f;
        if (col < ncols) {
            const int off = row_off + col;
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off]);
            // two rounding steps, like the unfused path's kernel boundary between them
            const float reduced = __fadd_rn(ggml_cuda_cast<float>(d_low), ggml_cuda_cast<float>(wire_other[off]));
            xi = __fadd_rn(reduced, residual[off]);
            if constexpr (write_reduced) {
                sendbuf[off] = reduced;
            }
            add_output[off] = xi;
            tmp += xi * xi;
        }
        xv[k] = xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int k = 0; k < VALUES; ++k) {
        const int col = tid + k * BLOCK_SIZE;
        if (col < ncols) {
            norm_output[row_off + col] = scale * xv[k] * norm_weight[col];
        }
    }
}


// Capture-safe 2-GPU small AllReduce kernel.
// Uses a per-(slot, block) device-side monotonic epoch counter (no frozen host token)
// and a pre-write peer done ack so back-to-back CUDA graph replays never race or
// overwrite peer-unread staging bytes, and requires zero host synchronization.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_capture_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ wire_mine,
        const T_wire * __restrict__ wire_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int *                       done_mine,
        int *                       done_other,
        int *                       epoch_mine) {

    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    __shared__ int s_epoch;
    if (tid == 0) {
        const int epoch = ggml_cuda_ar_signal_get(epoch_mine + bid * ARRIVAL_INTS);
        const int prev  = (int)((unsigned int)epoch - 1u);
        s_epoch = epoch;
        // Wait for all peer blocks to finish reading our previous write to wire_mine.
        for (int b = 0; b < gridDim.x; ++b) {
            const int * other_done = done_other + b * ARRIVAL_INTS;
            while ((int)((unsigned int)ggml_cuda_ar_signal_get(other_done) - (unsigned int)prev) < 0) {
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(100);
#endif
            }
        }
    }
    __syncthreads();
    const int epoch = s_epoch;
    __threadfence_system();

    // Phase 1: cast sendbuf (T_dst) -> wire_mine (T_wire).
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&wire_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            wire_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    __threadfence_system();
    __syncthreads();

    // Phase 2: signal arrival for this epoch and wait for peer's arrival >= epoch.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, epoch);
        __threadfence_system();

        while ((int)((unsigned int)ggml_cuda_ar_signal_get(other_slot) - (unsigned int)epoch) < 0) {
#ifdef GGML_USE_HIP
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#endif
        }
    }

    __syncthreads();
    __threadfence_system();

    // Phase 3: read peer's T_wire values, sum with local rounded value, write recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &wire_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(wire_other[tail + tid]));
        }
    }

    __syncthreads();
    // Phase 4: acknowledge all reads from wire_other are complete, then bump local epoch.
    if (tid == 0) {
        ggml_cuda_ar_signal_set(done_mine + bid * ARRIVAL_INTS, epoch);
        __threadfence_system();
        ggml_cuda_ar_signal_set(epoch_mine + bid * ARRIVAL_INTS, (int)((unsigned int)epoch + 1u));
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_src, half>) {
        const bool aligned = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0) &&
                             ((reinterpret_cast<uintptr_t>(src) &  7u) == 0);
        if (aligned && (count % 4 == 0)) {
            const int count4 = count >> 2;
            float4      * __restrict__ dst4 = reinterpret_cast<float4 *>(dst);
            const uint2 * __restrict__ src2 = reinterpret_cast<const uint2 *>(src);
            for (int i = tid; i < count4; i += nt) {
                const float4 dv  = dst4[i];
                const uint2  sv  = src2[i];
                const half2  d01 = __float22half2_rn(make_float2(dv.x, dv.y));
                const half2  d23 = __float22half2_rn(make_float2(dv.z, dv.w));
                half2 s01, s23;
                memcpy(&s01, &sv.x, sizeof(s01));
                memcpy(&s23, &sv.y, sizeof(s23));
                const float2 df01 = __half22float2(d01);
                const float2 df23 = __half22float2(d23);
                const float2 sf01 = __half22float2(s01);
                const float2 sf23 = __half22float2(s23);
                dst4[i] = make_float4(df01.x + sf01.x, df01.y + sf01.y, df23.x + sf23.x, df23.y + sf23.y);
            }
            return;
        }
    }
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Maximum wire bytes per slot in the dedicated CUDA-graph capture ring.
static constexpr size_t GGML_CUDA_AR_CAPTURE_MAX_BYTES = 65536; // 64 KB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    bool     copy_p2p;       // GGML_CUDA_AR_COPY_P2P=1: the copy-engine path reads the peer's contribution with a
                             // single peer DMA into dev_tmp (one pass over PCIe) instead of D2H + H2D (needs p2p)
    bool     use_f16_wire;   // true when fast_bf16_hardware_available(cc) is false (e.g. Pascal sm_60)
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // Peer-memory transport (GGML_CUDA_AR_P2P=1, both devices able to access each other): device
    // staging and arrival rings live in each GPU's own memory; the peer writes into them directly.
    bool   p2p;
    char * dev_buf[GGML_CUDA_MAX_DEVICES];      // POOL_SIZE * buf_bytes, on device i, written by the peer
    int *  dev_arrival[GGML_CUDA_MAX_DEVICES];  // (slot, rank) token ring on device i, written by the peer

    // Window mode (peer-memory transport only): its own staging and token ring, the epoch of each device, and the
    // number of reductions issued in the open window.
    char *         win_buf[GGML_CUDA_MAX_DEVICES];
    int *          win_arrival[GGML_CUDA_MAX_DEVICES];
    unsigned int * win_epoch[GGML_CUDA_MAX_DEVICES];
    int            win_site;

    // Dedicated capture-safe ring (GGML_CUDA_AR_CAPTURE_SLOTS fixed slots; disjoint from eager pool).
    bool                      cap_ready;
    size_t                    cap_buf_bytes;
    int                       cap_n_blocks;
    ggml_cuda_ar_host_mapping host_cap_buf[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_host_mapping host_cap_arrival;
    ggml_cuda_ar_host_mapping host_cap_done;
    char *                    dev_cap_buf[GGML_CUDA_MAX_DEVICES];
    int *                     dev_cap_arrival[GGML_CUDA_MAX_DEVICES];
    int *                     dev_cap_done[GGML_CUDA_MAX_DEVICES];
    int *                     dev_cap_epoch[GGML_CUDA_MAX_DEVICES];
};

// Token block for (slot, rank) inside device `owner`'s arrival ring.
static int * ggml_cuda_ar_dev_arrival_ptr(const ggml_cuda_ar_pipeline * p, int owner, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(reinterpret_cast<char *>(p->dev_arrival[owner]) + offset);
}

static int * ggml_cuda_ar_cap_dev_flag_ptr(int * base, int n_devices, int slot, int rank) {
    const size_t offset = ((size_t)slot * n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(reinterpret_cast<char *>(base) + offset);
}

static int * ggml_cuda_ar_cap_host_flag_ptr(const ggml_cuda_ar_host_mapping & m, int n_devices, int slot, int rank) {
    const size_t offset = ((size_t)slot * n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(m.dev + offset);
}

static int * ggml_cuda_ar_cap_epoch_ptr(int * base, int slot) {
    const size_t offset = (size_t)slot * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(reinterpret_cast<char *>(base) + offset);
}

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // Pascal (sm_60) supports system-scope volatile polling and __threadfence_system();
    // older architectures without FP16 / Pascal memory model fall back.
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_PASCAL) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_PASCAL, devices[i], cc);
            return nullptr;
        }
    }

    const int cc0 = ggml_cuda_info().devices[devices[0]].cc;
    const int cc1 = ggml_cuda_info().devices[devices[1]].cc;
    const bool is_sm60 = GGML_CUDA_CC_IS_NVIDIA(cc0) && cc0 >= GGML_CUDA_CC_PASCAL && cc0 < GGML_CUDA_CC_DP4A &&
                         GGML_CUDA_CC_IS_NVIDIA(cc1) && cc1 >= GGML_CUDA_CC_PASCAL && cc1 < GGML_CUDA_CC_DP4A;

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    p->copy_p2p         = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_P2P", 0) != 0;
    p->copy_p2p         = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_P2P", is_sm60 ? 1 : 0) != 0;
    p->use_f16_wire     = !fast_bf16_hardware_available(cc0) || !fast_bf16_hardware_available(cc1);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    // the smallest tensors stay F32 on the wire: an exchange of values that must arrive exact (the draft chain's
    // (value, index) pairs, 16 bytes); every tensor of a model's graph is larger
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 64);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Peer-memory transport for the chunked kernel: used when peer access works both ways
    // (GGML_CUDA_AR_P2P=0 forces the mapped-host path).
    p->p2p = false;
    if (ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P", 1) != 0) {
        int can01 = 0, can10 = 0;
        cudaDeviceCanAccessPeer(&can01, p->devices[0], p->devices[1]);
        cudaDeviceCanAccessPeer(&can10, p->devices[1], p->devices[0]);
        bool ok = can01 && can10;
        for (size_t i = 0; ok && i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            cudaError_t rc = cudaDeviceEnablePeerAccess(p->devices[1 - i], 0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) {
                rc = cudaSuccess;
                (void) cudaGetLastError();
            }
            ok = rc == cudaSuccess;
        }
        const size_t arrival_bytes_dev =
            (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        for (size_t i = 0; ok && i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            ok = cudaMalloc(reinterpret_cast<void **>(&p->dev_buf[i]), host_buf_total) == cudaSuccess &&
                 cudaMalloc(reinterpret_cast<void **>(&p->dev_arrival[i]), arrival_bytes_dev) == cudaSuccess &&
                 cudaMemset(p->dev_arrival[i], 0, arrival_bytes_dev) == cudaSuccess &&
                 cudaMalloc(reinterpret_cast<void **>(&p->win_buf[i]), host_buf_total) == cudaSuccess &&
                 cudaMemset(p->win_buf[i], 0, host_buf_total) == cudaSuccess && // units carry a token, never 0
                 cudaMalloc(reinterpret_cast<void **>(&p->win_arrival[i]), arrival_bytes_dev) == cudaSuccess &&
                 cudaMemset(p->win_arrival[i], 0, arrival_bytes_dev) == cudaSuccess &&
                 cudaMalloc(reinterpret_cast<void **>(&p->win_epoch[i]), sizeof(unsigned int)) == cudaSuccess &&
                 cudaMemset(p->win_epoch[i], 0, sizeof(unsigned int)) == cudaSuccess;
        }
        if (ok) {
            p->p2p = true;
            GGML_LOG_INFO("%s: AllReduce chunked kernel uses peer memory (P2P push)%s\n", __func__,
                          p->copy_p2p ? ", the copy-engine path reads the peer directly (GGML_CUDA_AR_COPY_P2P)" : "");
        } else {
            (void) cudaGetLastError();
            GGML_LOG_INFO("%s: peer access unavailable; AllReduce chunked kernel uses mapped host memory\n", __func__);
        }
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Capture-safe ring for single-graph local TP=2 execution (best-effort; never fails init).
    {
        p->cap_ready     = false;
        p->cap_buf_bytes = GGML_CUDA_AR_CAPTURE_MAX_BYTES;
        p->cap_n_blocks  = ggml_cuda_ar_get_small_blocks();
        const size_t cap_buf_total   = (size_t) GGML_CUDA_AR_CAPTURE_SLOTS * p->cap_buf_bytes;
        const size_t cap_flag_bytes  = (size_t) GGML_CUDA_AR_CAPTURE_SLOTS * n_devices *
                                       GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        const size_t cap_epoch_bytes = (size_t) GGML_CUDA_AR_CAPTURE_SLOTS *
                                       GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        std::vector<int> epoch_init(cap_epoch_bytes / sizeof(int), 0);
        constexpr int ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
        for (int s = 0; s < GGML_CUDA_AR_CAPTURE_SLOTS; ++s) {
            for (int b = 0; b < GGML_CUDA_AR_KERNEL_BLOCKS; ++b) {
                epoch_init[((size_t)s * GGML_CUDA_AR_KERNEL_BLOCKS + b) * ARRIVAL_INTS] = 1;
            }
        }
        bool cap_ok = true;
        for (size_t i = 0; cap_ok && i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            cap_ok = cudaMalloc(reinterpret_cast<void **>(&p->dev_cap_epoch[i]), cap_epoch_bytes) == cudaSuccess &&
                     cudaMemcpy(p->dev_cap_epoch[i], epoch_init.data(), cap_epoch_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (p->p2p) {
            for (size_t i = 0; cap_ok && i < n_devices; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                cap_ok = cudaMalloc(reinterpret_cast<void **>(&p->dev_cap_buf[i]), cap_buf_total) == cudaSuccess &&
                         cudaMalloc(reinterpret_cast<void **>(&p->dev_cap_arrival[i]), cap_flag_bytes) == cudaSuccess &&
                         cudaMalloc(reinterpret_cast<void **>(&p->dev_cap_done[i]), cap_flag_bytes) == cudaSuccess &&
                         cudaMemset(p->dev_cap_arrival[i], 0, cap_flag_bytes) == cudaSuccess &&
                         cudaMemset(p->dev_cap_done[i], 0, cap_flag_bytes) == cudaSuccess;
            }
        } else {
            ggml_cuda_set_device(p->devices[0]);
            cap_ok = cap_ok &&
                     p->host_cap_arrival.alloc(cap_flag_bytes) == cudaSuccess &&
                     p->host_cap_done.alloc(cap_flag_bytes) == cudaSuccess &&
                     cudaMemset(p->host_cap_arrival.dev, 0, cap_flag_bytes) == cudaSuccess &&
                     cudaMemset(p->host_cap_done.dev, 0, cap_flag_bytes) == cudaSuccess;
            for (size_t i = 0; cap_ok && i < n_devices; ++i) {
                cap_ok = p->host_cap_buf[i].alloc(cap_buf_total) == cudaSuccess;
            }
        }
        if (cap_ok) {
            p->cap_ready = true;
        } else {
            (void) cudaGetLastError();
            for (size_t i = 0; i < n_devices; ++i) {
                p->host_cap_buf[i].free();
                ggml_cuda_set_device(p->devices[i]);
                if (p->dev_cap_buf[i])     { cudaFree(p->dev_cap_buf[i]);     p->dev_cap_buf[i]     = nullptr; }
                if (p->dev_cap_arrival[i]) { cudaFree(p->dev_cap_arrival[i]); p->dev_cap_arrival[i] = nullptr; }
                if (p->dev_cap_done[i])    { cudaFree(p->dev_cap_done[i]);    p->dev_cap_done[i]    = nullptr; }
                if (p->dev_cap_epoch[i])   { cudaFree(p->dev_cap_epoch[i]);   p->dev_cap_epoch[i]   = nullptr; }
            }
            p->host_cap_arrival.free();
            p->host_cap_done.free();
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: capture-safe AllReduce ring init failed; local TP=2 single-graph disabled\n", __func__);
        }
    }

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU, "
                  "wire=%s, p2p=%d, copy_p2p=%d, cap_ring=%d\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20,
                  p->bf16_threshold == 0 ? "F32" : (p->use_f16_wire ? "F16" : "BF16"),
                  p->p2p ? 1 : 0, (p->p2p && p->copy_p2p) ? 1 : 0, p->cap_ready ? 1 : 0);

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_buf[i] || p->dev_arrival[i] || p->win_buf[i] || p->win_arrival[i] || p->win_epoch[i]) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->dev_buf[i])     { cudaFree(p->dev_buf[i]); }
            if (p->dev_arrival[i]) { cudaFree(p->dev_arrival[i]); }
            if (p->win_buf[i])     { cudaFree(p->win_buf[i]); }
            if (p->win_arrival[i]) { cudaFree(p->win_arrival[i]); }
            if (p->win_epoch[i])   { cudaFree(p->win_epoch[i]); }
        }
        if (p->dev_buf[i] || p->dev_arrival[i]) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->dev_buf[i])     { CUDA_CHECK(cudaFree(p->dev_buf[i])); }
            if (p->dev_arrival[i]) { CUDA_CHECK(cudaFree(p->dev_arrival[i])); }
        }
        p->host_cap_buf[i].free();
        if (p->dev_cap_buf[i] || p->dev_cap_arrival[i] || p->dev_cap_done[i] || p->dev_cap_epoch[i]) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->dev_cap_buf[i])     { CUDA_CHECK(cudaFree(p->dev_cap_buf[i])); }
            if (p->dev_cap_arrival[i]) { CUDA_CHECK(cudaFree(p->dev_cap_arrival[i])); }
            if (p->dev_cap_done[i])    { CUDA_CHECK(cudaFree(p->dev_cap_done[i])); }
            if (p->dev_cap_epoch[i])   { CUDA_CHECK(cudaFree(p->dev_cap_epoch[i])); }
        }
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->host_cap_arrival.free();
    p->host_cap_done.free();
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    if (p->p2p && p->copy_p2p) {
        // WP12: one pass over PCIe. Stage 1: each device's contribution is ready on its AR stream (the inactive
        // shard zeroed), recorded as cpy[0]. Stage 2: each device DMAs the peer's contribution into its own dev_tmp
        // (cudaMemcpyPeerAsync on its AR stream: the two copies run in opposite directions at once), records
        // host_large_read_done ("I am done reading the peer's source") and hands over to its compute stream, whose
        // add kernel waits for the peer's read of OUR source as well (the add writes dst = src in place).
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
            ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
            if (!compute[i]) {
                CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
            }
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
        }
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            if (p->dev_tmp_kernel_done_valid) {
                CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
            }
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[0]));
            CUDA_CHECK(cudaMemcpyPeerAsync(p->dev_tmp[i], p->devices[i], src_buf[peer], p->devices[peer], nbytes, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        }
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->host_large_read_done[peer]));
            const int block_size = 256;
            int n_blocks = (int) ((ne + block_size - 1) / block_size);
            if (n_blocks > 1024) {
                n_blocks = 1024;
            }
            ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
                dst_buf[i], reinterpret_cast<const T_src *>(p->dev_tmp[i]), (int) ne);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
        }
        p->host_large_read_done_valid = true;
        p->dev_tmp_kernel_done_valid  = true;
        return true;
    }

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

static bool ggml_cuda_ar_force_f32_wire(const ggml_tensor * t) {
    return t != nullptr &&
           ((t->op == GGML_OP_MUL_MAT && ggml_prec_get_acc(t) == GGML_PREC_F32) ||
            strncmp(t->name, "dflash2_gather_pairs", 20) == 0);
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // 16-bit wire round-trip: F32 inputs >= bf16_threshold are converted to
    // BF16 (when fast BF16 hardware is available) or F16 (on Pascal sm_60),
    // halving on-wire bytes.  The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool force_f32 = ggml_cuda_ar_force_f32_wire(tensors[0]);
    const bool use_16bit =
        !force_f32 &&
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;
    const bool use_f16  = use_16bit && p->use_f16_wire;
    const bool use_bf16 = use_16bit && !p->use_f16_wire;

    const ggml_type kernel_type = use_f16 ? GGML_TYPE_F16 : (use_bf16 ? GGML_TYPE_BF16 : input_type);
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // 16-bit inactive-shard zeroing: when use_16bit is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_16bit) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> F16/BF16 into a temp buffer ONLY for the copy_engine +
    // use_16bit path; the chunked kernel path converts inline on wire writes.
    ggml_cuda_pool_alloc<half>        f16_tmp[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_f16) {
        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            f16_tmp[i].pool = &cuda_ctx->pool();
            f16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_fp16(tensors[i]->data, f16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(f16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = f16_tmp[i].get();
        }
    } else if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front 16-bit conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_16bit ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_16bit
        // is on, the wire type is F16/BF16 and the accumulator is F32; the
        // combined add kernel rounds dst through the wire type for bit-equivalence
        // and writes F32 directly.  Otherwise src == dst (same native type).
        if (use_f16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_F16);
            half  * src[GGML_CUDA_MAX_DEVICES] = {};
            float * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<half *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<half, float>(
                p, backends, src, dst, inner_compute, ne);
        } else if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the 16-bit wire path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_16bit) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

                char * wire_mine  = p->p2p ? p->dev_buf[peer] + (size_t) slot * p->buf_bytes   // lands in the peer's memory
                                           : reinterpret_cast<char *>(p->host_buf[i].dev) + (size_t) slot * p->buf_bytes;
                char * wire_other = p->p2p ? p->dev_buf[i]    + (size_t) slot * p->buf_bytes   // the peer wrote it here
                                           : reinterpret_cast<char *>(p->host_buf[peer].dev) + (size_t) slot * p->buf_bytes;
                int * arr_mine  = p->p2p ? ggml_cuda_ar_dev_arrival_ptr(p, peer, slot, i)     // our token, in the peer's ring
                                         : ggml_cuda_ar_arrival_ptr(p, slot, i);
                int * arr_other = p->p2p ? ggml_cuda_ar_dev_arrival_ptr(p, i, slot, peer)     // the peer's token, in our ring
                                         : ggml_cuda_ar_arrival_ptr(p, slot, peer);

                const int small_blocks = ggml_cuda_ar_get_small_blocks();
                const size_t chunk_wire_bytes = chunk_elems * type_size;
                int n_blocks = GGML_CUDA_AR_KERNEL_BLOCKS;
                if (p->p2p) {
                    if (chunk_wire_bytes <= 32768) {
                        n_blocks = small_blocks;
                    } else if (chunk_wire_bytes <= 65536) {
                        n_blocks = std::min(GGML_CUDA_AR_KERNEL_BLOCKS, std::max(4, small_blocks));
                    }
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(n_blocks), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(wire_mine), \
                    reinterpret_cast<const T_wire *>(wire_other), \
                    static_cast<int>(chunk_elems), \
                    arr_mine, \
                    arr_other, \
                    token, \
                    nullptr)

                if (use_f16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, half);
                } else if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

// ---------------------------------------------------------------------------
// Window mode
// ---------------------------------------------------------------------------

bool ggml_cuda_ar_window_supported(const ggml_cuda_ar_pipeline * p, const size_t max_bytes) {
    // one launch of the chunked kernel per reduction, whatever the wire type
    return p != nullptr && p->n_devices == 2 && p->p2p && max_bytes <= p->buf_bytes;
}

void ggml_cuda_ar_window_begin(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends) {
    GGML_ASSERT(p != nullptr && p->p2p);
    p->win_site = 0;
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        unsigned long long * dbg = cuda_ctx->fn_dbg_get();
        ggml_cuda_ar_window_tick<<<1, 1, 0, cuda_ctx->stream()>>>(p->win_epoch[i], dbg, dbg != nullptr ? cuda_ctx->fn_probe : nullptr);
        CUDA_CHECK(cudaGetLastError());
    }
}

static_assert(GGML_CUDA_AR_KERNEL_BLOCKS == GGML_CUDA_AR_WINDOW_BLOCKS, "window blocks");
static_assert(GGML_CUDA_AR_ARRIVAL_STRIDE == GGML_CUDA_AR_WINDOW_ARRIVAL_INTS*sizeof(int), "window arrival stride");

void ggml_cuda_ar_window_next(ggml_cuda_ar_pipeline * p, ggml_cuda_ar_window_io * io) {
    GGML_ASSERT(p != nullptr && p->p2p);
    const int n    = p->n_devices;
    const int site = p->win_site++;
    GGML_ASSERT(site < (int) GGML_CUDA_AR_WINDOW_MAX_SITES);
    // consecutive reductions alternate between the two slots: a device can only be one reduction ahead of its peer
    const int slot = site % GGML_CUDA_AR_POOL_SIZE;

    const size_t ring_offset = (size_t) GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    for (int i = 0; i < n; ++i) {
        const int peer = 1 - i;
        io[i].wire_mine  = p->win_buf[peer] + (size_t) slot * p->buf_bytes; // lands in the peer's memory
        io[i].wire_other = p->win_buf[i]    + (size_t) slot * p->buf_bytes; // the peer wrote it here
        io[i].wire_bytes = p->buf_bytes;
        // the token of (slot, rank): ours in the peer's ring, the peer's in our ring
        io[i].arrival_mine  = reinterpret_cast<int *>(reinterpret_cast<char *>(p->win_arrival[peer]) + ((size_t) slot * n + i)    * ring_offset);
        io[i].arrival_other = reinterpret_cast<int *>(reinterpret_cast<char *>(p->win_arrival[i])    + ((size_t) slot * n + peer) * ring_offset);
        io[i].epoch = p->win_epoch[i];
        io[i].site  = site;
    }
}

// The plain reduction of a window with the flag-in-data exchange (allreduce.cuh): F32 data in units of four values.
// Every thread publishes all of its units before it polls any, so that no thread waits for a unit the peer's thread
// still has to publish. The result is formed of the two 24-bit values like the exchange of fn_ar_hc.
static __global__ void ggml_cuda_ar_fid_kernel(
        float * __restrict__ data, uint4 * __restrict__ wire_mine, const uint4 * __restrict__ wire_other,
        const int n4, const unsigned int * epoch, const int site) {
    const int token  = ggml_cuda_ar_window_token(epoch, site);
    const int stride = gridDim.x * blockDim.x;
    const int i0     = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = i0; i < n4; i += stride) {
        const float4 v = *(const float4 *) (data + 4*i);
        wire_mine[i] = ggml_cuda_ar_pack(ggml_cuda_ar_f24(v.x), ggml_cuda_ar_f24(v.y), ggml_cuda_ar_f24(v.z), ggml_cuda_ar_f24(v.w), token);
    }
    for (int i = i0; i < n4; i += stride) {
        // volatile: __ldcv() and inline PTX loads are loop-invariant for the compiler, which then drops the loop
        const volatile unsigned int * q = (const volatile unsigned int *) (wire_other + i);
        while ((int) q[3] != token) {
        }
        const float4 o = ggml_cuda_ar_unpack(make_uint4(q[0], q[1], q[2], 0));
        const float4 v = *(const float4 *) (data + 4*i);
        *(float4 *) (data + 4*i) = make_float4(
            __fadd_rn(ggml_cuda_ar_f24_value(ggml_cuda_ar_f24(v.x)), o.x), __fadd_rn(ggml_cuda_ar_f24_value(ggml_cuda_ar_f24(v.y)), o.y),
            __fadd_rn(ggml_cuda_ar_f24_value(ggml_cuda_ar_f24(v.z)), o.z), __fadd_rn(ggml_cuda_ar_f24_value(ggml_cuda_ar_f24(v.w)), o.w));
    }
}

bool ggml_cuda_ar_window_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr && p->p2p);
    const int n = p->n_devices;

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t input_nbytes = ggml_nbytes(tensors[0]);
    GGML_ASSERT(input_nbytes <= p->buf_bytes);

    // the wire type of ggml_cuda_ar_allreduce
    const bool force_f32 = ggml_cuda_ar_force_f32_wire(tensors[0]);
    const bool use_bf16 = !force_f32 && input_type == GGML_TYPE_F32 && p->bf16_threshold > 0 && input_nbytes >= p->bf16_threshold;
    // F32 in units of four: the flag-in-data exchange, no fences (GGML_CUDA_AR_FID=0 for the token ring)
    static const bool fid_on = getenv("GGML_CUDA_AR_FID") == nullptr || atoi(getenv("GGML_CUDA_AR_FID")) != 0;
    const bool use_fid = !force_f32 && fid_on && input_type == GGML_TYPE_F32 && ne % 4 == 0 && n == 2;

    ggml_cuda_ar_window_io io[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_window_next(p, io);

    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        ggml_cuda_flush_ar_wred(*cuda_ctx);
        cudaStream_t stream = cuda_ctx->stream();

        char * data = static_cast<char *>(tensors[i]->data);

        // inactive shards contribute zeros
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(data, 0, input_nbytes, stream));
        }

        char *       wire_mine  = io[i].wire_mine;
        const char * wire_other = io[i].wire_other;
        int *        arr_mine   = io[i].arrival_mine;
        int *        arr_other  = const_cast<int *>(io[i].arrival_other);
        const int    site       = io[i].site;

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
        ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
            reinterpret_cast<const T_dst *>(data), \
            reinterpret_cast<T_dst *>(data), \
            reinterpret_cast<T_wire *>(wire_mine), \
            reinterpret_cast<const T_wire *>(wire_other), \
            static_cast<int>(ne), \
            arr_mine, \
            arr_other, \
            site, \
            p->win_epoch[i])

        if (use_fid) {
            const int n4 = (int) (ne/4);
            ggml_cuda_ar_fid_kernel<<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
                reinterpret_cast<float *>(data), reinterpret_cast<uint4 *>(wire_mine), reinterpret_cast<const uint4 *>(wire_other),
                n4, p->win_epoch[i], site);
        } else if (use_bf16) {
            LAUNCH_AR_KERNEL(float, nv_bfloat16);
        } else {
            switch (input_type) {
                case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                default: GGML_ASSERT(false);
            }
        }
#undef LAUNCH_AR_KERNEL
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}

bool ggml_cuda_ar_allreduce_add_rms_norm_mul_supported(
        const ggml_cuda_ar_pipeline * p, const int64_t ncols, const int64_t nrows) {
    if (p == nullptr || p->n_devices != 2) {
        return false;
    }
    // one block per row, rows indexed into the per-block arrival ring; up to 8 columns per thread
    if (nrows < 1 || nrows > GGML_CUDA_AR_KERNEL_BLOCKS || ncols < 1 || ncols > 8*1024) {
        return false;
    }
    // the epilogue reads the peer's row from one wire slot: BF16 on wire, fits, chunked path
    const size_t input_nbytes = (size_t) ncols * nrows * sizeof(float);
    const size_t wire_nbytes  = (size_t) ncols * nrows * sizeof(nv_bfloat16);
    if (!(p->bf16_threshold > 0 && input_nbytes >= p->bf16_threshold)) {
        return false;
    }
    if (wire_nbytes > p->buf_bytes || (p->copy_threshold > 0 && wire_nbytes >= p->copy_threshold)) {
        return false;
    }
    return true;
}

bool ggml_cuda_ar_allreduce_add_rms_norm_mul(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        ggml_tensor           ** residuals,
        ggml_tensor           ** add_outputs,
        ggml_tensor           ** norm_weights,
        ggml_tensor           ** norm_outputs,
        const float              eps) {
    GGML_ASSERT(p != nullptr);
    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const int64_t ncols = tensors[0]->ne[0];
    const int64_t nrows = ggml_nrows(tensors[0]);
    if (!ggml_cuda_ar_allreduce_add_rms_norm_mul_supported(p, ncols, nrows) || tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }
    const size_t input_nbytes = (size_t) ncols * nrows * sizeof(float);

    // inactive shards contribute zeros, as on the plain path
    for (int i = 0; i < n; ++i) {
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, input_nbytes, cuda_ctx->stream()));
        }
    }

    const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
    for (int i = 0; i < n; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        ggml_cuda_flush_ar_wred(*cuda_ctx);
        cudaStream_t stream = cuda_ctx->stream();

        char * wire_mine  = p->p2p ? p->dev_buf[peer] + (size_t) slot * p->buf_bytes
                                   : reinterpret_cast<char *>(p->host_buf[i].dev) + (size_t) slot * p->buf_bytes;
        char * wire_other = p->p2p ? p->dev_buf[i]    + (size_t) slot * p->buf_bytes
                                   : reinterpret_cast<char *>(p->host_buf[peer].dev) + (size_t) slot * p->buf_bytes;
        int * arr_mine  = p->p2p ? ggml_cuda_ar_dev_arrival_ptr(p, peer, slot, i) : ggml_cuda_ar_arrival_ptr(p, slot, i);
        int * arr_other = p->p2p ? ggml_cuda_ar_dev_arrival_ptr(p, i, slot, peer) : ggml_cuda_ar_arrival_ptr(p, slot, peer);

        // The reduced tensor has a single consumer, the fused ADD, so it need not be materialized.
        // The store is kept behind an env toggle for A/B against the unfused path.
        static const bool write_reduced = getenv("GGML_CUDA_AR_FUSED_WRITE_REDUCED") != nullptr &&
            atoi(getenv("GGML_CUDA_AR_FUSED_WRITE_REDUCED")) != 0;
#define LAUNCH_AR_NORM_W(V, W) \
        ggml_cuda_ar_add_rms_norm_mul_kernel<nv_bfloat16, V, W><<<dim3(nrows), dim3(1024), 32*sizeof(float), stream>>>( \
            static_cast<float *>(tensors[i]->data),            \
            static_cast<const float *>(residuals[i]->data),    \
            static_cast<float *>(add_outputs[i]->data),        \
            static_cast<const float *>(norm_weights[i]->data), \
            static_cast<float *>(norm_outputs[i]->data),       \
            reinterpret_cast<nv_bfloat16 *>(wire_mine),        \
            reinterpret_cast<const nv_bfloat16 *>(wire_other), \
            (int) ncols, eps, arr_mine, arr_other, token)
#define LAUNCH_AR_NORM(V) do { if (write_reduced) { LAUNCH_AR_NORM_W(V, true); } else { LAUNCH_AR_NORM_W(V, false); } } while (0)
        switch ((ncols + 1023) / 1024) {
            case 1: LAUNCH_AR_NORM(1); break;
            case 2: LAUNCH_AR_NORM(2); break;
            case 3: LAUNCH_AR_NORM(3); break;
            case 4: LAUNCH_AR_NORM(4); break;
            case 5: LAUNCH_AR_NORM(5); break;
            case 6: LAUNCH_AR_NORM(6); break;
            case 7: LAUNCH_AR_NORM(7); break;
            case 8: LAUNCH_AR_NORM(8); break;
            default: GGML_ABORT("fused AllReduce norm: unsupported width");
        }
#undef LAUNCH_AR_NORM
#undef LAUNCH_AR_NORM_W
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
    }
    return true;
}


size_t ggml_cuda_ar_capture_max_bytes(const ggml_cuda_ar_pipeline * p) {
    if (!p || !p->cap_ready || p->n_devices != 2) {
        return 0;
    }
    return p->cap_buf_bytes;
}

bool ggml_cuda_ar_capture_fp16_wire(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->bf16_threshold > 0 && p->use_f16_wire;
}

bool ggml_cuda_ar_allreduce_capture(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        int                     ar_idx) {
    if (!p || !p->cap_ready || p->n_devices != 2 || ar_idx < 0 || ar_idx >= GGML_CUDA_AR_CAPTURE_SLOTS) {
        return false;
    }

    const ggml_type input_type = tensors[0]->type;
    if (input_type != GGML_TYPE_F32 && input_type != GGML_TYPE_F16 && input_type != GGML_TYPE_BF16) {
        return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true;
    }
    if (ne < 0) {
        return false;
    }

    const size_t input_nbytes    = ggml_nbytes(tensors[0]);
    const size_t input_type_size = ggml_type_size(input_type);
    const bool   force_f32       = ggml_cuda_ar_force_f32_wire(tensors[0]);
    const bool   use_16bit       = !force_f32 && input_type == GGML_TYPE_F32 && p->bf16_threshold > 0 && input_nbytes >= p->bf16_threshold;
    const bool   use_f16         = use_16bit && p->use_f16_wire;
    const bool   use_bf16        = use_16bit && !p->use_f16_wire;

    const ggml_type kernel_type = use_f16 ? GGML_TYPE_F16 : (use_bf16 ? GGML_TYPE_BF16 : input_type);
    const size_t    wire_bytes  = (size_t) ne * ggml_type_size(kernel_type);
    if (wire_bytes > p->cap_buf_bytes) {
        return false;
    }

    const int slot     = ar_idx;
    const int n_blocks = p->cap_n_blocks;
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        cudaStream_t stream = cuda_ctx->stream();

        const bool compute_flag = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
        if (!compute_flag) {
            CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * input_type_size, stream));
        }

        char * wire_mine  = p->p2p ? p->dev_cap_buf[peer] + (size_t) slot * p->cap_buf_bytes
                                   : reinterpret_cast<char *>(p->host_cap_buf[i].dev) + (size_t) slot * p->cap_buf_bytes;
        char * wire_other = p->p2p ? p->dev_cap_buf[i]    + (size_t) slot * p->cap_buf_bytes
                                   : reinterpret_cast<char *>(p->host_cap_buf[peer].dev) + (size_t) slot * p->cap_buf_bytes;
        int * arr_mine    = p->p2p ? ggml_cuda_ar_cap_dev_flag_ptr(p->dev_cap_arrival[peer], 2, slot, i)
                                   : ggml_cuda_ar_cap_host_flag_ptr(p->host_cap_arrival, 2, slot, i);
        int * arr_other   = p->p2p ? ggml_cuda_ar_cap_dev_flag_ptr(p->dev_cap_arrival[i], 2, slot, peer)
                                   : ggml_cuda_ar_cap_host_flag_ptr(p->host_cap_arrival, 2, slot, peer);
        int * done_mine   = p->p2p ? ggml_cuda_ar_cap_dev_flag_ptr(p->dev_cap_done[peer], 2, slot, i)
                                   : ggml_cuda_ar_cap_host_flag_ptr(p->host_cap_done, 2, slot, i);
        int * done_other  = p->p2p ? ggml_cuda_ar_cap_dev_flag_ptr(p->dev_cap_done[i], 2, slot, peer)
                                   : ggml_cuda_ar_cap_host_flag_ptr(p->host_cap_done, 2, slot, peer);
        int * epoch_mine  = ggml_cuda_ar_cap_epoch_ptr(p->dev_cap_epoch[i], slot);

#define LAUNCH_AR_CAP_KERNEL(T_dst, T_wire) \
        ggml_cuda_ar_capture_kernel<T_dst, T_wire><<<dim3(n_blocks), dim3(256), 0, stream>>>( \
            reinterpret_cast<const T_dst *>(tensors[i]->data), \
            reinterpret_cast<T_dst *>(tensors[i]->data), \
            reinterpret_cast<T_wire *>(wire_mine), \
            reinterpret_cast<const T_wire *>(wire_other), \
            static_cast<int>(ne), \
            arr_mine, \
            arr_other, \
            done_mine, \
            done_other, \
            epoch_mine)

        if (use_f16) {
            LAUNCH_AR_CAP_KERNEL(float, half);
        } else if (use_bf16) {
            LAUNCH_AR_CAP_KERNEL(float, nv_bfloat16);
        } else {
            switch (input_type) {
                case GGML_TYPE_F32:  LAUNCH_AR_CAP_KERNEL(float,       float);       break;
                case GGML_TYPE_F16:  LAUNCH_AR_CAP_KERNEL(half,        half);        break;
                case GGML_TYPE_BF16: LAUNCH_AR_CAP_KERNEL(nv_bfloat16, nv_bfloat16); break;
                default: return false;
            }
        }
#undef LAUNCH_AR_CAP_KERNEL
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            GGML_LOG_WARN("%s: capture kernel launch failed on device %d: %s\n",
                          __func__, p->devices[i], cudaGetErrorString(err));
            return false;
        }
    }

    return true;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_window_supported(const ggml_cuda_ar_pipeline *, size_t) {
    return false;
}
void ggml_cuda_ar_window_begin(ggml_cuda_ar_pipeline *, ggml_backend_t *) {
}
bool ggml_cuda_ar_window_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
void ggml_cuda_ar_window_next(ggml_cuda_ar_pipeline *, ggml_cuda_ar_window_io *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_allreduce_add_rms_norm_mul_supported(const ggml_cuda_ar_pipeline *, int64_t, int64_t) {
    return false;
}
bool ggml_cuda_ar_allreduce_add_rms_norm_mul(
        ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, ggml_tensor **, ggml_tensor **,
        ggml_tensor **, ggml_tensor **, float) {
    return false;
}
size_t ggml_cuda_ar_capture_max_bytes(const ggml_cuda_ar_pipeline *) {
    return 0;
}
bool ggml_cuda_ar_capture_fp16_wire(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_allreduce_capture(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, int) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
