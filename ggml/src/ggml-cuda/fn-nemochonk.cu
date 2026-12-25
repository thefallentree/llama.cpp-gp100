#include "fn-nemochonk.cuh"
#include "fn-engine.cuh"
#include "common-arch.cuh"
#include "common-fastdiv.cuh"
#include "convert.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#define FN_QK           32
#define FN_ACT_TPB      256
#define FN_ACT_MAX_COLS 6144
#define FN_SUM_U        4

#define FN_EPI_NONE     0
#define FN_EPI_RELU_SQR 1

// ---------------------------------------------------------------------------------------------------------------
// Env kill-switches

bool ggml_cuda_fn_nm_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN") != nullptr && atoi(getenv("GGML_CUDA_FN")) != 0;
    return enabled;
}

static bool fn_f16_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_F16") == nullptr || atoi(getenv("GGML_CUDA_FN_F16")) != 0;
    return enabled;
}

static bool fn_mixed_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_MIXED") == nullptr || atoi(getenv("GGML_CUDA_FN_MIXED")) != 0;
    return enabled;
}

static bool fn_reorder_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_REORDER") == nullptr || atoi(getenv("GGML_CUDA_FN_REORDER")) != 0;
    return enabled;
}

static bool fn_p5_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_P5") == nullptr || atoi(getenv("GGML_CUDA_FN_P5")) != 0;
    return enabled;
}

static bool fn_p8_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_P8") == nullptr || atoi(getenv("GGML_CUDA_FN_P8")) != 0;
    return enabled;
}

static bool fn_p4_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_P4") == nullptr || atoi(getenv("GGML_CUDA_FN_P4")) != 0;
    return enabled;
}

static bool fn_debug() {
    static const bool on = getenv("GGML_CUDA_FN_DEBUG") != nullptr && atoi(getenv("GGML_CUDA_FN_DEBUG")) != 0;
    return on;
}

bool ggml_cuda_fn_act_producer_fuse_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_ACT_PRODUCER_FUSE") == nullptr ||
                                atoi(getenv("GGML_CUDA_FN_ACT_PRODUCER_FUSE")) != 0;
    return ggml_cuda_fn_nm_enabled() && enabled;
}

static bool fn_is_sm60(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A;
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry tables (GP100 sm_60: 65,536 regs/SM, 48 KiB SMEM/SM, SPILLS=0 guaranteed)
//
// Supported TPR = cols / (16 * S):
//   TPR=16  (G=8, NT=128, 4w, DIRECT_WRED): cols=256  (GDN wo; 0 SMEM, 0 __syncthreads)
//   TPR=32  (G=4, NT=128, 4w, DIRECT_WRED): cols=512  (MQA wo; 0 SMEM, 0 __syncthreads)
//   TPR=40  (G=1, NT=64,  2w, PAD64 WRED):  cols=640  (Rank 0 down_shexp, 5-head MQA wo; NSP=2, 1-op gather)
//   TPR=44  (G=1, NT=64,  2w, PAD64 WRED):  cols=704  (Ranks 1-2 down_shexp; NSP=2, 1-op gather)
//   TPR=48  (G=1, NT=64,  2w, PAD64 WRED):  cols=768  (latent_up, 6-head MQA wo; NSP=2, 1-op gather)
//   TPR=128 (G=1, NT=128, 4w, WRED):        cols=2048 (S=1 dense ffn_down), cols=4096 (S=2 MTP wo / down_shexp)
//   TPR=192 (G=1, NT=192, 6w, WRED):        cols=3072 (ALL GDN/MQA/MoE/lm_head/MTP projections)
//   TPR=384 (G=1, NT=384,12w, WRED):        cols=6144 (MTP eh_proj)
//
// Invariants satisfied for every (T, TPR, Q):
//   1. R % 4 == 0 (R in {4, 8}), so NPG = R*T/2 is always even.
//   2. G * NPG <= NT (NT = 64 for PAD64, else G * TPR).
//   3. BPS * (R * T / 2) * (NSP | 1) * 4 <= 49,152 B (0 B for DIRECT_WRED, <= 2 KiB for all WRED).
//   4. Per-half-tile weight loading (R/2 rows live) + conservative BPS guarantee SPILLS=0 under __launch_bounds__.

//                        T   R16 B16  R32 B32  R40 B40  R44 B44  R48 B48  R128 B128  R192 B192  R384 B384
#define FN_DENSE_TABLE_P8(X)                                                                               \
                        X(1,    4,  6,   4,  6,   8, 10,   8, 10,   8, 10,    8,   6,    8,   4,    4,   2) \
                        X(2,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   6,    4,   4,    4,   2) \
                        X(3,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   5,    4,   4,    4,   1) \
                        X(4,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   5,    4,   3,    4,   1) \
                        X(5,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(6,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(7,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(8,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1)

// P5 (Q5_0): loads R/2 rows per half-tile (R=4 -> 8 weight regs) so T=2..3 hit BPS=4 (768 thr/SM) & T=4 hits BPS=3 (576 thr/SM) at TPR=192.
#define FN_DENSE_TABLE_P5(X)                                                                               \
                        X(1,    4,  6,   4,  6,   8, 10,   8, 10,   8, 10,    8,   5,    8,   3,    4,   2) \
                        X(2,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   6,    4,   4,    4,   1) \
                        X(3,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   5,    4,   4,    4,   1) \
                        X(4,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   5,    4,   3,    4,   1) \
                        X(5,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(6,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(7,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(8,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1)

// P4 (Q4_0): uint2 v[R/2], half d[R/2].
#define FN_DENSE_TABLE_P4(X)                                                                               \
                        X(1,    4,  6,   4,  6,   8, 10,   8, 10,   8, 10,    8,   6,    8,   4,    4,   2) \
                        X(2,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   6,    4,   4,    4,   2) \
                        X(3,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   5,    4,   4,    4,   1) \
                        X(4,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   5,    4,   3,    4,   1) \
                        X(5,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(6,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(7,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(8,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1)

// F16 (Q=16): direct 2x uint4 loads per half-tile (R=4 -> 2 rows/half = 16 regs for weights, 0 decode temps).
#define FN_DENSE_TABLE_F16(X)                                                                              \
                        X(1,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   6,    4,   4,    4,   2) \
                        X(2,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   6,    4,   4,    4,   2) \
                        X(3,    4,  6,   4,  6,   4, 10,   4, 10,   4, 10,    4,   5,    4,   3,    4,   1) \
                        X(4,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   5,    4,   3,    4,   1) \
                        X(5,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(6,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   4,    4,   2,    4,   1) \
                        X(7,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(8,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1)

// RELU_SQR epilogue (tanhf adds ~8-12 regs): conservative BPS guarantees SPILLS=0 across all widths.
#define FN_DENSE_TABLE_RS(X)                                                                               \
                        X(1,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   5,    4,   3,    4,   1) \
                        X(2,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   5,    4,   3,    4,   1) \
                        X(3,    4,  5,   4,  5,   4,  8,   4,  8,   4,  8,    4,   4,    4,   3,    4,   1) \
                        X(4,    4,  4,   4,  4,   4,  8,   4,  8,   4,  8,    4,   4,    4,   3,    4,   1) \
                        X(5,    4,  4,   4,  4,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(6,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(7,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(8,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1)

// Mixed 4-way fallback (Q=9): holds P5/P8/P4/F16 branches -> always R=4 and conservative BPS for SPILLS=0.
#define FN_DENSE_TABLE_MIXED(X)                                                                            \
                        X(1,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(2,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(3,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(4,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(5,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(6,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(7,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1) \
                        X(8,    4,  3,   4,  3,   4,  6,   4,  6,   4,  6,    4,   3,    4,   2,    4,   1)

struct fn_dense_geom {
    int tpr; // threads per row (of one part)
    int s;   // parts of a row (1, or 2 for cols=4096)
    int g;   // row groups per block
    int r;   // rows per group per tile
    int bps; // blocks per SM
};

static bool fn_dense_geometry(const int64_t cols, fn_dense_geom * gm = nullptr, const int nt = 1,
                              const int q = 8, const int epi = FN_EPI_NONE) {
    const int s   = (cols == 4096) ? 2 : 1;
    const int tpr = (int) (cols / (16 * s));
    if (cols <= 0 || cols % (16 * s) != 0 ||
        (tpr != 16 && tpr != 32 && tpr != 40 && tpr != 44 && tpr != 48 && tpr != 128 && tpr != 192 && tpr != 384)) {
        return false;
    }
    if (gm != nullptr) {
        gm->tpr = tpr;
        gm->s   = s;
        gm->g   = (tpr == 16) ? 8 : (tpr == 32) ? 4 : 1;
        if (q == 58 || q == 56) {
            if (tpr != 192 || s != 1 || nt < 1 || nt > FN_MAX_T) {
                return false;
            }
            gm->r   = 4;
            gm->bps = (nt <= 4) ? 3 : 2;
            return true;
        }
#define FN_ROW(N, R16, B16, R32, B32, R40, B40, R44, B44, R48, B48, R128, B128, R192, B192, R384, B384) \
        case N:                                                                                         \
            gm->r   = tpr == 16 ? R16 : tpr == 32 ? R32 : tpr == 40 ? R40 : tpr == 44 ? R44 :           \
                      tpr == 48 ? R48 : tpr == 128 ? R128 : tpr == 192 ? R192 : R384;                   \
            gm->bps = tpr == 16 ? B16 : tpr == 32 ? B32 : tpr == 40 ? B40 : tpr == 44 ? B44 :           \
                      tpr == 48 ? B48 : tpr == 128 ? B128 : tpr == 192 ? B192 : B384;                   \
            break;
        if (q == 9) {
            switch (nt) {
                FN_DENSE_TABLE_MIXED(FN_ROW)
                default: return false;
            }
        } else if (epi == FN_EPI_RELU_SQR) {
            switch (nt) {
                FN_DENSE_TABLE_RS(FN_ROW)
                default: return false;
            }
        } else if (q == 5) {
            switch (nt) {
                FN_DENSE_TABLE_P5(FN_ROW)
                default: return false;
            }
        } else if (q == 16) {
            switch (nt) {
                FN_DENSE_TABLE_F16(FN_ROW)
                default: return false;
            }
        } else if (q == 4) {
            switch (nt) {
                FN_DENSE_TABLE_P4(FN_ROW)
                default: return false;
            }
        } else {
            switch (nt) {
                FN_DENSE_TABLE_P8(FN_ROW)
                default: return false;
            }
        }
#undef FN_ROW
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Planar weight registry

struct fn_plane_entry {
    ggml_cuda_fn_nm_plane plane;
    int                device = 0;
};

static std::mutex                                       g_fn_mutex;
static std::unordered_map<const void *, fn_plane_entry> g_fn_planes;
static std::atomic<int>                                 g_fn_n_planes { 0 };

bool ggml_cuda_fn_nm_planar(const ggml_tensor * t, ggml_cuda_fn_nm_plane * plane) {
    if (t == nullptr || t->data == nullptr || g_fn_n_planes.load(std::memory_order_relaxed) == 0 ||
        (t->type != GGML_TYPE_Q5_0 && t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q4_0)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fn_mutex);
    const auto it = g_fn_planes.find(t->data);
    if (it == g_fn_planes.end()) {
        return false;
    }
    if (plane != nullptr) {
        *plane = it->second.plane;
    }
    return true;
}

void ggml_cuda_fn_nm_planes_release(const void * base, const size_t size) {
    if (base == nullptr || size == 0 || g_fn_n_planes.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_fn_mutex);
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!have_prev) {
        (void) cudaGetLastError();
    }
    bool changed_dev = false;
    for (auto it = g_fn_planes.begin(); it != g_fn_planes.end(); ) {
        const char * p = (const char *) it->first;
        if (p >= (const char *) base && p < (const char *) base + size) {
            if (it->second.plane.rowscale != nullptr) {
                ggml_cuda_set_device(it->second.device);
                changed_dev = true;
                cudaFree(it->second.plane.rowscale);
            }
            it = g_fn_planes.erase(it);
        } else {
            ++it;
        }
    }
    g_fn_n_planes.store((int) g_fn_planes.size(), std::memory_order_relaxed);
    if (changed_dev && have_prev && prev_dev >= 0) {
        cudaSetDevice(prev_dev);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// In-place repack kernels (P5 / P8 / P4)

// Extract raw fp16 block scale (at byte 0 of every Q8_0 / Q4_0 / Q5_0 block of bs bytes).
static __global__ void fn_block_scales(const char * __restrict__ src, const int64_t nblk, const int bs, half * __restrict__ d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nblk) {
        d[i] = *(const half *) (src + i * bs);
    }
}

// Largest |d| per row; one warp per row.
static __global__ void fn_rowmax_scales(const half * __restrict__ d, const int nb, float * __restrict__ rowscale) {
    const half * row = d + (size_t) blockIdx.x * nb;
    float m = 0.0f;
    for (int b = threadIdx.x; b < nb; b += WARP_SIZE) {
        m = fmaxf(m, fabsf(__half2float(row[b])));
    }
#pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if (threadIdx.x == 0) {
        rowscale[blockIdx.x] = m;
    }
}

// Relative fp16 block scales: d[blk] / rowscale[row].
static __global__ void fn_repack_scales(const half * __restrict__ d, const int nb, const int64_t nblk,
                                        const float * __restrict__ rowscale, half * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblk) {
        return;
    }
    const float rs = rowscale[i / nb];
    dst[i] = __float2half(rs > 0.0f ? __half2float(d[i]) / rs : 0.0f);
}

// P8 (Q8_0): 32 biased bytes per block -> code plane.
static __global__ void fn_p8_repack(const char * __restrict__ src, const int64_t n, char * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint16_t * q   = (const uint16_t *) (src + i * (FN_QK + 2) + 2);
    uint32_t *       out = (uint32_t *) (dst + i * FN_QK);
#pragma unroll
    for (int k = 0; k < FN_QK / 4; ++k) {
        out[k] = ((uint32_t) q[2 * k] | ((uint32_t) q[2 * k + 1] << 16)) ^ 0x80808080u;
    }
}

// P4 (Q4_0): 32 nibbles per block -> 16 B code plane (word byte b holds col b low and col b+4 high).
static __global__ void fn_p4_repack(const char * __restrict__ src, const int64_t n, char * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint8_t * qs = (const uint8_t *) (src + i * (FN_QK / 2 + 2) + 2);
    uint8_t q[FN_QK];
#pragma unroll
    for (int j = 0; j < FN_QK / 2; ++j) {
        q[j]             = qs[j] & 0x0fu;
        q[j + FN_QK / 2] = qs[j] >> 4;
    }
    uint32_t * out = (uint32_t *) (dst + i * (FN_QK / 2));
#pragma unroll
    for (int w = 0; w < FN_QK / 8; ++w) {
        const uint8_t * c = q + 8 * w;
        out[w] = (uint32_t) (c[0] | (c[4] << 4)) |
                 ((uint32_t) (c[1] | (c[5] << 4)) << 8) |
                 ((uint32_t) (c[2] | (c[6] << 4)) << 16) |
                 ((uint32_t) (c[3] | (c[7] << 4)) << 24);
    }
}

// P5 (Q5_0, 22 B/blk): one thread per 32-weight block.
// Splits each block into two 16-col groups (h = 0: weights 0..15, h = 1: weights 16..31):
//   dst_ql[2*i + h]: uint2, half2-interleaved low nibbles (pair p=0..3 in .x, p=4..7 in .y;
//                    weight 2p in [4*(p&3)..+3], weight 2p+1 in [16+4*(p&3)..+3])
//   dst_qh[2*i + h]: uint16_t, bit p = high bit of weight 2p, bit 8+p = high bit of weight 2p+1
//   dst_d[i]:        raw fp16 block scale
static __global__ void __launch_bounds__(256)
fn_p5_repack_chunk(const char * __restrict__ src, const int64_t n,
                   uint2 * __restrict__ dst_ql, uint16_t * __restrict__ dst_qh, half * __restrict__ dst_d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint8_t * blk = (const uint8_t *) src + i * 22;
    dst_d[i] = *(const half *) blk;

    // block_q5_0 is 2-byte aligned, so load qh byte-safely
    const uint32_t qh_raw = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) |
                            ((uint32_t) blk[4] << 16) | ((uint32_t) blk[5] << 24);
    const uint8_t * qs = blk + 6;

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t ql_x = 0, ql_y = 0;
        uint32_t qh_w = 0;
        const uint32_t qh_half = (h == 0) ? (qh_raw & 0xffffu) : (qh_raw >> 16);
        const int      ql_sh   = h * 4;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t l0  = (qs[2 * p + 0] >> ql_sh) & 0x0fu;
            const uint32_t l1  = (qs[2 * p + 1] >> ql_sh) & 0x0fu;
            const uint32_t hb0 = (qh_half >> (2 * p + 0)) & 1u;
            const uint32_t hb1 = (qh_half >> (2 * p + 1)) & 1u;
            const uint32_t lw  = l0 | (l1 << 16);
            if (p < 4) {
                ql_x |= lw << (4 * p);
            } else {
                ql_y |= lw << (4 * (p - 4));
            }
            qh_w |= (hb0 << p) | (hb1 << (8 + p));
        }
        dst_ql[2 * i + h] = make_uint2(ql_x, ql_y);
        dst_qh[2 * i + h] = (uint16_t) qh_w;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Eligibility & planes optimization

static bool fn_all_consumers_mul_mat_src0(const ggml_cgraph * cgraph, const ggml_tensor * w) {
    const char * wb = (const char *) w->data;
    const char * we = wb + ggml_nbytes(w);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * nd = cgraph->nodes[i];
        if (nd == nullptr) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = nd->src[j];
            if (s == nullptr || s->data == nullptr) {
                continue;
            }
            const char * sb = (const char *) s->data;
            const bool overlaps = (sb >= wb && sb < we) || s->view_src == w;
            if (!overlaps) {
                continue;
            }
            if (!(nd->op == GGML_OP_MUL_MAT && j == 0 && s->data == w->data &&
                  s->type == w->type && s->ne[0] == w->ne[0] && s->ne[1] == w->ne[1] &&
                  s->ne[2] == 1 && s->ne[3] == 1)) {
                return false;
            }
        }
    }
    return true;
}

static bool fn_planar_eligible(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    if (w == nullptr) {
        return false;
    }
    if (ggml_cuda_fn_planar(w)) {
        return false;
    }
    const bool type_ok = (w->type == GGML_TYPE_Q5_0 && fn_p5_enabled()) ||
                         (w->type == GGML_TYPE_Q8_0 && fn_p8_enabled()) ||
                         (w->type == GGML_TYPE_Q4_0 && fn_p4_enabled());
    if (!type_ok || w->data == nullptr || w->buffer == nullptr || w->view_src != nullptr ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
        !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    // Never repack token embeddings even if a partial graph only references them via MUL_MAT.
    if (strstr(w->name, "token_embd") != nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fn_is_sm60(cc)) {
        return false;
    }
    if ((((uintptr_t) w->data) & 15u) != 0) {
        return false;
    }
    const int64_t cols = w->ne[0];
    const int64_t rows = w->ne[1];
    if (cols % FN_QK != 0 || !fn_dense_geometry(cols) || rows < 1 || rows > INT_MAX ||
        rows * cols >= ((int64_t) 1 << 31)) {
        return false;
    }
    return true;
}

static void fn_act_prealloc(ggml_backend_cuda_context & ctx) {
    if (ctx.fn_act_prealloc_n >= FN_ACT_MAX_COLS) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fn_is_sm60(cc)) {
        return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    ggml_cuda_set_device(ctx.device);
    const size_t need = (size_t) FN_MAX_T * FN_ACT_MAX_COLS * sizeof(half) + FN_MAX_T * sizeof(float);
    bool all_ok = true;
    for (auto & s : ctx.fn_act) {
        if (s.cap >= need && s.mem != nullptr) {
            continue;
        }
        char * mem = nullptr;
        if (cudaMalloc((void **) &mem, need) != cudaSuccess) {
            (void) cudaGetLastError();
            all_ok = false;
            break;
        }
        if (s.mem != nullptr) {
            ctx.retire_cache_mem(s.mem, s.cap);
        }
        s.mem = mem;
        s.cap = need;
    }
    if (all_ok) {
        ctx.fn_act_prealloc_n = FN_ACT_MAX_COLS;
    }
}

// Defined in mm.cu (prewarms pinned small Q8_0 -> F16 weight cache before CUDA graph capture).
void ggml_cuda_q8_0_small_f16_cache_prewarm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

void ggml_cuda_fn_nm_planes_optimize(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    if (cgraph == nullptr) {
        return;
    }
    ggml_cuda_q8_0_small_f16_cache_prewarm(ctx, cgraph);
    if (!ggml_cuda_fn_nm_enabled()) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fn_is_sm60(cc)) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }

    // Pre-allocate all 8 fn_act slots before any CUDA graph capture begins.
    fn_act_prealloc(ctx);

    bool synced = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!fn_planar_eligible(ctx, node)) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        {
            std::lock_guard<std::mutex> lock(g_fn_mutex);
            if (g_fn_planes.count(w->data) != 0) {
                continue;
            }
        }
        if (!fn_all_consumers_mul_mat_src0(cgraph, w)) {
            continue;
        }
        if (!synced) {
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            synced = true;
        }

        const int64_t rows = w->ne[1];
        const int     nb   = (int) (w->ne[0] / FN_QK);
        const int64_t nblk = rows * nb;
        const size_t  nbytes = ggml_nbytes(w);

        if (w->type == GGML_TYPE_Q5_0) {
            GGML_ASSERT(nbytes == (size_t) nblk * 22);
            const int64_t chunk = std::min<int64_t>(nblk, 1 << 18);

            fn_plane_entry e;
            e.device     = ctx.device;
            e.plane.kind = GGML_CUDA_FN_PLANE_P5;

            char *     tmp    = nullptr;
            uint16_t * qh_tmp = nullptr;
            half *     d_tmp  = nullptr;
            if (cudaMalloc((void **) &e.plane.rowscale, (size_t) rows * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void **) &qh_tmp, (size_t) nblk * 4) != cudaSuccess ||
                cudaMalloc((void **) &d_tmp,  (size_t) nblk * sizeof(half)) != cudaSuccess ||
                cudaMalloc((void **) &tmp,    (size_t) chunk * 22) != cudaSuccess) {
                (void) cudaGetLastError();
                if (tmp != nullptr)              { cudaFree(tmp); }
                if (d_tmp != nullptr)            { cudaFree(d_tmp); }
                if (qh_tmp != nullptr)           { cudaFree(qh_tmp); }
                if (e.plane.rowscale != nullptr) { cudaFree(e.plane.rowscale); }
                continue;
            }

            // QL (16 B/blk) lands strictly before unread source blocks (22 B/blk).
            for (int64_t b0 = 0; b0 < nblk; b0 += chunk) {
                const int64_t n = std::min(chunk, nblk - b0);
                CUDA_CHECK(cudaMemcpyAsync(tmp, (const char *) w->data + (size_t) b0 * 22, (size_t) n * 22,
                                           cudaMemcpyDeviceToDevice, stream));
                fn_p5_repack_chunk<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(
                    tmp, n, (uint2 *) ((char *) w->data + (size_t) b0 * 16), qh_tmp + b0 * 2, d_tmp + b0);
            }
            fn_rowmax_scales<<<(unsigned) rows, WARP_SIZE, 0, stream>>>(d_tmp, nb, e.plane.rowscale);
            CUDA_CHECK(cudaMemcpyAsync((char *) w->data + (size_t) nblk * 16, qh_tmp, (size_t) nblk * 4,
                                       cudaMemcpyDeviceToDevice, stream));
            fn_repack_scales<<<(unsigned) ((nblk + 255) / 256), 256, 0, stream>>>(
                d_tmp, nb, nblk, e.plane.rowscale, (half *) ((char *) w->data + (size_t) nblk * 20));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(tmp));
            CUDA_CHECK(cudaFree(d_tmp));
            CUDA_CHECK(cudaFree(qh_tmp));

            if (fn_debug()) {
                fprintf(stderr, "fn-nemochonk: planar P5 %s [%lld x %lld] on dev %d\n",
                        w->name, (long long) w->ne[0], (long long) w->ne[1], ctx.device);
            }
            std::lock_guard<std::mutex> lock(g_fn_mutex);
            g_fn_planes[w->data] = e;
            g_fn_n_planes.store((int) g_fn_planes.size(), std::memory_order_relaxed);
            continue;
        }

        // Q8_0 (P8) or Q4_0 (P4)
        const bool is_q4 = (w->type == GGML_TYPE_Q4_0);
        const int  cb    = is_q4 ? FN_QK / 2 : FN_QK;
        const int  bs    = cb + 2;
        GGML_ASSERT(nbytes == (size_t) nblk * bs);

        fn_plane_entry e;
        e.device     = ctx.device;
        e.plane.kind = is_q4 ? GGML_CUDA_FN_PLANE_P4 : GGML_CUDA_FN_PLANE_P8;

        const int64_t chunk = std::min<int64_t>(nblk, 1 << 18);
        char * tmp  = nullptr;
        half * dtmp = nullptr;
        if (cudaMalloc((void **) &e.plane.rowscale, (size_t) rows * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **) &dtmp, (size_t) nblk * sizeof(half)) != cudaSuccess ||
            cudaMalloc((void **) &tmp,  (size_t) chunk * bs) != cudaSuccess) {
            (void) cudaGetLastError();
            if (tmp != nullptr)              { cudaFree(tmp); }
            if (dtmp != nullptr)             { cudaFree(dtmp); }
            if (e.plane.rowscale != nullptr) { cudaFree(e.plane.rowscale); }
            continue;
        }

        fn_block_scales<<<(unsigned) ((nblk + 255) / 256), 256, 0, stream>>>((const char *) w->data, nblk, bs, dtmp);
        fn_rowmax_scales<<<(unsigned) rows, WARP_SIZE, 0, stream>>>(dtmp, nb, e.plane.rowscale);
        for (int64_t b0 = 0; b0 < nblk; b0 += chunk) {
            const int64_t n = std::min(chunk, nblk - b0);
            CUDA_CHECK(cudaMemcpyAsync(tmp, (const char *) w->data + (size_t) b0 * bs, (size_t) n * bs,
                                       cudaMemcpyDeviceToDevice, stream));
            if (is_q4) {
                fn_p4_repack<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(tmp, n, (char *) w->data + (size_t) b0 * cb);
            } else {
                fn_p8_repack<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(tmp, n, (char *) w->data + (size_t) b0 * cb);
            }
        }
        fn_repack_scales<<<(unsigned) ((nblk + 255) / 256), 256, 0, stream>>>(
            dtmp, nb, nblk, e.plane.rowscale, (half *) ((char *) w->data + (size_t) nblk * cb));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp));
        CUDA_CHECK(cudaFree(dtmp));

        if (fn_debug()) {
            fprintf(stderr, "fn-nemochonk: planar %s %s [%lld x %lld] on dev %d\n",
                    is_q4 ? "P4" : "P8", w->name, (long long) w->ne[0], (long long) w->ne[1], ctx.device);
        }
        std::lock_guard<std::mutex> lock(g_fn_mutex);
        g_fn_planes[w->data] = e;
        g_fn_n_planes.store((int) g_fn_planes.size(), std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Planar dequantize (P5 / P8 / P4 -> F16 / BF16 / F32 for cuBLAS / prefill)

static __device__ __forceinline__ uint32_t fn_pack2(const half a, const half b) {
    return (uint32_t) __half_as_ushort(a) | ((uint32_t) __half_as_ushort(b) << 16);
}
static __device__ __forceinline__ uint32_t fn_pack2(const nv_bfloat16 a, const nv_bfloat16 b) {
    return (uint32_t) __bfloat16_as_ushort(a) | ((uint32_t) __bfloat16_as_ushort(b) << 16);
}

template <typename dst_t>
static __device__ __forceinline__ void fn_store16(dst_t * __restrict__ yo, const float s, const int (&q)[16]) {
    if ((((uintptr_t) yo) & 15u) == 0) {
        if constexpr (sizeof(dst_t) == 4) {
            float4 * y4 = (float4 *) yo;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                y4[v] = make_float4(s * (float) q[4 * v], s * (float) q[4 * v + 1],
                                    s * (float) q[4 * v + 2], s * (float) q[4 * v + 3]);
            }
        } else {
            uint4 * y4 = (uint4 *) yo;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                uint32_t p[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    p[h] = fn_pack2(ggml_cuda_cast<dst_t>(s * (float) q[8 * v + 2 * h]),
                                    ggml_cuda_cast<dst_t>(s * (float) q[8 * v + 2 * h + 1]));
                }
                y4[v] = make_uint4(p[0], p[1], p[2], p[3]);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            yo[j] = ggml_cuda_cast<dst_t>(s * (float) q[j]);
        }
    }
}

template <typename dst_t>
static __global__ void __launch_bounds__(256)
fn_p5_dequantize(const uint2 * __restrict__ QL, const uint16_t * __restrict__ QH,
                 const half * __restrict__ D, const float * __restrict__ rowscale,
                 const int tpr, const uint3 tpr_fdv, const int64_t n16, dst_t * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n16) {
        return;
    }
    int64_t r;
    int     k;
    if (n16 <= (int64_t) UINT32_MAX) {
        const uint2 dm = fast_div_modulo((uint32_t) i, tpr_fdv);
        r = (int64_t) dm.x;
        k = (int) dm.y;
    } else {
        r = i / tpr;
        k = (int) (i - r * tpr);
    }
    const uint2    v_ql = QL[i];
    const uint32_t v_qh = (uint32_t) QH[i];
    const float    s    = __half2float(D[r * (tpr >> 1) + (k >> 1)]) * rowscale[r];
    int q[16];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t ql_w = (p < 4 ? v_ql.x : v_ql.y) >> (4 * (p & 3));
        const int      hb0  = (int) ((v_qh >> p) & 1u);
        const int      hb1  = (int) ((v_qh >> (8 + p)) & 1u);
        q[2 * p + 0] = (int) ((ql_w & 0x0fu) | ((uint32_t) hb0 << 4)) - 16;
        q[2 * p + 1] = (int) (((ql_w >> 16) & 0x0fu) | ((uint32_t) hb1 << 4)) - 16;
    }
    fn_store16<dst_t>(y + i * 16, s, q);
}

template <typename dst_t>
static __global__ void __launch_bounds__(256)
fn_p8_dequantize(const uint4 * __restrict__ W, const half * __restrict__ D,
                 const float * __restrict__ rowscale, const int tpr, const uint3 tpr_fdv,
                 const int64_t n16, dst_t * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n16) {
        return;
    }
    int64_t r;
    int     k;
    if (n16 <= (int64_t) UINT32_MAX) {
        const uint2 dm = fast_div_modulo((uint32_t) i, tpr_fdv);
        r = (int64_t) dm.x;
        k = (int) dm.y;
    } else {
        r = i / tpr;
        k = (int) (i - r * tpr);
    }
    const uint4    v    = W[i];
    const float    s    = __half2float(D[r * (tpr >> 1) + (k >> 1)]) * rowscale[r];
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    int q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j] = (int) ((w[j / 4] >> (8 * (j % 4))) & 0xffu) - 128;
    }
    fn_store16<dst_t>(y + i * 16, s, q);
}

template <typename dst_t>
static __global__ void __launch_bounds__(256)
fn_p4_dequantize(const uint2 * __restrict__ W, const half * __restrict__ D,
                 const float * __restrict__ rowscale, const int tpr, const uint3 tpr_fdv,
                 const int64_t n16, dst_t * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n16) {
        return;
    }
    int64_t r;
    int     k;
    if (n16 <= (int64_t) UINT32_MAX) {
        const uint2 dm = fast_div_modulo((uint32_t) i, tpr_fdv);
        r = (int64_t) dm.x;
        k = (int) dm.y;
    } else {
        r = i / tpr;
        k = (int) (i - r * tpr);
    }
    const uint2    v    = W[i];
    const float    s    = __half2float(D[r * (tpr >> 1) + (k >> 1)]) * rowscale[r];
    const uint32_t w[2] = { v.x, v.y };
    int q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c = j % 8;
        q[j] = (int) ((w[j / 8] >> (8 * (c % 4) + 4 * (c / 4))) & 0x0fu) - 8;
    }
    fn_store16<dst_t>(y + i * 16, s, q);
}

void ggml_cuda_fn_nm_dequantize(const ggml_tensor * src0, void * dst, const ggml_type dst_type, cudaStream_t stream) {
    ggml_cuda_fn_nm_plane plane;
    GGML_ASSERT(ggml_cuda_fn_nm_planar(src0, &plane));
    const int64_t rows    = src0->ne[1];
    const int64_t cols    = src0->ne[0];
    const int     tpr     = (int) (cols / 16);
    const uint3   tpr_fdv = init_fastdiv_values((uint64_t) tpr);
    const int64_t n16     = rows * tpr;
    const unsigned grid   = (unsigned) ((n16 + 255) / 256);
    const char *  base    = (const char *) src0->data;

    if (plane.kind == GGML_CUDA_FN_PLANE_P5) {
        const int64_t    nblk = rows * (cols / FN_QK);
        const uint2 *    QL   = (const uint2 *) base;
        const uint16_t * QH   = (const uint16_t *) (base + (size_t) nblk * 16);
        const half *     D    = (const half *)     (base + (size_t) nblk * 20);
        switch (dst_type) {
            case GGML_TYPE_F16:
                fn_p5_dequantize<half><<<grid, 256, 0, stream>>>(QL, QH, D, plane.rowscale, tpr, tpr_fdv, n16, (half *) dst);
                break;
            case GGML_TYPE_BF16:
                fn_p5_dequantize<nv_bfloat16><<<grid, 256, 0, stream>>>(QL, QH, D, plane.rowscale, tpr, tpr_fdv, n16, (nv_bfloat16 *) dst);
                break;
            case GGML_TYPE_F32:
                fn_p5_dequantize<float><<<grid, 256, 0, stream>>>(QL, QH, D, plane.rowscale, tpr, tpr_fdv, n16, (float *) dst);
                break;
            default:
                GGML_ABORT("fn_p5_dequantize: unsupported dst_type");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (plane.kind == GGML_CUDA_FN_PLANE_P4) {
        const uint2 * W = (const uint2 *) base;
        const half *  D = (const half *) (base + (size_t) rows * cols / 2);
        switch (dst_type) {
            case GGML_TYPE_F16:
                fn_p4_dequantize<half><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (half *) dst);
                break;
            case GGML_TYPE_BF16:
                fn_p4_dequantize<nv_bfloat16><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (nv_bfloat16 *) dst);
                break;
            case GGML_TYPE_F32:
                fn_p4_dequantize<float><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (float *) dst);
                break;
            default:
                GGML_ABORT("fn_p4_dequantize: unsupported dst_type");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // P8 (Q8_0)
    const uint4 * W = (const uint4 *) base;
    const half *  D = (const half *) (base + (size_t) rows * cols);
    switch (dst_type) {
        case GGML_TYPE_F16:
            fn_p8_dequantize<half><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (half *) dst);
            break;
        case GGML_TYPE_BF16:
            fn_p8_dequantize<nv_bfloat16><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (nv_bfloat16 *) dst);
            break;
        case GGML_TYPE_F32:
            fn_p8_dequantize<float><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (float *) dst);
            break;
        default:
            GGML_ABORT("fn_p8_dequantize: unsupported dst_type");
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------
// Activations: fp32 -> fp16 with one scale per token, capture-safe pre-allocated cache

static __global__ void fn_act_h16(const float * __restrict__ x, const int64_t stride_t, const int n, const float gain,
                                  half * __restrict__ X, float * __restrict__ xscale) {
    __shared__ float s_red[FN_ACT_TPB / WARP_SIZE];
    const float * xt = x + (int64_t) blockIdx.x * stride_t;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n; i += FN_ACT_TPB) {
        m = fmaxf(m, fabsf(xt[i]));
    }
#pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        s_red[threadIdx.x / WARP_SIZE] = m;
    }
    __syncthreads();
    m = 0.0f;
#pragma unroll
    for (int w = 0; w < FN_ACT_TPB / WARP_SIZE; ++w) {
        m = fmaxf(m, s_red[w]);
    }
    const float s  = m > 0.0f ? gain / m : 0.0f;
    half *      Xt = X + (int64_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += FN_ACT_TPB) {
        Xt[i] = __float2half_rn(xt[i] * s);
    }
    if (threadIdx.x == 0) {
        xscale[blockIdx.x] = m > 0.0f ? m / gain : 0.0f;
    }
}

static float fn_gain(const int64_t n) {
    return ggml_cuda_fn_gain((int) n);
}

typedef ggml_backend_cuda_context::fn_act_slot fn_act_slot;

struct fn_act_produced_state {
    ggml_backend_cuda_context * ctx     = nullptr;
    int                         n       = 0;
    const void *                data[2] = { nullptr, nullptr };
};

static thread_local fn_act_produced_state t_fn_act_produced;

static const ggml_tensor * fn_act_data_key_sentinel() {
    static const ggml_tensor sentinel = {};
    return &sentinel;
}

static bool fn_act_is_just_produced(const ggml_backend_cuda_context & ctx, const void * data) {
    if (t_fn_act_produced.ctx != &ctx || data == nullptr) {
        return false;
    }
    for (int i = 0; i < t_fn_act_produced.n; ++i) {
        if (t_fn_act_produced.data[i] == data) {
            return true;
        }
    }
    return false;
}

static half * fn_act_X(const fn_act_slot & s) {
    return (half *) s.mem;
}

static float * fn_act_xs(const fn_act_slot & s) {
    return (float *) (s.mem + (size_t) FN_MAX_T * s.n * sizeof(half));
}

void ggml_cuda_fn_act_clear_just_produced(ggml_backend_cuda_context & ctx) {
    if (t_fn_act_produced.ctx == &ctx) {
        t_fn_act_produced = {};
    }
}

void ggml_cuda_fn_act_clear(ggml_backend_cuda_context & ctx) {
    ggml_cuda_fn_act_clear_just_produced(ctx);
    ctx.fn_act_clear();
}

void ggml_cuda_fn_act_invalidate(ggml_backend_cuda_context & ctx, const void * ptr, const size_t nbytes) {
    if (ptr == nullptr || nbytes == 0) {
        return;
    }
    if (t_fn_act_produced.ctx != &ctx || t_fn_act_produced.n == 0) {
        ctx.fn_act_invalidate_overlap(ptr, nbytes);
        return;
    }
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t d1 = d0 + nbytes;
    for (auto & s : ctx.fn_act) {
        if (s.key == nullptr || s.data == nullptr || s.src_bytes == 0) {
            continue;
        }
        if (fn_act_is_just_produced(ctx, s.data)) {
            continue;
        }
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(s.data);
        const uintptr_t s1 = s0 + s.src_bytes;
        if (d0 < s1 && s0 < d1) {
            s.key       = nullptr;
            s.data      = nullptr;
            s.src_bytes = 0;
            s.stride_t  = 0;
            s.full      = false;
        }
    }
}

bool ggml_cuda_fn_act_try_reserve(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src1,
        const void *                data,
        const int64_t               ne00,
        const int64_t               ne11,
        const int64_t               s11,
        half * &                    X_out,
        float * &                   xs_out) {
    X_out  = nullptr;
    xs_out = nullptr;
    if (!ggml_cuda_fn_act_producer_fuse_enabled() || ctx.curr_stream_no != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fn_is_sm60(cc)) {
        return false;
    }
    if (data == nullptr || ne11 < 1 || ne11 > FN_MAX_T ||
        ne00 < 256 || ne00 > FN_ACT_MAX_COLS || (ne00 % 16) != 0 || s11 < ne00) {
        return false;
    }
    if (src1 != nullptr) {
        if (src1->type != GGML_TYPE_F32 || src1->data != data ||
            src1->ne[0] != ne00 || src1->ne[1] != ne11 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) ||
            (src1->nb[1] % sizeof(float)) != 0 ||
            (int64_t) (src1->nb[1] / sizeof(float)) != s11) {
            return false;
        }
    }

    const size_t need      = (size_t) FN_MAX_T * (size_t) ne00 * sizeof(half) + FN_MAX_T * sizeof(float);
    const size_t src_bytes = ((size_t) (ne11 - 1) * (size_t) s11 + (size_t) ne00) * sizeof(float);

    if (t_fn_act_produced.ctx != &ctx) {
        t_fn_act_produced = { &ctx, 0, { nullptr, nullptr } };
    }

    // Clear any stale overlapping slots (preserving any sibling slot already produced in this node, e.g. DUAL HC).
    ggml_cuda_fn_act_invalidate(ctx, data, src_bytes);

    fn_act_slot * s = nullptr;
    for (auto & c : ctx.fn_act) {
        if (c.mem == nullptr || c.cap < need) {
            continue;
        }
        if (c.data == data) {
            s = &c;
            break;
        }
        if (fn_act_is_just_produced(ctx, c.data)) {
            continue;
        }
        if (s == nullptr || c.data == nullptr || (s->data != nullptr && c.last_use < s->last_use)) {
            s = &c;
        }
    }
    if (s == nullptr) {
        return false;
    }

    s->key       = (src1 != nullptr) ? src1 : fn_act_data_key_sentinel();
    s->data      = data;
    s->src_bytes = src_bytes;
    s->stride_t  = s11;
    s->n         = (int) ne00;
    s->nt        = (int) ne11;
    s->full      = true;
    s->last_use  = ++ctx.fn_act_clock;

    if (!fn_act_is_just_produced(ctx, data) && t_fn_act_produced.n < 2) {
        t_fn_act_produced.data[t_fn_act_produced.n++] = data;
    }

    X_out  = fn_act_X(*s);
    xs_out = fn_act_xs(*s);
    return true;
}

static size_t fn_tensor_span(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0;
    }
    size_t span = ggml_row_size(t->type, t->ne[0]);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            span += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ggml_nbytes(t));
}

static bool fn_ranges_overlap(const void * a_ptr, const size_t a_bytes,
                              const void * b_ptr, const size_t b_bytes) {
    if (a_ptr == nullptr || b_ptr == nullptr || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a_ptr);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b_ptr);
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

static fn_act_slot * fn_act_find(ggml_backend_cuda_context & ctx, const void * data,
                                 const int64_t stride_t, const int n, const int nt) {
    for (auto & s : ctx.fn_act) {
        if (s.mem != nullptr && s.full && s.data == data && s.n == n && s.nt == nt &&
            (nt == 1 || s.stride_t == stride_t)) {
            s.last_use = ++ctx.fn_act_clock;
            return &s;
        }
    }
    return nullptr;
}

// Acquire an activation slot without EVER calling cudaMalloc during compute / CUDA graph capture.
// Uses pre-allocated ctx.fn_act[0..7] when available on stream 0; otherwise falls back cleanly to ctx.pool().
struct fn_act_ref {
    fn_act_slot                tmp;
    const fn_act_slot *        slot = nullptr;
    ggml_cuda_pool_alloc<char> pool_buf;

    explicit fn_act_ref(ggml_cuda_pool & pool) : pool_buf(pool) {}

    const fn_act_slot & get() const { return *slot; }
};

static void fn_act_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const float * x,
                       const int64_t stride_t, const int n, const int nt, fn_act_ref & out) {
    ggml_cuda_fn_act_clear_just_produced(ctx);
    const size_t need = (size_t) FN_MAX_T * n * sizeof(half) + FN_MAX_T * sizeof(float);
    const size_t src_bytes = ((size_t) (nt - 1) * (size_t) stride_t + (size_t) n) * sizeof(float);

    if (ctx.curr_stream_no == 0) {
        fn_act_slot * f = fn_act_find(ctx, x, stride_t, n, nt);
        if (f != nullptr) {
            out.slot = f;
            return;
        }
        // Pick an LRU pre-allocated slot that already fits `need` (never cudaMalloc here!).
        fn_act_slot * s = nullptr;
        for (auto & c : ctx.fn_act) {
            if (c.mem == nullptr || c.cap < need) {
                continue;
            }
            if (c.data == x) {
                s = &c;
                break;
            }
            if (s == nullptr || c.last_use < s->last_use) {
                s = &c;
            }
        }
        if (s != nullptr) {
            s->key       = src1;
            s->data      = x;
            s->src_bytes = src_bytes;
            s->stride_t  = stride_t;
            s->n         = n;
            s->nt        = nt;
            s->full      = true;
            s->last_use  = ++ctx.fn_act_clock;
            fn_act_h16<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>(x, stride_t, n, fn_gain(n), fn_act_X(*s), fn_act_xs(*s));
            CUDA_CHECK(cudaGetLastError());
            out.slot = s;
            return;
        }
    }

    // Fallback (concurrent stream or un-preallocated / n > FN_ACT_MAX_COLS): pool-allocated, capture-safe.
    out.pool_buf.alloc(need);
    out.tmp.mem      = out.pool_buf.get();
    out.tmp.cap      = need;
    out.tmp.n        = n;
    out.tmp.nt       = nt;
    out.tmp.stride_t = stride_t;
    out.tmp.full     = true;
    fn_act_h16<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>(x, stride_t, n, fn_gain(n), fn_act_X(out.tmp), fn_act_xs(out.tmp));
    CUDA_CHECK(cudaGetLastError());
    out.slot = &out.tmp;
}

// ---------------------------------------------------------------------------------------------------------------
// Device decoders & dot products (P8, P5, P4, F16)

static __device__ __forceinline__ half2 fn_h2(const int v) { return *(const half2 *) &v; }
static __device__ __forceinline__ int   fn_i2(const half2 v) { return *(const int *) &v; }

// P8 (Q8_0): 16 biased uint8s -> 8 half2 exact signed weights [-128..+127] (magic = 1024 + 128 = 1152).
static __device__ __forceinline__ void fn_p8_decode(const uint4 v, const half2 magic, half2 * w) {
    w[0] = __hsub2(fn_h2(__byte_perm(v.x, 0x64646464u, 0x4140u)), magic);
    w[1] = __hsub2(fn_h2(__byte_perm(v.x, 0x64646464u, 0x4342u)), magic);
    w[2] = __hsub2(fn_h2(__byte_perm(v.y, 0x64646464u, 0x4140u)), magic);
    w[3] = __hsub2(fn_h2(__byte_perm(v.y, 0x64646464u, 0x4342u)), magic);
    w[4] = __hsub2(fn_h2(__byte_perm(v.z, 0x64646464u, 0x4140u)), magic);
    w[5] = __hsub2(fn_h2(__byte_perm(v.z, 0x64646464u, 0x4342u)), magic);
    w[6] = __hsub2(fn_h2(__byte_perm(v.w, 0x64646464u, 0x4140u)), magic);
    w[7] = __hsub2(fn_h2(__byte_perm(v.w, 0x64646464u, 0x4342u)), magic);
}

// P4 (Q4_0): 16 biased nibbles -> 8 half2 exact signed weights [-8..+7] (magic = 1024 + 8 = 1032).
static __device__ __forceinline__ void fn_p4_decode(const uint2 v, const half2 magic, half2 * w) {
    const uint32_t lo0 = v.x & 0x0f0f0f0fu;
    const uint32_t hi0 = (v.x >> 4) & 0x0f0f0f0fu;
    const uint32_t lo1 = v.y & 0x0f0f0f0fu;
    const uint32_t hi1 = (v.y >> 4) & 0x0f0f0f0fu;
    w[0] = __hsub2(fn_h2(__byte_perm(lo0, 0x64646464u, 0x4140u)), magic);
    w[1] = __hsub2(fn_h2(__byte_perm(lo0, 0x64646464u, 0x4342u)), magic);
    w[2] = __hsub2(fn_h2(__byte_perm(hi0, 0x64646464u, 0x4140u)), magic);
    w[3] = __hsub2(fn_h2(__byte_perm(hi0, 0x64646464u, 0x4342u)), magic);
    w[4] = __hsub2(fn_h2(__byte_perm(lo1, 0x64646464u, 0x4140u)), magic);
    w[5] = __hsub2(fn_h2(__byte_perm(lo1, 0x64646464u, 0x4342u)), magic);
    w[6] = __hsub2(fn_h2(__byte_perm(hi1, 0x64646464u, 0x4140u)), magic);
    w[7] = __hsub2(fn_h2(__byte_perm(hi1, 0x64646464u, 0x4342u)), magic);
}

// P5 (Q5_0): 16 half2-interleaved 5-bit quants (uint2 QL + uint16_t QH) -> 8 half2 exact signed weights [-16..+15]
// (magic = 1024 + 16 = 1040).
static __device__ __forceinline__ void fn_p5_decode(const uint2 v_ql, const uint16_t v_qh, const half2 magic, half2 * w) {
    // Byte 0 of v_qh holds high bits of even weights 2p (p=0..7), byte 1 holds odd weights 2p+1.
    // __byte_perm(..., 0x4140) places even bits in [7:0] and odd bits in [23:16].
    const uint32_t h32 = __byte_perm((uint32_t) v_qh, 0u, 0x4140u);
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(v_ql.x),       "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(v_ql.x >>  4), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t2) : "r"(v_ql.x >>  8), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t3) : "r"(v_ql.x >> 12), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t4) : "r"(v_ql.y),       "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t5) : "r"(v_ql.y >>  4), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t6) : "r"(v_ql.y >>  8), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t7) : "r"(v_ql.y >> 12), "n"(0x000f000f), "n"(0x64006400));

    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u0) : "r"(h32 << 4), "n"(0x00100010), "r"(t0));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u1) : "r"(h32 << 3), "n"(0x00100010), "r"(t1));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u2) : "r"(h32 << 2), "n"(0x00100010), "r"(t2));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u3) : "r"(h32 << 1), "n"(0x00100010), "r"(t3));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u4) : "r"(h32),      "n"(0x00100010), "r"(t4));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u5) : "r"(h32 >> 1), "n"(0x00100010), "r"(t5));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u6) : "r"(h32 >> 2), "n"(0x00100010), "r"(t6));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u7) : "r"(h32 >> 3), "n"(0x00100010), "r"(t7));
#else
    t0 = ((v_ql.x)       & 0x000f000fu) | 0x64006400u;
    t1 = ((v_ql.x >>  4) & 0x000f000fu) | 0x64006400u;
    t2 = ((v_ql.x >>  8) & 0x000f000fu) | 0x64006400u;
    t3 = ((v_ql.x >> 12) & 0x000f000fu) | 0x64006400u;
    t4 = ((v_ql.y)       & 0x000f000fu) | 0x64006400u;
    t5 = ((v_ql.y >>  4) & 0x000f000fu) | 0x64006400u;
    t6 = ((v_ql.y >>  8) & 0x000f000fu) | 0x64006400u;
    t7 = ((v_ql.y >> 12) & 0x000f000fu) | 0x64006400u;

    u0 = ((h32 << 4) & 0x00100010u) | t0;
    u1 = ((h32 << 3) & 0x00100010u) | t1;
    u2 = ((h32 << 2) & 0x00100010u) | t2;
    u3 = ((h32 << 1) & 0x00100010u) | t3;
    u4 = ((h32)      & 0x00100010u) | t4;
    u5 = ((h32 >> 1) & 0x00100010u) | t5;
    u6 = ((h32 >> 2) & 0x00100010u) | t6;
    u7 = ((h32 >> 3) & 0x00100010u) | t7;
#endif
    w[0] = __hsub2(fn_h2((int) u0), magic);
    w[1] = __hsub2(fn_h2((int) u1), magic);
    w[2] = __hsub2(fn_h2((int) u2), magic);
    w[3] = __hsub2(fn_h2((int) u3), magic);
    w[4] = __hsub2(fn_h2((int) u4), magic);
    w[5] = __hsub2(fn_h2((int) u5), magic);
    w[6] = __hsub2(fn_h2((int) u6), magic);
    w[7] = __hsub2(fn_h2((int) u7), magic);
}

template <int T>
static __device__ __forceinline__ void fn_load_act(const half2 * __restrict__ X, const int xstride, const int k, half2 a[T][8]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int4 * ap = (const int4 *) (X + (int64_t) t * xstride + k * 8);
        const int4   a0 = ap[0];
        const int4   a1 = ap[1];
        a[t][0] = fn_h2(a0.x); a[t][1] = fn_h2(a0.y); a[t][2] = fn_h2(a0.z); a[t][3] = fn_h2(a0.w);
        a[t][4] = fn_h2(a1.x); a[t][5] = fn_h2(a1.y); a[t][6] = fn_h2(a1.z); a[t][7] = fn_h2(a1.w);
    }
}

template <int T>
static __device__ __forceinline__ void fn_dot16_scaled(const half2 * w, const half d, const half2 a[T][8], half * s) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        half2 acc = __hmul2(w[0], a[t][0]);
#pragma unroll
        for (int c = 1; c < 8; ++c) {
            acc = __hfma2(w[c], a[t][c], acc);
        }
        s[t] = __hmul(__hadd(__low2half(acc), __high2half(acc)), d);
    }
}

template <int T>
static __device__ __forceinline__ void fn_dot16_f16(const uint4 va, const uint4 vb, const half2 a[T][8], half * s) {
    const half2 w[8] = {
        fn_h2((int) va.x), fn_h2((int) va.y), fn_h2((int) va.z), fn_h2((int) va.w),
        fn_h2((int) vb.x), fn_h2((int) vb.y), fn_h2((int) vb.z), fn_h2((int) vb.w),
    };
#pragma unroll
    for (int t = 0; t < T; ++t) {
        half2 acc = __hmul2(w[0], a[t][0]);
#pragma unroll
        for (int c = 1; c < 8; ++c) {
            acc = __hfma2(w[c], a[t][c], acc);
        }
        s[t] = __hadd(__low2half(acc), __high2half(acc));
    }
}

static __device__ __forceinline__ float2 fn_gather(const int * __restrict__ pp, const int n) {
    half2 c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        c[j] = fn_h2(pp[j]);
    }
#pragma unroll 1
    for (int j = 4; j < n; j += 4) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            c[q] = __hadd2(c[q], fn_h2(pp[j + q]));
        }
    }
    return __half22float2(__hadd2(__hadd2(c[0], c[1]), __hadd2(c[2], c[3])));
}

static __device__ __forceinline__ float2 fn_gather_few(const int * __restrict__ pp, const int n) {
    half2 c = fn_h2(pp[0]);
#pragma unroll
    for (int j = 1; j < n; ++j) {
        c = __hadd2(c, fn_h2(pp[j]));
    }
    return __half22float2(c);
}

static __device__ __forceinline__ float fn_epi_relu_sqr(const float v, const float inv_limit, const float limit) {
    if (limit > 0.0f) {
        if (!(v > 0.0f)) {
            return 0.0f;
        }
        const float r = tanhf(inv_limit * v) * limit;
        return r * r;
    }
    const float r = (v > 0.0f) ? v : 0.0f;
    return r * r;
}

static __device__ __forceinline__ void fn_concat_copy_col(
        const float * __restrict__ concat_src,
        float * __restrict__ dst,
        const int concat_ne0,
        const int concat_s1,
        const int stride_col_dst,
        const int col,
        const int tid,
        const int nthreads) {
    float *       dst_col = dst + (size_t) col * stride_col_dst;
    const float * src_col = concat_src + (size_t) col * concat_s1;
    if ((concat_ne0 & 3) == 0 && (concat_s1 & 3) == 0 && (stride_col_dst & 3) == 0 &&
        (((uintptr_t) concat_src) & 15u) == 0 && (((uintptr_t) dst) & 15u) == 0) {
        const int      n4 = concat_ne0 >> 2;
        const float4 * s4 = (const float4 *) src_col;
        float4 *       d4 = (float4 *) dst_col;
        for (int idx = tid; idx < n4; idx += nthreads) {
            d4[idx] = __ldg(s4 + idx);
        }
    } else {
        for (int idx = tid; idx < concat_ne0; idx += nthreads) {
            dst_col[idx] = __ldg(src_col + idx);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Dense mat-vec kernel (up to FN_MAX_SEG=6 segments, arbitrary rows >= 1, P5/P8/P4/F16/mixed, optional relu_sqr/concat)

struct fn_dense_seg {
    const char *     W;          // codes / QL / F16 base (shifted by part)
    const uint16_t * QH;         // P5 high-bit plane (shifted by part), nullptr otherwise
    const half *     D;          // relative block scales (shifted by part), nullptr for F16
    const float *    rowscale;   // [rows] float row scales, nullptr for F16
    const half2 *    X;          // fp16 activations [T][xstride half2]
    const float *    xscale;     // [T] float token scales
    float *          dst;        // [T][dst_stride]
    int              xstride;
    int              dst_stride;
    int              rows;       // exact output rows (>= 1); last tile clamps loads & guards stores
    int              ntiles;
    int              block_end;
    int              q;          // 5 (P5), 8 (P8), 4 (P4), 16 (F16)
    float            inv_limit;  // for FN_EPI_RELU_SQR (0 if no softcap)
    float            limit;
};

struct fn_dense_job {
    fn_dense_seg  seg[FN_MAX_SEG];
    const float * concat_src;    // non-null iff fused prefix copy is attached
    float *       concat_dst;    // comb->data
    int           concat_ne0;    // prefix->ne[0] (0 disables prefix copy)
    int           concat_s1;     // prefix->nb[1] / sizeof(float)
    int           concat_d1;     // comb->nb[1] / sizeof(float)
    int           mm_blocks;     // blocks [0..mm_blocks) run mat-vec; [mm_blocks..mm_blocks+T) copy prefix
};

template <int T, int R, int TPR, int G, int Q, int NPG, int NSP, bool WRED, bool DIRECT_WRED, int EPI>
static __device__ __forceinline__ void fn_dense_reduce_half(
        const fn_dense_seg & sg, const int row_base, const int h, const int tid, const int k,
        int (&pr)[NPG / 2], int (&s_part)[DIRECT_WRED ? 1 : NPG][DIRECT_WRED ? 1 : (NSP | 1)]) {
    if constexpr (DIRECT_WRED) {
        static_assert(TPR == 16 || TPR == 32, "DIRECT_WRED requires TPR == 16 or 32");
        GGML_UNUSED_VARS(tid, s_part);
#pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int q = 0; q < NPG / 2; ++q) {
                pr[q] = fn_i2(__hadd2(fn_h2(pr[q]), fn_h2(__shfl_xor_sync(0xffffffff, pr[q], off, TPR))));
            }
        }
        if (k == 0) {
            float rs[R / 2];
            if constexpr (Q != 16) {
#pragma unroll
                for (int r = 0; r < R / 2; ++r) {
                    const int row = row_base + (h * (R / 2) + r) * G;
                    rs[r] = row < sg.rows ? __ldg(sg.rowscale + row) : 0.0f;
                }
            }
#pragma unroll
            for (int q = 0; q < NPG / 2; ++q) {
                const float2 f   = __half22float2(fn_h2(pr[q]));
                const int    rs0 = (2 * q) / T;
                const int    vt0 = (2 * q) % T;
                const int    r0  = row_base + (h * (R / 2) + rs0) * G;
                if (r0 < sg.rows) {
                    float rsv0 = 1.0f;
                    if constexpr (Q != 16) {
                        rsv0 = rs[rs0];
                    }
                    float y0 = f.x * rsv0 * __ldg(sg.xscale + vt0);
                    if constexpr (EPI == FN_EPI_RELU_SQR) {
                        y0 = fn_epi_relu_sqr(y0, sg.inv_limit, sg.limit);
                    }
                    sg.dst[(size_t) vt0 * sg.dst_stride + r0] = y0;
                }
                const int rs1 = (2 * q + 1) / T;
                const int vt1 = (2 * q + 1) % T;
                const int r1  = row_base + (h * (R / 2) + rs1) * G;
                if (r1 < sg.rows) {
                    float rsv1 = 1.0f;
                    if constexpr (Q != 16) {
                        rsv1 = rs[rs1];
                    }
                    float y1 = f.y * rsv1 * __ldg(sg.xscale + vt1);
                    if constexpr (EPI == FN_EPI_RELU_SQR) {
                        y1 = fn_epi_relu_sqr(y1, sg.inv_limit, sg.limit);
                    }
                    sg.dst[(size_t) vt1 * sg.dst_stride + r1] = y1;
                }
            }
        }
    } else if constexpr (WRED) {
        GGML_UNUSED_VARS(sg, row_base, k);
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int q = 0; q < NPG / 2; ++q) {
                pr[q] = fn_i2(__hadd2(fn_h2(pr[q]), fn_h2(__shfl_xor_sync(0xffffffff, pr[q], off))));
            }
        }
        if ((tid & (WARP_SIZE - 1)) == 0) {
#pragma unroll
            for (int q = 0; q < NPG / 2; ++q) {
                s_part[h * (NPG / 2) + q][tid / WARP_SIZE] = pr[q];
            }
        }
    } else {
        GGML_UNUSED_VARS(sg, row_base, k);
#pragma unroll
        for (int q = 0; q < NPG / 2; ++q) {
            s_part[h * (NPG / 2) + q][tid] = pr[q];
        }
    }
}

template <int T, int R, int TPR, int G, int S, int Q, int NPG, int NSP, bool WRED, bool DIRECT_WRED, bool PAD64, int EPI>
static __device__ __forceinline__ void fn_dense_tiles(
        const fn_dense_job & job, volatile int & si_mem, const int b0, const int nb,
        const int ntiles, const int g, const int k, const half2 a[T][8],
        const bool gather, const int p, const int gg, const int vr0, const int vr1,
        const int vt0, const int vt1, const float xs0, const float xs1,
        int (&s_part)[DIRECT_WRED ? 1 : NPG][DIRECT_WRED ? 1 : (NSP | 1)]) {
    const int tid = threadIdx.x;
    for (int tile = (int) blockIdx.x - b0; tile < ntiles; tile += nb) {
        const fn_dense_seg & sg       = job.seg[si_mem];
        const int            row_base = tile * (G * R) + g;
        int   row0 = 0, row1 = 0;
        float rs0  = 1.0f, rs1 = 1.0f;
        if constexpr (!DIRECT_WRED) {
            row0 = tile * (G * R) + vr0;
            row1 = tile * (G * R) + vr1;
            if constexpr (Q != 16) {
                if (gather) {
                    rs0 = row0 < sg.rows ? sg.rowscale[row0] : 0.0f;
                    rs1 = row1 < sg.rows ? sg.rowscale[row1] : 0.0f;
                }
            }
        } else {
            GGML_UNUSED_VARS(gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1);
        }

        if constexpr (Q == 16) {
            // Native F16: load R/2 rows per half-tile (R=4 -> 2 rows/half = 16 regs for weights, 0 decode temps).
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int pr[NPG / 2];
                if (!PAD64 || k < TPR) {
                    uint4 va[R / 2];
                    uint4 vb[R / 2];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        const int     row = row_base + (h * (R / 2) + r) * G;
                        const int     rc  = row < sg.rows ? row : sg.rows - 1;
                        const uint4 * wp  = (const uint4 *) sg.W + ((size_t) rc * (TPR * S) + k) * 2;
                        va[r] = __ldg(wp + 0);
                        vb[r] = __ldg(wp + 1);
                    }
                    half s[(R / 2) * T];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        fn_dot16_f16<T>(va[r], vb[r], a, s + r * T);
                    }
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = fn_i2(__halves2half2(s[2 * q], s[2 * q + 1]));
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = 0;
                    }
                }
                fn_dense_reduce_half<T, R, TPR, G, Q, NPG, NSP, WRED, DIRECT_WRED, EPI>(
                    sg, row_base, h, tid, k, pr, s_part);
            }
        } else if constexpr (Q == 5) {
            const half2 magic = __float2half2_rn(1040.0f);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int pr[NPG / 2];
                if (!PAD64 || k < TPR) {
                    uint2    v_ql[R / 2];
                    uint16_t v_qh[R / 2];
                    half     d[R / 2];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        const int    row = row_base + (h * (R / 2) + r) * G;
                        const int    rc  = row < sg.rows ? row : sg.rows - 1;
                        const size_t idx = (size_t) rc * (TPR * S) + k;
                        v_ql[r] = __ldg((const uint2 *) sg.W + idx);
                        v_qh[r] = __ldg(sg.QH + idx);
                        d[r]    = __ldg(sg.D + (size_t) rc * (TPR * S / 2) + (k >> 1));
                    }
                    half s[(R / 2) * T];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        half2 w[8];
                        fn_p5_decode(v_ql[r], v_qh[r], magic, w);
                        fn_dot16_scaled<T>(w, d[r], a, s + r * T);
                    }
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = fn_i2(__halves2half2(s[2 * q], s[2 * q + 1]));
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = 0;
                    }
                }
                fn_dense_reduce_half<T, R, TPR, G, Q, NPG, NSP, WRED, DIRECT_WRED, EPI>(
                    sg, row_base, h, tid, k, pr, s_part);
            }
        } else if constexpr (Q == 8) {
            const half2 magic = __float2half2_rn(1152.0f);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int pr[NPG / 2];
                if (!PAD64 || k < TPR) {
                    uint4 v[R / 2];
                    half  d[R / 2];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        const int    row = row_base + (h * (R / 2) + r) * G;
                        const int    rc  = row < sg.rows ? row : sg.rows - 1;
                        const size_t idx = (size_t) rc * (TPR * S) + k;
                        v[r] = __ldg((const uint4 *) sg.W + idx);
                        d[r] = __ldg(sg.D + (size_t) rc * (TPR * S / 2) + (k >> 1));
                    }
                    half s[(R / 2) * T];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        half2 w[8];
                        fn_p8_decode(v[r], magic, w);
                        fn_dot16_scaled<T>(w, d[r], a, s + r * T);
                    }
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = fn_i2(__halves2half2(s[2 * q], s[2 * q + 1]));
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = 0;
                    }
                }
                fn_dense_reduce_half<T, R, TPR, G, Q, NPG, NSP, WRED, DIRECT_WRED, EPI>(
                    sg, row_base, h, tid, k, pr, s_part);
            }
        } else {
            // Q == 4 (P4)
            const half2 magic = __float2half2_rn(1032.0f);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int pr[NPG / 2];
                if (!PAD64 || k < TPR) {
                    uint2 v[R / 2];
                    half  d[R / 2];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        const int    row = row_base + (h * (R / 2) + r) * G;
                        const int    rc  = row < sg.rows ? row : sg.rows - 1;
                        const size_t idx = (size_t) rc * (TPR * S) + k;
                        v[r] = __ldg((const uint2 *) sg.W + idx);
                        d[r] = __ldg(sg.D + (size_t) rc * (TPR * S / 2) + (k >> 1));
                    }
                    half s[(R / 2) * T];
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        half2 w[8];
                        fn_p4_decode(v[r], magic, w);
                        fn_dot16_scaled<T>(w, d[r], a, s + r * T);
                    }
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = fn_i2(__halves2half2(s[2 * q], s[2 * q + 1]));
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < NPG / 2; ++q) {
                        pr[q] = 0;
                    }
                }
                fn_dense_reduce_half<T, R, TPR, G, Q, NPG, NSP, WRED, DIRECT_WRED, EPI>(
                    sg, row_base, h, tid, k, pr, s_part);
            }
        }

        if constexpr (!DIRECT_WRED) {
            __syncthreads();
            if (gather) {
                const fn_dense_seg & so = job.seg[si_mem];
                const float2 f = WRED ? fn_gather_few(&s_part[p][0], NSP) : fn_gather(&s_part[p][gg * TPR], TPR);
                if (row0 < so.rows) {
                    float y0 = f.x * rs0 * xs0;
                    if constexpr (EPI == FN_EPI_RELU_SQR) {
                        y0 = fn_epi_relu_sqr(y0, so.inv_limit, so.limit);
                    }
                    so.dst[(size_t) vt0 * so.dst_stride + row0] = y0;
                }
                if (row1 < so.rows) {
                    float y1 = f.y * rs1 * xs1;
                    if constexpr (EPI == FN_EPI_RELU_SQR) {
                        y1 = fn_epi_relu_sqr(y1, so.inv_limit, so.limit);
                    }
                    so.dst[(size_t) vt1 * so.dst_stride + row1] = y1;
                }
            }
            __syncthreads();
        }
    }
}

template <int T, int R, int TPR, int G, int BPS, int S, int Q, int EPI = FN_EPI_NONE>
static __global__ void __launch_bounds__((G == 1 && (TPR == 40 || TPR == 44 || TPR == 48)) ? 64 : (G * TPR), BPS)
fn_dense_kernel(const fn_dense_job job) {
#if defined(FP16_AVAILABLE)
    constexpr bool PAD64       = (G == 1 && (TPR == 40 || TPR == 44 || TPR == 48));
    constexpr bool DIRECT_WRED = (TPR == 16 && G == 8) || (TPR == 32 && G == 4);
    constexpr int  NT          = PAD64 ? 64 : (G * TPR);
    constexpr int  NPG         = R * T / 2;
    static_assert(R % 4 == 0, "R must be a multiple of 4");
    static_assert(G * NPG <= NT, "fn_dense_kernel gather threads exceed block size");
    constexpr bool WRED        = (G == 1 && (TPR % WARP_SIZE == 0 || PAD64));
    constexpr int  NSP         = WRED ? (NT / WARP_SIZE) : NT;

    if (job.concat_ne0 > 0 && (int) blockIdx.x >= job.mm_blocks) {
        fn_concat_copy_col(job.concat_src, job.concat_dst, job.concat_ne0, job.concat_s1, job.concat_d1,
                           (int) blockIdx.x - job.mm_blocks, threadIdx.x, NT);
        return;
    }

    __shared__ int s_part[DIRECT_WRED ? 1 : NPG][DIRECT_WRED ? 1 : (NSP | 1)];
    const int tid = threadIdx.x;
    const int g   = (G == 1) ? 0 : (tid / TPR);
    const int k   = (G == 1) ? tid : (tid - g * TPR);

    int si = 0, b0 = 0;
#pragma unroll
    for (int j = 0; j + 1 < FN_MAX_SEG; ++j) {
        if ((int) blockIdx.x >= job.seg[j].block_end) {
            si = j + 1;
            b0 = job.seg[j].block_end;
        }
    }
    const int nb     = job.seg[si].block_end - b0;
    const int ntiles = job.seg[si].ntiles;
    volatile int si_mem = si;

    half2 a[T][8];
    if constexpr (PAD64) {
        if (k < TPR) {
            fn_load_act<T>(job.seg[si].X, job.seg[si].xstride, k, a);
        }
    } else {
        fn_load_act<T>(job.seg[si].X, job.seg[si].xstride, k, a);
    }

    bool  gather = false;
    int   gg = 0, p = 0, vr0 = 0, vr1 = 0, vt0 = 0, vt1 = 0;
    float xs0 = 0.0f, xs1 = 0.0f;
    if constexpr (!DIRECT_WRED) {
        gather = tid < G * NPG;
        gg     = tid / NPG;
        p      = tid - gg * NPG;
        vr0    = ((2 * p) / T) * G + gg;
        vr1    = ((2 * p + 1) / T) * G + gg;
        vt0    = (2 * p) % T;
        vt1    = (2 * p + 1) % T;
        if (gather) {
            xs0 = job.seg[si].xscale[vt0];
            xs1 = job.seg[si].xscale[vt1];
        }
    }

    if constexpr (Q == 58) {
        if (job.seg[si].q == 5) {
            fn_dense_tiles<T, R, TPR, G, S, 5, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else {
            fn_dense_tiles<T, R, TPR, G, S, 8, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        }
    } else if constexpr (Q == 56) {
        if (job.seg[si].q == 5) {
            fn_dense_tiles<T, R, TPR, G, S, 5, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else {
            fn_dense_tiles<T, R, TPR, G, S, 16, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        }
    } else if constexpr (Q == 9) {
        const int q = job.seg[si].q;
        if (q == 5) {
            fn_dense_tiles<T, R, TPR, G, S, 5, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else if (q == 8) {
            fn_dense_tiles<T, R, TPR, G, S, 8, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else if (q == 16) {
            fn_dense_tiles<T, R, TPR, G, S, 16, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else {
            fn_dense_tiles<T, R, TPR, G, S, 4, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
                job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        }
    } else {
        fn_dense_tiles<T, R, TPR, G, S, Q, NPG, NSP, WRED, DIRECT_WRED, PAD64, EPI>(
            job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
    }
#else
    GGML_UNUSED_VARS(job);
    NO_DEVICE_CODE;
#endif
}

template <int N, int R, int BPS, int Q, int EPI>
static void fn_dense_launch_128(const int s, const int grid, cudaStream_t stream, const fn_dense_job & job) {
    if (s == 1) {
        fn_dense_kernel<N, R, 128, 1, BPS, 1, Q, EPI><<<grid, 128, 0, stream>>>(job);
    } else {
        fn_dense_kernel<N, R, 128, 1, BPS, 2, Q, EPI><<<grid, 128, 0, stream>>>(job);
    }
}

#define FN_DENSE_ROW_DISPATCH(N, Q, EPI, R16, B16, R32, B32, R40, B40, R44, B44, R48, B48, R128, B128, R192, B192, R384, B384) \
    case N:                                                                                                                    \
        switch (gm.tpr) {                                                                                                      \
            case  16: fn_dense_kernel<N, R16,   16, 8, B16,  1, Q, EPI><<<grid, 8 * 16, 0, stream>>>(job); break;              \
            case  32: fn_dense_kernel<N, R32,   32, 4, B32,  1, Q, EPI><<<grid, 4 * 32, 0, stream>>>(job); break;              \
            case  40: fn_dense_kernel<N, R40,   40, 1, B40,  1, Q, EPI><<<grid, 64,     0, stream>>>(job); break;              \
            case  44: fn_dense_kernel<N, R44,   44, 1, B44,  1, Q, EPI><<<grid, 64,     0, stream>>>(job); break;              \
            case  48: fn_dense_kernel<N, R48,   48, 1, B48,  1, Q, EPI><<<grid, 64,     0, stream>>>(job); break;              \
            case 128: fn_dense_launch_128<N, R128, B128, Q, EPI>(gm.s, grid, stream, job); break;                              \
            case 192: fn_dense_kernel<N, R192, 192, 1, B192, 1, Q, EPI><<<grid, 192,    0, stream>>>(job); break;              \
            default:  fn_dense_kernel<N, R384, 384, 1, B384, 1, Q, EPI><<<grid, 384,    0, stream>>>(job); break;              \
        }                                                                                                                      \
        break;

#define FN_DENSE_DEFINE_LAUNCH(name, table, CASE_MACRO)                                                                        \
static void name(const int nt, const fn_dense_geom & gm, const fn_dense_job & job, const int grid, cudaStream_t stream) {      \
    GGML_ASSERT(gm.s == 1 || gm.tpr == 128);                                                                                   \
    switch (nt) {                                                                                                              \
        table(CASE_MACRO)                                                                                                      \
        default:                                                                                                               \
            GGML_ABORT("fn_dense_launch: invalid nt");                                                                         \
    }                                                                                                                          \
    CUDA_CHECK(cudaGetLastError());                                                                                            \
}

#define FN_CASE_P8(N, ...)     FN_DENSE_ROW_DISPATCH(N,  8, FN_EPI_NONE,     __VA_ARGS__)
#define FN_CASE_P5(N, ...)     FN_DENSE_ROW_DISPATCH(N,  5, FN_EPI_NONE,     __VA_ARGS__)
#define FN_CASE_P4(N, ...)     FN_DENSE_ROW_DISPATCH(N,  4, FN_EPI_NONE,     __VA_ARGS__)
#define FN_CASE_F16(N, ...)    FN_DENSE_ROW_DISPATCH(N, 16, FN_EPI_NONE,     __VA_ARGS__)
#define FN_CASE_MIX(N, ...)    FN_DENSE_ROW_DISPATCH(N,  9, FN_EPI_NONE,     __VA_ARGS__)
#define FN_CASE_P8_RS(N, ...)  FN_DENSE_ROW_DISPATCH(N,  8, FN_EPI_RELU_SQR, __VA_ARGS__)
#define FN_CASE_P5_RS(N, ...)  FN_DENSE_ROW_DISPATCH(N,  5, FN_EPI_RELU_SQR, __VA_ARGS__)
#define FN_CASE_P4_RS(N, ...)  FN_DENSE_ROW_DISPATCH(N,  4, FN_EPI_RELU_SQR, __VA_ARGS__)
#define FN_CASE_F16_RS(N, ...) FN_DENSE_ROW_DISPATCH(N, 16, FN_EPI_RELU_SQR, __VA_ARGS__)

FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p8,     FN_DENSE_TABLE_P8,    FN_CASE_P8)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p5,     FN_DENSE_TABLE_P5,    FN_CASE_P5)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p4,     FN_DENSE_TABLE_P4,    FN_CASE_P4)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_f16,    FN_DENSE_TABLE_F16,   FN_CASE_F16)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_mixed,  FN_DENSE_TABLE_MIXED, FN_CASE_MIX)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p8_rs,  FN_DENSE_TABLE_RS,    FN_CASE_P8_RS)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p5_rs,  FN_DENSE_TABLE_RS,    FN_CASE_P5_RS)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p4_rs,  FN_DENSE_TABLE_RS,    FN_CASE_P4_RS)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_f16_rs, FN_DENSE_TABLE_RS,    FN_CASE_F16_RS)

#undef FN_CASE_F16_RS
#undef FN_CASE_P4_RS
#undef FN_CASE_P5_RS
#undef FN_CASE_P8_RS
#undef FN_CASE_MIX
#undef FN_CASE_F16
#undef FN_CASE_P4
#undef FN_CASE_P5
#undef FN_CASE_P8
#undef FN_DENSE_DEFINE_LAUNCH
#undef FN_DENSE_ROW_DISPATCH

template <int Q>
static void fn_dense_launch_mix2_192(const int nt, const fn_dense_geom & gm, const fn_dense_job & job,
                                     const int grid, cudaStream_t stream) {
    GGML_ASSERT(gm.tpr == 192 && gm.s == 1);
    switch (nt) {
        case 1: fn_dense_kernel<1, 4, 192, 1, 3, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 2: fn_dense_kernel<2, 4, 192, 1, 3, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 3: fn_dense_kernel<3, 4, 192, 1, 3, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 4: fn_dense_kernel<4, 4, 192, 1, 3, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 5: fn_dense_kernel<5, 4, 192, 1, 2, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 6: fn_dense_kernel<6, 4, 192, 1, 2, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 7: fn_dense_kernel<7, 4, 192, 1, 2, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        case 8: fn_dense_kernel<8, 4, 192, 1, 2, 1, Q, FN_EPI_NONE><<<grid, 192, 0, stream>>>(job); break;
        default: GGML_ABORT("fn_dense_launch_mix2_192: invalid nt");
    }
    CUDA_CHECK(cudaGetLastError());
}

static void fn_dense_launch(const int nt, const fn_dense_geom & gm, const fn_dense_job & job,
                            const int grid, const int q, const int epi, cudaStream_t stream) {
    if (epi == FN_EPI_RELU_SQR) {
        if (q == 5) {
            fn_dense_launch_p5_rs(nt, gm, job, grid, stream);
        } else if (q == 4) {
            fn_dense_launch_p4_rs(nt, gm, job, grid, stream);
        } else if (q == 16) {
            fn_dense_launch_f16_rs(nt, gm, job, grid, stream);
        } else {
            fn_dense_launch_p8_rs(nt, gm, job, grid, stream);
        }
        return;
    }
    if (q == 58) {
        fn_dense_launch_mix2_192<58>(nt, gm, job, grid, stream);
    } else if (q == 56) {
        fn_dense_launch_mix2_192<56>(nt, gm, job, grid, stream);
    } else if (q == 9) {
        fn_dense_launch_mixed(nt, gm, job, grid, stream);
    } else if (q == 5) {
        fn_dense_launch_p5(nt, gm, job, grid, stream);
    } else if (q == 4) {
        fn_dense_launch_p4(nt, gm, job, grid, stream);
    } else if (q == 16) {
        fn_dense_launch_f16(nt, gm, job, grid, stream);
    } else {
        fn_dense_launch_p8(nt, gm, job, grid, stream);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Multi-part reduction for S > 1 (cols = 4096 -> S = 2)

static __global__ void fn_sum_parts(const float * __restrict__ parts, const int np, const int n,
                                    const int epi, const float inv_limit, const float limit,
                                    float * __restrict__ dst, const int dst_stride) {
    constexpr int U  = FN_SUM_U;
    const int     t  = blockIdx.x;
    const int     nt = gridDim.x;
    for (int i0 = 0; i0 < n; i0 += U * FN_ACT_TPB) {
        float v[U][2];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + threadIdx.x + u * FN_ACT_TPB;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                v[u][q] = (q < np && i < n) ? parts[((int64_t) q * nt + t) * n + i] : 0.0f;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + threadIdx.x + u * FN_ACT_TPB;
            if (i < n) {
                float a = v[u][0] + (np > 1 ? v[u][1] : 0.0f);
                if (epi == FN_EPI_RELU_SQR) {
                    a = fn_epi_relu_sqr(a, inv_limit, limit);
                }
                dst[(size_t) t * dst_stride + i] = a;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Job builder & launcher

struct fn_dense_part {
    const char *  w          = nullptr;
    int64_t       rows       = 0;
    int64_t       cols       = 0;
    const float * rowscale   = nullptr;
    int           q          = 8; // 5 (P5), 8 (P8), 4 (P4), 16 (F16)
    int           part       = 0;
    const half *  X          = nullptr;
    int           xstride    = 0;
    const float * xscale     = nullptr;
    float *       dst        = nullptr;
    int           dst_stride = 0;
    float         inv_limit  = 0.0f;
    float         limit      = 0.0f;
};

struct fn_concat_args {
    const float * src   = nullptr;
    float *       dst   = nullptr;
    int           ne0   = 0;
    int           s1    = 0;
    int           d1    = 0;
};

static void fn_dense_q(const int nt, const fn_dense_part * parts, const int n, const int nsm,
                       const int epi, const fn_concat_args * cat, cudaStream_t stream) {
    GGML_ASSERT(n >= 1 && n <= FN_MAX_SEG);
    unsigned mask = 0;
    for (int i = 0; i < n; ++i) {
        if      (parts[i].q == 5)  { mask |= 1u; }
        else if (parts[i].q == 8)  { mask |= 2u; }
        else if (parts[i].q == 4)  { mask |= 4u; }
        else if (parts[i].q == 16) { mask |= 8u; }
        else { GGML_ABORT("fn_dense_q: invalid q=%d", parts[i].q); }
    }
    int q;
    if      (mask == 1u)                                { q = 5;  }
    else if (mask == 2u)                                { q = 8;  }
    else if (mask == 4u)                                { q = 4;  }
    else if (mask == 8u)                                { q = 16; }
    else if (mask == (1u | 2u) && parts[0].cols == 3072) { q = 58; }
    else if (mask == (1u | 8u) && parts[0].cols == 3072) { q = 56; }
    else                                                { q = 9;  }
    GGML_ASSERT(epi == FN_EPI_NONE || (q != 9 && q != 58 && q != 56));

    fn_dense_geom gm;
    GGML_ASSERT(fn_dense_geometry(parts[0].cols, &gm, nt, q, epi));
    const int tile_rows = gm.g * gm.r;

    int ntiles[FN_MAX_SEG];
    int total = 0;
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(parts[i].cols == parts[0].cols && parts[i].rows >= 1 && parts[i].part < gm.s);
        ntiles[i] = (int) ((parts[i].rows + tile_rows - 1) / tile_rows);
        total    += ntiles[i];
    }

    const int mm_blocks = std::max(n, std::min(total, nsm * gm.bps));
    int nb[FN_MAX_SEG];
    int used = 0;
    for (int i = 0; i < n; ++i) {
        nb[i] = std::min(ntiles[i], std::max(1, (int) ((int64_t) mm_blocks * ntiles[i] / total)));
        used += nb[i];
    }
    while (used != mm_blocks) {
        int best = -1;
        for (int i = 0; i < n; ++i) {
            if (used < mm_blocks ? nb[i] >= ntiles[i] : nb[i] <= 1) {
                continue;
            }
            if (best < 0 || (used < mm_blocks
                    ? (int64_t) ntiles[i] * nb[best] > (int64_t) ntiles[best] * nb[i]
                    : (int64_t) ntiles[i] * nb[best] < (int64_t) ntiles[best] * nb[i])) {
                best = i;
            }
        }
        GGML_ASSERT(best >= 0);
        nb[best] += used < mm_blocks ? 1 : -1;
        used     += used < mm_blocks ? 1 : -1;
    }

    fn_dense_job job = {};
    int end = 0;
    for (int i = 0; i < FN_MAX_SEG; ++i) {
        fn_dense_seg & sg = job.seg[i];
        if (i >= n) {
            sg           = job.seg[n - 1];
            sg.ntiles    = 0;
            sg.block_end = mm_blocks;
            continue;
        }
        const fn_dense_part & pt   = parts[i];
        const int64_t         nblk = pt.rows * (pt.cols / FN_QK);
        end += nb[i];
        if (pt.q == 5) {
            sg.W  = pt.w + (size_t) pt.part * gm.tpr * 8;
            sg.QH = (const uint16_t *) (pt.w + (size_t) nblk * 16) + (size_t) pt.part * gm.tpr;
            sg.D  = (const half *)     (pt.w + (size_t) nblk * 20) + (size_t) pt.part * (gm.tpr / 2);
        } else if (pt.q == 8) {
            sg.W  = pt.w + (size_t) pt.part * gm.tpr * 16;
            sg.QH = nullptr;
            sg.D  = (const half *) (pt.w + (size_t) nblk * 32) + (size_t) pt.part * (gm.tpr / 2);
        } else if (pt.q == 4) {
            sg.W  = pt.w + (size_t) pt.part * gm.tpr * 8;
            sg.QH = nullptr;
            sg.D  = (const half *) (pt.w + (size_t) nblk * 16) + (size_t) pt.part * (gm.tpr / 2);
        } else {
            // Q == 16 (F16)
            sg.W  = pt.w + (size_t) pt.part * gm.tpr * 32;
            sg.QH = nullptr;
            sg.D  = nullptr;
        }
        sg.rowscale   = pt.rowscale;
        sg.X          = (const half2 *) pt.X;
        sg.xscale     = pt.xscale;
        sg.dst        = pt.dst;
        sg.xstride    = pt.xstride / 2;
        sg.dst_stride = pt.dst_stride;
        sg.rows       = (int) pt.rows;
        sg.ntiles     = ntiles[i];
        sg.block_end  = end;
        sg.q          = pt.q;
        sg.inv_limit  = pt.inv_limit;
        sg.limit      = pt.limit;
    }

    int grid = mm_blocks;
    if (cat != nullptr && cat->ne0 > 0) {
        job.concat_src = cat->src;
        job.concat_dst = cat->dst;
        job.concat_ne0 = cat->ne0;
        job.concat_s1  = cat->s1;
        job.concat_d1  = cat->d1;
        job.mm_blocks  = mm_blocks;
        grid           = mm_blocks + nt;
    }

    fn_dense_launch(nt, gm, job, grid, q, epi, stream);
}

static void fn_dense(const int nt, const fn_dense_part * parts, const int n, const int nsm,
                     const int epi, const fn_concat_args * cat, cudaStream_t stream) {
    GGML_ASSERT(n >= 1 && n <= FN_MAX_SEG);
    if (n == 1 || fn_mixed_enabled()) {
        fn_dense_q(nt, parts, n, nsm, epi, cat, stream);
        return;
    }
    fn_dense_part group[FN_MAX_SEG];
    static const int widths[4] = { 5, 8, 4, 16 };
    const fn_concat_args * pending_cat = cat;
    for (int pass = 0; pass < 4; ++pass) {
        int m = 0;
        for (int i = 0; i < n; ++i) {
            if (parts[i].q == widths[pass]) {
                group[m++] = parts[i];
            }
        }
        if (m == n) {
            fn_dense_q(nt, parts, n, nsm, epi, pending_cat, stream);
            return;
        }
        if (m > 0) {
            fn_dense_q(nt, group, m, nsm, epi, pending_cat, stream);
            pending_cat = nullptr;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Weight resolution (planar P5/P8/P4 or native F16)

static bool fn_weight_info(const ggml_tensor * w, int * out_q, const float ** out_rowscale) {
    if (w == nullptr || w->data == nullptr) {
        return false;
    }
    ggml_cuda_fn_nm_plane plane;
    if (ggml_cuda_fn_nm_planar(w, &plane)) {
        if (out_q != nullptr) {
            *out_q = (plane.kind == GGML_CUDA_FN_PLANE_P5) ? 5 :
                     (plane.kind == GGML_CUDA_FN_PLANE_P4) ? 4 : 8;
        }
        if (out_rowscale != nullptr) {
            *out_rowscale = plane.rowscale;
        }
        return true;
    }
    if (fn_f16_enabled() && w->type == GGML_TYPE_F16 &&
        w->buffer != nullptr && w->view_src == nullptr &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
        (((uintptr_t) w->data) & 15u) == 0 &&
        w->ne[1] >= 1 && w->ne[1] <= INT_MAX && fn_dense_geometry(w->ne[0])) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (fn_is_sm60(cc) && ggml_backend_buffer_get_type(w->buffer) == ggml_backend_cuda_buffer_type(dev)) {
            if (out_q != nullptr) {
                *out_q = 16;
            }
            if (out_rowscale != nullptr) {
                *out_rowscale = nullptr;
            }
            return true;
        }
    }
    return false;
}

static fn_dense_part fn_dense_part_of(const ggml_tensor * w, const int q, const float * rowscale,
                                      const int part, const fn_act_slot & x, float * dst, const int64_t dst_stride,
                                      const float inv_limit = 0.0f, const float limit = 0.0f) {
    fn_dense_part pt;
    pt.w          = (const char *) w->data;
    pt.rows       = w->ne[1];
    pt.cols       = w->ne[0];
    pt.rowscale   = rowscale;
    pt.q          = q;
    pt.part       = part;
    pt.X          = fn_act_X(x);
    pt.xstride    = x.n;
    pt.xscale     = fn_act_xs(x);
    pt.dst        = dst;
    pt.dst_stride = (int) dst_stride;
    pt.inv_limit  = inv_limit;
    pt.limit      = limit;
    return pt;
}

static void fn_dense_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const int q, const float * rowscale,
                          const fn_act_slot & x, const int nt, const int epi, const float inv_limit, const float limit,
                          float * dst, const int64_t dst_stride, const fn_concat_args * cat) {
    fn_dense_geom gm;
    GGML_ASSERT(fn_dense_geometry(w->ne[0], &gm, nt, q, FN_EPI_NONE) && gm.s == 2);
    const int rows = (int) w->ne[1];
    GGML_ASSERT(x.n == w->ne[0]);
    ggml_cuda_pool_alloc<float> parts(ctx.pool(), (size_t) gm.s * nt * rows);
    fn_dense_part pt[2];
    for (int c = 0; c < gm.s; ++c) {
        pt[c]   = fn_dense_part_of(w, q, rowscale, c, x, parts.get() + (size_t) c * nt * rows, rows);
        pt[c].X = fn_act_X(x) + (size_t) c * (x.n / gm.s);
    }
    fn_dense(nt, pt, gm.s, ggml_cuda_info().devices[ctx.device].nsm, FN_EPI_NONE, cat, ctx.stream());
    fn_sum_parts<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>(
        parts.get(), gm.s, rows, epi, inv_limit, limit, dst, (int) dst_stride);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------
// Public MUL_MAT & epilogue APIs

bool ggml_cuda_fn_nm_mul_mat_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_fn_nm_enabled() || src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    int           q        = 0;
    const float * rowscale = nullptr;
    if (!fn_weight_info(src0, &q, &rowscale)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1] ||
        dst->ne[1] != src1->ne[1] || dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_vec = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const int64_t max_v = (q == 16) ? FN_MAX_T : (4 * FN_MAX_T);
    if (n_vec < 1 || n_vec > max_v) {
        return false;
    }
    const bool flat = (src1->ne[2] == 1 && src1->ne[3] == 1)
        ? true
        : (ggml_is_contiguous(src1) && src0->ne[2] == 1 && src0->ne[3] == 1);
    return flat && src0->ne[1] >= 1 && fn_dense_geometry(src0->ne[0]);
}

static void fn_mul_mat_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            ggml_tensor * dst, const int epi, const float inv_limit, const float limit) {
    int           q        = 0;
    const float * rowscale = nullptr;
    GGML_ASSERT(fn_weight_info(src0, &q, &rowscale));

    fn_dense_geom gm;
    GGML_ASSERT(fn_dense_geometry(src0->ne[0], &gm));

    const int     cols  = (int) src0->ne[0];
    const int     nsm   = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t s1    = src1->nb[1] / sizeof(float);
    const int64_t sd    = dst->nb[1] / sizeof(float);
    const int64_t n_vec = src1->ne[1] * src1->ne[2] * src1->ne[3];

    if (n_vec <= FN_MAX_T) {
        const int  nt = (int) n_vec;
        fn_act_ref xref(ctx.pool());
        fn_act_get(ctx, src1, (const float *) src1->data, s1, cols, nt, xref);
        if (gm.s > 1) {
            fn_dense_wide(ctx, src0, q, rowscale, xref.get(), nt, epi, inv_limit, limit,
                          (float *) dst->data, sd, nullptr);
        } else {
            const fn_dense_part pt = fn_dense_part_of(src0, q, rowscale, 0, xref.get(), (float *) dst->data, sd,
                                                      inv_limit, limit);
            fn_dense(nt, &pt, 1, nsm, epi, nullptr, ctx.stream());
        }
        if (fn_ranges_overlap(dst->data, fn_tensor_span(dst), src1->data, fn_tensor_span(src1))) {
            ctx.fn_act_invalidate_overlap(dst->data, fn_tensor_span(dst));
        }
        return;
    }

    // Multi-pass for FN_MAX_T < n_vec <= 4 * FN_MAX_T (planar weights).
    fn_act_slot x;
    ggml_cuda_pool_alloc<char> xm(ctx.pool(), (size_t) FN_MAX_T * cols * sizeof(half) + FN_MAX_T * sizeof(float));
    x.mem = xm.get();
    x.n   = cols;
    for (int64_t c0 = 0; c0 < n_vec; c0 += FN_MAX_T) {
        const int nt = (int) std::min<int64_t>(FN_MAX_T, n_vec - c0);
        fn_act_h16<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>(
            (const float *) src1->data + c0 * s1, s1, cols, fn_gain(cols), fn_act_X(x), fn_act_xs(x));
        CUDA_CHECK(cudaGetLastError());
        if (gm.s > 1) {
            fn_dense_wide(ctx, src0, q, rowscale, x, nt, epi, inv_limit, limit,
                          (float *) dst->data + c0 * sd, sd, nullptr);
        } else {
            const fn_dense_part pt = fn_dense_part_of(src0, q, rowscale, 0, x, (float *) dst->data + c0 * sd, sd,
                                                      inv_limit, limit);
            fn_dense(nt, &pt, 1, nsm, epi, nullptr, ctx.stream());
        }
    }
    if (fn_ranges_overlap(dst->data, fn_tensor_span(dst), src1->data, fn_tensor_span(src1))) {
        ctx.fn_act_invalidate_overlap(dst->data, fn_tensor_span(dst));
    }
}

void ggml_cuda_fn_nm_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    fn_mul_mat_impl(ctx, src0, src1, dst, FN_EPI_NONE, 0.0f, 0.0f);
}

bool ggml_cuda_fn_mul_mat_relu_sqr_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return ggml_cuda_fn_nm_mul_mat_supported(src0, src1, dst);
}

void ggml_cuda_fn_mul_mat_relu_sqr(ggml_backend_cuda_context & ctx,
                                   const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                   const float inv_limit, const float limit) {
    fn_mul_mat_impl(ctx, src0, src1, dst, FN_EPI_RELU_SQR, inv_limit, limit);
}

bool ggml_cuda_fn_mul_mat_concat_supported(const ggml_tensor * mm, const ggml_tensor * prefix, const ggml_tensor * comb) {
    if (!ggml_cuda_fn_nm_enabled() || mm == nullptr || prefix == nullptr || comb == nullptr) {
        return false;
    }
    if (mm->op != GGML_OP_MUL_MAT || comb->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(comb, 0) != 0 || comb->src[0] != prefix || comb->src[1] != mm) {
        return false;
    }
    if (prefix == mm || comb == prefix || comb == mm) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (src0 == nullptr || src1 == nullptr || src1->ne[1] < 1 || src1->ne[1] > FN_MAX_T ||
        src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_fn_nm_mul_mat_supported(src0, src1, mm)) {
        return false;
    }
    if (prefix->type != GGML_TYPE_F32 || comb->type != GGML_TYPE_F32 ||
        prefix->ne[2] != 1 || prefix->ne[3] != 1 || comb->ne[2] != 1 || comb->ne[3] != 1) {
        return false;
    }
    if (prefix->ne[0] < 1 || prefix->ne[0] > INT_MAX ||
        prefix->ne[1] != mm->ne[1] || comb->ne[1] != mm->ne[1] ||
        comb->ne[0] != prefix->ne[0] + mm->ne[0]) {
        return false;
    }
    if (prefix->nb[0] != sizeof(float) || (prefix->nb[1] % sizeof(float)) != 0 ||
        comb->nb[0] != sizeof(float) || (comb->nb[1] % sizeof(float)) != 0 ||
        !ggml_is_contiguous(comb)) {
        return false;
    }
    if ((prefix->nb[1] / sizeof(float)) > (size_t) INT_MAX ||
        (comb->nb[1] / sizeof(float)) > (size_t) INT_MAX) {
        return false;
    }
    if (prefix->data != nullptr && comb->data != nullptr &&
        fn_ranges_overlap(prefix->data, fn_tensor_span(prefix), comb->data, fn_tensor_span(comb))) {
        return false;
    }
    return true;
}

void ggml_cuda_fn_mul_mat_concat(ggml_backend_cuda_context & ctx,
                                 const ggml_tensor * mm, const ggml_tensor * prefix, ggml_tensor * comb) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    int           q        = 0;
    const float * rowscale = nullptr;
    GGML_ASSERT(fn_weight_info(src0, &q, &rowscale));

    fn_dense_geom gm;
    GGML_ASSERT(fn_dense_geometry(src0->ne[0], &gm));

    const int     cols = (int) src0->ne[0];
    const int     nt   = (int) src1->ne[1];
    const int     nsm  = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t s1   = src1->nb[1] / sizeof(float);
    const int64_t sd   = comb->nb[1] / sizeof(float);

    fn_act_ref xref(ctx.pool());
    fn_act_get(ctx, src1, (const float *) src1->data, s1, cols, nt, xref);

    fn_concat_args cat;
    cat.src = (const float *) prefix->data;
    cat.dst = (float *) comb->data;
    cat.ne0 = (int) prefix->ne[0];
    cat.s1  = (int) (prefix->nb[1] / sizeof(float));
    cat.d1  = (int) sd;

    float * mm_dst = (float *) comb->data + prefix->ne[0];
    if (gm.s > 1) {
        fn_dense_wide(ctx, src0, q, rowscale, xref.get(), nt, FN_EPI_NONE, 0.0f, 0.0f, mm_dst, sd, &cat);
    } else {
        const fn_dense_part pt = fn_dense_part_of(src0, q, rowscale, 0, xref.get(), mm_dst, sd);
        fn_dense(nt, &pt, 1, nsm, FN_EPI_NONE, &cat, ctx.stream());
    }

    if (fn_ranges_overlap(comb->data, fn_tensor_span(comb), src1->data, fn_tensor_span(src1))) {
        ctx.fn_act_invalidate_overlap(comb->data, fn_tensor_span(comb));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Multi-segment MUL_MAT run matching (view/noop-skipping) & hazard-checked graph reorder

static int fn_next_compute_node(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && (cgraph->nodes[j] == nullptr || ggml_cuda_is_view_or_noop(cgraph->nodes[j]))) {
        ++j;
    }
    return j;
}

// True if MUL_MAT at mm_idx feeds an immediately following GLU, [softcap->]RELU->SQR, or CONCAT(dim=0)
// that should stay fused with it rather than being pulled into a generic multi-MM launch.
static bool fn_mm_has_fused_consumer(const ggml_cgraph * cgraph, const int mm_idx) {
    const ggml_tensor * mm = cgraph->nodes[mm_idx];
    const int n1 = fn_next_compute_node(cgraph, mm_idx + 1);
    if (n1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * c1 = cgraph->nodes[n1];
    if (c1->op == GGML_OP_GLU && (c1->src[0] == mm || c1->src[1] == mm)) {
        return true;
    }
    if (c1->op == GGML_OP_CONCAT && ggml_get_op_params_i32(c1, 0) == 0 && c1->src[1] == mm) {
        return true;
    }
    if (c1->op == GGML_OP_UNARY && ggml_get_unary_op(c1) == GGML_UNARY_OP_RELU && c1->src[0] == mm) {
        const int n2 = fn_next_compute_node(cgraph, n1 + 1);
        if (n2 < cgraph->n_nodes && cgraph->nodes[n2]->op == GGML_OP_SQR && cgraph->nodes[n2]->src[0] == c1) {
            return true;
        }
    }
    if (c1->op == GGML_OP_SCALE && c1->src[0] == mm) {
        const int n2 = fn_next_compute_node(cgraph, n1 + 1);
        const int n3 = n2 < cgraph->n_nodes ? fn_next_compute_node(cgraph, n2 + 1) : cgraph->n_nodes;
        const int n4 = n3 < cgraph->n_nodes ? fn_next_compute_node(cgraph, n3 + 1) : cgraph->n_nodes;
        const int n5 = n4 < cgraph->n_nodes ? fn_next_compute_node(cgraph, n4 + 1) : cgraph->n_nodes;
        if (n5 < cgraph->n_nodes &&
            cgraph->nodes[n2]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[n2]) == GGML_UNARY_OP_TANH &&
            cgraph->nodes[n3]->op == GGML_OP_SCALE &&
            cgraph->nodes[n4]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[n4]) == GGML_UNARY_OP_RELU &&
            cgraph->nodes[n5]->op == GGML_OP_SQR) {
            return true;
        }
    }
    return false;
}

int ggml_cuda_fn_nm_mul_mat_run_match(const ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_fn_nm_enabled() || cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * first = cgraph->nodes[i];
    if (first == nullptr || first->op != GGML_OP_MUL_MAT || first->src[0] == nullptr || first->src[1] == nullptr ||
        ggml_is_empty(first) || ggml_get_src_scale(first, 0) != nullptr || ggml_get_src_scale(first, 1) != nullptr) {
        return 0;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1->ne[1] < 1 || src1->ne[1] > FN_MAX_T || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }
    fn_dense_geom gm;
    if (!ggml_cuda_fn_nm_mul_mat_supported(first->src[0], src1, first) ||
        !fn_dense_geometry(first->src[0]->ne[0], &gm) || gm.s != 1) {
        return 0;
    }

    int                 idxs[FN_MAX_SEG];
    const ggml_tensor * mms[FN_MAX_SEG];
    idxs[0] = i;
    mms[0]  = first;
    int count = 1;
    int j     = i + 1;

    while (count < FN_MAX_SEG && j < cgraph->n_nodes) {
        while (j < cgraph->n_nodes && cgraph->nodes[j] != nullptr && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes) {
            break;
        }
        const ggml_tensor * cand = cgraph->nodes[j];
        if (cand == nullptr || cand->op != GGML_OP_MUL_MAT || cand->src[0] == nullptr ||
            cand->src[1] != src1 || cand->src[0]->ne[0] != first->src[0]->ne[0] ||
            cand->flags != first->flags || ggml_is_empty(cand) ||
            ggml_get_src_scale(cand, 0) != nullptr || ggml_get_src_scale(cand, 1) != nullptr ||
            !ggml_cuda_fn_nm_mul_mat_supported(cand->src[0], cand->src[1], cand)) {
            break;
        }
        bool hazard = false;
        for (int a = 0; a < count; ++a) {
            if (cand->src[0] == mms[a]) {
                hazard = true;
                break;
            }
            if (cand->data != nullptr && mms[a]->data != nullptr &&
                fn_ranges_overlap(cand->data, fn_tensor_span(cand), mms[a]->data, fn_tensor_span(mms[a]))) {
                hazard = true;
                break;
            }
        }
        if (hazard) {
            break;
        }
        idxs[count] = j;
        mms[count]  = cand;
        ++count;
        ++j;
    }

    // Do not steal the trailing MUL_MAT if it feeds an immediately following fused consumer (GLU / RELU_SQR / CONCAT).
    while (count >= 2 && fn_mm_has_fused_consumer(cgraph, idxs[count - 1])) {
        --count;
    }

    // Also guard against stealing an earlier MUL_MAT whose output feeds an immediately following GLU.
    if (count >= 2) {
        const int next = fn_next_compute_node(cgraph, idxs[count - 1] + 1);
        if (next < cgraph->n_nodes && cgraph->nodes[next]->op == GGML_OP_GLU) {
            const ggml_tensor * glu = cgraph->nodes[next];
            for (int a = 0; a < count; ++a) {
                if (glu->src[0] == mms[a] || glu->src[1] == mms[a]) {
                    count = a;
                    break;
                }
            }
        }
    }

    if (count < 2) {
        return 0;
    }
    return idxs[count - 1] - i + 1;
}

void ggml_cuda_fn_nm_mul_mat_run(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    GGML_ASSERT(n >= 2 && nodes != nullptr && nodes[0] != nullptr);
    const ggml_tensor * src1 = nodes[0]->src[1];
    const int           cols = (int) src1->ne[0];
    const int           nt   = (int) src1->ne[1];
    const int64_t       s1   = src1->nb[1] / sizeof(float);

    fn_act_ref xref(ctx.pool());
    fn_act_get(ctx, src1, (const float *) src1->data, s1, cols, nt, xref);

    fn_dense_part pt[FN_MAX_SEG];
    int           n_seg = 0;
    bool          overlap_src1 = false;
    const size_t  src1_span    = fn_tensor_span(src1);

    for (int j = 0; j < n; ++j) {
        ggml_tensor * nd = nodes[j];
        if (nd == nullptr || ggml_cuda_is_view_or_noop(nd)) {
            continue;
        }
        GGML_ASSERT(nd->op == GGML_OP_MUL_MAT && n_seg < FN_MAX_SEG);
        int           q        = 0;
        const float * rowscale = nullptr;
        GGML_ASSERT(fn_weight_info(nd->src[0], &q, &rowscale));
        pt[n_seg++] = fn_dense_part_of(nd->src[0], q, rowscale, 0, xref.get(),
                                       (float *) nd->data, nd->nb[1] / sizeof(float));
        if (fn_ranges_overlap(nd->data, fn_tensor_span(nd), src1->data, src1_span)) {
            overlap_src1 = true;
        }
    }
    GGML_ASSERT(n_seg >= 2 && n_seg <= FN_MAX_SEG);
    fn_dense(nt, pt, n_seg, ggml_cuda_info().devices[ctx.device].nsm, FN_EPI_NONE, nullptr, ctx.stream());

    if (overlap_src1) {
        ctx.fn_act_invalidate_overlap(src1->data, src1_span);
    }
}

static const ggml_tensor * fn_view_root(const ggml_tensor * t) {
    int depth = 0;
    while (t != nullptr && t->view_src != nullptr && ++depth <= 32) {
        t = t->view_src;
    }
    return t;
}

static bool fn_tensor_aliases(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a == b || fn_view_root(a) == fn_view_root(b)) {
        return true;
    }
    if (a->data != nullptr && b->data != nullptr &&
        fn_ranges_overlap(a->data, fn_tensor_span(a), b->data, fn_tensor_span(b))) {
        return true;
    }
    return false;
}

// True if moving `cand` (at index j) up to index `insert_pos` is free of RAW/WAR/WAW hazards
// with every intermediate node in [insert_pos, j - 1].
static bool fn_can_hoist_mm(const ggml_cgraph * cgraph, const int insert_pos, const int j) {
    const ggml_tensor * cand = cgraph->nodes[j];
    const ggml_tensor * w    = cand->src[0];
    const ggml_tensor * x    = cand->src[1];
    for (int k = insert_pos; k < j; ++k) {
        const ggml_tensor * m = cgraph->nodes[k];
        if (m == nullptr) {
            continue;
        }
        // Check if m writes to x or w (RAW hazard) or if m aliases cand (WAW hazard).
        if (!ggml_cuda_is_view_or_noop(m)) {
            if (fn_tensor_aliases(m, x) || fn_tensor_aliases(m, w) || fn_tensor_aliases(m, cand)) {
                return false;
            }
            if (m->op == GGML_OP_CPY && m->src[1] != nullptr &&
                (fn_tensor_aliases(m->src[1], x) || fn_tensor_aliases(m->src[1], w) || fn_tensor_aliases(m->src[1], cand))) {
                return false;
            }
            if (m->op == GGML_OP_SET_ROWS && m->src[2] != nullptr &&
                (fn_tensor_aliases(m->src[2], x) || fn_tensor_aliases(m->src[2], w) || fn_tensor_aliases(m->src[2], cand))) {
                return false;
            }
        }
        // Check if m reads a buffer overlapping cand (WAR hazard when buffers are already allocated).
        if (cand->data != nullptr) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (m->src[s] != nullptr && fn_tensor_aliases(m->src[s], cand)) {
                    return false;
                }
            }
        }
    }
    return true;
}

void ggml_cuda_fn_nm_reorder(ggml_cgraph * cgraph) {
    if (!ggml_cuda_fn_nm_enabled() || !fn_reorder_enabled() || cgraph == nullptr) {
        return;
    }
    const int max_dist = 96;
    const auto candidate = [](const ggml_tensor * node) -> bool {
        if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 ||
            ggml_is_empty(node) || node->src[0] == nullptr || node->src[1] == nullptr ||
            ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
            return false;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        const bool wtype_ok = (w->type == GGML_TYPE_Q5_0 && fn_p5_enabled()) ||
                              (w->type == GGML_TYPE_Q8_0 && fn_p8_enabled()) ||
                              (w->type == GGML_TYPE_Q4_0 && fn_p4_enabled()) ||
                              (w->type == GGML_TYPE_F16  && fn_f16_enabled());
        if (!wtype_ok || w->buffer == nullptr || w->view_src != nullptr ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
        fn_dense_geom gm;
        if (!fn_dense_geometry(w->ne[0], &gm) || gm.s != 1) {
            return false;
        }
        return x->type == GGML_TYPE_F32 && x->ne[1] >= 1 && x->ne[1] <= FN_MAX_T &&
               x->ne[2] == 1 && x->ne[3] == 1;
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!candidate(cgraph->nodes[i]) || fn_mm_has_fused_consumer(cgraph, i)) {
            continue;
        }
        const ggml_tensor * first = cgraph->nodes[i];
        int n_mm = 1;
        int pos  = i + 1;
        // Skip already-adjacent same-input MUL_MATs (and any view/no-op nodes between them).
        while (pos < cgraph->n_nodes && n_mm < FN_MAX_SEG) {
            int nxt = fn_next_compute_node(cgraph, pos);
            if (nxt >= cgraph->n_nodes) {
                break;
            }
            const ggml_tensor * nd = cgraph->nodes[nxt];
            if (!candidate(nd) || nd->src[1] != first->src[1] ||
                nd->src[0]->ne[0] != first->src[0]->ne[0] || nd->flags != first->flags ||
                fn_mm_has_fused_consumer(cgraph, nxt)) {
                break;
            }
            ++n_mm;
            pos = nxt + 1;
        }

        // Hoist later same-input MUL_MATs up to `pos` if hazard-free.
        for (int j = pos; j < cgraph->n_nodes && j <= i + max_dist && n_mm < FN_MAX_SEG; ++j) {
            ggml_tensor * node = cgraph->nodes[j];
            if (!candidate(node) || node->src[1] != first->src[1] ||
                node->src[0]->ne[0] != first->src[0]->ne[0] || node->flags != first->flags ||
                fn_mm_has_fused_consumer(cgraph, j)) {
                continue;
            }
            if (!fn_can_hoist_mm(cgraph, pos, j)) {
                continue;
            }
            for (int q = j; q > pos; --q) {
                cgraph->nodes[q] = cgraph->nodes[q - 1];
            }
            cgraph->nodes[pos] = node;
            ++pos;
            ++n_mm;
        }
        i = pos - 1;
    }
}
