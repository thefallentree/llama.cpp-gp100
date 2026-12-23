// MXFP4 MUL_MAT_ID kernels for GP100 (sm_60) using native half2 HFMA2.
//
// GP100 has no __dp4a and runs F2F/I2F at quarter rate, while half2 HFMA2 runs at full rate (2 MACs/instr).
// block_mxfp4 (17 B, QK_MXFP4 = 32):
//   - e       : E8M0 shared exponent (byte 0); scale = ggml_cuda_e8m0_to_fp32(e)
//   - qs[0..15]: low nibble -> element j (0..15), high nibble -> element j + 16 (16..31)
// Real E2M1 FP16 magnitudes (= kvalues_mxfp4 * 0.5f):
//   {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} = {0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600}
//   with sign bit 0x8000 for indices 8..15 (index 8 cleared to +0.0h in lut256).
// Multiplying E2M1 values directly by ggml_cuda_e8m0_to_fp32(e) avoids an extra * 0.5f and stays far below FP16 max
// (max per-block sum of 16 pairs with |x| <= 1.0 is 16 * 6.0 = 96.0 per lane, 192.0 combined << 65504).
//
// K % 256 == 0 implies 8 blocks/chunk = 136 bytes (always 8-byte aligned for contiguous rows), even for K = 768
// (nb01 = 408 B, 408 % 16 == 8). All global weight loads use aligned 4B (uint32_t) or 8B (uint2) accesses with
// running offsets — never misaligned uint4 and never get_int_b1.
//
// Env kill-switches / tuning:
//   GGML_CUDA_MMID_MXFP4_VEC_SM60  (default 1): 0 disables decode GEMV (dst->ne[2] <= 8)
//   GGML_CUDA_MMID_MXFP4_GEMM_SM60 (default 1): 0 disables prefill GEMM (dst->ne[2] > 8)
//   GGML_CUDA_MMID_MXFP4_DEDUP     (default 0): 1 enables T=2..8 expert dedup in decode (unset + B16=1 + DEDUP_MIN_TOK>0 auto-enables at T>=DEDUP_MIN_TOK)
//   GGML_CUDA_MMID_MXFP4_DEDUP_MIN_TOK (default 0): min n_tokens for auto-enabling dedup when B16=1 and DEDUP is unset (0 disables auto-dedup)
//   GGML_CUDA_MMID_MXFP4_B16       (default 0): 1 enables B16 decode dispatch (shfl2_even/shfl4/auto-dedup); 0 uses B15 (blk2/shfl2)
//   GGML_CUDA_MMID_MXFP4_SHFL4     (default 0): 1 enables 4-row/subwarp shfl4 decode kernel under B16=1 (0 uses shfl2/shfl2_even)
//   GGML_CUDA_MMID_MXFP4_SHFL      (default 1): 0 disables register-shuffle !GROUPED ALIGN8 decode GEMV
//   GGML_CUDA_MMID_MXFP4_SHFL2     (default 1): 0 disables 2-row-per-subwarp register-shuffle decode GEMV
//   GGML_CUDA_MMID_MXFP4_SHFL2_PRMT(default 0): 1 uses register PRMT instead of 1 KB smem lut256 in shfl2
//   GGML_CUDA_MMID_MXFP4_SHFL2_NW  (default 0): 0=auto (4), or 2/4 warps per block override for shfl2
//   GGML_CUDA_MMID_MXFP4_SHFL2_TAIL(default 0): 1 uses coalesced 4B-aligned shfl2+tail for K%256!=0 / !align8
//   GGML_CUDA_MMID_MXFP4_BLK2_COALESCED (default 1): 0 disables 4B-aligned coalesced SMEM-staged blk2 decode loader
//   GGML_CUDA_MMID_MXFP4_VEC_FUSED_ACT (default 0): 1 fuses decode up_exps->down_exps act_cache pack in shfl2
//   GGML_CUDA_MMID_MXFP4_DECODE_INLINE_ACT (default 0): 1 enables inline FP32->half2 SMEM act convert in decode (shfl2/blk2)
//   GGML_CUDA_MMID_MXFP4_PRMT      (default 0): 1 replaces 1 KB smem lut256 with register PRMT decode (shfl1/vec/GEMM)
//   GGML_CUDA_MMID_MXFP4_K64NORM   (default 1): 0 disables K=64 shared-scale normalization + single epilogue in GEMM
//   GGML_CUDA_MMID_MXFP4_TILE      (default 0): 0=auto (36+ -> 148, else 129; 1324 when TN24_3BKT=1), or 16/24/32/124/129/148/1324
//   GGML_CUDA_MMID_MXFP4_TN16      (default 1): 0 disables TN=16 ragged tail tiles (falls back to TN=32)
//   GGML_CUDA_MMID_MXFP4_TN48      (default 1): 0 disables TN=48+16 mixed tiles for large prefill (n_assign>=36*ne02)
//   GGML_CUDA_MMID_MXFP4_TN24_3BKT (default 0): 1 enables 3-bucket tile_mode=1324 (TN=32/24/16); 0 uses 129
//   GGML_CUDA_MMID_MXFP4_TN24_TM128(default 1): 1 uses TM=128,NT=256,RPT=4,NJ=3 for TN=24 bucket; 0 uses TM=64,NT=128
//   GGML_CUDA_MMID_MXFP4_TN16_NT   (default 128): 128 uses <128,4,2> TN=16 kernel, 64 uses <64,4,4> TN=16 kernel
//   GGML_CUDA_MMID_MXFP4_META_CACHE(default 1): 0 disables cross-op (up_exps -> down_exps) ids sort/tile metadata cache
//   GGML_CUDA_MMID_MXFP4_PERSIST   (default 1): 0 disables persistent tile-consumer grid (restores t_max CTAs/row-tile)
//   GGML_CUDA_MMID_MXFP4_PERSIST_X (default 0): 0=auto (2 * nsm), or explicit persistent tile-consumer slot count
//   GGML_CUDA_MMID_MXFP4_TM128     (default 1): 0 disables TM=128,TN=32,NT=256,RPT=4,NJ=4 kernel for ne01 % 128 == 0
//   GGML_CUDA_MMID_MXFP4_TM128_UNALIGNED (default 0): 1 allows TM=128 for ne01 % 64 == 0 (e.g. ne01=704)
//   GGML_CUDA_MMID_MXFP4_TM128_HYBRID (default 1): 1 runs (ne01/128) TM=128 tiles + 1 TM=64 tail tile when ne01 % 128 == 64
//   GGML_CUDA_MMID_MXFP4_TM128_TN48 (default 0): 1 enables TM=128,TN=48,NT=384,RPT=4,NJ=4 kernel for tile_mode=148
//   GGML_CUDA_MMID_MXFP4_TN16_TM128 (default 0): 1 enables TM=128,TN=16,NT=256,RPT=4,NJ=2 kernel for tile_mode=129/1324 TN=16 bucket
//   GGML_CUDA_MMID_MXFP4_FUSED_UP_DOWN_ACT (default 1): 0 disables fused up_exps->down_exps SMEM activation quantize/cache
//   GGML_CUDA_MMID_MXFP4_SKIP_UP_DST (default 1): 0 re-enables writing up_exps fp32 dst when fused act store is active
//   GGML_CUDA_MMID_MXFP4_COALESCED_STORE (default 1): 0 disables ws-staged coalesced 128B warp stores in prefill GEMM
//   GGML_CUDA_MMID_MXFP4_UNIFIED   (default 0): 1 packs tile_mode=129 big+small tiles into one persistent TM=128 launch
//   GGML_CUDA_MMID_MXFP4_UNIQUE_ACT (default 1): 1 quantizes n_tokens unique rows for ne11==1 prefill and gathers via ids_src1
//   GGML_CUDA_MMID16_RELU_SQR      (default 1): 0 disables fused [softcap ->] relu -> sqr epilogue
//   GGML_CUDA_PMX4                 (default 1): 0 disables in-place per-expert planar MXFP4 repack & keeps 17 B AoS path
//   GGML_CUDA_PMX4_DEDUP           (default 0): 1 enables 2-row/subwarp T=2..8 token-expert dedup in PMX4 decode (or N>=2 sets min T)
//   GGML_CUDA_PMX4_R4              (default 1): 1 enables 4-row/subwarp (RPB=64, single-wave at T=2..8) PMX4 decode kernel
//   GGML_CUDA_PMX4_PREFILL_SMALL_M (default 1): 1 (=2) or 2..4 routes rem<=M prefill tiles in PMX4 to register-direct kernel (0 disables)
//   GGML_CUDA_PMX4_FUSE_WRED       (default 1): 0 disables fused PMX4 down_exps + MOE_WEIGHTED_RED epilogue
//   GGML_CUDA_PMX4_DEBUG           (default 0): 1 logs repacked PMX4 weight tensors, decode WRED rejects & first hits to stderr

#include "mmid-mxfp4-sm60.cuh"
#include "common-float.cuh"
#include "common-reduce.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#define MMID_MXFP4_TM        64
#define MMID_MXFP4_LDS       36   // words per shared row: 32 half2 + 4 pad keeps LDS.128 16B-aligned
#define MMID_MXFP4_MAX_EXP   1024
#define MMID_MXFP4_MAX_USED  1024
#define MMID_MXFP4_VEC_MAX_T 8
#define MMID_MXFP4_DEDUP_MAX 1024
#define MMID_MXFP4_ROW_STRIDE 48  // uint32_t words per decode row staging buffer (conflict-free STS.64 + LDS.32)
#define MMID_MXFP4_META_MAX_DEV 16

struct mmid_mxfp4_meta_cache {
    std::mutex   mtx;
    int32_t *    ptr         = nullptr;
    size_t       cap         = 0;
    half2 *      act_xh      = nullptr;
    float *      act_xs      = nullptr;
    size_t       act_cap_xh  = 0;
    size_t       act_cap_xs  = 0;
    cudaStream_t stream      = nullptr;
    const void * ids_data    = nullptr;
    const void * up_dst_data = nullptr;
    int64_t      si1         = 0;
    int64_t      up_sd1      = 0;
    int64_t      up_sd2      = 0;
    int          ne02        = 0;
    int          n_used      = 0;
    int          n_tokens    = 0;
    int          up_ne01     = 0;
    int          tile_mode   = 0;
    bool         unified     = false;
    bool         valid           = false;
    bool         act_valid       = false;
    // Dedicated small decode act_cache buffers (isolated from prefill act_xh/act_xs so CUDA graphs never see a realloc/free).
    half2 *      vec_act_xh      = nullptr;
    float *      vec_act_xs      = nullptr;
    size_t       vec_act_cap_xh  = 0;
    size_t       vec_act_cap_xs  = 0;
    cudaStream_t vec_stream      = nullptr;
    const void * vec_ids_data    = nullptr;
    const void * vec_up_dst_data = nullptr;
    int64_t      vec_si1         = 0;
    int64_t      vec_up_sd1      = 0;
    int64_t      vec_up_sd2      = 0;
    int          vec_ne02        = 0;
    int          vec_n_used      = 0;
    int          vec_n_tokens    = 0;
    int          vec_up_ne01     = 0;
    bool         vec_act_valid   = false;
    bool         vec_act_captured = false;
    // Dedicated fixed-size PMX4 decode dedup scratch buffer (pre-allocated in ggml_cuda_pmx4_optimize, capture-safe).
    int32_t *    pmx4_dedup_buf      = nullptr;
    size_t       pmx4_dedup_cap      = 0;
    cudaStream_t pmx4_dedup_stream   = nullptr;
    const void * pmx4_dedup_ids_data = nullptr;
    int64_t      pmx4_dedup_si1      = 0;
    int          pmx4_dedup_ne02     = 0;
    int          pmx4_dedup_n_used   = 0;
    int          pmx4_dedup_n_tokens = 0;
    bool         pmx4_dedup_valid    = false;
    bool         pmx4_dedup_captured = false;
};

static mmid_mxfp4_meta_cache g_mmid_mxfp4_meta_cache[MMID_MXFP4_META_MAX_DEV];

static bool mxfp4_env_enabled(const char * name, const bool def) {
    const char * v = getenv(name);
    return v == nullptr ? def : (atoi(v) != 0);
}

// =================================================================================================
// In-place per-expert planar MXFP4 (PMX4) weight registry & chunked repack (0 MiB persistent VRAM)
//
// Inside each expert e (base = w->data + e * nb02, guaranteed 16B-aligned since data%16==0 & nb02%16==0):
//   - QS plane: base + 0,                 size = ne01 * nb_row * 16 B  (uint4 at qs_base[row * nb_row + ib])
//   - E  plane: base + ne01 * nb_row * 16, size = ne01 * nb_row      B  (uint8_t at e_base[row * nb_row + ib])
// Total size per expert == ne01 * nb_row * 17 == nb02 exactly.
// =================================================================================================

struct pmx4_plane_entry {
    int     device = 0;
    int64_t ne00   = 0;
    int64_t ne01   = 0;
    int64_t ne02   = 0;
    size_t  nb02   = 0;
};

static std::mutex                                        g_pmx4_mutex;
static std::unordered_map<const void *, pmx4_plane_entry> g_pmx4_planes;
static std::atomic<int>                                  g_pmx4_n_planes { 0 };

bool ggml_cuda_pmx4_enabled() {
    static const bool enabled = mxfp4_env_enabled("GGML_CUDA_PMX4", true);
    return enabled;
}

bool ggml_cuda_pmx4_is_planar(const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr || t->type != GGML_TYPE_MXFP4 ||
            g_pmx4_n_planes.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_pmx4_mutex);
    return g_pmx4_planes.find(t->data) != g_pmx4_planes.end();
}

void ggml_cuda_pmx4_release(const void * base, const size_t size) {
    if (base == nullptr || size == 0 || g_pmx4_n_planes.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const char * b0 = (const char *) base;
    const char * b1 = b0 + size;
    std::lock_guard<std::mutex> lock(g_pmx4_mutex);
    for (auto it = g_pmx4_planes.begin(); it != g_pmx4_planes.end();) {
        const char * p = (const char *) it->first;
        if (p >= b0 && p < b1) {
            it = g_pmx4_planes.erase(it);
        } else {
            ++it;
        }
    }
    g_pmx4_n_planes.store((int) g_pmx4_planes.size(), std::memory_order_relaxed);
}

static __global__ void pmx4_repack_experts_kernel(
        const char * __restrict__ src,
        char * __restrict__ dst,
        const int64_t n_exp,
        const int64_t nblk_exp) {
    const int64_t total = n_exp * nblk_exp;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t le  = idx / nblk_exp;
    const int64_t blk = idx - le * nblk_exp;
    const size_t  nb02 = (size_t) nblk_exp * sizeof(block_mxfp4);

    const uint8_t * sb = (const uint8_t *) (src + (size_t) idx * sizeof(block_mxfp4));
    const uint8_t   eb = sb[0];
    const uint8_t * qs = sb + 1;
    const uint32_t  q0 = (uint32_t) qs[0]  | ((uint32_t) qs[1]  << 8) | ((uint32_t) qs[2]  << 16) | ((uint32_t) qs[3]  << 24);
    const uint32_t  q1 = (uint32_t) qs[4]  | ((uint32_t) qs[5]  << 8) | ((uint32_t) qs[6]  << 16) | ((uint32_t) qs[7]  << 24);
    const uint32_t  q2 = (uint32_t) qs[8]  | ((uint32_t) qs[9]  << 8) | ((uint32_t) qs[10] << 16) | ((uint32_t) qs[11] << 24);
    const uint32_t  q3 = (uint32_t) qs[12] | ((uint32_t) qs[13] << 8) | ((uint32_t) qs[14] << 16) | ((uint32_t) qs[15] << 24);

    char * dst_exp = dst + (size_t) le * nb02;
    ((uint4 *) dst_exp)[blk] = make_uint4(q0, q1, q2, q3);
    ((uint8_t *) (dst_exp + (size_t) nblk_exp * 16))[blk] = eb;
}

static bool pmx4_all_consumers_mul_mat_id_src0(const ggml_cgraph * cgraph, const ggml_tensor * w) {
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
            const char * se = sb + ggml_nbytes(s);
            const bool overlaps = (sb < we && wb < se) || s->view_src == w;
            if (!overlaps) {
                continue;
            }
            if (!(nd->op == GGML_OP_MUL_MAT_ID && j == 0 && s->data == w->data &&
                  s->type == w->type &&
                  s->ne[0] == w->ne[0] && s->ne[1] == w->ne[1] &&
                  s->ne[2] == w->ne[2] && s->ne[3] == 1 &&
                  s->nb[0] == w->nb[0] && s->nb[1] == w->nb[1] && s->nb[2] == w->nb[2] &&
                  nd->type == GGML_TYPE_F32 &&
                  nd->src[1] != nullptr && nd->src[1]->type == GGML_TYPE_F32 &&
                  nd->src[2] != nullptr && nd->src[2]->type == GGML_TYPE_I32 &&
                  ggml_get_src_scale(nd, 0) == nullptr)) {
                return false;
            }
        }
    }
    return true;
}

static bool pmx4_node_eligible(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    if (w == nullptr || w->type != GGML_TYPE_MXFP4 ||
            w->data == nullptr || w->buffer == nullptr || w->view_src != nullptr) {
        return false;
    }
    if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx.device)) {
        return false;
    }
    if (w->ne[0] < QK_MXFP4 || (w->ne[0] % QK_MXFP4) != 0 ||
            w->ne[1] < 1 || w->ne[2] < 1 || w->ne[2] > MMID_MXFP4_MAX_EXP || w->ne[3] != 1) {
        return false;
    }
    const int64_t nb_row   = w->ne[0] / QK_MXFP4;
    const size_t  exp_nb01 = (size_t) nb_row * sizeof(block_mxfp4);
    const size_t  exp_nb02 = (size_t) w->ne[1] * exp_nb01;
    if (w->nb[0] != sizeof(block_mxfp4) || w->nb[1] != exp_nb01 || w->nb[2] != exp_nb02) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(w->data) % 16) != 0 || (exp_nb02 % 16) != 0) {
        return false;
    }
    if (w->ne[1] * nb_row >= ((int64_t) 1 << 31)) {
        return false;
    }
    return true;
}

void ggml_cuda_pmx4_optimize(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_pmx4_enabled() || cgraph == nullptr) {
        return;
    }
    const int dev = ctx.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return;
    }

    ggml_cuda_set_device(dev);
    cudaStream_t stream = ctx.stream();
    {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        if (cap_err != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        if (cap_status != cudaStreamCaptureStatusNone) {
            return;
        }
    }

    static const bool debug_pmx4 = mxfp4_env_enabled("GGML_CUDA_PMX4_DEBUG", false);
    bool    synced       = false;
    bool    has_planar   = false;
    int64_t max_act_ne01 = 0;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!pmx4_node_eligible(ctx, node)) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        {
            std::lock_guard<std::mutex> lock(g_pmx4_mutex);
            if (g_pmx4_planes.count(w->data) != 0) {
                has_planar = true;
                if (w->ne[1] > max_act_ne01) {
                    max_act_ne01 = w->ne[1];
                }
                continue;
            }
        }
        if (!pmx4_all_consumers_mul_mat_id_src0(cgraph, w)) {
            continue;
        }
        if (!synced) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            synced = true;
        }

        const int64_t nb_row   = w->ne[0] / QK_MXFP4;
        const int64_t nblk_exp = w->ne[1] * nb_row;
        const size_t  nb02     = w->nb[2];
        const int64_t ne02     = w->ne[2];
        GGML_ASSERT(nb02 == (size_t) nblk_exp * sizeof(block_mxfp4));

        // Chunked in-place repack using <= 32 MiB temporary device buffer (falls back to 1 expert if VRAM is tight).
        const size_t  max_chunk_bytes = (size_t) 32 << 20;
        int64_t       chunk_experts   = std::max<int64_t>(1, std::min<int64_t>(ne02, (int64_t) (max_chunk_bytes / nb02)));
        if (chunk_experts > 64) {
            chunk_experts = 64;
        }
        char * tmp = nullptr;
        if (cudaMalloc((void **) &tmp, (size_t) chunk_experts * nb02) != cudaSuccess) {
            (void) cudaGetLastError();
            chunk_experts = 1;
            if (cudaMalloc((void **) &tmp, nb02) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
        }

        for (int64_t e0 = 0; e0 < ne02; e0 += chunk_experts) {
            const int64_t n_exp   = std::min<int64_t>(chunk_experts, ne02 - e0);
            char *        dst_ptr = (char *) w->data + (size_t) e0 * nb02;
            CUDA_CHECK(cudaMemcpyAsync(tmp, dst_ptr, (size_t) n_exp * nb02, cudaMemcpyDeviceToDevice, stream));
            const int64_t total_blk = n_exp * nblk_exp;
            const unsigned int grid = (unsigned int) ((total_blk + 255) / 256);
            pmx4_repack_experts_kernel<<<grid, 256, 0, stream>>>(tmp, dst_ptr, n_exp, nblk_exp);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp));

        pmx4_plane_entry entry;
        entry.device = dev;
        entry.ne00   = w->ne[0];
        entry.ne01   = w->ne[1];
        entry.ne02   = ne02;
        entry.nb02   = nb02;
        {
            std::lock_guard<std::mutex> lock(g_pmx4_mutex);
            g_pmx4_planes[w->data] = entry;
            g_pmx4_n_planes.store((int) g_pmx4_planes.size(), std::memory_order_relaxed);
        }
        has_planar = true;
        if (w->ne[1] > max_act_ne01) {
            max_act_ne01 = w->ne[1];
        }
        if (debug_pmx4) {
            fprintf(stderr, "pmx4: repacked %s [%lld x %lld x %lld] (%zu B/exp) on device %d\n",
                    w->name, (long long) w->ne[0], (long long) w->ne[1], (long long) ne02, nb02, dev);
        }
    }

    // Pre-allocate capture-safe PMX4 dedup scratch (20 KiB) & decode vec_act buffers BEFORE any CUDA graph capture.
    if (has_planar && dev < MMID_MXFP4_META_MAX_DEV) {
        mmid_mxfp4_meta_cache & cache = g_mmid_mxfp4_meta_cache[dev];
        std::lock_guard<std::mutex> lock(cache.mtx);
        const size_t need_dedup = (size_t) (2 + 5 * MMID_MXFP4_DEDUP_MAX);
        if (!cache.pmx4_dedup_captured && (cache.pmx4_dedup_buf == nullptr || cache.pmx4_dedup_cap < need_dedup)) {
            if (cache.pmx4_dedup_buf != nullptr) {
                CUDA_CHECK(cudaFree(cache.pmx4_dedup_buf));
                cache.pmx4_dedup_buf = nullptr;
                cache.pmx4_dedup_cap = 0;
            }
            int32_t * new_buf = nullptr;
            if (cudaMalloc((void **) &new_buf, need_dedup * sizeof(int32_t)) == cudaSuccess) {
                cache.pmx4_dedup_buf = new_buf;
                cache.pmx4_dedup_cap = need_dedup;
            } else {
                (void) cudaGetLastError();
            }
        }

        static const bool fused_act_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_FUSED_UP_DOWN_ACT", true);
        if (fused_act_enabled && !cache.vec_act_captured) {
            const size_t max_blocks = (size_t) std::max<int64_t>(32, (max_act_ne01 + 31) / 32);
            const size_t alloc_xh   = (size_t) MMID_MXFP4_VEC_MAX_T * 16 * max_blocks * 16;
            const size_t alloc_xs   = (size_t) MMID_MXFP4_VEC_MAX_T * 16 * max_blocks;
            if (cache.vec_act_xh == nullptr || cache.vec_act_cap_xh < alloc_xh) {
                if (cache.vec_act_xh != nullptr) {
                    CUDA_CHECK(cudaFree(cache.vec_act_xh));
                    cache.vec_act_xh     = nullptr;
                    cache.vec_act_cap_xh = 0;
                }
                half2 * new_xh = nullptr;
                if (cudaMalloc((void **) &new_xh, alloc_xh * sizeof(half2)) == cudaSuccess) {
                    cache.vec_act_xh     = new_xh;
                    cache.vec_act_cap_xh = alloc_xh;
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (cache.vec_act_xh != nullptr && (cache.vec_act_xs == nullptr || cache.vec_act_cap_xs < alloc_xs)) {
                if (cache.vec_act_xs != nullptr) {
                    CUDA_CHECK(cudaFree(cache.vec_act_xs));
                    cache.vec_act_xs     = nullptr;
                    cache.vec_act_cap_xs = 0;
                }
                float * new_xs = nullptr;
                if (cudaMalloc((void **) &new_xs, alloc_xs * sizeof(float)) == cudaSuccess) {
                    cache.vec_act_xs     = new_xs;
                    cache.vec_act_cap_xs = alloc_xs;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    }
}

// Optional fused epilogue matching build_relu_clamp (softcap_f32 + op_relu_sqr) bit-for-bit:
//   - limit > 0: y = tanhf(inv_limit * v) * limit; out = max(y, 0)^2  (exact shortcut: v <= 0 or NaN -> 0)
//   - limit <= 0: out = max(v, 0)^2
template <bool FUSE_RELU_SQR>
static __device__ __forceinline__ float mxfp4_epilogue(
        const float v, const float inv_limit, const float limit) {
    if constexpr (FUSE_RELU_SQR) {
        if (limit > 0.0f) {
            if (!(v > 0.0f)) {
                return 0.0f;
            }
            const float r = tanhf(inv_limit * v) * limit;
            return r * r;
        }
        const float r = fmaxf(v, 0.0f);
        return r * r;
    } else {
        GGML_UNUSED_VARS(inv_limit, limit);
        return v;
    }
}

static __device__ __forceinline__ uint32_t mxfp4_u32(const half2 v) {
    uint32_t r;
    memcpy(&r, &v, sizeof(r));
    return r;
}

static __device__ __forceinline__ half2 mxfp4_h2(const uint32_t v) {
    half2 r;
    memcpy(&r, &v, sizeof(r));
    return r;
}

// Decode one MXFP4 byte (lo nibble -> low half, hi nibble -> high half) into real E2M1 FP16 via PRMT.
// Bits 8..31 of b are ignored by all masks, so shifted words can be passed directly.
static __device__ __forceinline__ uint32_t mxfp4_decode_byte_prmt(const uint32_t b) {
    const uint32_t sel = ((b << 4) & 0x0070u) | ((b << 8) & 0x7000u);
    const uint32_t mag = __byte_perm(0x3e3c3800u, 0x46444240u, sel);
    const uint32_t sgn = ((b << 12) & 0x00008000u) | ((b << 24) & 0x80000000u);
    return mag | sgn;
}

// Populate 1 KB shared-memory lookup table lut256[b] = half2(e2m1(b & 0xF), e2m1(b >> 4)).
// Clears -0.0h (code 8) to +0.0h so every entry matches kvalues_mxfp4 * 0.5f bit-for-bit.
template <int NT>
static __device__ __forceinline__ void mxfp4_init_lut256_ct(uint32_t * __restrict__ lut256, const int tid) {
#pragma unroll
    for (int i = tid; i < 256; i += NT) {
        const uint32_t b = (uint32_t) i;
        uint32_t v = mxfp4_decode_byte_prmt(b);
        if ((b & 0x0Fu) == 8u) {
            v &= 0xFFFF0000u;
        }
        if ((b & 0xF0u) == 0x80u) {
            v &= 0x0000FFFFu;
        }
        lut256[i] = v;
    }
}

static __device__ __forceinline__ void mxfp4_init_lut256(uint32_t * __restrict__ lut256, const int tid, const int nt) {
    for (int i = tid; i < 256; i += nt) {
        const uint32_t b = (uint32_t) i;
        uint32_t v = mxfp4_decode_byte_prmt(b);
        if ((b & 0x0Fu) == 8u) {
            v &= 0xFFFF0000u;
        }
        if ((b & 0xF0u) == 0x80u) {
            v &= 0x0000FFFFu;
        }
        lut256[i] = v;
    }
}

template <bool USE_PRMT>
static __device__ __forceinline__ uint4 mxfp4_decode_u4(const uint32_t q, const uint32_t * __restrict__ lut256) {
    if constexpr (USE_PRMT) {
        return make_uint4(
            mxfp4_decode_byte_prmt(q),
            mxfp4_decode_byte_prmt(q >> 8),
            mxfp4_decode_byte_prmt(q >> 16),
            mxfp4_decode_byte_prmt(q >> 24));
    } else {
        const uint32_t o0 = (q <<  2) & 0x3FCu;
        const uint32_t o1 = (q >>  6) & 0x3FCu;
        const uint32_t o2 = (q >> 14) & 0x3FCu;
        const uint32_t o3 = (q >> 22) & 0x3FCu;
        const char * base = (const char *) lut256;
        return make_uint4(
            *(const uint32_t *) (base + o0),
            *(const uint32_t *) (base + o1),
            *(const uint32_t *) (base + o2),
            *(const uint32_t *) (base + o3));
    }
}

static __device__ __forceinline__ half2 mxfp4_hfma2_u4(const uint4 wv, const uint4 xv, half2 hacc) {
    hacc = __hfma2(mxfp4_h2(wv.x), mxfp4_h2(xv.x), hacc);
    hacc = __hfma2(mxfp4_h2(wv.y), mxfp4_h2(xv.y), hacc);
    hacc = __hfma2(mxfp4_h2(wv.z), mxfp4_h2(xv.z), hacc);
    hacc = __hfma2(mxfp4_h2(wv.w), mxfp4_h2(xv.w), hacc);
    return hacc;
}

static __device__ __forceinline__ half2 mxfp4_hfma2_u2(const uint2 wv, const uint2 xv, half2 hacc) {
    hacc = __hfma2(mxfp4_h2(wv.x), mxfp4_h2(xv.x), hacc);
    hacc = __hfma2(mxfp4_h2(wv.y), mxfp4_h2(xv.y), hacc);
    return hacc;
}

static __device__ __forceinline__ uint4 mxfp4_scale_u4(const uint4 v, const half2 s) {
    return make_uint4(
        mxfp4_u32(__hmul2(mxfp4_h2(v.x), s)),
        mxfp4_u32(__hmul2(mxfp4_h2(v.y), s)),
        mxfp4_u32(__hmul2(mxfp4_h2(v.z), s)),
        mxfp4_u32(__hmul2(mxfp4_h2(v.w), s)));
}

static __device__ __forceinline__ float2 mxfp4_hsum_pair(const half2 a, const half2 b) {
    const uint32_t ua  = mxfp4_u32(a);
    const uint32_t ub  = mxfp4_u32(b);
    const half2    lo2 = mxfp4_h2(__byte_perm(ua, ub, 0x5410u));
    const half2    hi2 = mxfp4_h2(__byte_perm(ua, ub, 0x7632u));
    return __half22float2(__hadd2(lo2, hi2));
}

// Extract one 17-byte block_mxfp4 from 5 contiguous 4B-aligned uint32_t words starting at byte offset -s (s in 0..3).
//   s == 0: e at w0.b0, qs at w0.b1..w4.b0
//   s == 1: e at w0.b1, qs at w0.b2..w4.b1
//   s == 2: e at w0.b2, qs at w0.b3..w4.b2
//   s == 3: e at w0.b3, qs at w1.b0..w4.b3 (must bypass __funnelshift_r because shift 32 wraps to 0)
static __device__ __forceinline__ void mxfp4_extract_block(
        const uint32_t w0, const uint32_t w1, const uint32_t w2, const uint32_t w3, const uint32_t w4,
        const int s, uint8_t & e, uint32_t & q0, uint32_t & q1, uint32_t & q2, uint32_t & q3) {
    e = (uint8_t) ((w0 >> (8 * s)) & 0xFFu);
    if (s == 3) {
        q0 = w1;
        q1 = w2;
        q2 = w3;
        q3 = w4;
    } else {
        const uint32_t sh = (uint32_t) ((s + 1) * 8);
        q0 = __funnelshift_r(w0, w1, sh);
        q1 = __funnelshift_r(w1, w2, sh);
        q2 = __funnelshift_r(w2, w3, sh);
        q3 = __funnelshift_r(w3, w4, sh);
    }
}

// =================================================================================================
// Activation conversion: per-32-element block -> 16 half2 pairs in (j, j+16) order + float scale.
// 1 warp converts 2 blocks (64 floats = 256 B coalesced float2 read -> 128 B coalesced uint2 write).
// =================================================================================================
template <bool ALIGN8, bool K64NORM = false>
static __device__ __forceinline__ void mxfp4_convert_pair_64(
        const float * __restrict__ x64, half2 * __restrict__ xh32, float * __restrict__ xs2, const int lane) {
    float2 v;
    if constexpr (ALIGN8) {
        v = ((const float2 *) x64)[lane];
    } else {
        v = make_float2(x64[2 * lane], x64[2 * lane + 1]);
    }
    float amax = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = (K64NORM ? 16 : 8); off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, K64NORM ? 32 : 16));
    }
    const bool  nz = amax > 1e-30f;
    const float s  = nz ? amax : 1.0f;
    const float id = nz ? (1.0f / amax) : 0.0f;
    const uint32_t own = mxfp4_u32(make_half2(__float2half(v.x * id), __float2half(v.y * id)));
    const uint32_t hi  = __shfl_down_sync(0xffffffffu, own, 8, 16);
    const int sub = lane >> 4;   // 0 or 1 (which 32-elem block in this 64-elem chunk)
    const int l16 = lane & 15;
    if (l16 < 8) {
        uint2 o;
        o.x = __byte_perm(own, hi, 0x5410u); // (x[2l],   x[2l+16])
        o.y = __byte_perm(own, hi, 0x7632u); // (x[2l+1], x[2l+17])
        ((uint2 *) (xh32 + sub * 16))[l16] = o;
    }
    if (l16 == 0) {
        xs2[sub] = s;
    }
}

// Cooperatively convert one FP32 row (n_blocks * 32 elements, n_blocks even & <= 32) into SMEM (s_xh, s_xs)
// using the exact bit-identical mxfp4_convert_pair_64<ALIGN8, false> lane mapping as mmid_mxfp4_convert_act_rows.
// All NWARPS warps execute uniformly over kb so __shfl_*_sync(0xffffffffu, ...) is unconditionally safe.
template <int NWARPS>
static __device__ __forceinline__ void mxfp4_convert_row_to_smem(
        const float * __restrict__ x_row, half2 * __restrict__ s_xh, float * __restrict__ s_xs,
        const int n_blocks, const int tid) {
    const int  wid    = tid >> 5;
    const int  lane   = tid & 31;
    const int  nkb64  = n_blocks >> 1;
    const bool align8 = (reinterpret_cast<uintptr_t>(x_row) & 7u) == 0;
    for (int kb = wid; kb < nkb64; kb += NWARPS) {
        if (align8) {
            mxfp4_convert_pair_64<true,  false>(x_row + kb * 64, s_xh + kb * 32, s_xs + kb * 2, lane);
        } else {
            mxfp4_convert_pair_64<false, false>(x_row + kb * 64, s_xh + kb * 32, s_xs + kb * 2, lane);
        }
    }
}

// Direct (tok, ch) activation conversion without ids_src1 indirection (used by decode and UNIQUE_ACT ne11==1 prefill).
// Grid: ((nkb64 + 3) / 4, n_tokens * ne11), Block: 128 (4 warps, 1 warp per 64-elem chunk).
template <bool ALIGN8, bool K64NORM = false>
static __global__ void mmid_mxfp4_convert_act_rows(
        const float * __restrict__ src1, half2 * __restrict__ xh, float * __restrict__ xs,
        const int64_t s11, const int64_t s12, const int ne11, const int nkb64) {
#if defined(FP16_AVAILABLE)
    const int row  = blockIdx.y;
    const int tok  = ne11 == 1 ? row : (row / ne11);
    const int ch   = ne11 == 1 ? 0   : (row - tok * ne11);
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb   = blockIdx.x * 4 + wid;
    if (kb >= nkb64) {
        return;
    }
    const float * x  = src1 + (int64_t) tok * s12 + (int64_t) ch * s11 + kb * 64;
    const int64_t bo = (int64_t) row * (nkb64 * 2) + kb * 2;
    mxfp4_convert_pair_64<ALIGN8, K64NORM>(x, xh + bo * 16, xs + bo, lane);
#else
    GGML_UNUSED_VARS(src1, xh, xs, s11, s12, ne11, nkb64);
    NO_DEVICE_CODE;
#endif
}

// Per-32-element block activation conversion for odd nb_row (ne00 % 64 == 32) in PMX4 decode.
// Grid: ((n_blocks + 3) / 4, n_tokens * ne11), Block: 128 (4 warps, 1 warp per 32-elem block).
static __global__ void mmid_mxfp4_convert_act_blocks32(
        const float * __restrict__ src1, half2 * __restrict__ xh, float * __restrict__ xs,
        const int64_t s11, const int64_t s12, const int ne11, const int n_blocks) {
#if defined(FP16_AVAILABLE)
    const int row  = blockIdx.y;
    const int tok  = ne11 == 1 ? row : (row / ne11);
    const int ch   = ne11 == 1 ? 0   : (row - tok * ne11);
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * 4 + wid;
    if (b >= n_blocks) {
        return;
    }
    const float    v     = src1[(int64_t) tok * s12 + (int64_t) ch * s11 + (int64_t) b * 32 + lane];
    const float    amax  = warp_reduce_max<32>(fabsf(v));
    const bool     nz    = amax > 1e-30f;
    const float    s     = nz ? amax : 1.0f;
    const float    id    = nz ? (1.0f / amax) : 0.0f;
    const half     qh    = __float2half(v * id);
    const uint32_t qh_u  = (uint32_t) __half_as_ushort(qh);
    const uint32_t qh_hu = __shfl_down_sync(0xffffffffu, qh_u, 16, 32);
    const int64_t  bo    = (int64_t) row * n_blocks + b;
    if (lane < 16) {
        xh[bo * 16 + lane] = mxfp4_h2(qh_u | (qh_hu << 16));
    }
    if (lane == 0) {
        xs[bo] = s;
    }
#else
    GGML_UNUSED_VARS(src1, xh, xs, s11, s12, ne11, n_blocks);
    NO_DEVICE_CODE;
#endif
}

// Prefill activation conversion: expert-sorted compact rows indexed by ids_src1.
// Grid: n_assign, Block: 128 (4 warps).
template <bool ALIGN8, bool K64NORM>
static __global__ void mmid_mxfp4_convert_act_sorted(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ bounds_end, half2 * __restrict__ xh, float * __restrict__ xs,
        const int64_t s11, const int64_t s12, const int ne11, const int nkb64) {
#if defined(FP16_AVAILABLE)
    const int c = blockIdx.x;
    if (c >= *bounds_end) {
        return;
    }
    const int idx  = ids_src1[c];
    const int tok  = ne11 == 1 ? idx : (idx / ne11);
    const int ch   = ne11 == 1 ? 0   : (idx - tok * ne11);
    const float * x = src1 + (int64_t) tok * s12 + (int64_t) ch * s11;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw   = blockDim.x >> 5;
    const int64_t row_base = (int64_t) c * (nkb64 * 2);
    for (int kb = wid; kb < nkb64; kb += nw) {
        mxfp4_convert_pair_64<ALIGN8, K64NORM>(x + kb * 64, xh + (row_base + kb * 2) * 16, xs + row_base + kb * 2, lane);
    }
#else
    GGML_UNUSED_VARS(src1, ids_src1, bounds_end, xh, xs, s11, s12, ne11, nkb64);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Path 1: Decode GEMV (dst->ne[2] <= 8)
// 8 lanes per row (4 rows per warp), 100% lane utilization for every K % 256 == 0 (incl. K=768).
// Each 256-elem chunk = 8 blocks = 136 bytes = 17 uint2 (8B aligned) or 34 uint32_t (4B aligned).
// =================================================================================================

// Single-block deterministic dedup for small decode batches (T=2..8, n_assign <= 1024, n_experts <= 1024).
// Writes meta[0]=n_unique, meta[1]=n_skip, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits.
static __global__ void mmid_mxfp4_dedup_decode(
        const int32_t * __restrict__ ids, const int64_t si1,
        const int n_experts, const int n_used, const int n_assign,
        int32_t * __restrict__ meta,
        int32_t * __restrict__ uniq_exp, int32_t * __restrict__ uniq_off, int32_t * __restrict__ uniq_cnt,
        int32_t * __restrict__ packed_hits, int32_t * __restrict__ skip_hits) {
    __shared__ int32_t s_e[MMID_MXFP4_DEDUP_MAX];
    __shared__ int32_t s_head[MMID_MXFP4_MAX_EXP];
    __shared__ int32_t s_cnt[MMID_MXFP4_DEDUP_MAX];
    __shared__ int32_t s_cur[MMID_MXFP4_DEDUP_MAX];

    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_head[e] = -1;
    }
    for (int i = tid; i < n_assign; i += blockDim.x) {
        const int tok  = i / n_used;
        const int slot = i - tok * n_used;
        s_e[i] = ids[(int64_t) tok * si1 + slot];
    }
    __syncthreads();

    if (tid == 0) {
        int n_uniq = 0;
        int n_skip = 0;
        int tok    = 0;
        int slot   = 0;
        for (int i = 0; i < n_assign; ++i) {
            const int e      = s_e[i];
            const int packed = (tok << 16) | slot;
            if (++slot == n_used) {
                slot = 0;
                ++tok;
            }
            if (e < 0 || e >= n_experts) {
                skip_hits[n_skip++] = packed;
                continue;
            }
            int u = s_head[e];
            if (u < 0) {
                u = n_uniq++;
                s_head[e] = u;
                uniq_exp[u] = e;
                s_cnt[u] = 0;
            }
            s_cnt[u]++;
        }
        int off = 0;
        for (int u = 0; u < n_uniq; ++u) {
            const int c = s_cnt[u];
            uniq_off[u] = off;
            uniq_cnt[u] = c;
            s_cur[u] = off;
            off += c;
        }
        tok  = 0;
        slot = 0;
        for (int i = 0; i < n_assign; ++i) {
            const int e      = s_e[i];
            const int packed = (tok << 16) | slot;
            if (++slot == n_used) {
                slot = 0;
                ++tok;
            }
            if (e >= 0 && e < n_experts) {
                const int u = s_head[e];
                packed_hits[s_cur[u]++] = packed;
            }
        }
        meta[0] = n_uniq;
        meta[1] = n_skip;
    }
}

template <bool ALIGN8>
static __device__ __forceinline__ void mxfp4_vec_load_chunk(
        const char * __restrict__ row_base, const int chunk, const int lane_k, const bool row_ok,
        uint2 & u0, uint2 & u1, uint2 & u2,
        uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3, uint32_t & a4) {
    if (!row_ok) {
        return;
    }
    if constexpr (ALIGN8) {
        const uint2 * rp2 = (const uint2 *) row_base + chunk * 17;
        u0 = __ldg(rp2 + lane_k);
        u1 = __ldg(rp2 + lane_k + 8);
        if (lane_k == 0) {
            u2 = __ldg(rp2 + 16);
        }
        GGML_UNUSED_VARS(a0, a1, a2, a3, a4);
    } else {
        const uint32_t * rp4 = (const uint32_t *) row_base + chunk * 34;
        a0 = __ldg(rp4 + lane_k);
        a1 = __ldg(rp4 + lane_k + 8);
        a2 = __ldg(rp4 + lane_k + 16);
        a3 = __ldg(rp4 + lane_k + 24);
        if (lane_k < 2) {
            a4 = __ldg(rp4 + 32 + lane_k);
        }
        GGML_UNUSED_VARS(u0, u1, u2);
    }
}

template <bool ALIGN8>
static __device__ __forceinline__ void mxfp4_vec_store_chunk(
        uint32_t * __restrict__ srow, const int lane_k, const bool row_ok,
        const uint2 u0, const uint2 u1, const uint2 u2,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t a4) {
    if (!row_ok) {
        return;
    }
    if constexpr (ALIGN8) {
        uint2 * sr2 = (uint2 *) srow;
        sr2[lane_k]     = u0;
        sr2[lane_k + 8] = u1;
        if (lane_k == 0) {
            sr2[16] = u2;
        }
    } else {
        srow[lane_k]      = a0;
        srow[lane_k + 8]  = a1;
        srow[lane_k + 16] = a2;
        srow[lane_k + 24] = a3;
        if (lane_k < 2) {
            srow[32 + lane_k] = a4;
        }
    }
}

template <bool USE_PRMT>
static __device__ __forceinline__ float mxfp4_vec_dot_block(
        const uint32_t q0, const uint32_t q1, const uint32_t q2, const uint32_t q3,
        const uint4 * __restrict__ xh_blk4, const uint32_t * __restrict__ lut256) {
    half2 hacc = make_half2(0.0f, 0.0f);
    hacc = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0, lut256), __ldg(xh_blk4 + 0), hacc);
    hacc = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1, lut256), __ldg(xh_blk4 + 1), hacc);
    hacc = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2, lut256), __ldg(xh_blk4 + 2), hacc);
    hacc = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3, lut256), __ldg(xh_blk4 + 3), hacc);
    return __half2float(__hadd(__low2half(hacc), __high2half(hacc)));
}

// Compute dot products for up to 4 active hits sharing the decoded weights in registers (strictly STACK=0).
template <bool USE_PRMT, int NH>
static __device__ __forceinline__ void mxfp4_vec_dot_block_multi(
        const uint32_t q0, const uint32_t q1, const uint32_t q2, const uint32_t q3,
        const float dw, const int b, const int n_blocks, const uint32_t * __restrict__ lut256,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int xrow0, const int xrow1, const int xrow2, const int xrow3,
        const bool ok1, const bool ok2, const bool ok3,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const uint4 w0 = mxfp4_decode_u4<USE_PRMT>(q0, lut256);
    const uint4 w1 = mxfp4_decode_u4<USE_PRMT>(q1, lut256);
    const uint4 w2 = mxfp4_decode_u4<USE_PRMT>(q2, lut256);
    const uint4 w3 = mxfp4_decode_u4<USE_PRMT>(q3, lut256);

    const uint4 * xp0 = (const uint4 *) (xh + ((int64_t) xrow0 * n_blocks + b) * 16);
    half2 h0 = make_half2(0.0f, 0.0f);
    h0 = mxfp4_hfma2_u4(w0, __ldg(xp0 + 0), h0);
    h0 = mxfp4_hfma2_u4(w1, __ldg(xp0 + 1), h0);
    h0 = mxfp4_hfma2_u4(w2, __ldg(xp0 + 2), h0);
    h0 = mxfp4_hfma2_u4(w3, __ldg(xp0 + 3), h0);
    acc0 += dw * xs[(int64_t) xrow0 * n_blocks + b] * __half2float(__hadd(__low2half(h0), __high2half(h0)));

    if constexpr (NH >= 2) {
        if (ok1) {
            const uint4 * xp1 = (const uint4 *) (xh + ((int64_t) xrow1 * n_blocks + b) * 16);
            half2 h1 = make_half2(0.0f, 0.0f);
            h1 = mxfp4_hfma2_u4(w0, __ldg(xp1 + 0), h1);
            h1 = mxfp4_hfma2_u4(w1, __ldg(xp1 + 1), h1);
            h1 = mxfp4_hfma2_u4(w2, __ldg(xp1 + 2), h1);
            h1 = mxfp4_hfma2_u4(w3, __ldg(xp1 + 3), h1);
            acc1 += dw * xs[(int64_t) xrow1 * n_blocks + b] * __half2float(__hadd(__low2half(h1), __high2half(h1)));
        }
    }
    if constexpr (NH >= 4) {
        if (ok2) {
            const uint4 * xp2 = (const uint4 *) (xh + ((int64_t) xrow2 * n_blocks + b) * 16);
            half2 h2 = make_half2(0.0f, 0.0f);
            h2 = mxfp4_hfma2_u4(w0, __ldg(xp2 + 0), h2);
            h2 = mxfp4_hfma2_u4(w1, __ldg(xp2 + 1), h2);
            h2 = mxfp4_hfma2_u4(w2, __ldg(xp2 + 2), h2);
            h2 = mxfp4_hfma2_u4(w3, __ldg(xp2 + 3), h2);
            acc2 += dw * xs[(int64_t) xrow2 * n_blocks + b] * __half2float(__hadd(__low2half(h2), __high2half(h2)));
        }
        if (ok3) {
            const uint4 * xp3 = (const uint4 *) (xh + ((int64_t) xrow3 * n_blocks + b) * 16);
            half2 h3 = make_half2(0.0f, 0.0f);
            h3 = mxfp4_hfma2_u4(w0, __ldg(xp3 + 0), h3);
            h3 = mxfp4_hfma2_u4(w1, __ldg(xp3 + 1), h3);
            h3 = mxfp4_hfma2_u4(w2, __ldg(xp3 + 2), h3);
            h3 = mxfp4_hfma2_u4(w3, __ldg(xp3 + 3), h3);
            acc3 += dw * xs[(int64_t) xrow3 * n_blocks + b] * __half2float(__hadd(__low2half(h3), __high2half(h3)));
        }
    }
    GGML_UNUSED_VARS(xrow1, xrow2, xrow3, ok1, ok2, ok3, acc1, acc2, acc3);
}

// Decode GEMV kernel:
//   GROUPED == false: blockIdx.y indexes flat assignment [0, n_tokens * n_used), reads ids directly (T=1 or dedup=0).
//   GROUPED == true : blockIdx.y indexes unique expert [0, n_unique) or tail skip-zero slots [n_assign - n_skip, n_assign).
template <int NWARPS, bool GROUPED, bool ALIGN8, bool USE_PRMT, bool FUSE_RELU_SQR>
static __global__ void __launch_bounds__(NWARPS * 32)
mmvq_mxfp4_sm60_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        const int32_t * __restrict__ meta,
        const int32_t * __restrict__ uniq_exp, const int32_t * __restrict__ uniq_off, const int32_t * __restrict__ uniq_cnt,
        const int32_t * __restrict__ packed_hits, const int32_t * __restrict__ skip_hits,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int n_chunks, const int ne11, const int n_used, const int n_assign,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit) {
#if defined(FP16_AVAILABLE)
    constexpr int NT  = NWARPS * 32;
    constexpr int RPB = NWARPS * 4;

    const int tid          = threadIdx.x;
    const int lane_k       = tid & 7;      // 0..7 -> block b = 8*chunk + lane_k
    const int row_in_block = tid >> 3;     // 0..RPB-1
    const int row          = blockIdx.x * RPB + row_in_block;
    const bool row_ok      = row < ne01;
    const int n_blocks     = n_chunks * 8;

    int e = -1;
    int off = 0, cnt = 1;
    int tok_direct = 0, slot_direct = 0;

    if constexpr (GROUPED) {
        const int n_uniq = meta[0];
        const int n_skip = meta[1];
        const int by = blockIdx.y;
        if (by >= n_assign - n_skip) {
            const int packed = skip_hits[n_assign - 1 - by];
            const int tok    = packed >> 16;
            const int slot   = packed & 0xFFFF;
            if (row_ok && lane_k == 0) {
                dst[(int64_t) tok * sd2 + (int64_t) slot * sd1 + row] = 0.0f;
            }
            return;
        }
        if (by >= n_uniq) {
            return;
        }
        e   = uniq_exp[by];
        off = uniq_off[by];
        cnt = uniq_cnt[by];
    } else {
        const int flat = blockIdx.y;
        tok_direct  = flat / n_used;
        slot_direct = flat - tok_direct * n_used;
        e = ids[(int64_t) tok_direct * si1 + slot_direct];
        if (e < 0 || e >= n_experts) {
            if (row_ok && lane_k == 0) {
                dst[(int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row] = 0.0f;
            }
            return;
        }
    }

    __shared__ __align__(16) uint32_t lut256[USE_PRMT ? 1 : 256];
    __shared__ __align__(16) uint32_t s_buf[RPB][MMID_MXFP4_ROW_STRIDE];
    if constexpr (!USE_PRMT) {
        mxfp4_init_lut256(lut256, tid, NT);
        __syncthreads();
    }

    const char * row_base = w + (int64_t) e * nb02 + (int64_t) (row_ok ? row : 0) * nb01;
    uint32_t * srow = s_buf[row_in_block];
    const int iw0   = 4 * lane_k + (lane_k >> 2);
    const int s     = lane_k & 3;

    if constexpr (!GROUPED) {
        const int xrow = tok_direct * ne11 + (ne11 == 1 ? 0 : slot_direct);
        const half2 * xh_row = xh + (int64_t) xrow * n_blocks * 16;
        const float * xs_row = xs + (int64_t) xrow * n_blocks;
        float acc = 0.0f;

        uint2 u0 = make_uint2(0, 0), u1 = make_uint2(0, 0), u2 = make_uint2(0, 0);
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
        mxfp4_vec_load_chunk<ALIGN8>(row_base, 0, lane_k, row_ok, u0, u1, u2, a0, a1, a2, a3, a4);

        for (int c = 0; c < n_chunks; ++c) {
            mxfp4_vec_store_chunk<ALIGN8>(srow, lane_k, row_ok, u0, u1, u2, a0, a1, a2, a3, a4);
            __syncwarp();
            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
            if (row_ok) {
                w0 = srow[iw0 + 0];
                w1 = srow[iw0 + 1];
                w2 = srow[iw0 + 2];
                w3 = srow[iw0 + 3];
                w4 = srow[iw0 + 4];
            }
            __syncwarp();
            if (c + 1 < n_chunks) {
                mxfp4_vec_load_chunk<ALIGN8>(row_base, c + 1, lane_k, row_ok, u0, u1, u2, a0, a1, a2, a3, a4);
            }
            if (row_ok) {
                uint8_t eb; uint32_t q0, q1, q2, q3;
                mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb, q0, q1, q2, q3);
                const int b = c * 8 + lane_k;
                const float dw = ggml_cuda_e8m0_to_fp32(eb);
                const float dot = mxfp4_vec_dot_block<USE_PRMT>(q0, q1, q2, q3, (const uint4 *) (xh_row + b * 16), lut256);
                acc += dw * xs_row[b] * dot;
            }
        }

        acc = warp_reduce_sum<8>(acc);
        if (row_ok && lane_k == 0) {
            dst[(int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row] = mxfp4_epilogue<FUSE_RELU_SQR>(acc, inv_limit, limit);
        }
    } else {
        for (int g0 = 0; g0 < cnt; g0 += 4) {
            const int rem = cnt - g0;
            const int p0 = packed_hits[off + g0];
            const int t0 = p0 >> 16, sl0 = p0 & 0xFFFF;
            const int xrow0 = t0 * ne11 + (ne11 == 1 ? 0 : sl0);

            int t1 = 0, sl1 = 0, xrow1 = 0;
            int t2 = 0, sl2 = 0, xrow2 = 0;
            int t3 = 0, sl3 = 0, xrow3 = 0;
            const bool ok1 = rem >= 2;
            const bool ok2 = rem >= 3;
            const bool ok3 = rem >= 4;
            if (ok1) { const int p1 = packed_hits[off + g0 + 1]; t1 = p1 >> 16; sl1 = p1 & 0xFFFF; xrow1 = t1 * ne11 + (ne11 == 1 ? 0 : sl1); }
            if (ok2) { const int p2 = packed_hits[off + g0 + 2]; t2 = p2 >> 16; sl2 = p2 & 0xFFFF; xrow2 = t2 * ne11 + (ne11 == 1 ? 0 : sl2); }
            if (ok3) { const int p3 = packed_hits[off + g0 + 3]; t3 = p3 >> 16; sl3 = p3 & 0xFFFF; xrow3 = t3 * ne11 + (ne11 == 1 ? 0 : sl3); }

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            uint2 u0 = make_uint2(0, 0), u1 = make_uint2(0, 0), u2 = make_uint2(0, 0);
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
            mxfp4_vec_load_chunk<ALIGN8>(row_base, 0, lane_k, row_ok, u0, u1, u2, a0, a1, a2, a3, a4);

            for (int c = 0; c < n_chunks; ++c) {
                mxfp4_vec_store_chunk<ALIGN8>(srow, lane_k, row_ok, u0, u1, u2, a0, a1, a2, a3, a4);
                __syncwarp();
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
                if (row_ok) {
                    w0 = srow[iw0 + 0];
                    w1 = srow[iw0 + 1];
                    w2 = srow[iw0 + 2];
                    w3 = srow[iw0 + 3];
                    w4 = srow[iw0 + 4];
                }
                __syncwarp();
                if (c + 1 < n_chunks) {
                    mxfp4_vec_load_chunk<ALIGN8>(row_base, c + 1, lane_k, row_ok, u0, u1, u2, a0, a1, a2, a3, a4);
                }
                if (row_ok) {
                    uint8_t eb; uint32_t q0, q1, q2, q3;
                    mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb, q0, q1, q2, q3);
                    const int b = c * 8 + lane_k;
                    const float dw = ggml_cuda_e8m0_to_fp32(eb);
                    if (rem == 1) {
                        const uint4 * xp0 = (const uint4 *) (xh + ((int64_t) xrow0 * n_blocks + b) * 16);
                        acc0 += dw * xs[(int64_t) xrow0 * n_blocks + b] * mxfp4_vec_dot_block<USE_PRMT>(q0, q1, q2, q3, xp0, lut256);
                    } else if (rem == 2) {
                        mxfp4_vec_dot_block_multi<USE_PRMT, 2>(
                            q0, q1, q2, q3, dw, b, n_blocks, lut256, xh, xs,
                            xrow0, xrow1, xrow2, xrow3, ok1, ok2, ok3, acc0, acc1, acc2, acc3);
                    } else {
                        mxfp4_vec_dot_block_multi<USE_PRMT, 4>(
                            q0, q1, q2, q3, dw, b, n_blocks, lut256, xh, xs,
                            xrow0, xrow1, xrow2, xrow3, ok1, ok2, ok3, acc0, acc1, acc2, acc3);
                    }
                }
            }

            acc0 = warp_reduce_sum<8>(acc0);
            if (ok1) { acc1 = warp_reduce_sum<8>(acc1); }
            if (ok2) { acc2 = warp_reduce_sum<8>(acc2); }
            if (ok3) { acc3 = warp_reduce_sum<8>(acc3); }
            if (row_ok && lane_k == 0) {
                dst[(int64_t) t0 * sd2 + (int64_t) sl0 * sd1 + row] = mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit);
                if (ok1) { dst[(int64_t) t1 * sd2 + (int64_t) sl1 * sd1 + row] = mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit); }
                if (ok2) { dst[(int64_t) t2 * sd2 + (int64_t) sl2 * sd1 + row] = mxfp4_epilogue<FUSE_RELU_SQR>(acc2, inv_limit, limit); }
                if (ok3) { dst[(int64_t) t3 * sd2 + (int64_t) sl3 * sd1 + row] = mxfp4_epilogue<FUSE_RELU_SQR>(acc3, inv_limit, limit); }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, meta, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits,
                     dst, ne01, n_experts, n_chunks, ne11, n_used, n_assign, nb01, nb02, sd1, sd2, inv_limit, limit);
    NO_DEVICE_CODE;
#endif
}

// Register-only 8-lane subwarp unpack of one 136 B (17 uint2 = 34 uint32_t W[0..33]) ALIGN8 chunk.
// All 32 lanes of a warp execute uniformly (blockIdx.y is CTA-uniform, row_ok=false passes zeros),
// so mask 0xffffffffu is always valid. Eliminates s_buf shared memory and both __syncwarp() calls.
// Per-lane mapping (iw0 = 4*lane_k + (lane_k >> 2)):
//   l=0: W[0..4]   l=1: W[4..8]   l=2: W[8..12]  l=3: W[12..16]
//   l=4: W[17..21] l=5: W[21..25] l=6: W[25..29] l=7: W[29..33]
static __device__ __forceinline__ void mxfp4_shfl_unpack_a8(
        const uint2 u0, const uint2 u1, const uint2 u2, const int lane_k,
        uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3, uint32_t & w4) {
    const int s  = lane_k & 3;
    const int hi = lane_k >> 2;
    const int k0 = s << 1;
    const int k1 = k0 + 1;
    const int k2 = (k0 + 2) & 7;

    const uint32_t u0x_k0 = __shfl_sync(0xffffffffu, u0.x, k0, 8);
    const uint32_t u0y_k0 = __shfl_sync(0xffffffffu, u0.y, k0, 8);
    const uint32_t u0x_k1 = __shfl_sync(0xffffffffu, u0.x, k1, 8);
    const uint32_t u0y_k1 = __shfl_sync(0xffffffffu, u0.y, k1, 8);
    const uint32_t u1y_k0 = __shfl_sync(0xffffffffu, u1.y, k0, 8);
    const uint32_t u1x_k1 = __shfl_sync(0xffffffffu, u1.x, k1, 8);
    const uint32_t u1y_k1 = __shfl_sync(0xffffffffu, u1.y, k1, 8);
    const uint32_t u1x_k2 = __shfl_sync(0xffffffffu, u1.x, k2, 8);
    const uint32_t u2x_0  = __shfl_sync(0xffffffffu, u2.x, 0,  8);
    const uint32_t u2y_0  = __shfl_sync(0xffffffffu, u2.y, 0,  8);

    w0 = hi ? u1y_k0 : u0x_k0;
    w1 = hi ? u1x_k1 : u0y_k0;
    w2 = hi ? u1y_k1 : u0x_k1;
    w3 = hi ? (s == 3 ? u2x_0 : u1x_k2) : u0y_k1;
    const uint32_t next_w0 = __shfl_down_sync(0xffffffffu, w0, 1, 8);
    w4 = (s == 3) ? (hi ? u2y_0 : u1x_k2) : next_w0;
}

// Register-shuffle !GROUPED ALIGN8 decode GEMV kernel: zero s_buf shared memory (only 1 KB lut256
// when !USE_PRMT), zero __syncwarp(), and prefetches chunk c+1 before the HFMA2 dot of chunk c.
template <int NWARPS, bool USE_PRMT, bool FUSE_RELU_SQR>
static __global__ void __launch_bounds__(NWARPS * 32)
mmvq_mxfp4_sm60_shfl_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int n_chunks, const int ne11, const int n_used,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit) {
#if defined(FP16_AVAILABLE)
    constexpr int NT  = NWARPS * 32;
    constexpr int RPB = NWARPS * 4;

    const int  tid          = threadIdx.x;
    const int  lane_k       = tid & 7;
    const int  row_in_block = tid >> 3;
    const int  row          = blockIdx.x * RPB + row_in_block;
    const bool row_ok       = row < ne01;
    const int  n_blocks     = n_chunks * 8;

    const int flat        = blockIdx.y;
    const int tok_direct  = flat / n_used;
    const int slot_direct = flat - tok_direct * n_used;
    const int e           = ids[(int64_t) tok_direct * si1 + slot_direct];
    if (e < 0 || e >= n_experts) {
        if (row_ok && lane_k == 0) {
            dst[(int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[USE_PRMT ? 1 : 256];
    if constexpr (!USE_PRMT) {
        mxfp4_init_lut256(lut256, tid, NT);
        __syncthreads();
    }

    const char *  row_base = w + (int64_t) e * nb02 + (int64_t) (row_ok ? row : 0) * nb01;
    const int     s        = lane_k & 3;
    const int     xrow     = tok_direct * ne11 + (ne11 == 1 ? 0 : slot_direct);
    const half2 * xh_row   = xh + (int64_t) xrow * n_blocks * 16;
    const float * xs_row   = xs + (int64_t) xrow * n_blocks;
    float acc = 0.0f;

    uint2 u0 = make_uint2(0, 0), u1 = make_uint2(0, 0), u2 = make_uint2(0, 0);
    if (row_ok && n_chunks > 0) {
        const uint2 * rp2 = (const uint2 *) row_base;
        u0 = __ldg(rp2 + lane_k);
        u1 = __ldg(rp2 + lane_k + 8);
        if (lane_k == 0) {
            u2 = __ldg(rp2 + 16);
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        uint32_t w0, w1, w2, w3, w4;
        mxfp4_shfl_unpack_a8(u0, u1, u2, lane_k, w0, w1, w2, w3, w4);
        if (c + 1 < n_chunks && row_ok) {
            const uint2 * rp2 = (const uint2 *) row_base + (c + 1) * 17;
            u0 = __ldg(rp2 + lane_k);
            u1 = __ldg(rp2 + lane_k + 8);
            if (lane_k == 0) {
                u2 = __ldg(rp2 + 16);
            }
        }
        if (row_ok) {
            uint8_t eb; uint32_t q0, q1, q2, q3;
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb, q0, q1, q2, q3);
            const int b = c * 8 + lane_k;
            const float dw = ggml_cuda_e8m0_to_fp32(eb);
            const float dot = mxfp4_vec_dot_block<USE_PRMT>(q0, q1, q2, q3, (const uint4 *) (xh_row + b * 16), lut256);
            acc += dw * __ldg(xs_row + b) * dot;
        }
    }

    acc = warp_reduce_sum<8>(acc);
    if (row_ok && lane_k == 0) {
        dst[(int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row] = mxfp4_epilogue<FUSE_RELU_SQR>(acc, inv_limit, limit);
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, dst, ne01, n_experts, n_chunks, ne11, n_used, nb01, nb02, sd1, sd2, inv_limit, limit);
    NO_DEVICE_CODE;
#endif
}

// Coalesced 4B-aligned load of up to 35 uint32_t words across an 8-lane subwarp (zero unaligned faults, zero overlap).
// For a full 8-block (136 B) chunk pass n_words = 34 + (align_off != 0 ? 1 : 0).
// For a tail chunk (1..7 blocks, align_off in 0..3) pass n_words = ((align_off + tail_blocks*17 - 1) >> 2) + 1 (<= 31).
static __device__ __forceinline__ void mxfp4_shfl_load_a4_chunk(
        const uint32_t * __restrict__ rp4, const int lane_k, const int align_off,
        const bool ok, const int n_words,
        uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3, uint32_t & a4) {
    if (!ok) {
        a0 = a1 = a2 = a3 = a4 = 0u;
        return;
    }
    if (n_words >= 34) {
        a0 = __ldg(rp4 + lane_k);
        a1 = __ldg(rp4 + lane_k + 8);
        a2 = __ldg(rp4 + lane_k + 16);
        a3 = __ldg(rp4 + lane_k + 24);
        a4 = (lane_k < 2 + (align_off != 0 ? 1 : 0)) ? __ldg(rp4 + lane_k + 32) : 0u;
    } else {
        a0 = (lane_k      < n_words) ? __ldg(rp4 + lane_k)      : 0u;
        a1 = (lane_k +  8 < n_words) ? __ldg(rp4 + lane_k +  8) : 0u;
        a2 = (lane_k + 16 < n_words) ? __ldg(rp4 + lane_k + 16) : 0u;
        a3 = (lane_k + 24 < n_words) ? __ldg(rp4 + lane_k + 24) : 0u;
        a4 = 0u;
    }
}

// Shift a 4B-aligned byte stream right by align_off bytes (0..3) so bytes [0..135] sit at W[0..33] as if 4B-aligned.
// All __shfl_sync calls stay outside the align_off branch so mask 0xffffffffu is unconditionally safe.
static __device__ __forceinline__ void mxfp4_shfl_align0_a4(
        uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3, uint32_t & a4,
        const int lane_k, const int align_off) {
    const uint32_t a1_0 = __shfl_sync(0xffffffffu, a1, 0, 8);
    const uint32_t a2_0 = __shfl_sync(0xffffffffu, a2, 0, 8);
    const uint32_t a3_0 = __shfl_sync(0xffffffffu, a3, 0, 8);
    const uint32_t a4_0 = __shfl_sync(0xffffffffu, a4, 0, 8);
    const uint32_t a0_n = __shfl_down_sync(0xffffffffu, a0, 1, 8);
    const uint32_t a1_n = __shfl_down_sync(0xffffffffu, a1, 1, 8);
    const uint32_t a2_n = __shfl_down_sync(0xffffffffu, a2, 1, 8);
    const uint32_t a3_n = __shfl_down_sync(0xffffffffu, a3, 1, 8);
    const uint32_t a4_n = __shfl_down_sync(0xffffffffu, a4, 1, 8);
    if (align_off != 0) {
        const uint32_t sh = (uint32_t) (align_off << 3);
        a0 = __funnelshift_r(a0, lane_k == 7 ? a1_0 : a0_n, sh);
        a1 = __funnelshift_r(a1, lane_k == 7 ? a2_0 : a1_n, sh);
        a2 = __funnelshift_r(a2, lane_k == 7 ? a3_0 : a2_n, sh);
        a3 = __funnelshift_r(a3, lane_k == 7 ? a4_0 : a3_n, sh);
        a4 = __funnelshift_r(a4, a4_n, sh);
    }
}

// Register-only 8-lane subwarp unpack of aligned uint32_t words W[0..33] held in (a0..a4) into per-lane W[iw0..iw0+4].
static __device__ __forceinline__ void mxfp4_shfl_unpack_a4_0(
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t a4,
        const int lane_k, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3, uint32_t & w4) {
    const int s  = lane_k & 3;
    const int hi = lane_k >> 2;
    const int s1 = s & 1;
    const int s2 = s >> 1;
    const int l0 = (s1 << 2) + hi;  // hi=0: 0,4,0,4 | hi=1: 1,5,1,5
    const int l1 = l0 + 1;          // hi=0: 1,5,1,5 | hi=1: 2,6,2,6
    const int l2 = l0 + 2;          // hi=0: 2,6,2,6 | hi=1: 3,7,3,7
    const int l3 = (l0 + 3) & 7;    // hi=0: 3,7,3,7 | hi=1: 4,0,4,0

    const uint32_t a0_0  = __shfl_sync(0xffffffffu, a0, l0, 8);
    const uint32_t a0_1  = __shfl_sync(0xffffffffu, a0, l1, 8);
    const uint32_t a0_2  = __shfl_sync(0xffffffffu, a0, l2, 8);
    const uint32_t a0_3  = __shfl_sync(0xffffffffu, a0, l3, 8);
    const uint32_t a1_0  = __shfl_sync(0xffffffffu, a1, l0, 8);
    const uint32_t a1_1  = __shfl_sync(0xffffffffu, a1, l1, 8);
    const uint32_t a1_2  = __shfl_sync(0xffffffffu, a1, l2, 8);
    const uint32_t a1_3  = __shfl_sync(0xffffffffu, a1, l3, 8);
    const uint32_t a2_0  = __shfl_sync(0xffffffffu, a2, l0, 8);
    const uint32_t a2_1  = __shfl_sync(0xffffffffu, a2, l1, 8);
    const uint32_t a2_2  = __shfl_sync(0xffffffffu, a2, l2, 8);
    const uint32_t a2_3  = __shfl_sync(0xffffffffu, a2, l3, 8);
    const uint32_t a3_0  = __shfl_sync(0xffffffffu, a3, l0, 8);
    const uint32_t a3_1  = __shfl_sync(0xffffffffu, a3, l1, 8);
    const uint32_t a3_2  = __shfl_sync(0xffffffffu, a3, l2, 8);
    const uint32_t a3_3  = __shfl_sync(0xffffffffu, a3, l3, 8);
    const uint32_t a2_00 = __shfl_sync(0xffffffffu, a2, 0,  8);
    const uint32_t a4_0  = __shfl_sync(0xffffffffu, a4, 0,  8);
    const uint32_t a4_1  = __shfl_sync(0xffffffffu, a4, 1,  8);

    w0 = hi ? (s2 ? a3_0 : a2_0) : (s2 ? a1_0 : a0_0);
    w1 = hi ? (s2 ? a3_1 : a2_1) : (s2 ? a1_1 : a0_1);
    w2 = hi ? (s2 ? a3_2 : a2_2) : (s2 ? a1_2 : a0_2);
    w3 = hi ? (s == 3 ? a4_0 : (s == 0 ? a2_3 : a3_3))
            : (s2 ? a1_3 : a0_3);
    const uint32_t next_w0 = __shfl_down_sync(0xffffffffu, w0, 1, 8);
    w4 = (s == 3) ? (hi ? a4_1 : a2_00) : next_w0;
}

// 2-rows-per-subwarp register-shuffle !GROUPED decode GEMV kernel.
//   HAS_TAIL == false: ALIGN8 K % 256 == 0 fast path (17 uint2/chunk, zero extra instructions).
//   HAS_TAIL == true : arbitrary 2B-aligned nb01/nb02 + K % 64 == 0 (coalesced 4B uint32_t shfl + prefetched tail).
//   STORE_ACT == true: NWARPS==4 (RPB==32), packs 1 K=32 block per CTA into out_xh/out_xs matching convert_act_rows.
//   EXACT_M == true  : ne01 % (NWARPS * 8) == 0; eliminates ok0/ok1 bounds branches.
//   INLINE_X == true : NWARPS==4, !USE_PRMT, !STORE_ACT, !HAS_TAIL, ne00<=1024; converts FP32 row into SMEM in-kernel.
template <int NWARPS, bool USE_PRMT, bool FUSE_RELU_SQR, bool STORE_ACT = false, bool HAS_TAIL = false, bool EXACT_M = false, bool INLINE_X = false>
static __global__ void __launch_bounds__(NWARPS * 32)
mmvq_mxfp4_sm60_shfl2_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int n_chunks, const int tail_blocks,
        const int ne11, const int n_used,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        half2 * __restrict__ out_xh, float * __restrict__ out_xs,
        const float * __restrict__ x_f32 = nullptr, const int64_t x_s11 = 0, const int64_t x_s12 = 0) {
#if defined(FP16_AVAILABLE)
    static_assert(!STORE_ACT || (NWARPS == 4 && !HAS_TAIL), "STORE_ACT requires NWARPS==4 and !HAS_TAIL");
    static_assert(!INLINE_X || (NWARPS == 4 && !USE_PRMT && !STORE_ACT && !HAS_TAIL), "INLINE_X requires NWARPS==4, !USE_PRMT, !STORE_ACT, !HAS_TAIL");
    constexpr int NT  = NWARPS * 32;
    constexpr int RPB = NWARPS * 8;

    const int  tid              = threadIdx.x;
    const int  lane_k           = tid & 7;
    const int  subwarp_in_block = tid >> 3;
    const int  row0             = blockIdx.x * RPB + 2 * subwarp_in_block;
    const int  row1             = row0 + 1;
    const bool ok0              = EXACT_M ? true : (row0 < ne01);
    const bool ok1              = EXACT_M ? true : (row1 < ne01);
    const int  n_blocks         = n_chunks * 8 + (HAS_TAIL ? tail_blocks : 0);

    const int flat        = blockIdx.y;
    const int tok_direct  = flat / n_used;
    const int slot_direct = flat - tok_direct * n_used;
    const int e           = ids[(int64_t) tok_direct * si1 + slot_direct];
    if (e < 0 || e >= n_experts) {
        if (lane_k == 0) {
            float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1;
            if (ok0) { d[row0] = 0.0f; }
            if (ok1) { d[row1] = 0.0f; }
        }
        if constexpr (STORE_ACT) {
            const int64_t bo = (int64_t) flat * (ne01 >> 5) + blockIdx.x;
            if (tid < 8) {
                ((uint2 *) (out_xh + bo * 16))[tid] = make_uint2(0u, 0u);
            }
            if (tid == 0) {
                out_xs[bo] = 1.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[USE_PRMT ? 1 : 256];
    __shared__ float s_act[STORE_ACT ? 32 : 1];
    __shared__ __align__(16) half2 s_xh[INLINE_X ? 512 : 1];
    __shared__ float s_xs[INLINE_X ? 32 : 1];
    if constexpr (!USE_PRMT) {
        mxfp4_init_lut256(lut256, tid, NT);
    }
    if constexpr (INLINE_X) {
        const float * x_row = x_f32 + (int64_t) tok_direct * x_s12
                            + (ne11 == 1 ? (int64_t) 0 : (int64_t) slot_direct * x_s11);
        mxfp4_convert_row_to_smem<NWARPS>(x_row, s_xh, s_xs, n_blocks, tid);
    }
    if constexpr (!USE_PRMT || INLINE_X) {
        __syncthreads();
    }

    const char *  wexp  = w + (int64_t) e * nb02;
    const int     s     = lane_k & 3;
    const uint4 * xp    = nullptr;
    const float * xsp   = nullptr;
    int           x_blk = lane_k;
    if constexpr (INLINE_X) {
        GGML_UNUSED_VARS(xh, xs, xp, xsp);
    } else {
        GGML_UNUSED_VARS(s_xh, s_xs, x_f32, x_s11, x_s12, x_blk);
        const int     xrow = tok_direct * ne11 + (ne11 == 1 ? 0 : slot_direct);
        const int64_t xbo  = (int64_t) xrow * n_blocks + lane_k;
        xp  = (const uint4 *) (xh + xbo * 16);
        xsp = xs + xbo;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if constexpr (!HAS_TAIL) {
        GGML_UNUSED_VARS(tail_blocks);
        const uint2 * rp0  = (const uint2 *) (wexp + (int64_t) (ok0 ? row0 : 0) * nb01);
        const uint2 * rp1  = (const uint2 *) (ok1 ? ((const char *) rp0 + nb01) : wexp);

        uint2 u0_0 = make_uint2(0, 0), u1_0 = make_uint2(0, 0), u2_0 = make_uint2(0, 0);
        uint2 u0_1 = make_uint2(0, 0), u1_1 = make_uint2(0, 0), u2_1 = make_uint2(0, 0);
        if (n_chunks > 0) {
            if (ok0) {
                u0_0 = __ldg(rp0 + lane_k);
                u1_0 = __ldg(rp0 + lane_k + 8);
                if (lane_k == 0) {
                    u2_0 = __ldg(rp0 + 16);
                }
            }
            if (ok1) {
                u0_1 = __ldg(rp1 + lane_k);
                u1_1 = __ldg(rp1 + lane_k + 8);
                if (lane_k == 0) {
                    u2_1 = __ldg(rp1 + 16);
                }
            }
        }

        for (int c = 0; c < n_chunks; ++c) {
            uint32_t w0, w1, w2, w3, w4;
            uint8_t  eb0, eb1;
            uint32_t q0_0, q1_0, q2_0, q3_0;
            uint32_t q0_1, q1_1, q2_1, q3_1;
            mxfp4_shfl_unpack_a8(u0_0, u1_0, u2_0, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
            mxfp4_shfl_unpack_a8(u0_1, u1_1, u2_1, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);

            if (c + 1 < n_chunks) {
                if (ok0) {
                    rp0 += 17;
                    u0_0 = __ldg(rp0 + lane_k);
                    u1_0 = __ldg(rp0 + lane_k + 8);
                    if (lane_k == 0) {
                        u2_0 = __ldg(rp0 + 16);
                    }
                }
                if (ok1) {
                    rp1 += 17;
                    u0_1 = __ldg(rp1 + lane_k);
                    u1_1 = __ldg(rp1 + lane_k + 8);
                    if (lane_k == 0) {
                        u2_1 = __ldg(rp1 + 16);
                    }
                }
            }

            if (ok0 || ok1) {
                float xs_val;
                if constexpr (INLINE_X) {
                    xs_val = s_xs[x_blk];
                } else {
                    xs_val = __ldg(xsp);
                }
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    uint4 xv0, xv1;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + x_blk * 16);
                        xv0 = s_xp[0];
                        xv1 = s_xp[1];
                    } else {
                        xv0 = __ldg(xp + 0);
                        xv1 = __ldg(xp + 1);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_0, lut256), xv0, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_1, lut256), xv0, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_0, lut256), xv1, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_1, lut256), xv1, h1); }
                }
                {
                    uint4 xv2, xv3;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + x_blk * 16);
                        xv2 = s_xp[2];
                        xv3 = s_xp[3];
                    } else {
                        xv2 = __ldg(xp + 2);
                        xv3 = __ldg(xp + 3);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_0, lut256), xv2, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_1, lut256), xv2, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_0, lut256), xv3, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_1, lut256), xv3, h1); }
                }
                const float2 f2 = mxfp4_hsum_pair(h0, h1);
                if (ok0) {
                    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
                }
                if (ok1) {
                    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
                }
            }
            if constexpr (INLINE_X) {
                x_blk += 8;
            } else {
                xp  += 32;
                xsp += 8;
            }
        }
    } else {
        const uintptr_t  row0_addr = (uintptr_t) (wexp + (int64_t) (ok0 ? row0 : 0) * nb01);
        const uintptr_t  row1_addr = (uintptr_t) (wexp + (int64_t) (ok1 ? row1 : 0) * nb01);
        const int        align0    = (int) (row0_addr & 3u);
        const int        align1    = (int) (row1_addr & 3u);
        const uint32_t * rp0_4     = (const uint32_t *) (row0_addr & ~uintptr_t(3));
        const uint32_t * rp1_4     = (const uint32_t *) (row1_addr & ~uintptr_t(3));
        const int        nw0_chunk = 34 + (align0 != 0 ? 1 : 0);
        const int        nw1_chunk = 34 + (align1 != 0 ? 1 : 0);
        const int        nw0_tail  = tail_blocks > 0 ? ((align0 + tail_blocks * 17 - 1) >> 2) + 1 : 0;
        const int        nw1_tail  = tail_blocks > 0 ? ((align1 + tail_blocks * 17 - 1) >> 2) + 1 : 0;

        uint32_t a0_0 = 0, a1_0 = 0, a2_0 = 0, a3_0 = 0, a4_0 = 0;
        uint32_t a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0, a4_1 = 0;
        if (n_chunks > 0) {
            mxfp4_shfl_load_a4_chunk(rp0_4, lane_k, align0, ok0, nw0_chunk, a0_0, a1_0, a2_0, a3_0, a4_0);
            mxfp4_shfl_load_a4_chunk(rp1_4, lane_k, align1, ok1, nw1_chunk, a0_1, a1_1, a2_1, a3_1, a4_1);
        } else if (tail_blocks > 0) {
            mxfp4_shfl_load_a4_chunk(rp0_4, lane_k, align0, ok0, nw0_tail, a0_0, a1_0, a2_0, a3_0, a4_0);
            mxfp4_shfl_load_a4_chunk(rp1_4, lane_k, align1, ok1, nw1_tail, a0_1, a1_1, a2_1, a3_1, a4_1);
        }

        for (int c = 0; c < n_chunks; ++c) {
            uint32_t w0, w1, w2, w3, w4;
            uint8_t  eb0, eb1;
            uint32_t q0_0, q1_0, q2_0, q3_0;
            uint32_t q0_1, q1_1, q2_1, q3_1;
            mxfp4_shfl_align0_a4(a0_0, a1_0, a2_0, a3_0, a4_0, lane_k, align0);
            mxfp4_shfl_unpack_a4_0(a0_0, a1_0, a2_0, a3_0, a4_0, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
            mxfp4_shfl_align0_a4(a0_1, a1_1, a2_1, a3_1, a4_1, lane_k, align1);
            mxfp4_shfl_unpack_a4_0(a0_1, a1_1, a2_1, a3_1, a4_1, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);

            if (c + 1 < n_chunks) {
                rp0_4 += 34;
                rp1_4 += 34;
                mxfp4_shfl_load_a4_chunk(rp0_4, lane_k, align0, ok0, nw0_chunk, a0_0, a1_0, a2_0, a3_0, a4_0);
                mxfp4_shfl_load_a4_chunk(rp1_4, lane_k, align1, ok1, nw1_chunk, a0_1, a1_1, a2_1, a3_1, a4_1);
            } else if (tail_blocks > 0) {
                rp0_4 += 34;
                rp1_4 += 34;
                mxfp4_shfl_load_a4_chunk(rp0_4, lane_k, align0, ok0, nw0_tail, a0_0, a1_0, a2_0, a3_0, a4_0);
                mxfp4_shfl_load_a4_chunk(rp1_4, lane_k, align1, ok1, nw1_tail, a0_1, a1_1, a2_1, a3_1, a4_1);
            }

            if (ok0 || ok1) {
                const float xs_val = __ldg(xsp);
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    const uint4 xv0 = __ldg(xp + 0);
                    const uint4 xv1 = __ldg(xp + 1);
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_0, lut256), xv0, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_1, lut256), xv0, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_0, lut256), xv1, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_1, lut256), xv1, h1); }
                }
                {
                    const uint4 xv2 = __ldg(xp + 2);
                    const uint4 xv3 = __ldg(xp + 3);
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_0, lut256), xv2, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_1, lut256), xv2, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_0, lut256), xv3, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_1, lut256), xv3, h1); }
                }
                const float2 f2 = mxfp4_hsum_pair(h0, h1);
                if (ok0) {
                    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
                }
                if (ok1) {
                    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
                }
            }
            xp  += 32;
            xsp += 8;
        }

        if (tail_blocks > 0) {
            uint32_t w0, w1, w2, w3, w4;
            uint8_t  eb0, eb1;
            uint32_t q0_0, q1_0, q2_0, q3_0;
            uint32_t q0_1, q1_1, q2_1, q3_1;
            mxfp4_shfl_align0_a4(a0_0, a1_0, a2_0, a3_0, a4_0, lane_k, align0);
            mxfp4_shfl_unpack_a4_0(a0_0, a1_0, a2_0, a3_0, a4_0, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
            mxfp4_shfl_align0_a4(a0_1, a1_1, a2_1, a3_1, a4_1, lane_k, align1);
            mxfp4_shfl_unpack_a4_0(a0_1, a1_1, a2_1, a3_1, a4_1, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);

            if (lane_k < tail_blocks && (ok0 || ok1)) {
                const float xs_val = __ldg(xsp);
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    const uint4 xv0 = __ldg(xp + 0);
                    const uint4 xv1 = __ldg(xp + 1);
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_0, lut256), xv0, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_1, lut256), xv0, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_0, lut256), xv1, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_1, lut256), xv1, h1); }
                }
                {
                    const uint4 xv2 = __ldg(xp + 2);
                    const uint4 xv3 = __ldg(xp + 3);
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_0, lut256), xv2, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_1, lut256), xv2, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_0, lut256), xv3, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_1, lut256), xv3, h1); }
                }
                const float2 f2 = mxfp4_hsum_pair(h0, h1);
                if (ok0) {
                    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
                }
                if (ok1) {
                    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
                }
            }
        }
    }

    acc0 = warp_reduce_sum<8>(acc0);
    acc1 = warp_reduce_sum<8>(acc1);
    if (lane_k == 0) {
        float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1;
        const float v0 = ok0 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit) : 0.0f;
        const float v1 = ok1 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit) : 0.0f;
        if (ok0) { d[row0] = v0; }
        if (ok1) { d[row1] = v1; }
        if constexpr (STORE_ACT) {
            s_act[2 * subwarp_in_block + 0] = v0;
            s_act[2 * subwarp_in_block + 1] = v1;
        }
    }
    if constexpr (STORE_ACT) {
        __syncthreads();
        if (tid < 32) {
            const float    v     = s_act[tid];
            float          amax  = warp_reduce_max<32>(fabsf(v));
            const bool     nz    = amax > 1e-30f;
            const float    s_q   = nz ? amax : 1.0f;
            const float    id    = nz ? (1.0f / amax) : 0.0f;
            const half     qh    = __float2half(v * id);
            const uint32_t qh_u  = (uint32_t) __half_as_ushort(qh);
            const uint32_t qh_hu = __shfl_down_sync(0xffffffffu, qh_u, 16, 32);
            const int64_t  bo    = (int64_t) flat * (ne01 >> 5) + blockIdx.x;
            if (tid < 16) {
                out_xh[bo * 16 + tid] = mxfp4_h2(qh_u | (qh_hu << 16));
            }
            if (tid == 0) {
                out_xs[bo] = s_q;
            }
        }
    } else {
        GGML_UNUSED_VARS(out_xh, out_xs);
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, dst, ne01, n_experts, n_chunks, tail_blocks,
                     ne11, n_used, nb01, nb02, sd1, sd2, inv_limit, limit, out_xh, out_xs,
                     x_f32, x_s11, x_s12);
    NO_DEVICE_CODE;
#endif
}

// Coalesced 8B-aligned (uint2) load of one 8-block (FULL=true, 136 B) or tail (FULL=false, 1..7 blocks) chunk
// for 2B-aligned rows (align_off = row_addr & 7 in {0, 2, 4, 6}, invariant across 136 B chunks).
// Guards word 35 so align_off in {2, 4} only reads uint32_t word 34, and tail reads never pass the row's 4B ceiling.
template <bool FULL>
static __device__ __forceinline__ void mxfp4_shfl_load_a8e_chunk(
        const uint2 * __restrict__ rp2, const int lane_k, const int align_off,
        const bool ok, const int n_words,
        uint2 & u0, uint2 & u1, uint2 & u2) {
    if (!ok) {
        u0 = u1 = u2 = make_uint2(0u, 0u);
        return;
    }
    if constexpr (FULL) {
        GGML_UNUSED_VARS(n_words);
        u0 = __ldg(rp2 + lane_k);
        u1 = __ldg(rp2 + lane_k + 8);
        u2 = make_uint2(0u, 0u);
        if (lane_k == 0) {
            u2 = __ldg(rp2 + 16);
        } else if (lane_k == 1 && align_off != 0) {
            if (align_off == 6) {
                u2 = __ldg(rp2 + 17);
            } else {
                u2.x = __ldg((const uint32_t *) (rp2 + 17));
            }
        }
    } else {
        GGML_UNUSED_VARS(align_off);
        const uint32_t * rp4 = (const uint32_t *) rp2;
        const int i0 = lane_k * 2;
        const int i1 = i0 + 16;
        u0 = (i0 + 1 < n_words) ? __ldg(rp2 + lane_k)
                                : (i0 < n_words ? make_uint2(__ldg(rp4 + i0), 0u) : make_uint2(0u, 0u));
        u1 = (i1 + 1 < n_words) ? __ldg(rp2 + lane_k + 8)
                                : (i1 < n_words ? make_uint2(__ldg(rp4 + i1), 0u) : make_uint2(0u, 0u));
        u2 = make_uint2(0u, 0u);
    }
}

// Shift an 8B-aligned byte stream right by align_off in {0, 2, 4, 6} bytes into W'[0..33] and return
// the aligned lane-0 tail words (u2x_0_out, u2y_0_out) so mxfp4_shfl_unpack_a8_u2 skips 2 shuffles.
// All __shfl*_sync calls remain outside align_off branches so mask 0xffffffffu is unconditionally safe.
static __device__ __forceinline__ void mxfp4_shfl_align_a8_even(
        uint2 & u0, uint2 & u1, uint2 & u2,
        const int lane_k, const int align_off,
        uint32_t & u2x_0_out, uint32_t & u2y_0_out) {
    const uint32_t u0x_n = __shfl_down_sync(0xffffffffu, u0.x, 1, 8);
    const uint32_t u0y_n = __shfl_down_sync(0xffffffffu, u0.y, 1, 8);
    const uint32_t u1x_n = __shfl_down_sync(0xffffffffu, u1.x, 1, 8);
    const uint32_t u1y_n = __shfl_down_sync(0xffffffffu, u1.y, 1, 8);
    const uint32_t u1x_0 = __shfl_sync(0xffffffffu, u1.x, 0, 8);
    const uint32_t u1y_0 = __shfl_sync(0xffffffffu, u1.y, 0, 8);
    const uint32_t u2x_0 = __shfl_sync(0xffffffffu, u2.x, 0, 8);
    const uint32_t u2y_0 = __shfl_sync(0xffffffffu, u2.y, 0, 8);
    const uint32_t u2x_1 = __shfl_sync(0xffffffffu, u2.x, 1, 8);
    const uint32_t u2y_1 = __shfl_sync(0xffffffffu, u2.y, 1, 8);

    const bool     w1  = (align_off & 4) != 0;
    const bool     b16 = (align_off & 2) != 0;
    const uint32_t n0x = (lane_k == 7) ? u1x_0 : u0x_n;
    const uint32_t n0y = (lane_k == 7) ? u1y_0 : u0y_n;
    const uint32_t n1x = (lane_k == 7) ? u2x_0 : u1x_n;
    const uint32_t n1y = (lane_k == 7) ? u2y_0 : u1y_n;

    const uint32_t p0x = w1 ? u0.y : u0.x;
    const uint32_t p0y = w1 ? n0x  : u0.y;
    const uint32_t p0z = w1 ? n0y  : n0x;
    const uint32_t p1x = w1 ? u1.y : u1.x;
    const uint32_t p1y = w1 ? n1x  : u1.y;
    const uint32_t p1z = w1 ? n1y  : n1x;
    const uint32_t p2x = w1 ? u2y_0 : u2x_0;
    const uint32_t p2y = w1 ? u2x_1 : u2y_0;
    const uint32_t p2z = w1 ? u2y_1 : u2x_1;

    if (b16) {
        u0.x      = __funnelshift_r(p0x, p0y, 16);
        u0.y      = __funnelshift_r(p0y, p0z, 16);
        u1.x      = __funnelshift_r(p1x, p1y, 16);
        u1.y      = __funnelshift_r(p1y, p1z, 16);
        u2x_0_out = __funnelshift_r(p2x, p2y, 16);
        u2y_0_out = __funnelshift_r(p2y, p2z, 16);
    } else {
        u0.x      = p0x;
        u0.y      = p0y;
        u1.x      = p1x;
        u1.y      = p1y;
        u2x_0_out = p2x;
        u2y_0_out = p2y;
    }
}

// Same mapping as mxfp4_shfl_unpack_a8, consuming pre-broadcast (u2x_0, u2y_0) (9 shuffles total).
static __device__ __forceinline__ void mxfp4_shfl_unpack_a8_u2(
        const uint2 u0, const uint2 u1, const uint32_t u2x_0, const uint32_t u2y_0,
        const int lane_k, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3, uint32_t & w4) {
    const int s  = lane_k & 3;
    const int hi = lane_k >> 2;
    const int k0 = s << 1;
    const int k1 = k0 + 1;
    const int k2 = (k0 + 2) & 7;

    const uint32_t u0x_k0 = __shfl_sync(0xffffffffu, u0.x, k0, 8);
    const uint32_t u0y_k0 = __shfl_sync(0xffffffffu, u0.y, k0, 8);
    const uint32_t u0x_k1 = __shfl_sync(0xffffffffu, u0.x, k1, 8);
    const uint32_t u0y_k1 = __shfl_sync(0xffffffffu, u0.y, k1, 8);
    const uint32_t u1y_k0 = __shfl_sync(0xffffffffu, u1.y, k0, 8);
    const uint32_t u1x_k1 = __shfl_sync(0xffffffffu, u1.x, k1, 8);
    const uint32_t u1y_k1 = __shfl_sync(0xffffffffu, u1.y, k1, 8);
    const uint32_t u1x_k2 = __shfl_sync(0xffffffffu, u1.x, k2, 8);

    w0 = hi ? u1y_k0 : u0x_k0;
    w1 = hi ? u1x_k1 : u0y_k0;
    w2 = hi ? u1y_k1 : u0x_k1;
    w3 = hi ? (s == 3 ? u2x_0 : u1x_k2) : u0y_k1;
    const uint32_t next_w0 = __shfl_down_sync(0xffffffffu, w0, 1, 8);
    w4 = (s == 3) ? (hi ? u2y_0 : u1x_k2) : next_w0;
}

static __device__ __forceinline__ void mxfp4_shfl_dot_pair_xv(
        const uint32_t q0_0, const uint32_t q1_0, const uint32_t q2_0, const uint32_t q3_0,
        const uint32_t q0_1, const uint32_t q1_1, const uint32_t q2_1, const uint32_t q3_1,
        const uint8_t eb0, const uint8_t eb1,
        const uint4 xv0, const uint4 xv1, const uint4 xv2, const uint4 xv3,
        const float xs_val, const uint32_t * __restrict__ lut256,
        float & acc0, float & acc1) {
    half2 h0 = make_half2(0.0f, 0.0f);
    half2 h1 = make_half2(0.0f, 0.0f);
    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0_0, lut256), xv0, h0);
    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0_1, lut256), xv0, h1);
    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1_0, lut256), xv1, h0);
    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1_1, lut256), xv1, h1);
    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q2_0, lut256), xv2, h0);
    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q2_1, lut256), xv2, h1);
    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q3_0, lut256), xv3, h0);
    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q3_1, lut256), xv3, h1);
    const float2 f2 = mxfp4_hsum_pair(h0, h1);
    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
}

// 2-rows-per-subwarp zero-s_buf register-shuffle decode GEMV for 2B-aligned rows (e.g. K=704, nb01=374).
// Uses LDG.E.64 (uint2) + 19 shuffles/row (vs 28 in shfl2_tail and s_buf+__syncwarp()+2-way LDS conflicts in blk2).
// Requires ne01 % (NWARPS * 8) == 0, (src0->data | nb01 | nb02) % 2 == 0, !USE_PRMT, !INLINE_X.
template <int NWARPS, bool FUSE_RELU_SQR>
static __global__ void __launch_bounds__(NWARPS * 32)
mmvq_mxfp4_sm60_shfl2_even_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int n_chunks, const int tail_blocks,
        const int ne11, const int n_used,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit) {
#if defined(FP16_AVAILABLE)
    constexpr int NT  = NWARPS * 32;
    constexpr int RPB = NWARPS * 8;

    const int tid              = threadIdx.x;
    const int lane_k           = tid & 7;
    const int subwarp_in_block = tid >> 3;
    const int row0             = blockIdx.x * RPB + 2 * subwarp_in_block;
    const int n_blocks         = n_chunks * 8 + tail_blocks;

    const int flat        = blockIdx.y;
    const int tok_direct  = flat / n_used;
    const int slot_direct = flat - tok_direct * n_used;
    const int e           = ids[(int64_t) tok_direct * si1 + slot_direct];
    if (e < 0 || e >= n_experts) {
        if (lane_k == 0) {
            float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row0;
            d[0] = 0.0f;
            d[1] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[256];
    mxfp4_init_lut256(lut256, tid, NT);
    __syncthreads();

    const char *    wexp      = w + (int64_t) e * nb02;
    const uintptr_t row0_addr = (uintptr_t) (wexp + (int64_t) row0 * nb01);
    const uintptr_t row1_addr = row0_addr + (uintptr_t) nb01;
    const int       align0    = (int) (row0_addr & 7u);
    const int       align1    = (int) (row1_addr & 7u);
    const uint2 *   rp0_2     = (const uint2 *) (row0_addr & ~uintptr_t(7));
    const uint2 *   rp1_2     = (const uint2 *) (row1_addr & ~uintptr_t(7));
    const int       nw0_tail  = tail_blocks > 0 ? ((align0 + tail_blocks * 17 + 3) >> 2) : 0;
    const int       nw1_tail  = tail_blocks > 0 ? ((align1 + tail_blocks * 17 + 3) >> 2) : 0;
    const int       s         = lane_k & 3;

    const int     xrow = tok_direct * ne11 + (ne11 == 1 ? 0 : slot_direct);
    const int64_t xbo  = (int64_t) xrow * n_blocks + lane_k;
    const uint4 * xp   = (const uint4 *) (xh + xbo * 16);
    const float * xsp  = xs + xbo;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint2 u0_0 = make_uint2(0u, 0u), u1_0 = make_uint2(0u, 0u), u2_0 = make_uint2(0u, 0u);
    uint2 u0_1 = make_uint2(0u, 0u), u1_1 = make_uint2(0u, 0u), u2_1 = make_uint2(0u, 0u);
    if (n_chunks > 0) {
        mxfp4_shfl_load_a8e_chunk<true>(rp0_2, lane_k, align0, true, 0, u0_0, u1_0, u2_0);
        mxfp4_shfl_load_a8e_chunk<true>(rp1_2, lane_k, align1, true, 0, u0_1, u1_1, u2_1);
    } else if (tail_blocks > 0) {
        mxfp4_shfl_load_a8e_chunk<false>(rp0_2, lane_k, align0, true, nw0_tail, u0_0, u1_0, u2_0);
        mxfp4_shfl_load_a8e_chunk<false>(rp1_2, lane_k, align1, true, nw1_tail, u0_1, u1_1, u2_1);
    }

    for (int c = 0; c < n_chunks; ++c) {
        uint32_t w0, w1, w2, w3, w4, u2x_0, u2y_0;
        uint8_t  eb0, eb1;
        uint32_t q0_0, q1_0, q2_0, q3_0;
        uint32_t q0_1, q1_1, q2_1, q3_1;
        mxfp4_shfl_align_a8_even(u0_0, u1_0, u2_0, lane_k, align0, u2x_0, u2y_0);
        mxfp4_shfl_unpack_a8_u2(u0_0, u1_0, u2x_0, u2y_0, lane_k, w0, w1, w2, w3, w4);
        mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
        mxfp4_shfl_align_a8_even(u0_1, u1_1, u2_1, lane_k, align1, u2x_0, u2y_0);
        mxfp4_shfl_unpack_a8_u2(u0_1, u1_1, u2x_0, u2y_0, lane_k, w0, w1, w2, w3, w4);
        mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);

        if (c + 1 < n_chunks) {
            rp0_2 += 17;
            rp1_2 += 17;
            mxfp4_shfl_load_a8e_chunk<true>(rp0_2, lane_k, align0, true, 0, u0_0, u1_0, u2_0);
            mxfp4_shfl_load_a8e_chunk<true>(rp1_2, lane_k, align1, true, 0, u0_1, u1_1, u2_1);
        } else if (tail_blocks > 0) {
            rp0_2 += 17;
            rp1_2 += 17;
            mxfp4_shfl_load_a8e_chunk<false>(rp0_2, lane_k, align0, true, nw0_tail, u0_0, u1_0, u2_0);
            mxfp4_shfl_load_a8e_chunk<false>(rp1_2, lane_k, align1, true, nw1_tail, u0_1, u1_1, u2_1);
        }

        const float xs_val = __ldg(xsp);
        const uint4 xv0 = __ldg(xp + 0);
        const uint4 xv1 = __ldg(xp + 1);
        const uint4 xv2 = __ldg(xp + 2);
        const uint4 xv3 = __ldg(xp + 3);
        mxfp4_shfl_dot_pair_xv(q0_0, q1_0, q2_0, q3_0, q0_1, q1_1, q2_1, q3_1,
                               eb0, eb1, xv0, xv1, xv2, xv3, xs_val, lut256, acc0, acc1);
        xp  += 32;
        xsp += 8;
    }

    if (tail_blocks > 0) {
        uint32_t w0, w1, w2, w3, w4, u2x_0, u2y_0;
        uint8_t  eb0, eb1;
        uint32_t q0_0, q1_0, q2_0, q3_0;
        uint32_t q0_1, q1_1, q2_1, q3_1;
        mxfp4_shfl_align_a8_even(u0_0, u1_0, u2_0, lane_k, align0, u2x_0, u2y_0);
        mxfp4_shfl_unpack_a8_u2(u0_0, u1_0, u2x_0, u2y_0, lane_k, w0, w1, w2, w3, w4);
        mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
        mxfp4_shfl_align_a8_even(u0_1, u1_1, u2_1, lane_k, align1, u2x_0, u2y_0);
        mxfp4_shfl_unpack_a8_u2(u0_1, u1_1, u2x_0, u2y_0, lane_k, w0, w1, w2, w3, w4);
        mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);

        if (lane_k < tail_blocks) {
            const float xs_val = __ldg(xsp);
            const uint4 xv0 = __ldg(xp + 0);
            const uint4 xv1 = __ldg(xp + 1);
            const uint4 xv2 = __ldg(xp + 2);
            const uint4 xv3 = __ldg(xp + 3);
            mxfp4_shfl_dot_pair_xv(q0_0, q1_0, q2_0, q3_0, q0_1, q1_1, q2_1, q3_1,
                                   eb0, eb1, xv0, xv1, xv2, xv3, xs_val, lut256, acc0, acc1);
        }
    }

    acc0 = warp_reduce_sum<8>(acc0);
    acc1 = warp_reduce_sum<8>(acc1);
    if (lane_k == 0) {
        float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row0;
        d[0] = mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit);
        d[1] = mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit);
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, dst, ne01, n_experts, n_chunks, tail_blocks,
                     ne11, n_used, nb01, nb02, sd1, sd2, inv_limit, limit);
    NO_DEVICE_CODE;
#endif
}

// 4-rows-per-subwarp zero-s_buf register-shuffle decode GEMV (NWARPS=4, RPB=64).
// Processes pairs (0,1) and (2,3) per chunk with interleaved HBM2 prefetch and reuses xv0..xv3 + xs_val
// across all 4 rows (halves CTAs, lut256 inits, ids loads, and xh/xs LDG issue count vs shfl2).
//   EVEN_TAIL == false: ALIGN8 K % 256 == 0 fast path (17 uint2/chunk, 11 shuffles/row).
//   EVEN_TAIL == true : 2B-aligned rows (e.g. K=704, nb01=374), LDG.E.64 + 19 shuffles/row + tail.
// Requires ne01 % 64 == 0, !USE_PRMT, !INLINE_X.
template <bool FUSE_RELU_SQR, bool EVEN_TAIL>
static __global__ void __launch_bounds__(128)
mmvq_mxfp4_sm60_shfl4_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int n_chunks, const int tail_blocks,
        const int ne11, const int n_used,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit) {
#if defined(FP16_AVAILABLE)
    constexpr int NT  = 128;
    constexpr int RPB = 64;

    const int tid              = threadIdx.x;
    const int lane_k           = tid & 7;
    const int subwarp_in_block = tid >> 3;
    const int row0             = blockIdx.x * RPB + 4 * subwarp_in_block;
    const int n_blocks         = n_chunks * 8 + (EVEN_TAIL ? tail_blocks : 0);

    const int flat        = blockIdx.y;
    const int tok_direct  = flat / n_used;
    const int slot_direct = flat - tok_direct * n_used;
    const int e           = ids[(int64_t) tok_direct * si1 + slot_direct];
    if (e < 0 || e >= n_experts) {
        if (lane_k == 0) {
            float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row0;
            d[0] = 0.0f;
            d[1] = 0.0f;
            d[2] = 0.0f;
            d[3] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[256];
    mxfp4_init_lut256(lut256, tid, NT);
    __syncthreads();

    const char *  wexp     = w + (int64_t) e * nb02;
    uintptr_t     row_addr = (uintptr_t) (wexp + (int64_t) row0 * nb01);
    const int     s        = lane_k & 3;
    const int     xrow     = tok_direct * ne11 + (ne11 == 1 ? 0 : slot_direct);
    const int64_t xbo      = (int64_t) xrow * n_blocks + lane_k;
    const uint4 * xp       = (const uint4 *) (xh + xbo * 16);
    const float * xsp      = xs + xbo;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    uint2 u0_0 = make_uint2(0u, 0u), u1_0 = make_uint2(0u, 0u), u2_0 = make_uint2(0u, 0u);
    uint2 u0_1 = make_uint2(0u, 0u), u1_1 = make_uint2(0u, 0u), u2_1 = make_uint2(0u, 0u);

    auto load_pair_a8 = [&](const uint2 * rp0, const uint2 * rp1) {
        u0_0 = __ldg(rp0 + lane_k);
        u1_0 = __ldg(rp0 + lane_k + 8);
        if (lane_k == 0) { u2_0 = __ldg(rp0 + 16); }
        u0_1 = __ldg(rp1 + lane_k);
        u1_1 = __ldg(rp1 + lane_k + 8);
        if (lane_k == 0) { u2_1 = __ldg(rp1 + 16); }
    };

    auto load_pair_even_full = [&](const uintptr_t a0, const uintptr_t a1) {
        mxfp4_shfl_load_a8e_chunk<true>((const uint2 *) (a0 & ~uintptr_t(7)), lane_k, (int) (a0 & 7u), true, 0, u0_0, u1_0, u2_0);
        mxfp4_shfl_load_a8e_chunk<true>((const uint2 *) (a1 & ~uintptr_t(7)), lane_k, (int) (a1 & 7u), true, 0, u0_1, u1_1, u2_1);
    };

    auto load_pair_even_tail = [&](const uintptr_t a0, const uintptr_t a1) {
        const int al0 = (int) (a0 & 7u);
        const int al1 = (int) (a1 & 7u);
        mxfp4_shfl_load_a8e_chunk<false>((const uint2 *) (a0 & ~uintptr_t(7)), lane_k, al0, true, (al0 + tail_blocks * 17 + 3) >> 2, u0_0, u1_0, u2_0);
        mxfp4_shfl_load_a8e_chunk<false>((const uint2 *) (a1 & ~uintptr_t(7)), lane_k, al1, true, (al1 + tail_blocks * 17 + 3) >> 2, u0_1, u1_1, u2_1);
    };

    auto unpack_pair = [&](const int al0, const int al1,
                           uint8_t & eb0, uint32_t & q0_0, uint32_t & q1_0, uint32_t & q2_0, uint32_t & q3_0,
                           uint8_t & eb1, uint32_t & q0_1, uint32_t & q1_1, uint32_t & q2_1, uint32_t & q3_1) {
        uint32_t w0, w1, w2, w3, w4;
        if constexpr (EVEN_TAIL) {
            uint32_t u2x_0, u2y_0;
            mxfp4_shfl_align_a8_even(u0_0, u1_0, u2_0, lane_k, al0, u2x_0, u2y_0);
            mxfp4_shfl_unpack_a8_u2(u0_0, u1_0, u2x_0, u2y_0, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
            mxfp4_shfl_align_a8_even(u0_1, u1_1, u2_1, lane_k, al1, u2x_0, u2y_0);
            mxfp4_shfl_unpack_a8_u2(u0_1, u1_1, u2x_0, u2y_0, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);
        } else {
            GGML_UNUSED_VARS(al0, al1);
            mxfp4_shfl_unpack_a8(u0_0, u1_0, u2_0, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb0, q0_0, q1_0, q2_0, q3_0);
            mxfp4_shfl_unpack_a8(u0_1, u1_1, u2_1, lane_k, w0, w1, w2, w3, w4);
            mxfp4_extract_block(w0, w1, w2, w3, w4, s, eb1, q0_1, q1_1, q2_1, q3_1);
        }
    };

    const int al0 = EVEN_TAIL ? (int) (row_addr & 7u) : 0;
    const int al1 = EVEN_TAIL ? (int) ((row_addr + (uintptr_t) nb01) & 7u) : 0;
    const int al2 = EVEN_TAIL ? (int) ((row_addr + (uintptr_t) (2 * nb01)) & 7u) : 0;
    const int al3 = EVEN_TAIL ? (int) ((row_addr + (uintptr_t) (3 * nb01)) & 7u) : 0;

    if (n_chunks > 0) {
        if constexpr (EVEN_TAIL) {
            load_pair_even_full(row_addr, row_addr + (uintptr_t) nb01);
        } else {
            load_pair_a8((const uint2 *) row_addr, (const uint2 *) (row_addr + (uintptr_t) nb01));
        }
    } else if constexpr (EVEN_TAIL) {
        if (tail_blocks > 0) {
            load_pair_even_tail(row_addr, row_addr + (uintptr_t) nb01);
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        uint8_t  eb0, eb1;
        uint32_t q0_0, q1_0, q2_0, q3_0;
        uint32_t q0_1, q1_1, q2_1, q3_1;
        unpack_pair(al0, al1, eb0, q0_0, q1_0, q2_0, q3_0, eb1, q0_1, q1_1, q2_1, q3_1);

        if constexpr (EVEN_TAIL) {
            load_pair_even_full(row_addr + (uintptr_t) (2 * nb01), row_addr + (uintptr_t) (3 * nb01));
        } else {
            load_pair_a8((const uint2 *) (row_addr + (uintptr_t) (2 * nb01)),
                         (const uint2 *) (row_addr + (uintptr_t) (3 * nb01)));
        }

        const float xs_val = __ldg(xsp);
        const uint4 xv0 = __ldg(xp + 0);
        const uint4 xv1 = __ldg(xp + 1);
        const uint4 xv2 = __ldg(xp + 2);
        const uint4 xv3 = __ldg(xp + 3);
        mxfp4_shfl_dot_pair_xv(q0_0, q1_0, q2_0, q3_0, q0_1, q1_1, q2_1, q3_1,
                               eb0, eb1, xv0, xv1, xv2, xv3, xs_val, lut256, acc0, acc1);

        unpack_pair(al2, al3, eb0, q0_0, q1_0, q2_0, q3_0, eb1, q0_1, q1_1, q2_1, q3_1);

        row_addr += 136u;
        if (c + 1 < n_chunks) {
            if constexpr (EVEN_TAIL) {
                load_pair_even_full(row_addr, row_addr + (uintptr_t) nb01);
            } else {
                load_pair_a8((const uint2 *) row_addr, (const uint2 *) (row_addr + (uintptr_t) nb01));
            }
        } else if constexpr (EVEN_TAIL) {
            if (tail_blocks > 0) {
                load_pair_even_tail(row_addr, row_addr + (uintptr_t) nb01);
            }
        }

        mxfp4_shfl_dot_pair_xv(q0_0, q1_0, q2_0, q3_0, q0_1, q1_1, q2_1, q3_1,
                               eb0, eb1, xv0, xv1, xv2, xv3, xs_val, lut256, acc2, acc3);

        xp  += 32;
        xsp += 8;
    }

    if constexpr (EVEN_TAIL) {
        if (tail_blocks > 0) {
            uint8_t  eb0, eb1;
            uint32_t q0_0, q1_0, q2_0, q3_0;
            uint32_t q0_1, q1_1, q2_1, q3_1;
            unpack_pair(al0, al1, eb0, q0_0, q1_0, q2_0, q3_0, eb1, q0_1, q1_1, q2_1, q3_1);

            load_pair_even_tail(row_addr + (uintptr_t) (2 * nb01), row_addr + (uintptr_t) (3 * nb01));

            float xs_val = 0.0f;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xv2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xv3 = make_uint4(0u, 0u, 0u, 0u);
            if (lane_k < tail_blocks) {
                xs_val = __ldg(xsp);
                xv0 = __ldg(xp + 0);
                xv1 = __ldg(xp + 1);
                xv2 = __ldg(xp + 2);
                xv3 = __ldg(xp + 3);
                mxfp4_shfl_dot_pair_xv(q0_0, q1_0, q2_0, q3_0, q0_1, q1_1, q2_1, q3_1,
                                       eb0, eb1, xv0, xv1, xv2, xv3, xs_val, lut256, acc0, acc1);
            }

            unpack_pair(al2, al3, eb0, q0_0, q1_0, q2_0, q3_0, eb1, q0_1, q1_1, q2_1, q3_1);

            if (lane_k < tail_blocks) {
                mxfp4_shfl_dot_pair_xv(q0_0, q1_0, q2_0, q3_0, q0_1, q1_1, q2_1, q3_1,
                                       eb0, eb1, xv0, xv1, xv2, xv3, xs_val, lut256, acc2, acc3);
            }
        }
    }

    acc0 = warp_reduce_sum<8>(acc0);
    acc1 = warp_reduce_sum<8>(acc1);
    acc2 = warp_reduce_sum<8>(acc2);
    acc3 = warp_reduce_sum<8>(acc3);
    if (lane_k == 0) {
        float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1 + row0;
        const float v0 = mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit);
        const float v1 = mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit);
        const float v2 = mxfp4_epilogue<FUSE_RELU_SQR>(acc2, inv_limit, limit);
        const float v3 = mxfp4_epilogue<FUSE_RELU_SQR>(acc3, inv_limit, limit);
        if ((reinterpret_cast<uintptr_t>(d) & 15u) == 0) {
            *reinterpret_cast<float4 *>(d) = make_float4(v0, v1, v2, v3);
        } else {
            d[0] = v0;
            d[1] = v1;
            d[2] = v2;
            d[3] = v3;
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, dst, ne01, n_experts, n_chunks, tail_blocks,
                     ne11, n_used, nb01, nb02, sd1, sd2, inv_limit, limit);
    NO_DEVICE_CODE;
#endif
}

// Branch-minimal 4B-aligned coalesced load of one 8-block (FULL=true, 34 or 35 words) or tail (FULL=false, <=31 words) chunk.
template <bool FULL>
static __device__ __forceinline__ void mxfp4_blk2_load_a4(
        const uint32_t * __restrict__ rp4, const int lane_k, const bool has_w34,
        const bool ok, const int n_words,
        uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3, uint32_t & a4) {
    if (!ok) {
        a0 = a1 = a2 = a3 = a4 = 0u;
        return;
    }
    if constexpr (FULL) {
        GGML_UNUSED_VARS(n_words);
        a0 = __ldg(rp4 + lane_k);
        a1 = __ldg(rp4 + lane_k + 8);
        a2 = __ldg(rp4 + lane_k + 16);
        a3 = __ldg(rp4 + lane_k + 24);
        a4 = (lane_k < (has_w34 ? 3 : 2)) ? __ldg(rp4 + lane_k + 32) : 0u;
    } else {
        GGML_UNUSED_VARS(has_w34);
        a0 = (lane_k      < n_words) ? __ldg(rp4 + lane_k)      : 0u;
        a1 = (lane_k +  8 < n_words) ? __ldg(rp4 + lane_k +  8) : 0u;
        a2 = (lane_k + 16 < n_words) ? __ldg(rp4 + lane_k + 16) : 0u;
        a3 = (lane_k + 24 < n_words) ? __ldg(rp4 + lane_k + 24) : 0u;
        a4 = 0u;
    }
}

// 2-rows-per-subwarp general (ne00 % 64 == 0, nb01/nb02 % 2 == 0, src0->data % 4 == 0) decode GEMV kernel.
// Shares xh/xs loads (and optional lut256 SMEM when !USE_PRMT) across two adjacent rows per 8-lane subwarp (RPB = NWARPS * 8).
//   EXACT_M == true  : ne01 % RPB == 0; eliminates ok0/ok1 bounds branches.
//   COALESCED == true: coalesced 4B-aligned uint32_t loads staged via conflict-minimal s_buf[RPB][36] with prefetching
//                      and zero shuffle/funnelshift overhead (align in {0, 2}, invariant across 8-block / 136 B chunks).
//   INLINE_X == true : NWARPS==4, !USE_PRMT, ne00<=1024; converts FP32 row into SMEM in-kernel.
template <int NWARPS, bool USE_PRMT, bool FUSE_RELU_SQR, bool EXACT_M = false, bool COALESCED = false, bool INLINE_X = false>
static __global__ void __launch_bounds__(NWARPS * 32)
mmvq_mxfp4_sm60_blk2_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int n_blocks, const int ne11, const int n_used,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        const float * __restrict__ x_f32 = nullptr, const int64_t x_s11 = 0, const int64_t x_s12 = 0) {
#if defined(FP16_AVAILABLE)
    static_assert(!INLINE_X || (NWARPS == 4 && !USE_PRMT), "INLINE_X requires NWARPS==4 and !USE_PRMT");
    constexpr int NT  = NWARPS * 32;
    constexpr int RPB = NWARPS * 8;

    const int  tid              = threadIdx.x;
    const int  lane_k           = tid & 7;
    const int  subwarp_in_block = tid >> 3;
    const int  row0             = blockIdx.x * RPB + 2 * subwarp_in_block;
    const int  row1             = row0 + 1;
    const bool ok0              = EXACT_M ? true : (row0 < ne01);
    const bool ok1              = EXACT_M ? true : (row1 < ne01);

    const int flat        = blockIdx.y;
    const int tok_direct  = flat / n_used;
    const int slot_direct = flat - tok_direct * n_used;
    const int e           = ids[(int64_t) tok_direct * si1 + slot_direct];
    if (e < 0 || e >= n_experts) {
        if (lane_k == 0) {
            float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1;
            if (ok0) { d[row0] = 0.0f; }
            if (ok1) { d[row1] = 0.0f; }
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[USE_PRMT ? 1 : 256];
    // Stride 36 puts the 4 subwarps of a warp at banks {0,8,16,24} (row0) and {4,12,20,28} (row1):
    // 0 bank conflicts on STS.32 and <= 2-way on LDS.32, using only 4,608 B for NWARPS=4.
    __shared__ __align__(16) uint32_t s_buf[COALESCED ? RPB : 1][COALESCED ? 36 : 1];
    __shared__ __align__(16) half2 s_xh[INLINE_X ? 512 : 1];
    __shared__ float s_xs[INLINE_X ? 32 : 1];
    if constexpr (!USE_PRMT) {
        mxfp4_init_lut256(lut256, tid, NT);
    }
    if constexpr (INLINE_X) {
        const float * x_row = x_f32 + (int64_t) tok_direct * x_s12
                            + (ne11 == 1 ? (int64_t) 0 : (int64_t) slot_direct * x_s11);
        mxfp4_convert_row_to_smem<NWARPS>(x_row, s_xh, s_xs, n_blocks, tid);
    }
    if constexpr (!USE_PRMT || INLINE_X) {
        __syncthreads();
    }

    const char *    wexp      = w + (int64_t) e * nb02;
    const uintptr_t row0_addr = (uintptr_t) (wexp + (int64_t) (ok0 ? row0 : 0) * nb01);
    const uintptr_t row1_addr = EXACT_M ? (row0_addr + (uintptr_t) nb01)
                                        : (ok1 ? (row0_addr + (uintptr_t) nb01) : (uintptr_t) wexp);
    const uint4 *   xp        = nullptr;
    const float *   xsp       = nullptr;
    int             x_blk     = lane_k;
    if constexpr (INLINE_X) {
        GGML_UNUSED_VARS(xh, xs, xp, xsp);
    } else {
        GGML_UNUSED_VARS(s_xh, s_xs, x_f32, x_s11, x_s12, x_blk);
        const int     xrow = tok_direct * ne11 + (ne11 == 1 ? 0 : slot_direct);
        const int64_t xbo  = (int64_t) xrow * n_blocks + lane_k;
        xp  = (const uint4 *) (xh + xbo * 16);
        xsp = xs + xbo;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if constexpr (!COALESCED) {
        GGML_UNUSED_VARS(s_buf, x_blk);
        // 8 * 17 = 136 = 34 * 4 bytes, so alignment offsets s0/s1 are loop-invariant across b0 += 8.
        const uintptr_t  a0_init = row0_addr + (uintptr_t) lane_k * 17u;
        const uintptr_t  a1_init = row1_addr + (uintptr_t) lane_k * 17u;
        const int        s0      = (int) (a0_init & 3u);
        const int        s1      = (int) (a1_init & 3u);
        const uint32_t * p0      = (const uint32_t *) (a0_init & ~uintptr_t(3));
        const uint32_t * p1      = (const uint32_t *) (a1_init & ~uintptr_t(3));

        for (int b0 = 0; b0 < n_blocks; b0 += 8) {
            const int b = b0 + lane_k;
            if (b < n_blocks && (ok0 || ok1)) {
                uint8_t  eb0 = 0, eb1 = 0;
                uint32_t q0_0 = 0, q1_0 = 0, q2_0 = 0, q3_0 = 0;
                uint32_t q0_1 = 0, q1_1 = 0, q2_1 = 0, q3_1 = 0;
                if (ok0) {
                    mxfp4_extract_block(__ldg(p0 + 0), __ldg(p0 + 1), __ldg(p0 + 2), __ldg(p0 + 3), __ldg(p0 + 4),
                                        s0, eb0, q0_0, q1_0, q2_0, q3_0);
                }
                if (ok1) {
                    mxfp4_extract_block(__ldg(p1 + 0), __ldg(p1 + 1), __ldg(p1 + 2), __ldg(p1 + 3), __ldg(p1 + 4),
                                        s1, eb1, q0_1, q1_1, q2_1, q3_1);
                }

                float xs_val;
                if constexpr (INLINE_X) {
                    xs_val = s_xs[b];
                } else {
                    xs_val = __ldg(xsp);
                }
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    uint4 xv0, xv1;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + b * 16);
                        xv0 = s_xp[0];
                        xv1 = s_xp[1];
                    } else {
                        xv0 = __ldg(xp + 0);
                        xv1 = __ldg(xp + 1);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_0, lut256), xv0, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_1, lut256), xv0, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_0, lut256), xv1, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_1, lut256), xv1, h1); }
                }
                {
                    uint4 xv2, xv3;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + b * 16);
                        xv2 = s_xp[2];
                        xv3 = s_xp[3];
                    } else {
                        xv2 = __ldg(xp + 2);
                        xv3 = __ldg(xp + 3);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_0, lut256), xv2, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_1, lut256), xv2, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_0, lut256), xv3, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_1, lut256), xv3, h1); }
                }
                const float2 f2 = mxfp4_hsum_pair(h0, h1);
                if (ok0) {
                    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
                }
                if (ok1) {
                    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
                }
            }
            p0  += 34;
            p1  += 34;
            if constexpr (!INLINE_X) {
                xp  += 32;
                xsp += 8;
            }
        }
    } else {
        // src0->data % 4 == 0 and nb01/nb02 % 2 == 0 guarantee align0, align1 in {0, 2}.
        // Since 8 * 17 = 136 bytes (34 uint32_t), align, iw0, and s are invariant across chunks.
        const int        align0   = (int) (row0_addr & 3u);
        const int        align1   = (int) (row1_addr & 3u);
        const bool       has_w34_0 = (align0 != 0);
        const bool       has_w34_1 = (align1 != 0);
        const uint32_t * rp0_4    = (const uint32_t *) (row0_addr & ~uintptr_t(3));
        const uint32_t * rp1_4    = (const uint32_t *) (row1_addr & ~uintptr_t(3));
        const int        iw0_0    = (align0 + (lane_k << 4) + lane_k) >> 2;
        const int        iw0_1    = (align1 + (lane_k << 4) + lane_k) >> 2;
        const int        s0       = (align0 + lane_k) & 3;
        const int        s1       = (align1 + lane_k) & 3;
        const int        n_chunks = n_blocks >> 3;
        const int        tail_blk = n_blocks & 7;
        const int        nw0_tail = tail_blk > 0 ? ((align0 + tail_blk * 17 + 3) >> 2) : 0;
        const int        nw1_tail = tail_blk > 0 ? ((align1 + tail_blk * 17 + 3) >> 2) : 0;
        uint32_t *       srow0    = s_buf[2 * subwarp_in_block + 0];
        uint32_t *       srow1    = s_buf[2 * subwarp_in_block + 1];

        uint32_t a0_0 = 0, a1_0 = 0, a2_0 = 0, a3_0 = 0, a4_0 = 0;
        uint32_t a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0, a4_1 = 0;
        if (n_chunks > 0) {
            mxfp4_blk2_load_a4<true>(rp0_4, lane_k, has_w34_0, ok0, 0, a0_0, a1_0, a2_0, a3_0, a4_0);
            mxfp4_blk2_load_a4<true>(rp1_4, lane_k, has_w34_1, ok1, 0, a0_1, a1_1, a2_1, a3_1, a4_1);
        } else if (tail_blk > 0) {
            mxfp4_blk2_load_a4<false>(rp0_4, lane_k, false, ok0, nw0_tail, a0_0, a1_0, a2_0, a3_0, a4_0);
            mxfp4_blk2_load_a4<false>(rp1_4, lane_k, false, ok1, nw1_tail, a0_1, a1_1, a2_1, a3_1, a4_1);
        }

        for (int c = 0; c < n_chunks; ++c) {
            if (ok0) {
                srow0[lane_k]      = a0_0;
                srow0[lane_k + 8]  = a1_0;
                srow0[lane_k + 16] = a2_0;
                srow0[lane_k + 24] = a3_0;
                if (lane_k < 3) {
                    srow0[lane_k + 32] = a4_0;
                }
            }
            if (ok1) {
                srow1[lane_k]      = a0_1;
                srow1[lane_k + 8]  = a1_1;
                srow1[lane_k + 16] = a2_1;
                srow1[lane_k + 24] = a3_1;
                if (lane_k < 3) {
                    srow1[lane_k + 32] = a4_1;
                }
            }
            __syncwarp();

            uint8_t  eb0 = 0, eb1 = 0;
            uint32_t q0_0 = 0, q1_0 = 0, q2_0 = 0, q3_0 = 0;
            uint32_t q0_1 = 0, q1_1 = 0, q2_1 = 0, q3_1 = 0;
            if (ok0) {
                mxfp4_extract_block(
                    srow0[iw0_0 + 0], srow0[iw0_0 + 1], srow0[iw0_0 + 2], srow0[iw0_0 + 3], srow0[iw0_0 + 4],
                    s0, eb0, q0_0, q1_0, q2_0, q3_0);
            }
            if (ok1) {
                mxfp4_extract_block(
                    srow1[iw0_1 + 0], srow1[iw0_1 + 1], srow1[iw0_1 + 2], srow1[iw0_1 + 3], srow1[iw0_1 + 4],
                    s1, eb1, q0_1, q1_1, q2_1, q3_1);
            }

            if (c + 1 < n_chunks) {
                rp0_4 += 34;
                rp1_4 += 34;
                mxfp4_blk2_load_a4<true>(rp0_4, lane_k, has_w34_0, ok0, 0, a0_0, a1_0, a2_0, a3_0, a4_0);
                mxfp4_blk2_load_a4<true>(rp1_4, lane_k, has_w34_1, ok1, 0, a0_1, a1_1, a2_1, a3_1, a4_1);
            } else if (tail_blk > 0) {
                rp0_4 += 34;
                rp1_4 += 34;
                mxfp4_blk2_load_a4<false>(rp0_4, lane_k, false, ok0, nw0_tail, a0_0, a1_0, a2_0, a3_0, a4_0);
                mxfp4_blk2_load_a4<false>(rp1_4, lane_k, false, ok1, nw1_tail, a0_1, a1_1, a2_1, a3_1, a4_1);
            }

            if (ok0 || ok1) {
                float xs_val;
                if constexpr (INLINE_X) {
                    xs_val = s_xs[x_blk];
                } else {
                    xs_val = __ldg(xsp);
                }
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    uint4 xv0, xv1;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + x_blk * 16);
                        xv0 = s_xp[0];
                        xv1 = s_xp[1];
                    } else {
                        xv0 = __ldg(xp + 0);
                        xv1 = __ldg(xp + 1);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_0, lut256), xv0, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_1, lut256), xv0, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_0, lut256), xv1, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_1, lut256), xv1, h1); }
                }
                {
                    uint4 xv2, xv3;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + x_blk * 16);
                        xv2 = s_xp[2];
                        xv3 = s_xp[3];
                    } else {
                        xv2 = __ldg(xp + 2);
                        xv3 = __ldg(xp + 3);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_0, lut256), xv2, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_1, lut256), xv2, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_0, lut256), xv3, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_1, lut256), xv3, h1); }
                }
                const float2 f2 = mxfp4_hsum_pair(h0, h1);
                if (ok0) {
                    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
                }
                if (ok1) {
                    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
                }
            }
            if constexpr (INLINE_X) {
                x_blk += 8;
            } else {
                xp  += 32;
                xsp += 8;
            }
            if (c + 1 < n_chunks || tail_blk > 0) {
                __syncwarp();
            }
        }

        if (tail_blk > 0) {
            if (ok0) {
                srow0[lane_k]      = a0_0;
                srow0[lane_k + 8]  = a1_0;
                srow0[lane_k + 16] = a2_0;
                srow0[lane_k + 24] = a3_0;
            }
            if (ok1) {
                srow1[lane_k]      = a0_1;
                srow1[lane_k + 8]  = a1_1;
                srow1[lane_k + 16] = a2_1;
                srow1[lane_k + 24] = a3_1;
            }
            __syncwarp();

            if (lane_k < tail_blk && (ok0 || ok1)) {
                uint8_t  eb0 = 0, eb1 = 0;
                uint32_t q0_0 = 0, q1_0 = 0, q2_0 = 0, q3_0 = 0;
                uint32_t q0_1 = 0, q1_1 = 0, q2_1 = 0, q3_1 = 0;
                if (ok0) {
                    mxfp4_extract_block(
                        srow0[iw0_0 + 0], srow0[iw0_0 + 1], srow0[iw0_0 + 2], srow0[iw0_0 + 3], srow0[iw0_0 + 4],
                        s0, eb0, q0_0, q1_0, q2_0, q3_0);
                }
                if (ok1) {
                    mxfp4_extract_block(
                        srow1[iw0_1 + 0], srow1[iw0_1 + 1], srow1[iw0_1 + 2], srow1[iw0_1 + 3], srow1[iw0_1 + 4],
                        s1, eb1, q0_1, q1_1, q2_1, q3_1);
                }

                float xs_val;
                if constexpr (INLINE_X) {
                    xs_val = s_xs[x_blk];
                } else {
                    xs_val = __ldg(xsp);
                }
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    uint4 xv0, xv1;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + x_blk * 16);
                        xv0 = s_xp[0];
                        xv1 = s_xp[1];
                    } else {
                        xv0 = __ldg(xp + 0);
                        xv1 = __ldg(xp + 1);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_0, lut256), xv0, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q0_1, lut256), xv0, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_0, lut256), xv1, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q1_1, lut256), xv1, h1); }
                }
                {
                    uint4 xv2, xv3;
                    if constexpr (INLINE_X) {
                        const uint4 * s_xp = (const uint4 *) (s_xh + x_blk * 16);
                        xv2 = s_xp[2];
                        xv3 = s_xp[3];
                    } else {
                        xv2 = __ldg(xp + 2);
                        xv3 = __ldg(xp + 3);
                    }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_0, lut256), xv2, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q2_1, lut256), xv2, h1); }
                    if (ok0) { h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_0, lut256), xv3, h0); }
                    if (ok1) { h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<USE_PRMT>(q3_1, lut256), xv3, h1); }
                }
                const float2 f2 = mxfp4_hsum_pair(h0, h1);
                if (ok0) {
                    acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
                }
                if (ok1) {
                    acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
                }
            }
        }
    }

    acc0 = warp_reduce_sum<8>(acc0);
    acc1 = warp_reduce_sum<8>(acc1);
    if (lane_k == 0) {
        float * d = dst + (int64_t) tok_direct * sd2 + (int64_t) slot_direct * sd1;
        if (ok0) { d[row0] = mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit); }
        if (ok1) { d[row1] = mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit); }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, dst, ne01, n_experts, n_blocks, ne11, n_used, nb01, nb02, sd1, sd2, inv_limit, limit,
                     x_f32, x_s11, x_s12);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Path 1B: Planar PMX4 Decode Kernels (T = 1..8, 100% 16B-aligned LDG.E.128, 0 SMEM weight staging)
// =================================================================================================

// Non-dedup PMX4 decode GEMV (T == 1, non-R4 shapes, or GGML_CUDA_PMX4_R4=0):
// NT = 128 (4 warps, 16 subwarps of 8 lanes), RPB = 32 (2 rows per subwarp).
// 3D grid (ceil(ne01/32), n_used, n_tokens) avoids software division; compile-time LUT init +
// 32-bit block offsets + lean register footprint allow 12 CTAs/SM (48 warps/SM, <=40 regs, 0 spills).
template <bool FUSE_RELU_SQR, bool STORE_ACT, bool FUSE_WRED>
static __global__ void __launch_bounds__(128, 12)
mmvq_pmx4_sm60_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        const float * __restrict__ probs, const int64_t p_s_slot, const int64_t p_s_tok,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int nb_row, const int ne11, const int n_used,
        const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        half2 * __restrict__ out_xh, float * __restrict__ out_xs, const bool skip_dst) {
#if defined(FP16_AVAILABLE)
    static_assert(!(FUSE_WRED && (FUSE_RELU_SQR || STORE_ACT)), "FUSE_WRED cannot combine with RELU_SQR or STORE_ACT");
    constexpr int NT  = 128;
    constexpr int RPB = 32;

    const int  tid    = threadIdx.x;
    const int  lane_k = tid & 7;
    const int  sw     = tid >> 3; // 0..15
    const int  row0   = blockIdx.x * RPB + 2 * sw;
    const int  row1   = row0 + 1;
    const bool ok0    = row0 < ne01;
    const bool ok1    = row1 < ne01;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = ids[(int64_t) tok * si1 + slot];
    if (e < 0 || e >= n_experts) {
        if constexpr (!FUSE_WRED) {
            if (!skip_dst && lane_k == 0) {
                float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row0;
                if (ok0) { d[0] = 0.0f; }
                if (ok1) { d[1] = 0.0f; }
            }
            if constexpr (STORE_ACT) {
                const int     flat = tok * n_used + slot;
                const int64_t bo   = (int64_t) flat * (ne01 >> 5) + blockIdx.x;
                if (tid < 8) {
                    ((uint2 *) (out_xh + bo * 16))[tid] = make_uint2(0u, 0u);
                }
                if (tid == 0) {
                    out_xs[bo] = 1.0f;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[256];
    __shared__ float s_act[STORE_ACT ? 32 : 1];
    mxfp4_init_lut256_ct<NT>(lut256, tid);
    __syncthreads();

    const char *    wexp     = w + (size_t) e * (size_t) nb02;
    const uint32_t  nblk_exp = (uint32_t) ne01 * (uint32_t) nb_row;
    const uint32_t  row0_off = (uint32_t) (ok0 ? row0 : 0) * (uint32_t) nb_row;
    const int       row1_off = (ok0 && ok1) ? nb_row : 0;
    const uint4 *   qs0      = (const uint4 *) wexp + row0_off;
    const uint8_t * e0       = (const uint8_t *) (wexp + (size_t) nblk_exp * 16) + row0_off;

    const int     xrow = tok * ne11 + (ne11 == 1 ? 0 : slot);
    const int     xbo  = xrow * nb_row + lane_k;
    const uint4 * xp   = (const uint4 *) (xh + (int64_t) xbo * 16);
    const float * xsp  = xs + xbo;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

#pragma unroll 1
    for (int b = lane_k; b < nb_row; b += 8) {
        const uint4   q0  = __ldg(qs0 + b);
        const uint4   q1  = __ldg(qs0 + row1_off + b);
        const uint8_t eb0 = __ldg(e0  + b);
        const uint8_t eb1 = __ldg(e0  + row1_off + b);

        half2 h0 = make_half2(0.0f, 0.0f);
        half2 h1 = make_half2(0.0f, 0.0f);
        if constexpr (STORE_ACT) {
            {
                const uint4 xv = __ldg(xp + 0);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.x, lut256), xv, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.x, lut256), xv, h1);
            }
            {
                const uint4 xv = __ldg(xp + 1);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.y, lut256), xv, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.y, lut256), xv, h1);
            }
            {
                const uint4 xv = __ldg(xp + 2);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.z, lut256), xv, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.z, lut256), xv, h1);
            }
            {
                const uint4 xv = __ldg(xp + 3);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.w, lut256), xv, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.w, lut256), xv, h1);
            }
        } else {
            {
                const uint4 xv0 = __ldg(xp + 0);
                const uint4 xv1 = __ldg(xp + 1);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.x, lut256), xv0, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.x, lut256), xv0, h1);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.y, lut256), xv1, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.y, lut256), xv1, h1);
            }
            {
                const uint4 xv2 = __ldg(xp + 2);
                const uint4 xv3 = __ldg(xp + 3);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.z, lut256), xv2, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.z, lut256), xv2, h1);
                h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.w, lut256), xv3, h0);
                h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.w, lut256), xv3, h1);
            }
        }
        const float  xs_val = __ldg(xsp);
        const float2 f2     = mxfp4_hsum_pair(h0, h1);
        acc0 += ggml_cuda_e8m0_to_fp32(eb0) * xs_val * f2.x;
        acc1 += ggml_cuda_e8m0_to_fp32(eb1) * xs_val * f2.y;
        xp  += 32;
        xsp += 8;
    }

    acc0 = warp_reduce_sum<8>(acc0);
    acc1 = warp_reduce_sum<8>(acc1);

    if constexpr (FUSE_WRED) {
        if (lane_k == 0) {
            const float prob = __ldg(probs + (int64_t) blockIdx.z * p_s_tok + (int64_t) blockIdx.y * p_s_slot);
            float * d = dst + (int64_t) blockIdx.z * sd2 + row0;
            if (ok0) { atomicAdd(d + 0, acc0 * prob); }
            if (ok1) { atomicAdd(d + 1, acc1 * prob); }
        }
        GGML_UNUSED_VARS(n_used, sd1, inv_limit, limit, out_xh, out_xs, skip_dst, s_act);
    } else {
        GGML_UNUSED_VARS(probs, p_s_slot, p_s_tok);
        if (lane_k == 0) {
            const float v0 = ok0 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit) : 0.0f;
            const float v1 = ok1 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit) : 0.0f;
            if (!skip_dst) {
                float * d = dst + (int64_t) blockIdx.z * sd2 + (int64_t) blockIdx.y * sd1 + row0;
                if (ok0) { d[0] = v0; }
                if (ok1) { d[1] = v1; }
            }
            if constexpr (STORE_ACT) {
                s_act[2 * sw + 0] = v0;
                s_act[2 * sw + 1] = v1;
            }
        }
        if constexpr (STORE_ACT) {
            __syncthreads();
            if (tid < 32) {
                const float    v     = s_act[tid];
                const float    amax  = warp_reduce_max<32>(fabsf(v));
                const bool     nz    = amax > 1e-30f;
                const float    s_q   = nz ? amax : 1.0f;
                const float    id    = nz ? (1.0f / amax) : 0.0f;
                const half     qh    = __float2half(v * id);
                const uint32_t qh_u  = (uint32_t) __half_as_ushort(qh);
                const uint32_t qh_hu = __shfl_down_sync(0xffffffffu, qh_u, 16, 32);
                const int      flat  = (int) blockIdx.z * n_used + (int) blockIdx.y;
                const int64_t  bo    = (int64_t) flat * (ne01 >> 5) + blockIdx.x;
                if (tid < 16) {
                    out_xh[bo * 16 + tid] = mxfp4_h2(qh_u | (qh_hu << 16));
                }
                if (tid == 0) {
                    out_xs[bo] = s_q;
                }
            }
        } else {
            GGML_UNUSED_VARS(n_used, out_xh, out_xs, s_act);
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, probs, p_s_slot, p_s_tok, dst, ne01, n_experts, nb_row,
                     ne11, n_used, nb02, sd1, sd2, inv_limit, limit, out_xh, out_xs, skip_dst);
    NO_DEVICE_CODE;
#endif
}

// 4-row/subwarp single-wave PMX4 decode GEMV (RPB = 64, NT = 128, ne01 % 64 == 0, T = 2..8):
// Amortizes each 64B activation block across 4 rows (2x lower act bandwidth, 2x fewer CTAs/lut inits/barriers),
// fitting 400..480 CTAs at T=4 into ONE single wave on 56 SMs (<= 48..56 regs, 9..10 CTAs/SM, 0 spills).
template <bool FUSE_RELU_SQR, bool STORE_ACT, bool FUSE_WRED>
static __global__ void __launch_bounds__(128, STORE_ACT ? 9 : 10)
mmvq_pmx4_sm60_r4_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids, const int64_t si1,
        const float * __restrict__ probs, const int64_t p_s_slot, const int64_t p_s_tok,
        float * __restrict__ dst,
        const int ne01, const int n_experts, const int nb_row, const int ne11, const int n_used,
        const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        half2 * __restrict__ out_xh, float * __restrict__ out_xs, const bool skip_dst) {
#if defined(FP16_AVAILABLE)
    static_assert(!(FUSE_WRED && (FUSE_RELU_SQR || STORE_ACT)), "FUSE_WRED cannot combine with RELU_SQR or STORE_ACT");
    constexpr int NT  = 128;
    constexpr int RPB = 64;

    const int tid    = threadIdx.x;
    const int lane_k = tid & 7;
    const int sw     = tid >> 3; // 0..15
    const int row0   = blockIdx.x * RPB + 4 * sw;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = ids[(int64_t) tok * si1 + slot];
    if (e < 0 || e >= n_experts) {
        if constexpr (!FUSE_WRED) {
            if (!skip_dst && lane_k == 0) {
                float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row0;
                d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f; d[3] = 0.0f;
            }
            if constexpr (STORE_ACT) {
                const int     flat = tok * n_used + slot;
                const int64_t bo0  = (int64_t) flat * (ne01 >> 5) + (int64_t) blockIdx.x * 2;
                if (tid < 16) {
                    ((uint2 *) (out_xh + bo0 * 16))[tid] = make_uint2(0u, 0u);
                }
                if (tid < 2) {
                    out_xs[bo0 + tid] = 1.0f;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) uint32_t lut256[256];
    __shared__ float s_act[STORE_ACT ? 64 : 1];
    mxfp4_init_lut256_ct<NT>(lut256, tid);
    __syncthreads();

    const char *    wexp     = w + (size_t) e * (size_t) nb02;
    const uint32_t  nblk_exp = (uint32_t) ne01 * (uint32_t) nb_row;
    const uint32_t  row0_off = (uint32_t) row0 * (uint32_t) nb_row;
    const uint4 *   qs0      = (const uint4 *) wexp + row0_off;
    const uint8_t * e0       = (const uint8_t *) (wexp + (size_t) nblk_exp * 16) + row0_off;

    const int     xrow = tok * ne11 + (ne11 == 1 ? 0 : slot);
    const int     xbo  = xrow * nb_row + lane_k;
    const uint4 * xp   = (const uint4 *) (xh + (int64_t) xbo * 16);
    const float * xsp  = xs + xbo;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

#pragma unroll 1
    for (int b = lane_k; b < nb_row; b += 8) {
        const uint4 q0 = __ldg(qs0 + b);
        const uint4 q1 = __ldg(qs0 + b + nb_row);
        const uint4 q2 = __ldg(qs0 + b + 2 * nb_row);
        const uint4 q3 = __ldg(qs0 + b + 3 * nb_row);

        half2 h0 = make_half2(0.0f, 0.0f);
        half2 h1 = make_half2(0.0f, 0.0f);
        half2 h2 = make_half2(0.0f, 0.0f);
        half2 h3 = make_half2(0.0f, 0.0f);
        {
            const uint4 xv = __ldg(xp + 0);
            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.x, lut256), xv, h0);
            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.x, lut256), xv, h1);
            h2 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q2.x, lut256), xv, h2);
            h3 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q3.x, lut256), xv, h3);
        }
        {
            const uint4 xv = __ldg(xp + 1);
            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.y, lut256), xv, h0);
            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.y, lut256), xv, h1);
            h2 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q2.y, lut256), xv, h2);
            h3 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q3.y, lut256), xv, h3);
        }
        {
            const uint4 xv = __ldg(xp + 2);
            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.z, lut256), xv, h0);
            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.z, lut256), xv, h1);
            h2 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q2.z, lut256), xv, h2);
            h3 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q3.z, lut256), xv, h3);
        }
        {
            const uint4 xv = __ldg(xp + 3);
            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.w, lut256), xv, h0);
            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.w, lut256), xv, h1);
            h2 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q2.w, lut256), xv, h2);
            h3 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q3.w, lut256), xv, h3);
        }
        const float  xs_val = __ldg(xsp);
        const float2 f01    = mxfp4_hsum_pair(h0, h1);
        const float2 f23    = mxfp4_hsum_pair(h2, h3);
        acc0 += ggml_cuda_e8m0_to_fp32(__ldg(e0 + b))              * xs_val * f01.x;
        acc1 += ggml_cuda_e8m0_to_fp32(__ldg(e0 + b + nb_row))     * xs_val * f01.y;
        acc2 += ggml_cuda_e8m0_to_fp32(__ldg(e0 + b + 2 * nb_row)) * xs_val * f23.x;
        acc3 += ggml_cuda_e8m0_to_fp32(__ldg(e0 + b + 3 * nb_row)) * xs_val * f23.y;
        xp  += 32;
        xsp += 8;
    }

    acc0 = warp_reduce_sum<8>(acc0);
    acc1 = warp_reduce_sum<8>(acc1);
    acc2 = warp_reduce_sum<8>(acc2);
    acc3 = warp_reduce_sum<8>(acc3);

    if constexpr (FUSE_WRED) {
        if (lane_k == 0) {
            const float prob = __ldg(probs + (int64_t) tok * p_s_tok + (int64_t) slot * p_s_slot);
            float * d = dst + (int64_t) tok * sd2 + row0;
            atomicAdd(d + 0, acc0 * prob);
            atomicAdd(d + 1, acc1 * prob);
            atomicAdd(d + 2, acc2 * prob);
            atomicAdd(d + 3, acc3 * prob);
        }
        GGML_UNUSED_VARS(n_used, sd1, inv_limit, limit, out_xh, out_xs, skip_dst, s_act);
    } else {
        GGML_UNUSED_VARS(probs, p_s_slot, p_s_tok);
        if (lane_k == 0) {
            const float v0 = mxfp4_epilogue<FUSE_RELU_SQR>(acc0, inv_limit, limit);
            const float v1 = mxfp4_epilogue<FUSE_RELU_SQR>(acc1, inv_limit, limit);
            const float v2 = mxfp4_epilogue<FUSE_RELU_SQR>(acc2, inv_limit, limit);
            const float v3 = mxfp4_epilogue<FUSE_RELU_SQR>(acc3, inv_limit, limit);
            if (!skip_dst) {
                float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row0;
                d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
            }
            if constexpr (STORE_ACT) {
                s_act[4 * sw + 0] = v0;
                s_act[4 * sw + 1] = v1;
                s_act[4 * sw + 2] = v2;
                s_act[4 * sw + 3] = v3;
            }
        }
        if constexpr (STORE_ACT) {
            __syncthreads();
            const int wid  = tid >> 5;
            const int lane = tid & 31;
            if (wid < 2) {
                const float    v     = s_act[wid * 32 + lane];
                const float    amax  = warp_reduce_max<32>(fabsf(v));
                const bool     nz    = amax > 1e-30f;
                const float    s_q   = nz ? amax : 1.0f;
                const float    id    = nz ? (1.0f / amax) : 0.0f;
                const half     qh    = __float2half(v * id);
                const uint32_t qh_u  = (uint32_t) __half_as_ushort(qh);
                const uint32_t qh_hu = __shfl_down_sync(0xffffffffu, qh_u, 16, 32);
                const int      flat  = tok * n_used + slot;
                const int64_t  bo    = (int64_t) flat * (ne01 >> 5) + (int64_t) blockIdx.x * 2 + wid;
                if (lane < 16) {
                    out_xh[bo * 16 + lane] = mxfp4_h2(qh_u | (qh_hu << 16));
                }
                if (lane == 0) {
                    out_xs[bo] = s_q;
                }
            }
        } else {
            GGML_UNUSED_VARS(n_used, out_xh, out_xs, s_act);
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids, si1, probs, p_s_slot, p_s_tok, dst, ne01, n_experts, nb_row,
                     ne11, n_used, nb02, sd1, sd2, inv_limit, limit, out_xh, out_xs, skip_dst);
    NO_DEVICE_CODE;
#endif
}

// Stream-decoded 1-word-at-a-time helper for 2 tokens sharing one decoded weight word.
static __device__ __forceinline__ void pmx4_step_word_2tok(
        const uint32_t qw, const uint32_t * __restrict__ lut256,
        const uint4 * __restrict__ pa, const uint4 * __restrict__ pb,
        half2 & ha, half2 & hb) {
    const uint4 wv = mxfp4_decode_u4<false>(qw, lut256);
    ha = mxfp4_hfma2_u4(wv, __ldg(pa), ha);
    hb = mxfp4_hfma2_u4(wv, __ldg(pb), hb);
}

// 2-row/subwarp low-register token-expert dedup PMX4 decode kernel (T = 2..8, opt-in GGML_CUDA_PMX4_DEDUP=1):
// NT = 128 (4 warps, 16 subwarps of 8 lanes), RPB = 32 (2 rows per subwarp — matches mmvq_pmx4_sm60_kernel).
// Processes up to 2 hits per pass (g0 += 2):
//   - 1 hit  (~70% of unique experts at T=4): pure-register 2-row path matching mmvq_pmx4_sm60_kernel.
//   - 2 hits (~25% of unique experts at T=4): loads q0/q1 ONCE from HBM2, decodes each word ONCE across both tokens.
// __launch_bounds__(128, 9) holds REG = 56, STACK = 0 (0 spills), SHARED = 1040..1296 B (9 CTAs/SM = 36 warps/SM on sm_60).
template <bool FUSE_RELU_SQR, bool STORE_ACT, bool FUSE_WRED>
static __global__ void __launch_bounds__(128, 9)
mmvq_pmx4_sm60_dedup_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ meta,
        const int32_t * __restrict__ uniq_exp, const int32_t * __restrict__ uniq_off, const int32_t * __restrict__ uniq_cnt,
        const int32_t * __restrict__ packed_hits, const int32_t * __restrict__ skip_hits,
        const float * __restrict__ probs, const int64_t p_s_slot, const int64_t p_s_tok,
        float * __restrict__ dst,
        const int ne01, const int nb_row, const int ne11, const int n_used, const int n_assign,
        const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        half2 * __restrict__ out_xh, float * __restrict__ out_xs, const bool skip_dst) {
#if defined(FP16_AVAILABLE)
    static_assert(!(FUSE_WRED && (FUSE_RELU_SQR || STORE_ACT)), "FUSE_WRED cannot combine with RELU_SQR or STORE_ACT");
    constexpr int NT  = 128;
    constexpr int RPB = 32;

    const int  tid    = threadIdx.x;
    const int  lane_k = tid & 7;
    const int  sw     = tid >> 3; // 0..15
    const int  row0   = blockIdx.x * RPB + 2 * sw;
    const int  row1   = row0 + 1;
    const bool ok0    = row0 < ne01;
    const bool ok1    = row1 < ne01;

    const int n_uniq = meta[0];
    const int n_skip = meta[1];
    const int by     = blockIdx.y;

    if (by >= n_assign - n_skip) {
        if constexpr (!FUSE_WRED) {
            const int packed = skip_hits[n_assign - 1 - by];
            const int tok    = packed >> 16;
            const int slot   = packed & 0xFFFF;
            if (!skip_dst && lane_k == 0) {
                float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1;
                if (ok0) { d[row0] = 0.0f; }
                if (ok1) { d[row1] = 0.0f; }
            }
            if constexpr (STORE_ACT) {
                const int     flat = tok * n_used + slot;
                const int64_t bo   = (int64_t) flat * (ne01 >> 5) + blockIdx.x;
                if (tid < 8) {
                    ((uint2 *) (out_xh + bo * 16))[tid] = make_uint2(0u, 0u);
                }
                if (tid == 0) {
                    out_xs[bo] = 1.0f;
                }
            }
        }
        return;
    }
    if (by >= n_uniq) {
        return;
    }

    __shared__ __align__(16) uint32_t lut256[256];
    __shared__ float s_act[STORE_ACT ? 2 : 1][STORE_ACT ? 32 : 1];
    __shared__ int   s_packed[2];
    __shared__ int   s_xoff[2];
    __shared__ float s_prob[FUSE_WRED ? 2 : 1];

    mxfp4_init_lut256_ct<NT>(lut256, tid);
    __syncthreads();

    const int e   = uniq_exp[by];
    const int off = uniq_off[by];
    const int cnt = uniq_cnt[by];

    const char *    wexp     = w + (size_t) e * (size_t) nb02;
    const size_t    nblk_exp = (size_t) ne01 * (size_t) nb_row;
    const size_t    row0_off = (size_t) (ok0 ? row0 : 0) * (size_t) nb_row;
    const int       row1_off = (ok0 && ok1) ? nb_row : 0;
    const uint4 *   qs0      = (const uint4 *) wexp + row0_off;
    const uint8_t * e0       = (const uint8_t *) (wexp + nblk_exp * 16) + row0_off;
    const uint4 *   xh4      = (const uint4 *) xh;

    for (int g0 = 0; g0 < cnt; g0 += 2) {
        const bool has2 = (g0 + 1) < cnt;
        if (tid < (has2 ? 2 : 1)) {
            const int p    = packed_hits[off + g0 + tid];
            const int tok  = p >> 16;
            const int slot = p & 0xFFFF;
            const int xrow = tok * ne11 + (ne11 == 1 ? 0 : slot);
            s_packed[tid]  = p;
            s_xoff[tid]    = xrow * nb_row;
            if constexpr (FUSE_WRED) {
                s_prob[tid] = __ldg(probs + (int64_t) tok * p_s_tok + (int64_t) slot * p_s_slot);
            }
        }
        __syncthreads();

        float acc0a = 0.0f, acc1a = 0.0f;
        float acc0b = 0.0f, acc1b = 0.0f;

        if (!has2) {
            const uint4 * xp0 = xh4 + (((int64_t) (s_xoff[0] + lane_k)) << 2);
#pragma unroll 1
            for (int b = lane_k; b < nb_row; b += 8) {
                const uint4 q0 = __ldg(qs0 + b);
                const uint4 q1 = __ldg(qs0 + row1_off + b);
                half2 h0 = make_half2(0.0f, 0.0f);
                half2 h1 = make_half2(0.0f, 0.0f);
                {
                    const uint4 xv = __ldg(xp0 + 0);
                    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.x, lut256), xv, h0);
                    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.x, lut256), xv, h1);
                }
                {
                    const uint4 xv = __ldg(xp0 + 1);
                    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.y, lut256), xv, h0);
                    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.y, lut256), xv, h1);
                }
                {
                    const uint4 xv = __ldg(xp0 + 2);
                    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.z, lut256), xv, h0);
                    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.z, lut256), xv, h1);
                }
                {
                    const uint4 xv = __ldg(xp0 + 3);
                    h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.w, lut256), xv, h0);
                    h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.w, lut256), xv, h1);
                }
                const float  dw0 = ggml_cuda_e8m0_to_fp32(__ldg(e0 + b));
                const float  dw1 = ggml_cuda_e8m0_to_fp32(__ldg(e0 + row1_off + b));
                const float  xs0 = __ldg(xs + s_xoff[0] + b);
                const float2 f2  = mxfp4_hsum_pair(h0, h1);
                acc0a += dw0 * xs0 * f2.x;
                acc1a += dw1 * xs0 * f2.y;
                xp0  += 32;
            }
        } else {
            const uint4 * xp0 = xh4 + (((int64_t) (s_xoff[0] + lane_k)) << 2);
            const uint4 * xp1 = xh4 + (((int64_t) (s_xoff[1] + lane_k)) << 2);
#pragma unroll 1
            for (int b = lane_k; b < nb_row; b += 8) {
                const uint4 q0 = __ldg(qs0 + b);
                const uint4 q1 = __ldg(qs0 + row1_off + b);
                {
                    half2 h0a = make_half2(0.0f, 0.0f);
                    half2 h0b = make_half2(0.0f, 0.0f);
                    pmx4_step_word_2tok(q0.x, lut256, xp0 + 0, xp1 + 0, h0a, h0b);
                    pmx4_step_word_2tok(q0.y, lut256, xp0 + 1, xp1 + 1, h0a, h0b);
                    pmx4_step_word_2tok(q0.z, lut256, xp0 + 2, xp1 + 2, h0a, h0b);
                    pmx4_step_word_2tok(q0.w, lut256, xp0 + 3, xp1 + 3, h0a, h0b);
                    const float  dw0 = ggml_cuda_e8m0_to_fp32(__ldg(e0 + b));
                    const float2 f0  = mxfp4_hsum_pair(h0a, h0b);
                    acc0a += dw0 * __ldg(xs + s_xoff[0] + b) * f0.x;
                    acc0b += dw0 * __ldg(xs + s_xoff[1] + b) * f0.y;
                }
                {
                    half2 h1a = make_half2(0.0f, 0.0f);
                    half2 h1b = make_half2(0.0f, 0.0f);
                    pmx4_step_word_2tok(q1.x, lut256, xp0 + 0, xp1 + 0, h1a, h1b);
                    pmx4_step_word_2tok(q1.y, lut256, xp0 + 1, xp1 + 1, h1a, h1b);
                    pmx4_step_word_2tok(q1.z, lut256, xp0 + 2, xp1 + 2, h1a, h1b);
                    pmx4_step_word_2tok(q1.w, lut256, xp0 + 3, xp1 + 3, h1a, h1b);
                    const float  dw1 = ggml_cuda_e8m0_to_fp32(__ldg(e0 + row1_off + b));
                    const float2 f1  = mxfp4_hsum_pair(h1a, h1b);
                    acc1a += dw1 * __ldg(xs + s_xoff[0] + b) * f1.x;
                    acc1b += dw1 * __ldg(xs + s_xoff[1] + b) * f1.y;
                }
                xp0  += 32;
                xp1  += 32;
            }
        }

        acc0a = warp_reduce_sum<8>(acc0a);
        acc1a = warp_reduce_sum<8>(acc1a);
        if (has2) {
            acc0b = warp_reduce_sum<8>(acc0b);
            acc1b = warp_reduce_sum<8>(acc1b);
        }

        if (lane_k == 0) {
            auto emit = [&](const int k, const float a0, const float a1) {
                if constexpr (FUSE_WRED) {
                    const int   tok  = s_packed[k] >> 16;
                    const float prob = s_prob[k];
                    float * d = dst + (int64_t) tok * sd2;
                    if (ok0) { atomicAdd(d + row0, a0 * prob); }
                    if (ok1) { atomicAdd(d + row1, a1 * prob); }
                } else {
                    const float v0 = ok0 ? mxfp4_epilogue<FUSE_RELU_SQR>(a0, inv_limit, limit) : 0.0f;
                    const float v1 = ok1 ? mxfp4_epilogue<FUSE_RELU_SQR>(a1, inv_limit, limit) : 0.0f;
                    if (!skip_dst) {
                        const int p    = s_packed[k];
                        const int tok  = p >> 16;
                        const int slot = p & 0xFFFF;
                        float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1;
                        if (ok0) { d[row0] = v0; }
                        if (ok1) { d[row1] = v1; }
                    }
                    if constexpr (STORE_ACT) {
                        s_act[k][2 * sw + 0] = v0;
                        s_act[k][2 * sw + 1] = v1;
                    }
                }
            };
            emit(0, acc0a, acc1a);
            if (has2) { emit(1, acc0b, acc1b); }
        }

        if constexpr (STORE_ACT) {
            __syncthreads();
            const int wid  = tid >> 5;
            const int lane = tid & 31;
            if (wid < (has2 ? 2 : 1)) {
                const float    v     = s_act[wid][lane];
                const float    amax  = warp_reduce_max<32>(fabsf(v));
                const bool     nz    = amax > 1e-30f;
                const float    s_q   = nz ? amax : 1.0f;
                const float    id    = nz ? (1.0f / amax) : 0.0f;
                const half     qh    = __float2half(v * id);
                const uint32_t qh_u  = (uint32_t) __half_as_ushort(qh);
                const uint32_t qh_hu = __shfl_down_sync(0xffffffffu, qh_u, 16, 32);
                const int      p     = s_packed[wid];
                const int      tok   = p >> 16;
                const int      slot  = p & 0xFFFF;
                const int      flat  = tok * n_used + slot;
                const int64_t  bo    = (int64_t) flat * (ne01 >> 5) + blockIdx.x;
                if (lane < 16) {
                    out_xh[bo * 16 + lane] = mxfp4_h2(qh_u | (qh_hu << 16));
                }
                if (lane == 0) {
                    out_xs[bo] = s_q;
                }
            }
        }
        if (g0 + 2 < cnt) {
            __syncthreads();
        }
    }
    if constexpr (FUSE_WRED) {
        GGML_UNUSED_VARS(sd1, inv_limit, limit, out_xh, out_xs, skip_dst, s_act, n_used);
    } else {
        GGML_UNUSED_VARS(probs, p_s_slot, p_s_tok, s_prob);
        if constexpr (!STORE_ACT) {
            GGML_UNUSED_VARS(out_xh, out_xs, s_act, n_used);
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, meta, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits,
                     probs, p_s_slot, p_s_tok, dst, ne01, nb_row, ne11, n_used, n_assign,
                     nb02, sd1, sd2, inv_limit, limit, out_xh, out_xs, skip_dst);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Path 2: Prefill Grouped GEMM (dst->ne[2] > 8)
// Pure device-side count / scan+tile / scatter / zero-skipped -> convert_act_sorted -> HFMA2 GEMM.
// =================================================================================================

static __global__ void mmid_mxfp4_fill_zero(int32_t * __restrict__ data, const int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        data[i] = 0;
    }
}

// Counts valid expert hits into counts[0..n_experts-1] and pushes skipped slot indices backward from ids_src1[n_assign-1].
// Valid slots grow upward [0, n_valid) during scatter while skipped slots sit at [n_valid, n_assign): strictly disjoint.
static __global__ void mmid_mxfp4_count(
        const int32_t * __restrict__ ids, const int64_t si1,
        const int n_experts, const int n_used, const int n_assign,
        int32_t * __restrict__ counts, int32_t * __restrict__ d_n_skip, int32_t * __restrict__ ids_src1) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_assign; i += gridDim.x * blockDim.x) {
        const int tok  = i / n_used;
        const int slot = i - tok * n_used;
        const int e    = ids[(int64_t) tok * si1 + slot];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&counts[e], 1);
        } else {
            const int k = atomicAdd(d_n_skip, 1);
            ids_src1[n_assign - 1 - k] = i;
        }
    }
}

// Single-block exclusive scan of counts -> bounds[0..n_experts] + cursor[0..n_experts-1], then builds tile tables.
// MIXED == false: single tile width TN1 (16, 24, or 32) covering all slots.
// MIXED == true : smart split: full groups of TN1 (24, 32, or 48) + remainders 17..TN1-1 use TN1 (1x weight read),
//                 remainders 1..16 use a single TN2=16 tile.
// UNIFIED == true (requires MIXED == true): packs all primary tiles first and appends all remainder 1..16 tiles
//                 into tile_expert/tile_col0, writing total tile count into d_n_tiles[0] and 0 into d_n_tiles[1].
template <int TN1, bool MIXED, bool UNIFIED = false>
static __global__ void mmid_mxfp4_scan_and_tiles(
        const int32_t * __restrict__ counts,
        int32_t * __restrict__ bounds, int32_t * __restrict__ cursor,
        int32_t * __restrict__ d_n_tiles,
        int32_t * __restrict__ tile_expert,  int32_t * __restrict__ tile_col0,
        int32_t * __restrict__ tile_expert2, int32_t * __restrict__ tile_col02,
        const int n_experts) {
    static_assert(!UNIFIED || MIXED, "UNIFIED requires MIXED");
    __shared__ int32_t scan[MMID_MXFP4_MAX_EXP];
    const int e    = threadIdx.x;
    const int nthr = blockDim.x;
    const int cnt  = e < n_experts ? counts[e] : 0;

    scan[e] = cnt;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int b0 = scan[e] - cnt;
    if (e < n_experts) {
        bounds[e] = b0;
        cursor[e] = b0;
    }
    if (e == n_experts - 1) {
        bounds[n_experts] = scan[e];
    }
    __syncthreads();

    // Pass 1: primary tile table
    const int rem_off = (cnt / TN1) * TN1;
    const int rem     = cnt - rem_off;
    const int nt1     = MIXED ? (cnt / TN1 + (rem > 16 ? 1 : 0)) : ((cnt + TN1 - 1) / TN1);
    scan[e] = nt1;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start1 = scan[e] - nt1;
    for (int i = 0; i < nt1; ++i) {
        tile_expert[start1 + i] = e;
        tile_col0[start1 + i]   = b0 + i * TN1;
    }
    if (e == n_experts - 1) {
        d_n_tiles[0] = scan[e];
    }

    if constexpr (MIXED) {
        const int n_tiles1 = UNIFIED ? scan[n_experts - 1] : 0;
        __syncthreads();
        const int nt2 = (rem > 0 && rem <= 16) ? 1 : 0;
        scan[e] = nt2;
        __syncthreads();
        for (int off = 1; off < nthr; off <<= 1) {
            const int v = e >= off ? scan[e - off] : 0;
            __syncthreads();
            scan[e] += v;
            __syncthreads();
        }
        const int start2 = scan[e] - nt2;
        if constexpr (UNIFIED) {
            if (nt2) {
                tile_expert[n_tiles1 + start2] = e;
                tile_col0[n_tiles1 + start2]   = b0 + rem_off;
            }
            if (e == n_experts - 1) {
                d_n_tiles[0] = n_tiles1 + scan[e];
                d_n_tiles[1] = 0;
            }
            GGML_UNUSED_VARS(tile_expert2, tile_col02);
        } else {
            if (nt2) {
                tile_expert2[start2] = e;
                tile_col02[start2]   = b0 + rem_off;
            }
            if (e == n_experts - 1) {
                d_n_tiles[1] = scan[e];
            }
        }
    } else {
        if (e == 0) {
            d_n_tiles[1] = 0;
            d_n_tiles[2] = 0;
        }
        GGML_UNUSED_VARS(tile_expert2, tile_col02);
    }
    if constexpr (MIXED) {
        if (e == 0) {
            d_n_tiles[2] = 0;
        }
    }
}

// 3-bucket tile table builder for tile_mode == 1324 (TN=32 / TN=24 / TN=16):
//   For each expert with cnt > 0, c = b0, rem = cnt:
//     while (rem >= 25): emit (e, c) to bucket 0 (TN=32), c += 32, rem -= 32
//     if    (rem >= 17): emit (e, c) to bucket 1 (TN=24), c += 24, rem = 0
//     if    (rem >=  1): emit (e, c) to bucket 2 (TN=16), c += 16, rem = 0
// Closed form via q32 = cnt >> 5, r32 = cnt & 31 (equivalent for all cnt >= 0).
static __global__ void mmid_mxfp4_scan_and_tiles_3bkt(
        const int32_t * __restrict__ counts,
        int32_t * __restrict__ bounds, int32_t * __restrict__ cursor,
        int32_t * __restrict__ d_n_tiles,
        int32_t * __restrict__ tile_expert,  int32_t * __restrict__ tile_col0,
        int32_t * __restrict__ tile_expert2, int32_t * __restrict__ tile_col02,
        int32_t * __restrict__ tile_expert3, int32_t * __restrict__ tile_col03,
        const int n_experts) {
    __shared__ int32_t scan[MMID_MXFP4_MAX_EXP];
    const int e    = threadIdx.x;
    const int nthr = blockDim.x;
    const int cnt  = e < n_experts ? counts[e] : 0;

    scan[e] = cnt;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int b0 = scan[e] - cnt;
    if (e < n_experts) {
        bounds[e] = b0;
        cursor[e] = b0;
    }
    if (e == n_experts - 1) {
        bounds[n_experts] = scan[e];
    }
    __syncthreads();

    const int q32     = cnt >> 5;
    const int r32     = cnt & 31;
    const int rem_off = q32 << 5;
    const int nt1     = q32 + (r32 >= 25 ? 1 : 0);
    const int nt2     = (r32 >= 17 && r32 <= 24) ? 1 : 0;
    const int nt3     = (r32 >= 1  && r32 <= 16) ? 1 : 0;

    // Bucket 0: TN=32
    scan[e] = nt1;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start1 = scan[e] - nt1;
    for (int i = 0; i < nt1; ++i) {
        tile_expert[start1 + i] = e;
        tile_col0[start1 + i]   = b0 + i * 32;
    }
    if (e == n_experts - 1) {
        d_n_tiles[0] = scan[e];
    }
    __syncthreads();

    // Bucket 1: TN=24
    scan[e] = nt2;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start2 = scan[e] - nt2;
    if (nt2) {
        tile_expert2[start2] = e;
        tile_col02[start2]   = b0 + rem_off;
    }
    if (e == n_experts - 1) {
        d_n_tiles[1] = scan[e];
    }
    __syncthreads();

    // Bucket 2: TN=16
    scan[e] = nt3;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start3 = scan[e] - nt3;
    if (nt3) {
        tile_expert3[start3] = e;
        tile_col03[start3]   = b0 + rem_off;
    }
    if (e == n_experts - 1) {
        d_n_tiles[2] = scan[e];
    }
}

// 3-bucket tile table builder for planar PMX4 tile_mode=129 with small-M fast-path:
//   Bucket 0 (TN=32): full 32-col chunks + remainder in [17..31]
//   Bucket 1 (TN=16): remainder in [small_m+1..16]
//   Bucket 2 (SMALL_M): remainder in [1..small_m] (1 <= small_m <= 4)
static __global__ void mmid_mxfp4_scan_and_tiles_smallm(
        const int32_t * __restrict__ counts,
        int32_t * __restrict__ bounds, int32_t * __restrict__ cursor,
        int32_t * __restrict__ d_n_tiles,
        int32_t * __restrict__ tile_expert,  int32_t * __restrict__ tile_col0,
        int32_t * __restrict__ tile_expert2, int32_t * __restrict__ tile_col02,
        int32_t * __restrict__ tile_expert3, int32_t * __restrict__ tile_col03,
        const int n_experts, const int small_m) {
    __shared__ int32_t scan[MMID_MXFP4_MAX_EXP];
    const int e    = threadIdx.x;
    const int nthr = blockDim.x;
    const int cnt  = e < n_experts ? counts[e] : 0;

    scan[e] = cnt;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int b0 = scan[e] - cnt;
    if (e < n_experts) {
        bounds[e] = b0;
        cursor[e] = b0;
    }
    if (e == n_experts - 1) {
        bounds[n_experts] = scan[e];
    }
    __syncthreads();

    const int q32     = cnt >> 5;
    const int r32     = cnt & 31;
    const int rem_off = q32 << 5;
    const int nt1     = q32 + (r32 >= 17 ? 1 : 0);
    const int nt2     = (r32 > small_m && r32 <= 16) ? 1 : 0;
    const int nt3     = (r32 >= 1 && r32 <= small_m) ? 1 : 0;

    // Bucket 0: TN=32
    scan[e] = nt1;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start1 = scan[e] - nt1;
    for (int i = 0; i < nt1; ++i) {
        tile_expert[start1 + i] = e;
        tile_col0[start1 + i]   = b0 + i * 32;
    }
    if (e == n_experts - 1) {
        d_n_tiles[0] = scan[e];
    }
    __syncthreads();

    // Bucket 1: TN=16 (small_m < r32 <= 16)
    scan[e] = nt2;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start2 = scan[e] - nt2;
    if (nt2) {
        tile_expert2[start2] = e;
        tile_col02[start2]   = b0 + rem_off;
    }
    if (e == n_experts - 1) {
        d_n_tiles[1] = scan[e];
    }
    __syncthreads();

    // Bucket 2: SMALL_M (1 <= r32 <= small_m)
    scan[e] = nt3;
    __syncthreads();
    for (int off = 1; off < nthr; off <<= 1) {
        const int v = e >= off ? scan[e - off] : 0;
        __syncthreads();
        scan[e] += v;
        __syncthreads();
    }
    const int start3 = scan[e] - nt3;
    if (nt3) {
        tile_expert3[start3] = e;
        tile_col03[start3]   = b0 + rem_off;
    }
    if (e == n_experts - 1) {
        d_n_tiles[2] = scan[e];
    }
}

// Persistent register-direct PMX4 prefill kernel for small-M remainder tiles (1 <= m <= 4).
// Avoids SMEM ws/xsm staging, K64NORM weight-ratio scaling, inner-loop barriers, and 14/16..15/16 wasted TN=16 columns.
// Computes TM = 64 rows per CTA in two 32-row passes (2 rows/subwarp, NT=128) and emits coalesced 128B stores
// and/or bit-exact K64NORM fused activation cache (STORE_ACT) matching mmid16_mxfp4_gemm_p.
template <bool FUSE_RELU_SQR, bool INDIRECT_X, bool STORE_ACT>
static __global__ void __launch_bounds__(128, 8)
pmx4_prefill_small_m_kernel(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst,
        const int ne01, const int n_used, const int nkb,
        const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        const bool persist,
        half2 * __restrict__ out_xh, float * __restrict__ out_xs,
        const int nkb_down, const bool skip_dst) {
#if defined(FP16_AVAILABLE)
    constexpr int NT = 128;
    const int n_tiles     = *d_n_tiles;
    const int m_tile      = persist ? (int) blockIdx.x : (int) blockIdx.y;
    const int tile0       = persist ? (int) blockIdx.y : (int) blockIdx.x;
    const int tile_stride = persist ? (int) gridDim.y  : (int) gridDim.x;
    if (tile0 >= n_tiles) {
        return;
    }

    __shared__ __align__(16) uint32_t lut256[256];
    __shared__ float s_out[4][65];
    __shared__ int   s_xrow[4];
    __shared__ int   s_dst[4];

    const int tid    = threadIdx.x;
    const int lane_k = tid & 7;
    const int sw     = tid >> 3; // 0..15
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int nb_row = nkb * 2;
    const int row_base = m_tile * 64;
    const uint32_t nblk_exp = (uint32_t) ne01 * (uint32_t) nb_row;
    const uint4 * xh4 = (const uint4 *) xh;

    mxfp4_init_lut256_ct<NT>(lut256, tid);
    __syncthreads();

    for (int tile_idx = tile0; tile_idx < n_tiles; tile_idx += tile_stride) {
        const int e = tile_expert[tile_idx];
        if (e < 0) {
            continue;
        }
        const int c0   = tile_col0[tile_idx];
        const int cend = expert_bounds[e + 1];
        const int m    = cend - c0; // 1..4
        if (tid < m) {
            s_xrow[tid] = INDIRECT_X ? __ldg(&ids_src1[c0 + tid]) : (c0 + tid);
            s_dst[tid]  = __ldg(&ids_dst[c0 + tid]);
        }
        __syncthreads();

        const char *    wexp   = w + (size_t) e * (size_t) nb02;
        const uint4 *   qs_exp = (const uint4 *) wexp;
        const uint8_t * e_exp  = (const uint8_t *) (wexp + (size_t) nblk_exp * 16);

        for (int rp = 0; rp < 2; ++rp) {
            const int  r0_loc = rp * 32 + 2 * sw;
            const int  row0   = row_base + r0_loc;
            const int  row1   = row0 + 1;
            const bool ok0    = row0 < ne01;
            const bool ok1    = row1 < ne01;
            const uint32_t row0_off = (uint32_t) (ok0 ? row0 : 0) * (uint32_t) nb_row;
            const int      row1_off = (ok0 && ok1) ? nb_row : 0;
            const uint4 *   qs0 = qs_exp + row0_off;
            const uint8_t * e0  = e_exp  + row0_off;

            for (int g0 = 0; g0 < m; g0 += 2) {
                const bool has2 = (g0 + 1) < m;
                const int  xoff0 = s_xrow[g0] * nb_row;
                float acc0a = 0.0f, acc1a = 0.0f;
                float acc0b = 0.0f, acc1b = 0.0f;

                if (!has2) {
                    const uint4 * xp0 = xh4 + (((int64_t) (xoff0 + lane_k)) << 2);
#pragma unroll 1
                    for (int b = lane_k; b < nb_row; b += 8) {
                        const uint4 q0 = __ldg(qs0 + b);
                        const uint4 q1 = __ldg(qs0 + row1_off + b);
                        half2 h0 = make_half2(0.0f, 0.0f);
                        half2 h1 = make_half2(0.0f, 0.0f);
                        {
                            const uint4 xv = __ldg(xp0 + 0);
                            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.x, lut256), xv, h0);
                            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.x, lut256), xv, h1);
                        }
                        {
                            const uint4 xv = __ldg(xp0 + 1);
                            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.y, lut256), xv, h0);
                            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.y, lut256), xv, h1);
                        }
                        {
                            const uint4 xv = __ldg(xp0 + 2);
                            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.z, lut256), xv, h0);
                            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.z, lut256), xv, h1);
                        }
                        {
                            const uint4 xv = __ldg(xp0 + 3);
                            h0 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q0.w, lut256), xv, h0);
                            h1 = mxfp4_hfma2_u4(mxfp4_decode_u4<false>(q1.w, lut256), xv, h1);
                        }
                        const float  xs0 = __ldg(xs + xoff0 + b);
                        const float2 f2  = mxfp4_hsum_pair(h0, h1);
                        acc0a += ggml_cuda_e8m0_to_fp32(__ldg(e0 + b))            * xs0 * f2.x;
                        acc1a += ggml_cuda_e8m0_to_fp32(__ldg(e0 + row1_off + b)) * xs0 * f2.y;
                        xp0 += 32;
                    }
                } else {
                    const int     xoff1 = s_xrow[g0 + 1] * nb_row;
                    const uint4 * xp0   = xh4 + (((int64_t) (xoff0 + lane_k)) << 2);
                    const uint4 * xp1   = xh4 + (((int64_t) (xoff1 + lane_k)) << 2);
#pragma unroll 1
                    for (int b = lane_k; b < nb_row; b += 8) {
                        const uint4 q0 = __ldg(qs0 + b);
                        const uint4 q1 = __ldg(qs0 + row1_off + b);
                        {
                            half2 h0a = make_half2(0.0f, 0.0f);
                            half2 h0b = make_half2(0.0f, 0.0f);
                            pmx4_step_word_2tok(q0.x, lut256, xp0 + 0, xp1 + 0, h0a, h0b);
                            pmx4_step_word_2tok(q0.y, lut256, xp0 + 1, xp1 + 1, h0a, h0b);
                            pmx4_step_word_2tok(q0.z, lut256, xp0 + 2, xp1 + 2, h0a, h0b);
                            pmx4_step_word_2tok(q0.w, lut256, xp0 + 3, xp1 + 3, h0a, h0b);
                            const float  dw0 = ggml_cuda_e8m0_to_fp32(__ldg(e0 + b));
                            const float2 f0  = mxfp4_hsum_pair(h0a, h0b);
                            acc0a += dw0 * __ldg(xs + xoff0 + b) * f0.x;
                            acc0b += dw0 * __ldg(xs + xoff1 + b) * f0.y;
                        }
                        {
                            half2 h1a = make_half2(0.0f, 0.0f);
                            half2 h1b = make_half2(0.0f, 0.0f);
                            pmx4_step_word_2tok(q1.x, lut256, xp0 + 0, xp1 + 0, h1a, h1b);
                            pmx4_step_word_2tok(q1.y, lut256, xp0 + 1, xp1 + 1, h1a, h1b);
                            pmx4_step_word_2tok(q1.z, lut256, xp0 + 2, xp1 + 2, h1a, h1b);
                            pmx4_step_word_2tok(q1.w, lut256, xp0 + 3, xp1 + 3, h1a, h1b);
                            const float  dw1 = ggml_cuda_e8m0_to_fp32(__ldg(e0 + row1_off + b));
                            const float2 f1  = mxfp4_hsum_pair(h1a, h1b);
                            acc1a += dw1 * __ldg(xs + xoff0 + b) * f1.x;
                            acc1b += dw1 * __ldg(xs + xoff1 + b) * f1.y;
                        }
                        xp0 += 32;
                        xp1 += 32;
                    }
                }

                acc0a = warp_reduce_sum<8>(acc0a);
                acc1a = warp_reduce_sum<8>(acc1a);
                if (has2) {
                    acc0b = warp_reduce_sum<8>(acc0b);
                    acc1b = warp_reduce_sum<8>(acc1b);
                }
                if (lane_k == 0) {
                    s_out[g0][r0_loc + 0] = ok0 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc0a, inv_limit, limit) : 0.0f;
                    s_out[g0][r0_loc + 1] = ok1 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc1a, inv_limit, limit) : 0.0f;
                    if (has2) {
                        s_out[g0 + 1][r0_loc + 0] = ok0 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc0b, inv_limit, limit) : 0.0f;
                        s_out[g0 + 1][r0_loc + 1] = ok1 ? mxfp4_epilogue<FUSE_RELU_SQR>(acc1b, inv_limit, limit) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            if (!STORE_ACT || !skip_dst) {
                const int dst_idx = s_dst[wid];
                const int tok     = dst_idx / n_used;
                const int slot    = dst_idx - tok * n_used;
                float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row_base;
                const float * sc = s_out[wid];
                if (row_base + lane < ne01) {
                    d[lane] = sc[lane];
                }
                if (row_base + lane + 32 < ne01) {
                    d[lane + 32] = sc[lane + 32];
                }
            }
            if constexpr (STORE_ACT) {
                if (m_tile < nkb_down) {
                    const int64_t act_bo = (int64_t) (c0 + wid) * ((int64_t) nkb_down * 2) + (int64_t) m_tile * 2;
                    mxfp4_convert_pair_64<false, true>(
                        s_out[wid],
                        out_xh + act_bo * 16,
                        out_xs + act_bo,
                        lane);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (!STORE_ACT) {
        GGML_UNUSED_VARS(out_xh, out_xs, nkb_down, skip_dst);
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_src1, ids_dst, expert_bounds, d_n_tiles, tile_expert, tile_col0,
                     dst, ne01, n_used, nkb, nb02, sd1, sd2, inv_limit, limit, persist,
                     out_xh, out_xs, nkb_down, skip_dst);
    NO_DEVICE_CODE;
#endif
}

static __global__ void mmid_mxfp4_scatter(
        const int32_t * __restrict__ ids, const int64_t si1,
        const int n_experts, const int ne11, const int n_used, const int n_assign,
        int32_t * __restrict__ cursor,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_assign; i += gridDim.x * blockDim.x) {
        const int tok  = i / n_used;
        const int slot = i - tok * n_used;
        const int e    = ids[(int64_t) tok * si1 + slot];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&cursor[e], 1);
            ids_src1[pos] = tok * ne11 + (ne11 == 1 ? 0 : slot);
            ids_dst[pos]  = i;
        }
    }
}

static __global__ void mmid_mxfp4_zero_skipped(
        const int32_t * __restrict__ d_n_skip, const int32_t * __restrict__ ids_src1,
        float * __restrict__ dst, const int ne01, const int n_used, const int n_assign,
        const int64_t sd1, const int64_t sd2) {
    const int n_skip = *d_n_skip;
    for (int k = blockIdx.x; k < n_skip; k += gridDim.x) {
        const int i    = ids_src1[n_assign - 1 - k];
        const int tok  = i / n_used;
        const int slot = i - tok * n_used;
        float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1;
        for (int r = threadIdx.x; r < ne01; r += blockDim.x) {
            d[r] = 0.0f;
        }
    }
}

template <int NT, int RPT, int NJ, bool USE_PRMT, bool K64NORM, int TM_VAL = MMID_MXFP4_TM>
struct mmid16_mxfp4_cfg {
    static constexpr int TM      = TM_VAL;
    static constexpr int RG      = TM / RPT;               // 16 (TM=64) or 32 (TM=128, RPT=4) row groups
    static constexpr int TX      = NT / RG;                // 4 (NT=64), 8 (NT=128 or TM=128/NT=256), or 12 (NT=192 or TM=128/NT=384)
    static constexpr int TN      = TX * NJ;                // 16 (NT=64), 32 (NT=128 or TM=128/NT=256), or 48 (NT=192 or TM=128/NT=384)
    static constexpr bool W_GUARD = (NT > TM * 2);         // true when NT=192 > 128 or NT=384 > 256 weight blocks
    static constexpr int WI      = (TM * 2 + NT - 1) / NT; // block_mxfp4 blocks per thread per k-block (2 or 1)
    static constexpr int XI      = (TN * 8 + NT - 1) / NT; // activation uint4 per thread per k-block
    static constexpr int SC_B    = K64NORM ? 1 : 2;
    static constexpr int SMEM    = TM * MMID_MXFP4_LDS * 4 + TN * MMID_MXFP4_LDS * 4
                                 + TM * SC_B * 4 + TN * SC_B * 4 + (USE_PRMT ? 0 : 1024);
    static constexpr int MAX_THR = (NT == 384 && TM == 128) ? 768 : 512;
    static constexpr int MINB    = (65536 / SMEM) < (MAX_THR / NT) ? (65536 / SMEM) : (MAX_THR / NT);
    static_assert((TM * 2) % NT == 0 || (NT == 192 && TM == 64) || (NT == 384 && TM == 128), "weight blocks per thread");
    static_assert(!W_GUARD || ((TM * 2) % 32 == 0), "W_GUARD active weight threads must be warp-aligned");
    static_assert(NT % RG == 0, "thread mapping");
};

// Pipelined HFMA2 grouped GEMM on GP100 (sm_60):
//   - Tile: TM (64 or 128) rows x TN slots (TN=16, 24, 32, or 48), TK=64 (2 block_mxfp4 per row).
//   - Non-persistent grid: (t_max, ceil(ne01 / TM)) — tile index in blockIdx.x avoids the 65535 y-grid limit.
//   - Persistent grid:     (ceil(ne01 / TM), min(t_max, persist_x)) — all M-tiles share sorted activations in L2,
//                          and each CTA loops tile_idx += gridDim.y up to *d_n_tiles with zero dummy-wave explosion.
//   - Weights are loaded with 4B-aligned uint32_t running pointers (+8 / +9 words per kb, matching 68B per 4 blocks),
//     which handles K=768 (nb01 = 408 B, 8B aligned) and any padded nb01 % 4 == 0 safely without s_raw.
//   - K64NORM shares one E8M0 weight scale across both K=32 halves via __shfl_xor_sync(..., 1) + exact power-of-2
//     FP16 ratio scaling (<= 1.0), pairing with K=64-normalized activations from mmid_mxfp4_convert_act_sorted so
//     all p4=0..7 accumulate in one hacc[RPT][NJ] (max |hacc| <= 384 << 65504) with half the epilogue work.
template <int RPT, int NJ_FULL, int NJ_ACT, int TX, int RG, int SC_B, int TM, int TN, bool K64NORM, bool LOW_REG = false>
static __device__ __forceinline__ void mxfp4_compute_kb_tile(
        const uint32_t (&ws)[TM][MMID_MXFP4_LDS],
        const uint32_t (&xsm)[TN][MMID_MXFP4_LDS],
        const float (&wd)[SC_B][TM],
        const float (&xsc)[SC_B][TN],
        const int tx,
        const int ty,
        float (&acc)[RPT][NJ_FULL]) {
    static_assert(!LOW_REG || (NJ_ACT % 2 == 0), "LOW_REG requires even NJ_ACT");
    if constexpr (K64NORM) {
        if constexpr (LOW_REG) {
            // Pair 2 columns at a time (hacc[RPT][2] + xv[2]) with unroll 2 on p4 so NT=384,TM=128 stays <=80 regs (STACK=0, 2 CTAs/SM).
#pragma unroll
            for (int j0 = 0; j0 < NJ_ACT; j0 += 2) {
                half2 hacc[RPT][2];
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    hacc[i][0] = make_half2(0.0f, 0.0f);
                    hacc[i][1] = make_half2(0.0f, 0.0f);
                }
#pragma unroll 1
                for (int p2 = 0; p2 < 16; ++p2) {
                    const uint2 xv0 = *((const uint2 *) &xsm[tx + TX * (j0 + 0)][2 * p2]);
                    const uint2 xv1 = *((const uint2 *) &xsm[tx + TX * (j0 + 1)][2 * p2]);
#pragma unroll
                    for (int i = 0; i < RPT; ++i) {
                        const uint2 wv_i = *((const uint2 *) &ws[ty + RG * i][2 * p2]);
                        hacc[i][0] = mxfp4_hfma2_u2(wv_i, xv0, hacc[i][0]);
                        hacc[i][1] = mxfp4_hfma2_u2(wv_i, xv1, hacc[i][1]);
                    }
                }
                const float xsc0 = xsc[0][tx + TX * (j0 + 0)];
                const float xsc1 = xsc[0][tx + TX * (j0 + 1)];
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    const float dw = wd[0][ty + RG * i];
                    const float2 f2 = mxfp4_hsum_pair(hacc[i][0], hacc[i][1]);
                    acc[i][j0 + 0] += dw * xsc0 * f2.x;
                    acc[i][j0 + 1] += dw * xsc1 * f2.y;
                }
            }
        } else {
            // Single K=64 accumulation (elements 0..63 -> p4 = 0..7) with paired HADD2 + __half22float2 epilogue.
            half2 hacc[RPT][NJ_ACT];
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
#pragma unroll
                for (int j = 0; j < NJ_ACT; ++j) {
                    hacc[i][j] = make_half2(0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int p4 = 0; p4 < 8; ++p4) {
                uint4 xv[NJ_ACT];
#pragma unroll
                for (int j = 0; j < NJ_ACT; ++j) {
                    xv[j] = *((const uint4 *) &xsm[tx + TX * j][4 * p4]);
                }
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    const uint4 wv_i = *((const uint4 *) &ws[ty + RG * i][4 * p4]);
#pragma unroll
                    for (int j = 0; j < NJ_ACT; ++j) {
                        hacc[i][j] = mxfp4_hfma2_u4(wv_i, xv[j], hacc[i][j]);
                    }
                }
            }
            float xsc_j[NJ_ACT];
#pragma unroll
            for (int j = 0; j < NJ_ACT; ++j) {
                xsc_j[j] = xsc[0][tx + TX * j];
            }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const float dw = wd[0][ty + RG * i];
                if constexpr ((NJ_ACT & 1) == 0) {
#pragma unroll
                    for (int j = 0; j < NJ_ACT; j += 2) {
                        const float2 f2 = mxfp4_hsum_pair(hacc[i][j], hacc[i][j + 1]);
                        acc[i][j + 0] += dw * xsc_j[j + 0] * f2.x;
                        acc[i][j + 1] += dw * xsc_j[j + 1] * f2.y;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < NJ_ACT; ++j) {
                        acc[i][j] += dw * xsc_j[j] * __half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
                    }
                }
            }
        }
    } else {
        // Separate K=32 sub-blocks (elements 0..31 and 32..63) with paired HADD2 + __half22float2 epilogue.
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            if constexpr (LOW_REG) {
#pragma unroll
                for (int j0 = 0; j0 < NJ_ACT; j0 += 2) {
                    half2 hacc[RPT][2];
#pragma unroll
                    for (int i = 0; i < RPT; ++i) {
                        hacc[i][0] = make_half2(0.0f, 0.0f);
                        hacc[i][1] = make_half2(0.0f, 0.0f);
                    }
#pragma unroll 1
                    for (int p2 = 0; p2 < 8; ++p2) {
                        const int po = 2 * (sb * 8 + p2);
                        const uint2 xv0 = *((const uint2 *) &xsm[tx + TX * (j0 + 0)][po]);
                        const uint2 xv1 = *((const uint2 *) &xsm[tx + TX * (j0 + 1)][po]);
#pragma unroll
                        for (int i = 0; i < RPT; ++i) {
                            const uint2 wv_i = *((const uint2 *) &ws[ty + RG * i][po]);
                            hacc[i][0] = mxfp4_hfma2_u2(wv_i, xv0, hacc[i][0]);
                            hacc[i][1] = mxfp4_hfma2_u2(wv_i, xv1, hacc[i][1]);
                        }
                    }
                    const float xsc0 = xsc[sb][tx + TX * (j0 + 0)];
                    const float xsc1 = xsc[sb][tx + TX * (j0 + 1)];
#pragma unroll
                    for (int i = 0; i < RPT; ++i) {
                        const float dw = wd[sb][ty + RG * i];
                        const float2 f2 = mxfp4_hsum_pair(hacc[i][0], hacc[i][1]);
                        acc[i][j0 + 0] += dw * xsc0 * f2.x;
                        acc[i][j0 + 1] += dw * xsc1 * f2.y;
                    }
                }
            } else {
                half2 hacc[RPT][NJ_ACT];
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
#pragma unroll
                    for (int j = 0; j < NJ_ACT; ++j) {
                        hacc[i][j] = make_half2(0.0f, 0.0f);
                    }
                }
#pragma unroll
                for (int p4 = 0; p4 < 4; ++p4) {
                    const int po = 4 * (sb * 4 + p4);
                    uint4 xv[NJ_ACT];
#pragma unroll
                    for (int j = 0; j < NJ_ACT; ++j) {
                        xv[j] = *((const uint4 *) &xsm[tx + TX * j][po]);
                    }
#pragma unroll
                    for (int i = 0; i < RPT; ++i) {
                        const uint4 wv_i = *((const uint4 *) &ws[ty + RG * i][po]);
#pragma unroll
                        for (int j = 0; j < NJ_ACT; ++j) {
                            hacc[i][j] = mxfp4_hfma2_u4(wv_i, xv[j], hacc[i][j]);
                        }
                    }
                }
                float xsc_j[NJ_ACT];
#pragma unroll
                for (int j = 0; j < NJ_ACT; ++j) {
                    xsc_j[j] = xsc[sb][tx + TX * j];
                }
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    const float dw = wd[sb][ty + RG * i];
                    if constexpr ((NJ_ACT & 1) == 0) {
#pragma unroll
                        for (int j = 0; j < NJ_ACT; j += 2) {
                            const float2 f2 = mxfp4_hsum_pair(hacc[i][j], hacc[i][j + 1]);
                            acc[i][j + 0] += dw * xsc_j[j + 0] * f2.x;
                            acc[i][j + 1] += dw * xsc_j[j + 1] * f2.y;
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NJ_ACT; ++j) {
                            acc[i][j] += dw * xsc_j[j] * __half2float(__hadd(__low2half(hacc[i][j]), __high2half(hacc[i][j])));
                        }
                    }
                }
            }
        }
    }
}

template <int NT, int RPT, int NJ, bool USE_PRMT, bool K64NORM, bool FUSE_RELU_SQR, int TM_VAL = MMID_MXFP4_TM, bool HALF_N_OPT = false, bool INDIRECT_X = false, bool STORE_ACT = false, bool PLANAR = false>
static __global__ void __launch_bounds__(NT, mmid16_mxfp4_cfg<NT, RPT, NJ, USE_PRMT, K64NORM, TM_VAL>::MINB)
mmid16_mxfp4_gemm_p(
        const char * __restrict__ w,
        const half2 * __restrict__ xh, const float * __restrict__ xs,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ d_n_tiles,
        const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_col0,
        float * __restrict__ dst,
        const int ne01, const int n_used, const int nkb,
        const int64_t nb01, const int64_t nb02, const int64_t sd1, const int64_t sd2,
        const float inv_limit, const float limit,
        const bool persist, const int row_base,
        half2 * __restrict__ out_xh, float * __restrict__ out_xs,
        const int nkb_down, const bool skip_dst, const bool coalesced_store) {
#if defined(FP16_AVAILABLE)
    using C = mmid16_mxfp4_cfg<NT, RPT, NJ, USE_PRMT, K64NORM, TM_VAL>;
    constexpr int TM = C::TM, RG = C::RG, TX = C::TX, TN = C::TN, WI = C::WI, XI = C::XI, SC_B = C::SC_B;
    constexpr bool W_GUARD = C::W_GUARD;
    constexpr bool LOW_REG = (NT == 384 && TM == 128);
    static_assert(!HALF_N_OPT || (NJ == 4 && TN == 32), "HALF_N_OPT requires TN=32, NJ=4");

    const int n_tiles     = *d_n_tiles;
    const int m_tile      = persist ? (int) blockIdx.x : (int) blockIdx.y;
    const int tile0       = persist ? (int) blockIdx.y : (int) blockIdx.x;
    const int tile_stride = persist ? (int) gridDim.y  : (int) gridDim.x;
    if (tile0 >= n_tiles) {
        return;
    }
    const int row0 = row_base + m_tile * TM;

    __shared__ __align__(16) uint32_t ws[TM][MMID_MXFP4_LDS];
    __shared__ __align__(16) uint32_t xsm[TN][MMID_MXFP4_LDS];
    __shared__ float wd[SC_B][TM];
    __shared__ float xsc[SC_B][TN];
    __shared__ __align__(16) uint32_t lut256[USE_PRMT ? 1 : 256];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const int blk = tid & 1; // identical for all WI iterations (NT is even)

    if constexpr (!USE_PRMT) {
        mxfp4_init_lut256(lut256, tid, NT);
        __syncthreads();
    }

    for (int tile_idx = tile0; tile_idx < n_tiles; tile_idx += tile_stride) {
        const int e = tile_expert[tile_idx];
        if (e < 0) {
            continue;
        }
        const int c0   = tile_col0[tile_idx];
        const int cend = expert_bounds[e + 1];
        const bool half_n = HALF_N_OPT && ((cend - c0) <= 16);
        const char * wexp = w + (int64_t) e * nb02;

        float acc[RPT][NJ];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] = 0.0f;
            }
        }

        constexpr int WI_AOS = PLANAR ? 1 : WI;
        constexpr int WI_PLN = PLANAR ? WI : 1;
        uint32_t rw0[WI_AOS], rw1[WI_AOS], rw2[WI_AOS], rw3[WI_AOS], rw4[WI_AOS];
        uint4    rq[WI_PLN];
        uint8_t  re[WI_PLN];
        uint4    rx[XI];
        float2   rxs = make_float2(0.0f, 0.0f);

        const uint32_t * wp[WI_AOS];
        int              rs0[WI_AOS];
        const uint4 *    wp_q[WI_PLN];
        const uint8_t *  wp_e[WI_PLN];
        bool             rok[WI];
        const uint4 *    xp[XI];
        bool             xok[XI];
        if constexpr (PLANAR) {
            GGML_UNUSED_VARS(nb01, rw0, rw1, rw2, rw3, rw4, wp, rs0);
            const int       nb_row   = nkb * 2;
            const size_t    nblk_exp = (size_t) ne01 * (size_t) nb_row;
            const uint4 *   qs_exp   = (const uint4 *) wexp;
            const uint8_t * e_exp    = (const uint8_t *) (wexp + nblk_exp * 16);
#pragma unroll
            for (int i = 0; i < WI; ++i) {
                const int widx = i * NT + tid;
                if (!W_GUARD || widx < TM * 2) {
                    const int lr = widx >> 1;
                    rok[i] = (row0 + lr) < ne01;
                    const size_t blk_off = (size_t) (rok[i] ? (row0 + lr) : 0) * (size_t) nb_row + (size_t) blk;
                    wp_q[i] = qs_exp + blk_off;
                    wp_e[i] = e_exp  + blk_off;
                } else {
                    rok[i]  = false;
                    wp_q[i] = nullptr;
                    wp_e[i] = nullptr;
                }
            }
        } else {
            GGML_UNUSED_VARS(rq, re, wp_q, wp_e);
#pragma unroll
            for (int i = 0; i < WI; ++i) {
                const int widx = i * NT + tid;
                if (!W_GUARD || widx < TM * 2) {
                    const int lr = widx >> 1;
                    rok[i] = (row0 + lr) < ne01;
                    const uintptr_t row_addr = (uintptr_t) (wexp + (int64_t) (rok[i] ? (row0 + lr) : 0) * nb01) + (uintptr_t) blk * 17u;
                    rs0[i] = (int) (row_addr & 3u);
                    wp[i]  = (const uint32_t *) (row_addr & ~uintptr_t(3));
                } else {
                    rok[i] = false;
                    rs0[i] = 0;
                    wp[i]  = nullptr;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < XI; ++i) {
            const int idx  = i * NT + tid;
            const int col  = idx / 8;
            const int part = idx % 8;
            const int c    = c0 + col;
            xok[i] = (idx < TN * 8) && (c < cend);
            const int xrow = INDIRECT_X
                ? (xok[i] ? __ldg(&ids_src1[c]) : 0)
                : (xok[i] ? c : c0);
            xp[i]  = (const uint4 *) (xh + (int64_t) xrow * nkb * 32) + part;
        }
        const bool xsok = (tid < TN) && (c0 + tid < cend);
        const int xsrow = INDIRECT_X
            ? (xsok ? __ldg(&ids_src1[c0 + tid]) : 0)
            : (xsok ? (c0 + tid) : c0);
        const float * xsp = xs + (int64_t) xsrow * (nkb * 2);

        int kb_load = 0;
        if constexpr (PLANAR) {
            GGML_UNUSED(kb_load);
        }

#define MMID_MXFP4_LOAD() do { \
            if constexpr (PLANAR) { \
                _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
                    const int widx = i * NT + tid; \
                    if (!W_GUARD || widx < TM * 2) { \
                        if (rok[i]) { \
                            rq[i] = __ldg(wp_q[i]); \
                            re[i] = __ldg(wp_e[i]); \
                        } else { \
                            rq[i] = make_uint4(0u, 0u, 0u, 0u); \
                            re[i] = 0u; \
                        } \
                        wp_q[i] += 2; \
                        wp_e[i] += 2; \
                    } \
                } \
            } else { \
                _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
                    const int widx = i * NT + tid; \
                    if (!W_GUARD || widx < TM * 2) { \
                        if (rok[i]) { \
                            rw0[i] = __ldg(wp[i] + 0); \
                            rw1[i] = __ldg(wp[i] + 1); \
                            rw2[i] = __ldg(wp[i] + 2); \
                            rw3[i] = __ldg(wp[i] + 3); \
                            rw4[i] = __ldg(wp[i] + 4); \
                        } else { \
                            rw0[i] = 0; rw1[i] = 0; rw2[i] = 0; rw3[i] = 0; rw4[i] = 0; \
                        } \
                        const int s_ld = (rs0[i] + ((kb_load & 1) << 1)) & 3; \
                        wp[i] += 8 + ((s_ld + 2) >> 2); \
                    } \
                } \
                kb_load++; \
            } \
            _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
                rx[i] = xok[i] ? __ldg(xp[i]) : make_uint4(0, 0, 0, 0); \
                xp[i] += 8; \
            } \
            if constexpr (K64NORM) { \
                rxs.x = xsok ? __ldg(xsp) : 0.0f; \
            } else { \
                rxs = xsok ? __ldg((const float2 *) xsp) : make_float2(0.0f, 0.0f); \
            } \
            xsp += 2; \
        } while (0)

#define MMID_MXFP4_STORE(KB_CUR) do { \
            _Pragma("unroll") for (int i = 0; i < WI; ++i) { \
                const int widx = i * NT + tid; \
                if (!W_GUARD || widx < TM * 2) { \
                    const int lr = widx >> 1; \
                    uint8_t eb; uint32_t q0, q1, q2, q3; \
                    if constexpr (PLANAR) { \
                        eb = re[i]; \
                        q0 = rq[i].x; \
                        q1 = rq[i].y; \
                        q2 = rq[i].z; \
                        q3 = rq[i].w; \
                    } else { \
                        const int s_cur = (rs0[i] + (((KB_CUR) & 1) << 1)) & 3; \
                        mxfp4_extract_block(rw0[i], rw1[i], rw2[i], rw3[i], rw4[i], s_cur, eb, q0, q1, q2, q3); \
                    } \
                    uint4 * wsp = (uint4 *) &ws[lr][16 * blk]; \
                    if constexpr (K64NORM) { \
                        const uint32_t eb_u = rok[i] ? (uint32_t) eb : 0u; \
                        const uint32_t eb_p = __shfl_xor_sync(0xffffffffu, eb_u, 1); \
                        const uint32_t eb_m = eb_u > eb_p ? eb_u : eb_p; \
                        const uint32_t diff = eb_m - eb_u; \
                        const uint32_t rh   = (eb_m == 255u) ? 0x3C00u \
                                            : (diff <= 14u)  ? ((15u - diff) << 10) \
                                            : (diff <= 24u)  ? (1u << (24u - diff)) \
                                                             : 0u; \
                        const half2 w_ratio = mxfp4_h2(rh | (rh << 16)); \
                        wsp[0] = mxfp4_scale_u4(mxfp4_decode_u4<USE_PRMT>(q0, lut256), w_ratio); \
                        wsp[1] = mxfp4_scale_u4(mxfp4_decode_u4<USE_PRMT>(q1, lut256), w_ratio); \
                        wsp[2] = mxfp4_scale_u4(mxfp4_decode_u4<USE_PRMT>(q2, lut256), w_ratio); \
                        wsp[3] = mxfp4_scale_u4(mxfp4_decode_u4<USE_PRMT>(q3, lut256), w_ratio); \
                        if (blk == 0) { \
                            wd[0][lr] = rok[i] ? ggml_cuda_e8m0_to_fp32((uint8_t) eb_m) : 0.0f; \
                        } \
                    } else { \
                        wsp[0] = mxfp4_decode_u4<USE_PRMT>(q0, lut256); \
                        wsp[1] = mxfp4_decode_u4<USE_PRMT>(q1, lut256); \
                        wsp[2] = mxfp4_decode_u4<USE_PRMT>(q2, lut256); \
                        wsp[3] = mxfp4_decode_u4<USE_PRMT>(q3, lut256); \
                        wd[blk][lr] = rok[i] ? ggml_cuda_e8m0_to_fp32(eb) : 0.0f; \
                    } \
                } \
            } \
            _Pragma("unroll") for (int i = 0; i < XI; ++i) { \
                const int idx  = i * NT + tid; \
                const int col  = idx / 8; \
                const int part = idx % 8; \
                if (idx < TN * 8 && (!HALF_N_OPT || !half_n || col < 16)) { \
                    *((uint4 *) &xsm[col][4 * part]) = rx[i]; \
                } \
            } \
            if (tid < TN && (!HALF_N_OPT || !half_n || tid < 16)) { \
                xsc[0][tid] = rxs.x; \
                if constexpr (!K64NORM) { \
                    xsc[1][tid] = rxs.y; \
                } \
            } \
        } while (0)

        MMID_MXFP4_LOAD();

        for (int kb = 0; kb < nkb; ++kb) {
            MMID_MXFP4_STORE(kb);
            __syncthreads();
            if (kb + 1 < nkb) {
                MMID_MXFP4_LOAD();
            }

            if constexpr (HALF_N_OPT) {
                if (half_n) {
                    mxfp4_compute_kb_tile<RPT, NJ, 2, TX, RG, SC_B, TM, TN, K64NORM, false>(ws, xsm, wd, xsc, tx, ty, acc);
                } else {
                    mxfp4_compute_kb_tile<RPT, NJ, NJ, TX, RG, SC_B, TM, TN, K64NORM, false>(ws, xsm, wd, xsc, tx, ty, acc);
                }
            } else {
                mxfp4_compute_kb_tile<RPT, NJ, NJ, TX, RG, SC_B, TM, TN, K64NORM, LOW_REG>(ws, xsm, wd, xsc, tx, ty, acc);
            }
            // Also fences SMEM before the next persistent tile_idx iteration overwrites ws/xsm/wd/xsc.
            __syncthreads();
        }

#undef MMID_MXFP4_LOAD
#undef MMID_MXFP4_STORE

        if constexpr (STORE_ACT) {
            static_assert(FUSE_RELU_SQR && K64NORM && !USE_PRMT && !HALF_N_OPT, "STORE_ACT requires FUSE_RELU_SQR, K64NORM, !USE_PRMT, !HALF_N_OPT");
            static_assert(TN * (TM + 1) <= TM * MMID_MXFP4_LDS, "s_out must fit in ws");
            constexpr int n_kb_loc = TM / 64;
            constexpr int n_pairs  = TN * n_kb_loc;
            constexpr int nw       = NT / 32;
            static_assert(n_pairs % nw == 0, "STORE_ACT requires warp-uniform loop");

            float * s_out = reinterpret_cast<float *>(ws);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int col   = tx + TX * j;
                const int c     = c0 + col;
                const bool c_ok = (col < TN) && (c < cend);
                float * d = nullptr;
                if (!skip_dst && c_ok) {
                    const int dst_idx = ids_dst[c];
                    const int tok     = dst_idx / n_used;
                    const int slot    = dst_idx - tok * n_used;
                    d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row0;
                }
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    const int r = ty + RG * i;
                    const bool valid = c_ok && (row0 + r < ne01);
                    const float v = valid
                        ? mxfp4_epilogue<true>(acc[i][j], inv_limit, limit)
                        : 0.0f;
                    s_out[col * (TM + 1) + r] = v;
                    if (!skip_dst && valid) {
                        d[r] = v;
                    }
                }
            }
            __syncthreads();

            const int wid  = tid >> 5;
            const int lane = tid & 31;
            const int kb0  = row0 >> 6;
            for (int idx = wid; idx < n_pairs; idx += nw) {
                const int col    = (n_kb_loc == 1) ? idx : (idx / n_kb_loc);
                const int kb_loc = (n_kb_loc == 1) ? 0   : (idx - col * n_kb_loc);
                const int c      = c0 + col;
                const int kb_out = kb0 + kb_loc;
                if (c < cend && kb_out < nkb_down) {
                    const int64_t act_bo = (int64_t) c * ((int64_t) nkb_down * 2) + (int64_t) kb_out * 2;
                    mxfp4_convert_pair_64<false, true>(
                        s_out + col * (TM + 1) + kb_loc * 64,
                        out_xh + act_bo * 16,
                        out_xs + act_bo,
                        lane);
                }
            }
            // Fence s_out (aliased to ws) before the next persistent tile_idx iteration overwrites ws.
            __syncthreads();
        } else {
            GGML_UNUSED_VARS(out_xh, out_xs, nkb_down, skip_dst);
            bool did_coalesced = false;
            if constexpr (K64NORM) {
                if (coalesced_store) {
                    did_coalesced = true;
                    // Stage outputs through dead ws with bank-conflict-free stride (TM + 1) so each warp
                    // performs contiguous 128 B column stores across rows instead of scattered 4 B writes.
                    constexpr bool FITS_ALL  = (TN * (TM + 1) <= TM * MMID_MXFP4_LDS);
                    constexpr int  NJ_WAVE   = FITS_ALL ? NJ : 2;
                    constexpr int  TN_WAVE   = TX * NJ_WAVE;
                    constexpr bool FITS_WAVE = (TN_WAVE * (TM + 1) <= TM * MMID_MXFP4_LDS);
                    static_assert(FITS_WAVE, "s_out wave must fit in ws");
                    static_assert((NJ % NJ_WAVE) == 0, "NJ must be divisible by NJ_WAVE");
                    static_assert((NT % 32) == 0, "NT must be warp-aligned");

                    float * s_out = reinterpret_cast<float *>(ws);
                    const int wid  = tid >> 5;
                    const int lane = tid & 31;
                    constexpr int nw = NT >> 5;
                    const int col_lim = (HALF_N_OPT && half_n) ? 16 : TN_WAVE;

#pragma unroll
                    for (int j_base = 0; j_base < NJ; j_base += NJ_WAVE) {
                        const int col_base = TX * j_base;
#pragma unroll
                        for (int j_loc = 0; j_loc < NJ_WAVE; ++j_loc) {
                            const int j = j_base + j_loc;
                            if constexpr (HALF_N_OPT) {
                                if (half_n && j >= 2) {
                                    continue;
                                }
                            }
                            const int col_local = tx + TX * j_loc;
                            const int c         = c0 + col_base + col_local;
                            if (c < cend) {
#pragma unroll
                                for (int i = 0; i < RPT; ++i) {
                                    const int r = ty + RG * i;
                                    if (row0 + r < ne01) {
                                        s_out[col_local * (TM + 1) + r] = mxfp4_epilogue<FUSE_RELU_SQR>(acc[i][j], inv_limit, limit);
                                    }
                                }
                            }
                        }
                        __syncthreads();

                        for (int col_local = wid; col_local < col_lim; col_local += nw) {
                            const int c = c0 + col_base + col_local;
                            if (c < cend) {
                                const int dst_idx = ids_dst[c];
                                const int tok     = dst_idx / n_used;
                                const int slot    = dst_idx - tok * n_used;
                                float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row0;
                                const float * sc = s_out + col_local * (TM + 1);
#pragma unroll
                                for (int r = lane; r < TM; r += 32) {
                                    if (row0 + r < ne01) {
                                        d[r] = sc[r];
                                    }
                                }
                            }
                        }
                        // Fence s_out (aliased to ws) before the next wave or persistent tile_idx iteration overwrites ws.
                        __syncthreads();
                    }
                }
            } else {
                GGML_UNUSED_VARS(coalesced_store);
            }
            if (!did_coalesced) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if constexpr (HALF_N_OPT) {
                        if (half_n && j >= 2) {
                            continue;
                        }
                    }
                    const int c = c0 + tx + TX * j;
                    if (c < cend) {
                        const int dst_idx = ids_dst[c];
                        const int tok     = dst_idx / n_used;
                        const int slot    = dst_idx - tok * n_used;
                        float * d = dst + (int64_t) tok * sd2 + (int64_t) slot * sd1 + row0;
#pragma unroll
                        for (int i = 0; i < RPT; ++i) {
                            const int r = ty + RG * i;
                            if (row0 + r < ne01) {
                                d[r] = mxfp4_epilogue<FUSE_RELU_SQR>(acc[i][j], inv_limit, limit);
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, xs, ids_src1, ids_dst, expert_bounds, d_n_tiles, tile_expert, tile_col0,
                     dst, ne01, n_used, nkb, nb01, nb02, sd1, sd2, inv_limit, limit, persist, row_base,
                     out_xh, out_xs, nkb_down, skip_dst, coalesced_store);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Host support check & dispatcher
// =================================================================================================

bool ggml_cuda_mmid_mxfp4_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst) {
    if (src0 == nullptr || src1 == nullptr || ids == nullptr || dst == nullptr) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (src0->type != GGML_TYPE_MXFP4 || src1->type != GGML_TYPE_F32 ||
        dst->type  != GGML_TYPE_F32   || ids->type  != GGML_TYPE_I32) {
        return false;
    }
    const bool is_planar = ggml_cuda_pmx4_is_planar(src0);
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if (ne00 <= 0 || (is_planar ? (ne00 % QK_MXFP4 != 0) : (ne00 % 64 != 0)) || src1->ne[0] != ne00) {
        return false;
    }
    if (ne01 <= 0 || dst->ne[0] != ne01) {
        return false;
    }
    if (ne02 <= 0 || ne02 > MMID_MXFP4_MAX_EXP) {
        return false;
    }
    if (n_used <= 0 || n_used > MMID_MXFP4_MAX_USED || n_tokens <= 0) {
        return false;
    }
    if (src1->ne[2] != n_tokens || dst->ne[2] != n_tokens || dst->ne[1] != n_used) {
        return false;
    }
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (n_tokens * n_used > INT32_MAX) {
        return false;
    }
    const size_t min_nb01 = (size_t) (ne00 / QK_MXFP4) * sizeof(block_mxfp4);
    if (is_planar) {
        if (src0->nb[0] != sizeof(block_mxfp4) || src0->nb[1] != min_nb01 ||
            src0->nb[2] != (size_t) ne01 * min_nb01 || (src0->nb[2] % 16) != 0 ||
            ((reinterpret_cast<uintptr_t>(src0->data)) % 16) != 0) {
            return false;
        }
    } else {
        if (src0->nb[0] != sizeof(block_mxfp4) || src0->nb[1] < min_nb01 ||
            (src0->nb[1] % 2) != 0 || (src0->nb[2] % 2) != 0 ||
            ((reinterpret_cast<uintptr_t>(src0->data)) % 4) != 0) {
            return false;
        }
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        (src1->nb[2] % sizeof(float)) != 0 || ((reinterpret_cast<uintptr_t>(src1->data)) % 4) != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0 ||
        (dst->nb[2] % sizeof(float)) != 0 || ((reinterpret_cast<uintptr_t>(dst->data)) % 4) != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
        ((reinterpret_cast<uintptr_t>(ids->data)) % 4) != 0) {
        return false;
    }
    // Planar PMX4 weights MUST never fall back to generic AoS mmid/mmvq kernels (which expect 17 B blocks).
    if (is_planar) {
        return true;
    }
    if (dst->ne[2] <= MMID_MXFP4_VEC_MAX_T) {
        static const bool vec_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_VEC_SM60", true);
        return vec_enabled;
    } else {
        static const bool gemm_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_GEMM_SM60", true);
        return gemm_enabled;
    }
}

static void launch_mmvq_mxfp4_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst,
        const bool use_prmt,
        const bool fuse_relu_sqr = false,
        const float inv_limit = 0.0f,
        const float limit = 0.0f) {
    cudaStream_t stream = ctx.stream();
    const int ne00      = (int) src0->ne[0];
    const int ne01      = (int) src0->ne[1];
    const int ne02      = (int) src0->ne[2];
    const int ne11      = (int) src1->ne[1];
    const int n_used    = (int) ids->ne[0];
    const int n_tokens  = (int) ids->ne[1];
    const int n_assign  = n_tokens * n_used;
    const int nkb64     = ne00 / 64;
    const int n_blocks  = ne00 / 32;
    const int n_chunks  = ne00 / 256;
    const int64_t si1   = ids->nb[1]  / sizeof(int32_t);
    const int64_t s11   = src1->nb[1] / sizeof(float);
    const int64_t s12   = src1->nb[2] / sizeof(float);
    const int64_t sd1   = dst->nb[1]  / sizeof(float);
    const int64_t sd2   = dst->nb[2]  / sizeof(float);

    const bool src1_align8 = (((reinterpret_cast<uintptr_t>(src1->data)) | src1->nb[1] | src1->nb[2]) & 7) == 0;
    const bool src0_align8 = (((reinterpret_cast<uintptr_t>(src0->data)) | src0->nb[1] | src0->nb[2]) & 7) == 0;

    const int n_xrows = n_tokens * ne11;
    static const bool b16_enabled        = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_B16", false);
    static const bool shfl4_env          = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SHFL4", false);
    static const char * dedup_str        = getenv("GGML_CUDA_MMID_MXFP4_DEDUP");
    static const int  dedup_min_tok      = []() {
        const char * v = getenv("GGML_CUDA_MMID_MXFP4_DEDUP_MIN_TOK");
        if (v == nullptr) {
            return 0;
        }
        const int n = atoi(v);
        return n > 0 ? std::max(2, n) : 0;
    }();
    static const bool use_shfl           = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SHFL", true);
    static const bool use_shfl2          = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SHFL2", true);
    static const bool shfl2_tail         = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SHFL2_TAIL", false);
    static const bool shfl2_prmt         = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SHFL2_PRMT", false);
    static const bool blk2_coalesced     = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_BLK2_COALESCED", true);
    static const bool vec_fused_act_env  = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_VEC_FUSED_ACT", false);
    static const bool inline_act_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_DECODE_INLINE_ACT", false);
    static const int  shfl2_nw_ev        = getenv("GGML_CUDA_MMID_MXFP4_SHFL2_NW") != nullptr
        ? atoi(getenv("GGML_CUDA_MMID_MXFP4_SHFL2_NW")) : 0;
    const int  shfl2_nw       = (shfl2_nw_ev == 2 || shfl2_nw_ev == 4) ? shfl2_nw_ev : 4;
    const bool align8_full    = (ne00 % 256 == 0) && src0_align8;
    const bool src0_align2    = (((reinterpret_cast<uintptr_t>(src0->data)) | src0->nb[1] | src0->nb[2]) & 1u) == 0;
    const bool dedup_req      = (dedup_str != nullptr)
        ? (atoi(dedup_str) != 0)
        : (b16_enabled && dedup_min_tok > 0 && n_tokens >= dedup_min_tok);
    const bool use_grouped    = align8_full && dedup_req && n_tokens > 1 && n_assign <= MMID_MXFP4_DEDUP_MAX;
    const bool use_shfl2_tail = shfl2_tail && !align8_full && !use_grouped && use_shfl && use_shfl2 && (ne01 >= 32);
    const bool dispatch_shfl2 = !use_grouped && use_shfl && use_shfl2 && (ne01 >= 32) && (align8_full || use_shfl2_tail);
    const int  tail_blocks    = n_blocks - n_chunks * 8;
    const bool use_shfl2_even = b16_enabled && !align8_full && !use_grouped && !use_shfl2_tail &&
                                use_shfl && use_shfl2 && !use_prmt && !shfl2_prmt && !inline_act_enabled &&
                                src0_align2 && (ne01 >= 32) && ((ne01 % 32) == 0) &&
                                (n_chunks > 0 || tail_blocks > 0);

    const int  dev            = ggml_cuda_get_device();
    const bool dev_ok         = (dev >= 0 && dev < MMID_MXFP4_META_MAX_DEV);
    const bool dst_contig     = (dst->nb[1] == (size_t) ne01 * sizeof(float)) &&
                                (dst->nb[2] == (size_t) n_used * dst->nb[1]);
    const bool vec_store_elig = vec_fused_act_env && dev_ok && (n_used > 1) &&
                                dispatch_shfl2 && !use_shfl2_tail && (shfl2_nw == 4) &&
                                (ne11 == 1) && fuse_relu_sqr && ((ne01 % 32) == 0) && dst_contig;
    const bool use_shfl4      = b16_enabled && shfl4_env && !use_grouped && !use_shfl2_tail &&
                                !use_prmt && !shfl2_prmt && !inline_act_enabled && !vec_store_elig &&
                                use_shfl && use_shfl2 && (shfl2_nw == 4) &&
                                (ne01 >= 64) && ((ne01 % 64) == 0) &&
                                (align8_full || src0_align2) &&
                                (((ne01 / 64) * n_assign) >= 224) &&
                                (n_chunks > 0 || tail_blocks > 0);
    const bool dispatch_shfl2_even = !use_shfl4 && use_shfl2_even;
    const bool dispatch_blk2       = !align8_full && !use_shfl2_tail && !dispatch_shfl2_even && !use_shfl4;

    bool capturing = false;
    if (vec_fused_act_env && dev_ok) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        if (cap_err != cudaSuccess) {
            (void) cudaGetLastError();
            capturing = true;
        } else {
            capturing = (cap_status != cudaStreamCaptureStatusNone);
        }
    }

    std::unique_lock<std::mutex> vec_lock;
    bool          vec_store_act     = false;
    half2 *       vec_out_xh        = nullptr;
    float *       vec_out_xs        = nullptr;
    bool          use_vec_fused_act = false;
    const half2 * xh_ptr            = nullptr;
    const float * xs_ptr            = nullptr;
    if (vec_fused_act_env && dev_ok) {
        mmid_mxfp4_meta_cache & cache = g_mmid_mxfp4_meta_cache[dev];
        vec_lock = std::unique_lock<std::mutex>(cache.mtx);
        cache.pmx4_dedup_valid = false;
        if (vec_store_elig) {
            cache.vec_act_valid = false;
            const size_t n_blocks_down = (size_t) (ne01 >> 5);
            const size_t need_xh  = (size_t) n_assign * n_blocks_down * 16;
            const size_t need_xs  = (size_t) n_assign * n_blocks_down;
            const size_t alloc_xh = std::max(need_xh, (size_t) MMID_MXFP4_VEC_MAX_T * (size_t) std::max(n_used, 16) * std::max(n_blocks_down, (size_t) 32) * 16);
            const size_t alloc_xs = std::max(need_xs, (size_t) MMID_MXFP4_VEC_MAX_T * (size_t) std::max(n_used, 16) * std::max(n_blocks_down, (size_t) 32));
            if (!capturing && !cache.vec_act_captured) {
                if (cache.vec_act_cap_xh < need_xh) {
                    if (cache.vec_act_xh != nullptr) {
                        CUDA_CHECK(cudaFree(cache.vec_act_xh));
                        cache.vec_act_xh     = nullptr;
                        cache.vec_act_cap_xh = 0;
                    }
                    half2 * new_xh = nullptr;
                    const cudaError_t err = cudaMalloc((void **) &new_xh, alloc_xh * sizeof(half2));
                    if (err == cudaSuccess) {
                        cache.vec_act_xh     = new_xh;
                        cache.vec_act_cap_xh = alloc_xh;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (cache.vec_act_xh != nullptr && cache.vec_act_cap_xs < need_xs) {
                    if (cache.vec_act_xs != nullptr) {
                        CUDA_CHECK(cudaFree(cache.vec_act_xs));
                        cache.vec_act_xs     = nullptr;
                        cache.vec_act_cap_xs = 0;
                    }
                    float * new_xs = nullptr;
                    const cudaError_t err = cudaMalloc((void **) &new_xs, alloc_xs * sizeof(float));
                    if (err == cudaSuccess) {
                        cache.vec_act_xs     = new_xs;
                        cache.vec_act_cap_xs = alloc_xs;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (cache.vec_act_xh != nullptr && cache.vec_act_cap_xh >= need_xh &&
                    cache.vec_act_xs != nullptr && cache.vec_act_cap_xs >= need_xs) {
                vec_out_xh            = cache.vec_act_xh;
                vec_out_xs            = cache.vec_act_xs;
                vec_store_act         = true;
                cache.vec_stream      = stream;
                cache.vec_ids_data    = ids->data;
                cache.vec_si1         = si1;
                cache.vec_ne02        = ne02;
                cache.vec_n_used      = n_used;
                cache.vec_n_tokens    = n_tokens;
                cache.vec_up_dst_data = dst->data;
                cache.vec_up_ne01     = ne01;
                cache.vec_up_sd1      = sd1;
                cache.vec_up_sd2      = sd2;
                cache.vec_act_valid   = true;
                if (capturing) {
                    cache.vec_act_captured = true;
                }
            } else {
                vec_lock.unlock();
            }
        } else if (n_used > 1 && ne11 == n_used) {
            const bool vec_act_match = cache.vec_act_valid &&
                cache.vec_act_xh != nullptr &&
                cache.vec_act_xs != nullptr &&
                cache.vec_stream == stream &&
                cache.vec_ids_data == ids->data &&
                cache.vec_si1 == si1 &&
                cache.vec_ne02 == ne02 &&
                cache.vec_n_used == n_used &&
                cache.vec_n_tokens == n_tokens &&
                cache.vec_up_ne01 == ne00 &&
                cache.vec_up_sd1 == s11 &&
                cache.vec_up_sd2 == s12 &&
                src1->data == cache.vec_up_dst_data &&
                cache.vec_act_cap_xh >= (size_t) n_xrows * (size_t) n_blocks * 16 &&
                cache.vec_act_cap_xs >= (size_t) n_xrows * (size_t) n_blocks;
            cache.vec_act_valid = false;
            if (vec_act_match) {
                use_vec_fused_act = true;
                xh_ptr = cache.vec_act_xh;
                xs_ptr = cache.vec_act_xs;
                if (capturing) {
                    cache.vec_act_captured = true;
                }
            } else {
                vec_lock.unlock();
            }
        } else {
            cache.vec_act_valid = false;
            vec_lock.unlock();
        }
    } else if (dev_ok) {
        std::lock_guard<std::mutex> lock(g_mmid_mxfp4_meta_cache[dev].mtx);
        g_mmid_mxfp4_meta_cache[dev].vec_act_valid    = false;
        g_mmid_mxfp4_meta_cache[dev].pmx4_dedup_valid = false;
    }

    const bool use_inline_act = inline_act_enabled && !use_vec_fused_act && !vec_store_act &&
                                !use_grouped && !use_prmt && !shfl2_prmt &&
                                (ne00 <= 1024) && ((ne00 % 64) == 0) &&
                                (dispatch_shfl2 ? (!use_shfl2_tail && shfl2_nw == 4)
                                                : (dispatch_blk2 && !use_prmt));

    ggml_cuda_pool_alloc<half2> xh(ctx.pool());
    ggml_cuda_pool_alloc<float> xs(ctx.pool());
    if (!use_vec_fused_act && !use_inline_act) {
        xh.alloc((size_t) n_xrows * n_blocks * 16);
        xs.alloc((size_t) n_xrows * n_blocks);
        xh_ptr = xh.get();
        xs_ptr = xs.get();

        const dim3 cgrid((nkb64 + 3) / 4, n_xrows, 1);
        if (src1_align8) {
            mmid_mxfp4_convert_act_rows<true><<<cgrid, 128, 0, stream>>>(
                (const float *) src1->data, xh.get(), xs.get(), s11, s12, ne11, nkb64);
        } else {
            mmid_mxfp4_convert_act_rows<false><<<cgrid, 128, 0, stream>>>(
                (const float *) src1->data, xh.get(), xs.get(), s11, s12, ne11, nkb64);
        }
    }

    ggml_cuda_pool_alloc<int32_t> dedup_buf(ctx.pool());
    int32_t * meta = nullptr, * uniq_exp = nullptr, * uniq_off = nullptr, * uniq_cnt = nullptr;
    int32_t * packed_hits = nullptr, * skip_hits = nullptr;
    if (use_grouped) {
        dedup_buf.alloc((size_t) (2 + 5 * n_assign));
        meta        = dedup_buf.get();
        uniq_exp    = meta + 2;
        uniq_off    = uniq_exp + n_assign;
        uniq_cnt    = uniq_off + n_assign;
        packed_hits = uniq_cnt + n_assign;
        skip_hits   = packed_hits + n_assign;
        mmid_mxfp4_dedup_decode<<<1, 128, 0, stream>>>(
            (const int32_t *) ids->data, si1, ne02, n_used, n_assign,
            meta, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits);
    }

    const bool use_nw4 = (ne01 > 1024);
    const int  rpb     = use_shfl4 ? 64 : ((dispatch_blk2 || dispatch_shfl2_even) ? 32 : (dispatch_shfl2 ? (shfl2_nw * 8) : (use_nw4 ? 16 : 8)));
    const dim3 vgrid((ne01 + rpb - 1) / rpb, n_assign, 1);

#define LAUNCH_MMVQ_SHFL4(FR, ET) \
    mmvq_mxfp4_sm60_shfl4_kernel<FR, ET><<<vgrid, 128, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        (float *) dst->data, ne01, ne02, n_chunks, (ET) ? tail_blocks : 0, ne11, n_used, \
        src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit)

#define LAUNCH_MMVQ_SHFL2_EVEN(NW, FR) \
    mmvq_mxfp4_sm60_shfl2_even_kernel<NW, FR><<<vgrid, (NW) * 32, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        (float *) dst->data, ne01, ne02, n_chunks, tail_blocks, ne11, n_used, \
        src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit)

#define LAUNCH_MMVQ_BLK2(NW, PR, FR, EM, CO, IX) \
    mmvq_mxfp4_sm60_blk2_kernel<NW, PR, FR, EM, CO, IX><<<vgrid, (NW) * 32, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        (float *) dst->data, ne01, ne02, n_blocks, ne11, n_used, \
        src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit, \
        (IX) ? (const float *) src1->data : nullptr, (IX) ? s11 : 0, (IX) ? s12 : 0)

#define LAUNCH_MMVQ_SHFL2(NW, PR, FR, SA, HT, EM, IX) \
    mmvq_mxfp4_sm60_shfl2_kernel<NW, PR, FR, SA, HT, EM, IX><<<vgrid, (NW) * 32, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        (float *) dst->data, ne01, ne02, n_chunks, (HT) ? tail_blocks : 0, ne11, n_used, \
        src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit, \
        (SA) ? vec_out_xh : nullptr, (SA) ? vec_out_xs : nullptr, \
        (IX) ? (const float *) src1->data : nullptr, (IX) ? s11 : 0, (IX) ? s12 : 0)

#define LAUNCH_MMVQ_SHFL(NW, PR, FR) \
    mmvq_mxfp4_sm60_shfl_kernel<NW, PR, FR><<<vgrid, (NW) * 32, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        (float *) dst->data, ne01, ne02, n_chunks, ne11, n_used, \
        src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit)

#define LAUNCH_MMVQ(NW, GRP, A8, PR, FR) \
    mmvq_mxfp4_sm60_kernel<NW, GRP, A8, PR, FR><<<vgrid, (NW) * 32, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        meta, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits, \
        (float *) dst->data, ne01, ne02, n_chunks, ne11, n_used, n_assign, \
        src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit)

#define DISPATCH_MMVQ_FR(NW, GRP, A8, PR) do { \
        if (fuse_relu_sqr) { LAUNCH_MMVQ(NW, GRP, A8, PR, true); } \
        else               { LAUNCH_MMVQ(NW, GRP, A8, PR, false); } \
    } while (0)

#define DISPATCH_MMVQ_PR(NW, GRP, A8) do { \
        if (use_prmt) { DISPATCH_MMVQ_FR(NW, GRP, A8, true); } \
        else          { DISPATCH_MMVQ_FR(NW, GRP, A8, false); } \
    } while (0)

#define DISPATCH_MMVQ_A8(NW, GRP) do { \
        if (src0_align8) { DISPATCH_MMVQ_PR(NW, GRP, true); } \
        else             { DISPATCH_MMVQ_PR(NW, GRP, false); } \
    } while (0)

    const bool exact_m32 = (ne01 % 32) == 0;
    if (use_shfl4) {
        if (align8_full) {
            if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL4(true,  false); }
            else               { LAUNCH_MMVQ_SHFL4(false, false); }
        } else {
            if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL4(true,  true); }
            else               { LAUNCH_MMVQ_SHFL4(false, true); }
        }
    } else if (dispatch_shfl2_even) {
        if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2_EVEN(4, true); }
        else               { LAUNCH_MMVQ_SHFL2_EVEN(4, false); }
    } else if (dispatch_blk2) {
        if (use_prmt) {
            if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, true,  true,  false, false, false); }
            else               { LAUNCH_MMVQ_BLK2(4, true,  false, false, false, false); }
        } else if (blk2_coalesced) {
            if (use_inline_act) {
                if (exact_m32) {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  true,  true,  true); }
                    else               { LAUNCH_MMVQ_BLK2(4, false, false, true,  true,  true); }
                } else {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  false, true,  true); }
                    else               { LAUNCH_MMVQ_BLK2(4, false, false, false, true,  true); }
                }
            } else if (exact_m32) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  true,  true,  false); }
                else               { LAUNCH_MMVQ_BLK2(4, false, false, true,  true,  false); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  false, true,  false); }
                else               { LAUNCH_MMVQ_BLK2(4, false, false, false, true,  false); }
            }
        } else {
            if (use_inline_act) {
                if (exact_m32) {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  true,  false, true); }
                    else               { LAUNCH_MMVQ_BLK2(4, false, false, true,  false, true); }
                } else {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  false, false, true); }
                    else               { LAUNCH_MMVQ_BLK2(4, false, false, false, false, true); }
                }
            } else if (exact_m32) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  true,  false, false); }
                else               { LAUNCH_MMVQ_BLK2(4, false, false, true,  false, false); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_BLK2(4, false, true,  false, false, false); }
                else               { LAUNCH_MMVQ_BLK2(4, false, false, false, false, false); }
            }
        }
    } else if (dispatch_shfl2) {
        if (use_shfl2_tail) {
            if (shfl2_nw == 2) {
                if (shfl2_prmt) {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(2, true,  true,  false, true, false, false); }
                    else               { LAUNCH_MMVQ_SHFL2(2, true,  false, false, true, false, false); }
                } else {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(2, false, true,  false, true, false, false); }
                    else               { LAUNCH_MMVQ_SHFL2(2, false, false, false, true, false, false); }
                }
            } else {
                if (shfl2_prmt) {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, true,  true,  false, true, false, false); }
                    else               { LAUNCH_MMVQ_SHFL2(4, true,  false, false, true, false, false); }
                } else {
                    if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, false, true,  false, true, false, false); }
                    else               { LAUNCH_MMVQ_SHFL2(4, false, false, false, true, false, false); }
                }
            }
        } else if (vec_store_act) {
            if (shfl2_prmt) { LAUNCH_MMVQ_SHFL2(4, true,  true, true, false, true, false); }
            else            { LAUNCH_MMVQ_SHFL2(4, false, true, true, false, true, false); }
        } else if (shfl2_nw == 2) {
            if (shfl2_prmt) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(2, true,  true,  false, false, false, false); }
                else               { LAUNCH_MMVQ_SHFL2(2, true,  false, false, false, false, false); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(2, false, true,  false, false, false, false); }
                else               { LAUNCH_MMVQ_SHFL2(2, false, false, false, false, false, false); }
            }
        } else if (exact_m32) {
            if (shfl2_prmt) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, true,  true,  false, false, true, false); }
                else               { LAUNCH_MMVQ_SHFL2(4, true,  false, false, false, true, false); }
            } else if (use_inline_act) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, false, true,  false, false, true, true); }
                else               { LAUNCH_MMVQ_SHFL2(4, false, false, false, false, true, true); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, false, true,  false, false, true, false); }
                else               { LAUNCH_MMVQ_SHFL2(4, false, false, false, false, true, false); }
            }
        } else {
            if (shfl2_prmt) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, true,  true,  false, false, false, false); }
                else               { LAUNCH_MMVQ_SHFL2(4, true,  false, false, false, false, false); }
            } else if (use_inline_act) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, false, true,  false, false, false, true); }
                else               { LAUNCH_MMVQ_SHFL2(4, false, false, false, false, false, true); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL2(4, false, true,  false, false, false, false); }
                else               { LAUNCH_MMVQ_SHFL2(4, false, false, false, false, false, false); }
            }
        }
    } else if (!use_grouped && src0_align8 && use_shfl) {
        if (use_nw4) {
            if (use_prmt) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL(4, true,  true); }
                else               { LAUNCH_MMVQ_SHFL(4, true,  false); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL(4, false, true); }
                else               { LAUNCH_MMVQ_SHFL(4, false, false); }
            }
        } else {
            if (use_prmt) {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL(2, true,  true); }
                else               { LAUNCH_MMVQ_SHFL(2, true,  false); }
            } else {
                if (fuse_relu_sqr) { LAUNCH_MMVQ_SHFL(2, false, true); }
                else               { LAUNCH_MMVQ_SHFL(2, false, false); }
            }
        }
    } else if (use_nw4) {
        if (use_grouped) { DISPATCH_MMVQ_A8(4, true); }
        else             { DISPATCH_MMVQ_A8(4, false); }
    } else {
        if (use_grouped) { DISPATCH_MMVQ_A8(2, true); }
        else             { DISPATCH_MMVQ_A8(2, false); }
    }

#undef DISPATCH_MMVQ_A8
#undef DISPATCH_MMVQ_PR
#undef DISPATCH_MMVQ_FR
#undef LAUNCH_MMVQ
#undef LAUNCH_MMVQ_SHFL
#undef LAUNCH_MMVQ_SHFL2
#undef LAUNCH_MMVQ_SHFL2_EVEN
#undef LAUNCH_MMVQ_SHFL4
#undef LAUNCH_MMVQ_BLK2
    CUDA_CHECK(cudaGetLastError());
}

static bool pmx4_extract_probs_strides(
        const ggml_tensor * probs_node,
        const int64_t n_used, const int64_t n_tokens,
        int64_t & p_s_slot, int64_t & p_s_tok) {
    if (probs_node == nullptr || probs_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (probs_node->nb[0] != sizeof(float) ||
            (probs_node->nb[1] % sizeof(float)) != 0 ||
            (probs_node->nb[2] % sizeof(float)) != 0 ||
            (reinterpret_cast<uintptr_t>(probs_node->data) % 4) != 0) {
        return false;
    }
    if (probs_node->ne[0] == 1 && probs_node->ne[1] == n_used &&
            probs_node->ne[2] == n_tokens && probs_node->ne[3] == 1) {
        p_s_slot = n_used   > 1 ? (int64_t) (probs_node->nb[1] / sizeof(float)) : 0;
        p_s_tok  = n_tokens > 1 ? (int64_t) (probs_node->nb[2] / sizeof(float)) : 0;
        return true;
    }
    if (probs_node->ne[0] == n_used && probs_node->ne[1] == n_tokens &&
            probs_node->ne[2] == 1 && probs_node->ne[3] == 1) {
        p_s_slot = n_used   > 1 ? (int64_t) (probs_node->nb[0] / sizeof(float)) : 0;
        p_s_tok  = n_tokens > 1 ? (int64_t) (probs_node->nb[1] / sizeof(float)) : 0;
        return true;
    }
    return false;
}

static bool pmx4_extract_wred_dst_stride(
        const ggml_tensor * dst_node,
        const int64_t ne01, const int64_t n_tokens,
        int64_t & dst_stride, size_t & dst_stride_bytes) {
    if (dst_node == nullptr || dst_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst_node->nb[0] != sizeof(float) || (reinterpret_cast<uintptr_t>(dst_node->data) % 4) != 0) {
        return false;
    }
    if (dst_node->ne[0] == ne01 && dst_node->ne[1] == n_tokens &&
            dst_node->ne[2] == 1 && dst_node->ne[3] == 1) {
        if (n_tokens == 1) {
            dst_stride_bytes = (size_t) ne01 * sizeof(float);
            dst_stride       = ne01;
            return true;
        }
        if ((dst_node->nb[1] % sizeof(float)) != 0 || dst_node->nb[1] < (size_t) ne01 * sizeof(float)) {
            return false;
        }
        dst_stride_bytes = dst_node->nb[1];
        dst_stride       = (int64_t) (dst_node->nb[1] / sizeof(float));
        return true;
    }
    if (dst_node->ne[0] == ne01 && dst_node->ne[1] == 1 &&
            dst_node->ne[2] == n_tokens && dst_node->ne[3] == 1) {
        if (n_tokens == 1) {
            dst_stride_bytes = (size_t) ne01 * sizeof(float);
            dst_stride       = ne01;
            return true;
        }
        if ((dst_node->nb[2] % sizeof(float)) != 0 || dst_node->nb[2] < (size_t) ne01 * sizeof(float)) {
            return false;
        }
        dst_stride_bytes = dst_node->nb[2];
        dst_stride       = (int64_t) (dst_node->nb[2] / sizeof(float));
        return true;
    }
    return false;
}

static void launch_pmx4_decode(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst,
        const bool fuse_relu_sqr = false,
        const float inv_limit = 0.0f,
        const float limit = 0.0f,
        const ggml_tensor * probs_node = nullptr) {
    cudaStream_t stream = ctx.stream();
    const int ne00      = (int) src0->ne[0];
    const int ne01      = (int) src0->ne[1];
    const int ne02      = (int) src0->ne[2];
    const int ne11      = (int) src1->ne[1];
    const int n_used    = (int) ids->ne[0];
    const int n_tokens  = (int) ids->ne[1];
    const int n_assign  = n_tokens * n_used;
    const int nb_row    = ne00 / QK_MXFP4;
    const int n_xrows   = n_tokens * ne11;
    const int64_t si1   = (int64_t) (ids->nb[1]  / sizeof(int32_t));
    const int64_t s11   = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t s12   = (int64_t) (src1->nb[2] / sizeof(float));

    const bool fuse_wred = (probs_node != nullptr);
    int64_t p_s_slot = 0, p_s_tok = 0;
    int64_t sd1 = 0, sd2 = 0;
    size_t  wred_dst_stride_bytes = 0;
    if (fuse_wred) {
        GGML_ASSERT(pmx4_extract_probs_strides(probs_node, n_used, n_tokens, p_s_slot, p_s_tok));
        GGML_ASSERT(pmx4_extract_wred_dst_stride(dst, ne01, n_tokens, sd2, wred_dst_stride_bytes));
    } else {
        sd1 = (int64_t) (dst->nb[1] / sizeof(float));
        sd2 = (int64_t) (dst->nb[2] / sizeof(float));
    }

    static const int pmx4_dedup_cfg = []() {
        const char * v = getenv("GGML_CUDA_PMX4_DEDUP");
        return v == nullptr ? 0 : atoi(v);
    }();
    static const bool fused_act_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_FUSED_UP_DOWN_ACT", true);
    static const bool skip_up_dst_env   = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SKIP_UP_DST", true);

    const int  dev    = ggml_cuda_get_device();
    const bool dev_ok = (dev >= 0 && dev < MMID_MXFP4_META_MAX_DEV);

    const bool dst_contig     = !fuse_wred &&
                                (dst->nb[1] == (size_t) ne01 * sizeof(float)) &&
                                (dst->nb[2] == (size_t) n_used * dst->nb[1]);
    const bool vec_store_elig = fused_act_enabled && dev_ok && !fuse_wred && (n_used > 1) &&
                                (ne11 == 1) && fuse_relu_sqr && ((ne01 % 32) == 0) && dst_contig;
    const int  dedup_min_t    = pmx4_dedup_cfg >= 2 ? pmx4_dedup_cfg : 2;
    const bool want_dedup     = (pmx4_dedup_cfg > 0) && dev_ok && (n_tokens >= dedup_min_t) &&
                                (n_assign <= MMID_MXFP4_DEDUP_MAX);

    std::unique_lock<std::mutex> cache_lock;
    bool          vec_store_act     = false;
    bool          skip_up_dst       = false;
    half2 *       vec_out_xh        = nullptr;
    float *       vec_out_xs        = nullptr;
    bool          use_vec_fused_act = false;
    const half2 * xh_ptr            = nullptr;
    const float * xs_ptr            = nullptr;

    bool          use_dedup         = false;
    bool          dedup_hit         = false;
    int32_t *     dedup_ptr         = nullptr;

    if (dev_ok) {
        mmid_mxfp4_meta_cache & cache = g_mmid_mxfp4_meta_cache[dev];
        cache_lock = std::unique_lock<std::mutex>(cache.mtx);

        bool capturing = false;
        if (!cache.vec_act_captured || (want_dedup && !cache.pmx4_dedup_captured)) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
            if (cap_err != cudaSuccess) {
                (void) cudaGetLastError();
                capturing = true;
            } else {
                capturing = (cap_status != cudaStreamCaptureStatusNone);
            }
        }

        // 1) Fused up_exps -> down_exps activation cache (vec_act_xh / vec_act_xs)
        if (vec_store_elig) {
            cache.vec_act_valid = false;
            const size_t n_blocks_down = (size_t) (ne01 >> 5);
            const size_t need_xh       = (size_t) n_assign * n_blocks_down * 16;
            const size_t need_xs       = (size_t) n_assign * n_blocks_down;
            const size_t alloc_xh      = std::max(need_xh, (size_t) MMID_MXFP4_VEC_MAX_T * (size_t) std::max(n_used, 16) * std::max(n_blocks_down, (size_t) 32) * 16);
            const size_t alloc_xs      = std::max(need_xs, (size_t) MMID_MXFP4_VEC_MAX_T * (size_t) std::max(n_used, 16) * std::max(n_blocks_down, (size_t) 32));
            if (!capturing && !cache.vec_act_captured) {
                if (cache.vec_act_cap_xh < need_xh) {
                    if (cache.vec_act_xh != nullptr) {
                        CUDA_CHECK(cudaFree(cache.vec_act_xh));
                        cache.vec_act_xh     = nullptr;
                        cache.vec_act_cap_xh = 0;
                    }
                    half2 * new_xh = nullptr;
                    if (cudaMalloc((void **) &new_xh, alloc_xh * sizeof(half2)) == cudaSuccess) {
                        cache.vec_act_xh     = new_xh;
                        cache.vec_act_cap_xh = alloc_xh;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (cache.vec_act_xh != nullptr && cache.vec_act_cap_xs < need_xs) {
                    if (cache.vec_act_xs != nullptr) {
                        CUDA_CHECK(cudaFree(cache.vec_act_xs));
                        cache.vec_act_xs     = nullptr;
                        cache.vec_act_cap_xs = 0;
                    }
                    float * new_xs = nullptr;
                    if (cudaMalloc((void **) &new_xs, alloc_xs * sizeof(float)) == cudaSuccess) {
                        cache.vec_act_xs     = new_xs;
                        cache.vec_act_cap_xs = alloc_xs;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (cache.vec_act_xh != nullptr && cache.vec_act_cap_xh >= need_xh &&
                    cache.vec_act_xs != nullptr && cache.vec_act_cap_xs >= need_xs) {
                vec_out_xh            = cache.vec_act_xh;
                vec_out_xs            = cache.vec_act_xs;
                vec_store_act         = true;
                skip_up_dst           = skip_up_dst_env;
                cache.vec_stream      = stream;
                cache.vec_ids_data    = ids->data;
                cache.vec_si1         = si1;
                cache.vec_ne02        = ne02;
                cache.vec_n_used      = n_used;
                cache.vec_n_tokens    = n_tokens;
                cache.vec_up_dst_data = dst->data;
                cache.vec_up_ne01     = ne01;
                cache.vec_up_sd1      = sd1;
                cache.vec_up_sd2      = sd2;
                cache.vec_act_valid   = true;
                if (capturing) {
                    cache.vec_act_captured = true;
                }
            }
        } else if (fused_act_enabled && n_used > 1 && ne11 == n_used) {
            const bool vec_act_match = cache.vec_act_valid &&
                cache.vec_act_xh != nullptr &&
                cache.vec_act_xs != nullptr &&
                cache.vec_stream == stream &&
                cache.vec_ids_data == ids->data &&
                cache.vec_si1 == si1 &&
                cache.vec_ne02 == ne02 &&
                cache.vec_n_used == n_used &&
                cache.vec_n_tokens == n_tokens &&
                cache.vec_up_ne01 == ne00 &&
                cache.vec_up_sd1 == s11 &&
                cache.vec_up_sd2 == s12 &&
                src1->data == cache.vec_up_dst_data &&
                cache.vec_act_cap_xh >= (size_t) n_xrows * (size_t) nb_row * 16 &&
                cache.vec_act_cap_xs >= (size_t) n_xrows * (size_t) nb_row;
            cache.vec_act_valid = false;
            if (vec_act_match) {
                use_vec_fused_act = true;
                xh_ptr = cache.vec_act_xh;
                xs_ptr = cache.vec_act_xs;
                if (capturing) {
                    cache.vec_act_captured = true;
                }
            }
        } else {
            cache.vec_act_valid = false;
        }

        // 2) Fixed-size capture-safe PMX4 dedup scratch buffer (shared across up_exps -> down_exps)
        if (want_dedup) {
            const size_t need_dedup = (size_t) (2 + 5 * n_assign);
            if (!capturing && !cache.pmx4_dedup_captured &&
                    (cache.pmx4_dedup_buf == nullptr || cache.pmx4_dedup_cap < need_dedup)) {
                if (cache.pmx4_dedup_buf != nullptr) {
                    CUDA_CHECK(cudaFree(cache.pmx4_dedup_buf));
                    cache.pmx4_dedup_buf = nullptr;
                    cache.pmx4_dedup_cap = 0;
                }
                const size_t alloc_dedup = std::max(need_dedup, (size_t) (2 + 5 * MMID_MXFP4_DEDUP_MAX));
                int32_t * new_buf = nullptr;
                if (cudaMalloc((void **) &new_buf, alloc_dedup * sizeof(int32_t)) == cudaSuccess) {
                    cache.pmx4_dedup_buf = new_buf;
                    cache.pmx4_dedup_cap = alloc_dedup;
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (cache.pmx4_dedup_buf != nullptr && cache.pmx4_dedup_cap >= need_dedup) {
                use_dedup = true;
                dedup_ptr = cache.pmx4_dedup_buf;
                if (ne11 == n_used && n_used > 1) {
                    dedup_hit = cache.pmx4_dedup_valid &&
                        cache.pmx4_dedup_stream == stream &&
                        cache.pmx4_dedup_ids_data == ids->data &&
                        cache.pmx4_dedup_si1 == si1 &&
                        cache.pmx4_dedup_ne02 == ne02 &&
                        cache.pmx4_dedup_n_used == n_used &&
                        cache.pmx4_dedup_n_tokens == n_tokens;
                    cache.pmx4_dedup_valid = false;
                } else if (ne11 == 1 && n_used > 1) {
                    dedup_hit                 = false;
                    cache.pmx4_dedup_stream   = stream;
                    cache.pmx4_dedup_ids_data = ids->data;
                    cache.pmx4_dedup_si1      = si1;
                    cache.pmx4_dedup_ne02     = ne02;
                    cache.pmx4_dedup_n_used   = n_used;
                    cache.pmx4_dedup_n_tokens = n_tokens;
                    cache.pmx4_dedup_valid    = true;
                } else {
                    dedup_hit              = false;
                    cache.pmx4_dedup_valid = false;
                }
                if (capturing) {
                    cache.pmx4_dedup_captured = true;
                }
            } else {
                cache.pmx4_dedup_valid = false;
            }
        } else {
            cache.pmx4_dedup_valid = false;
        }

        if (!vec_store_act && !use_vec_fused_act && !use_dedup) {
            cache_lock.unlock();
        }
    }

    ggml_cuda_pool_alloc<half2> xh_pool(ctx.pool());
    ggml_cuda_pool_alloc<float> xs_pool(ctx.pool());
    if (!use_vec_fused_act) {
        xh_pool.alloc((size_t) n_xrows * nb_row * 16);
        xs_pool.alloc((size_t) n_xrows * nb_row);
        xh_ptr = xh_pool.get();
        xs_ptr = xs_pool.get();

        if ((nb_row & 1) == 0) {
            const int nkb64 = nb_row >> 1;
            const bool src1_align8 = (((reinterpret_cast<uintptr_t>(src1->data)) | src1->nb[1] | src1->nb[2]) & 7) == 0;
            const dim3 cgrid((nkb64 + 3) / 4, n_xrows, 1);
            if (src1_align8) {
                mmid_mxfp4_convert_act_rows<true><<<cgrid, 128, 0, stream>>>(
                    (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
            } else {
                mmid_mxfp4_convert_act_rows<false><<<cgrid, 128, 0, stream>>>(
                    (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
            }
        } else {
            const dim3 cgrid((nb_row + 3) / 4, n_xrows, 1);
            mmid_mxfp4_convert_act_blocks32<<<cgrid, 128, 0, stream>>>(
                (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nb_row);
        }
    }

    int32_t * meta = nullptr, * uniq_exp = nullptr, * uniq_off = nullptr, * uniq_cnt = nullptr;
    int32_t * packed_hits = nullptr, * skip_hits = nullptr;
    if (use_dedup) {
        meta        = dedup_ptr;
        uniq_exp    = meta + 2;
        uniq_off    = uniq_exp + n_assign;
        uniq_cnt    = uniq_off + n_assign;
        packed_hits = uniq_cnt + n_assign;
        skip_hits   = packed_hits + n_assign;
        if (!dedup_hit) {
            mmid_mxfp4_dedup_decode<<<1, 128, 0, stream>>>(
                (const int32_t *) ids->data, si1, ne02, n_used, n_assign,
                meta, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits);
        }
    }

    if (fuse_wred) {
        if (wred_dst_stride_bytes == (size_t) ne01 * sizeof(float)) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t) n_tokens * (size_t) ne01 * sizeof(float), stream));
        } else {
            CUDA_CHECK(cudaMemset2DAsync(dst->data, wred_dst_stride_bytes, 0,
                                         (size_t) ne01 * sizeof(float), (size_t) n_tokens, stream));
        }
    }

    const dim3 vgrid_dedup((ne01 + 31) / 32, n_assign, 1);
    const dim3 vgrid_r2((ne01 + 31) / 32, n_used, n_tokens);
    const dim3 vgrid_r4(ne01 / 64, n_used, n_tokens);
    const float * probs_ptr = fuse_wred ? (const float *) probs_node->data : nullptr;

    static const bool pmx4_r4_enabled = mxfp4_env_enabled("GGML_CUDA_PMX4_R4", true);
    const bool use_r4 = !use_dedup && pmx4_r4_enabled &&
                        (n_assign >= 20) && (ne01 >= 256) && ((ne01 % 64) == 0);

#define LAUNCH_PMX4_DEDUP(FR, SA, FW) \
    mmvq_pmx4_sm60_dedup_kernel<FR, SA, FW><<<vgrid_dedup, 128, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, \
        meta, uniq_exp, uniq_off, uniq_cnt, packed_hits, skip_hits, \
        probs_ptr, p_s_slot, p_s_tok, (float *) dst->data, \
        ne01, nb_row, ne11, n_used, n_assign, src0->nb[2], sd1, sd2, \
        inv_limit, limit, (SA) ? vec_out_xh : nullptr, (SA) ? vec_out_xs : nullptr, skip_up_dst)

#define LAUNCH_PMX4_DIRECT(FR, SA, FW) \
    mmvq_pmx4_sm60_kernel<FR, SA, FW><<<vgrid_r2, 128, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        probs_ptr, p_s_slot, p_s_tok, (float *) dst->data, \
        ne01, ne02, nb_row, ne11, n_used, src0->nb[2], sd1, sd2, \
        inv_limit, limit, (SA) ? vec_out_xh : nullptr, (SA) ? vec_out_xs : nullptr, skip_up_dst)

#define LAUNCH_PMX4_R4(FR, SA, FW) \
    mmvq_pmx4_sm60_r4_kernel<FR, SA, FW><<<vgrid_r4, 128, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (const int32_t *) ids->data, si1, \
        probs_ptr, p_s_slot, p_s_tok, (float *) dst->data, \
        ne01, ne02, nb_row, ne11, n_used, src0->nb[2], sd1, sd2, \
        inv_limit, limit, (SA) ? vec_out_xh : nullptr, (SA) ? vec_out_xs : nullptr, skip_up_dst)

    if (use_dedup) {
        if (fuse_wred) {
            LAUNCH_PMX4_DEDUP(false, false, true);
        } else if (vec_store_act) {
            LAUNCH_PMX4_DEDUP(true,  true,  false);
        } else if (fuse_relu_sqr) {
            LAUNCH_PMX4_DEDUP(true,  false, false);
        } else {
            LAUNCH_PMX4_DEDUP(false, false, false);
        }
    } else if (use_r4) {
        if (fuse_wred) {
            LAUNCH_PMX4_R4(false, false, true);
        } else if (vec_store_act) {
            LAUNCH_PMX4_R4(true,  true,  false);
        } else if (fuse_relu_sqr) {
            LAUNCH_PMX4_R4(true,  false, false);
        } else {
            LAUNCH_PMX4_R4(false, false, false);
        }
    } else {
        if (fuse_wred) {
            LAUNCH_PMX4_DIRECT(false, false, true);
        } else if (vec_store_act) {
            LAUNCH_PMX4_DIRECT(true,  true,  false);
        } else if (fuse_relu_sqr) {
            LAUNCH_PMX4_DIRECT(true,  false, false);
        } else {
            LAUNCH_PMX4_DIRECT(false, false, false);
        }
    }

#undef LAUNCH_PMX4_R4
#undef LAUNCH_PMX4_DIRECT
#undef LAUNCH_PMX4_DEDUP
    CUDA_CHECK(cudaGetLastError());
}

// Fallback for planar PMX4 tensors with odd nb_row (ne00 % 64 == 32) and n_tokens > 8:
// slices along tokens in chunks of MMID_MXFP4_VEC_MAX_T so planar tensors never fall back to AoS kernels.
static void launch_pmx4_decode_sliced(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst,
        const bool fuse_relu_sqr = false,
        const float inv_limit = 0.0f,
        const float limit = 0.0f) {
    const int64_t n_tokens = ids->ne[1];
    for (int64_t t0 = 0; t0 < n_tokens; t0 += MMID_MXFP4_VEC_MAX_T) {
        const int64_t nt = std::min<int64_t>(MMID_MXFP4_VEC_MAX_T, n_tokens - t0);
        ggml_tensor s1_v  = *src1;
        ggml_tensor ids_v = *ids;
        ggml_tensor dst_v = *dst;
        s1_v.ne[2]  = nt;
        s1_v.data   = (char *) src1->data + (size_t) t0 * src1->nb[2];
        ids_v.ne[1] = nt;
        ids_v.data  = (char *) ids->data  + (size_t) t0 * ids->nb[1];
        dst_v.ne[2] = nt;
        dst_v.data  = (char *) dst->data  + (size_t) t0 * dst->nb[2];
        launch_pmx4_decode(ctx, src0, &s1_v, &ids_v, &dst_v, fuse_relu_sqr, inv_limit, limit);
    }
}

static void launch_mmid16_mxfp4_gemm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst,
        const bool use_prmt,
        const bool fuse_relu_sqr = false,
        const float inv_limit = 0.0f,
        const float limit = 0.0f) {
    cudaStream_t stream = ctx.stream();
    const int ne00      = (int) src0->ne[0];
    const int ne01      = (int) src0->ne[1];
    const int ne02      = (int) src0->ne[2];
    const int ne11      = (int) src1->ne[1];
    const int n_used    = (int) ids->ne[0];
    const int n_tokens  = (int) ids->ne[1];
    const int n_assign  = n_tokens * n_used;
    const int nkb64     = ne00 / 64;
    const int64_t si1   = ids->nb[1]  / sizeof(int32_t);
    const int64_t s11   = src1->nb[1] / sizeof(float);
    const int64_t s12   = src1->nb[2] / sizeof(float);
    const int64_t sd1   = dst->nb[1]  / sizeof(float);
    const int64_t sd2   = dst->nb[2]  / sizeof(float);

    const bool src1_align8 = (((reinterpret_cast<uintptr_t>(src1->data)) | src1->nb[1] | src1->nb[2]) & 7) == 0;
    const bool is_planar   = ggml_cuda_pmx4_is_planar(src0);
    const bool eff_prmt    = is_planar ? false : use_prmt;

    static const int  tile_env           = getenv("GGML_CUDA_MMID_MXFP4_TILE") != nullptr ? atoi(getenv("GGML_CUDA_MMID_MXFP4_TILE")) : 0;
    static const bool tn16_enabled       = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TN16", true);
    static const bool tn48_enabled       = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TN48", true);
    static const bool tn24_3bkt_enabled  = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TN24_3BKT", false);
    static const bool tn24_tm128_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TN24_TM128", true);
    static const int  tn16_nt_env        = getenv("GGML_CUDA_MMID_MXFP4_TN16_NT") != nullptr ? atoi(getenv("GGML_CUDA_MMID_MXFP4_TN16_NT")) : 128;
    const bool tn16_use_nt128 = is_planar ? true : (tn16_nt_env != 64);

    const int raw_tile_mode = (tile_env == 16 || tile_env == 24 || tile_env == 32 ||
                               tile_env == 124 || tile_env == 129 || tile_env == 148 || tile_env == 1324)
        ? tile_env
        : (!tn16_enabled ? 32
           : (n_assign < 17 ? 16
              : (tn48_enabled && n_assign >= 36 * ne02 ? 148
                 : (tn24_3bkt_enabled ? 1324 : 129))));
    const int tile_mode = (is_planar && raw_tile_mode == 24) ? 32
                        : ((is_planar && raw_tile_mode == 124) ? 129 : raw_tile_mode);
    static const bool tm128_enabled      = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TM128", true);
    static const bool tm128_unaligned    = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TM128_UNALIGNED", false);
    static const bool tm128_hybrid       = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TM128_HYBRID", true);
    static const bool tm128_tn48_enabled   = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TM128_TN48", false);
    static const bool tn16_tm128_enabled   = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_TN16_TM128", false);
    static const bool unified_enabled      = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_UNIFIED", false);
    static const bool k64norm_env          = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_K64NORM", true);
    const bool k64norm                     = is_planar ? true : k64norm_env;
    static const bool fused_act_enabled       = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_FUSED_UP_DOWN_ACT", true);
    static const bool skip_up_dst_enabled     = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_SKIP_UP_DST", true);
    static const bool coalesced_store_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_COALESCED_STORE", true);
    const bool tm128_ok = tm128_enabled && (ne01 >= 128) &&
                          (tm128_unaligned ? ((ne01 % 64) == 0) : ((ne01 % 128) == 0));
    const bool tm128_hybrid_ok = tm128_enabled && tm128_hybrid && !tm128_unaligned &&
                                 (ne01 >= 128) && ((ne01 % 64) == 0) && ((ne01 % 128) != 0);
    const bool unified_ok = !is_planar && unified_enabled && (tile_mode == 129) && (n_assign >= 17) && tm128_ok;
    static const int pmx4_small_m_cfg = []() {
        const char * v = getenv("GGML_CUDA_PMX4_PREFILL_SMALL_M");
        if (v == nullptr) {
            return 2;
        }
        const int x = atoi(v);
        if (x <= 0) {
            return 0;
        }
        return x == 1 ? 2 : std::min(x, 4);
    }();
    const bool pmx4_small_m   = is_planar && (tile_mode == 129) && !unified_ok && (pmx4_small_m_cfg > 0);
    const int  cache_tile_key = pmx4_small_m ? (1290 + pmx4_small_m_cfg) : tile_mode;
    const bool has_bkt3       = (tile_mode == 1324) || pmx4_small_m;
    const bool is_mixed = (tile_mode == 124 || tile_mode == 129 || tile_mode == 148 || tile_mode == 1324);
    const int  t_max1   = tile_mode == 16
        ? (n_assign + 15) / 16 + ne02
        : tile_mode == 24
            ? (n_assign + 23) / 24 + ne02
            : tile_mode == 32
                ? (n_assign + 31) / 32 + ne02
                : tile_mode == 124
                    ? std::max(1, std::min(n_assign / 17, n_assign / 24 + ne02))
                    : tile_mode == 148
                        ? std::max(1, std::min(n_assign / 17, n_assign / 48 + ne02))
                        : tile_mode == 1324
                            ? std::max(1, n_assign / 25)
                            : unified_ok
                                ? std::max(1, std::min(n_assign, n_assign / 32 + std::min(ne02, n_assign)))
                                : std::max(1, n_assign / 17);
    const int  t_max2   = tile_mode == 1324
        ? std::max(1, std::min(ne02, n_assign / 17))
        : ((is_mixed && !unified_ok) ? std::max(1, std::min(ne02, n_assign)) : 0);
    const int  t_max3   = has_bkt3 ? std::max(1, std::min(ne02, n_assign)) : 0;

    static const bool meta_cache_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_META_CACHE", true);
    bool capturing = false;
    if (meta_cache_enabled) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        if (cap_err != cudaSuccess) {
            (void) cudaGetLastError();
            capturing = true;
        } else {
            capturing = (cap_status != cudaStreamCaptureStatusNone);
        }
    }

    const int dev = ggml_cuda_get_device();
    const bool dev_ok = (dev >= 0 && dev < MMID_MXFP4_META_MAX_DEV);
    const bool can_cache = meta_cache_enabled && !capturing && dev_ok && (n_used > 1);

    // Single int32 scratch layout:
    //   counts[ne02] | d_n_skip[1] | cursor[ne02] | bounds[ne02+1] | d_n_tiles[3]
    //   | ids_src1[n_assign] | ids_dst[n_assign] | tile_expert[t_max1] | tile_col0[t_max1]
    //   | (tile_expert2[t_max2] | tile_col02[t_max2]) | (tile_expert3[t_max3] | tile_col03[t_max3])
    const size_t n_zero = (size_t) ne02 + 1; // counts + d_n_skip
    const size_t n_meta = n_zero + (size_t) ne02 + (size_t) (ne02 + 1) + 3
                        + (size_t) 2 * n_assign + (size_t) 2 * t_max1 + (size_t) 2 * t_max2 + (size_t) 2 * t_max3;

    const bool fused_act_up_eligible = fused_act_enabled &&
                                       (ne11 == 1) &&
                                       fuse_relu_sqr &&
                                       k64norm &&
                                       !eff_prmt &&
                                       ((ne01 % 64) == 0) &&
                                       tn16_use_nt128 &&
                                       !unified_ok &&
                                       (tile_mode == 1324 || tile_mode == 129 || tile_mode == 32 || tile_mode == 16);

    std::unique_lock<std::mutex> meta_lock;
    int32_t *     meta_ptr       = nullptr;
    bool          meta_cache_hit = false;
    half2 *       act_out_xh     = nullptr;
    float *       act_out_xs     = nullptr;
    int           nkb_down       = 0;
    bool          store_act      = false;
    const half2 * fused_act_xh   = nullptr;
    const float * fused_act_xs   = nullptr;
    bool          use_fused_act  = false;
    if (can_cache) {
        mmid_mxfp4_meta_cache & cache = g_mmid_mxfp4_meta_cache[dev];
        meta_lock = std::unique_lock<std::mutex>(cache.mtx);
        cache.vec_act_valid    = false;
        cache.pmx4_dedup_valid = false;
        if (ne11 == 1) {
            cache.valid     = false;
            cache.act_valid = false;
            if (cache.cap < n_meta) {
                if (cache.ptr != nullptr) {
                    CUDA_CHECK(cudaFree(cache.ptr));
                    cache.ptr = nullptr;
                    cache.cap = 0;
                }
                int32_t * new_ptr = nullptr;
                const cudaError_t err = cudaMalloc((void **) &new_ptr, n_meta * sizeof(int32_t));
                if (err == cudaSuccess) {
                    cache.ptr = new_ptr;
                    cache.cap = n_meta;
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (cache.ptr != nullptr) {
                meta_ptr        = cache.ptr;
                cache.stream    = stream;
                cache.ids_data  = ids->data;
                cache.si1       = si1;
                cache.ne02      = ne02;
                cache.n_used    = n_used;
                cache.n_tokens  = n_tokens;
                cache.tile_mode = cache_tile_key;
                cache.unified   = unified_ok;
                cache.valid     = true;
                if (fused_act_up_eligible) {
                    const size_t need_xh = (size_t) n_assign * (size_t) (ne01 / 64) * 32;
                    const size_t need_xs = (size_t) n_assign * (size_t) (ne01 / 64) * 2;
                    if (cache.act_cap_xh < need_xh) {
                        if (cache.act_xh != nullptr) {
                            CUDA_CHECK(cudaFree(cache.act_xh));
                            cache.act_xh     = nullptr;
                            cache.act_cap_xh = 0;
                        }
                        half2 * new_xh = nullptr;
                        const cudaError_t err = cudaMalloc((void **) &new_xh, need_xh * sizeof(half2));
                        if (err == cudaSuccess) {
                            cache.act_xh     = new_xh;
                            cache.act_cap_xh = need_xh;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                    if (cache.act_xh != nullptr && cache.act_cap_xs < need_xs) {
                        if (cache.act_xs != nullptr) {
                            CUDA_CHECK(cudaFree(cache.act_xs));
                            cache.act_xs     = nullptr;
                            cache.act_cap_xs = 0;
                        }
                        float * new_xs = nullptr;
                        const cudaError_t err = cudaMalloc((void **) &new_xs, need_xs * sizeof(float));
                        if (err == cudaSuccess) {
                            cache.act_xs     = new_xs;
                            cache.act_cap_xs = need_xs;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                    if (cache.act_xh != nullptr && cache.act_cap_xh >= need_xh &&
                            cache.act_xs != nullptr && cache.act_cap_xs >= need_xs) {
                        act_out_xh        = cache.act_xh;
                        act_out_xs        = cache.act_xs;
                        nkb_down          = ne01 / 64;
                        store_act         = true;
                        cache.up_dst_data = dst->data;
                        cache.up_ne01     = ne01;
                        cache.up_sd1      = sd1;
                        cache.up_sd2      = sd2;
                        cache.act_valid   = true;
                    }
                }
            } else {
                meta_lock.unlock();
            }
        } else if (ne11 == n_used) {
            const bool key_match = cache.valid &&
                cache.ptr != nullptr &&
                cache.cap >= n_meta &&
                cache.stream == stream &&
                cache.ids_data == ids->data &&
                cache.si1 == si1 &&
                cache.ne02 == ne02 &&
                cache.n_used == n_used &&
                cache.n_tokens == n_tokens &&
                cache.tile_mode == cache_tile_key &&
                cache.unified == unified_ok;
            const bool act_match = key_match &&
                fused_act_enabled &&
                k64norm &&
                cache.act_valid &&
                cache.act_xh != nullptr &&
                cache.act_xs != nullptr &&
                src1->data == cache.up_dst_data &&
                ne00 == cache.up_ne01 &&
                s11 == cache.up_sd1 &&
                s12 == cache.up_sd2 &&
                nkb64 == (ne00 / 64) &&
                cache.act_cap_xh >= (size_t) n_assign * (size_t) nkb64 * 32 &&
                cache.act_cap_xs >= (size_t) n_assign * (size_t) nkb64 * 2;
            cache.valid     = false;
            cache.act_valid = false;
            if (key_match) {
                meta_ptr = cache.ptr;
                meta_cache_hit = true;
                if (act_match) {
                    fused_act_xh  = cache.act_xh;
                    fused_act_xs  = cache.act_xs;
                    use_fused_act = true;
                }
            } else {
                meta_lock.unlock();
            }
        } else {
            cache.valid     = false;
            cache.act_valid = false;
            meta_lock.unlock();
        }
    } else if (meta_cache_enabled && dev_ok) {
        std::lock_guard<std::mutex> lock(g_mmid_mxfp4_meta_cache[dev].mtx);
        g_mmid_mxfp4_meta_cache[dev].valid            = false;
        g_mmid_mxfp4_meta_cache[dev].act_valid        = false;
        g_mmid_mxfp4_meta_cache[dev].vec_act_valid    = false;
        g_mmid_mxfp4_meta_cache[dev].pmx4_dedup_valid = false;
    }
    const bool skip_up_dst = store_act && skip_up_dst_enabled;

    ggml_cuda_pool_alloc<int32_t> meta_buf(ctx.pool());
    if (meta_ptr == nullptr) {
        meta_buf.alloc(n_meta);
        meta_ptr = meta_buf.get();
    }
    int32_t * counts       = meta_ptr;
    int32_t * d_n_skip     = counts + ne02;
    int32_t * cursor       = d_n_skip + 1;
    int32_t * bounds       = cursor + ne02;
    int32_t * d_n_tiles    = bounds + (ne02 + 1);
    int32_t * ids_src1     = d_n_tiles + 3;
    int32_t * ids_dst      = ids_src1 + n_assign;
    int32_t * tile_expert  = ids_dst + n_assign;
    int32_t * tile_col0    = tile_expert + t_max1;
    int32_t * tile_expert2 = (is_mixed && !unified_ok) ? (tile_col0 + t_max1) : nullptr;
    int32_t * tile_col02   = (is_mixed && !unified_ok) ? (tile_expert2 + t_max2) : nullptr;
    int32_t * tile_expert3 = has_bkt3 ? (tile_col02 + t_max2) : nullptr;
    int32_t * tile_col03   = has_bkt3 ? (tile_expert3 + t_max3) : nullptr;

    if (!meta_cache_hit) {
        mmid_mxfp4_fill_zero<<<1, 256, 0, stream>>>(counts, (int) n_zero);

        const int cblocks = std::max(1, std::min(256, (n_assign + 255) / 256));
        mmid_mxfp4_count<<<cblocks, 256, 0, stream>>>(
            (const int32_t *) ids->data, si1, ne02, n_used, n_assign, counts, d_n_skip, ids_src1);

        int nthr = 32;
        while (nthr < ne02) {
            nthr <<= 1;
        }
        if (tile_mode == 16) {
            mmid_mxfp4_scan_and_tiles<16, false><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, nullptr, nullptr, ne02);
        } else if (tile_mode == 24) {
            mmid_mxfp4_scan_and_tiles<24, false><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, nullptr, nullptr, ne02);
        } else if (tile_mode == 32) {
            mmid_mxfp4_scan_and_tiles<32, false><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, nullptr, nullptr, ne02);
        } else if (tile_mode == 124) {
            mmid_mxfp4_scan_and_tiles<24, true><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, tile_expert2, tile_col02, ne02);
        } else if (tile_mode == 148) {
            mmid_mxfp4_scan_and_tiles<48, true><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, tile_expert2, tile_col02, ne02);
        } else if (tile_mode == 1324) {
            mmid_mxfp4_scan_and_tiles_3bkt<<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles,
                tile_expert, tile_col0, tile_expert2, tile_col02, tile_expert3, tile_col03, ne02);
        } else if (pmx4_small_m) {
            mmid_mxfp4_scan_and_tiles_smallm<<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles,
                tile_expert, tile_col0, tile_expert2, tile_col02, tile_expert3, tile_col03, ne02, pmx4_small_m_cfg);
        } else if (unified_ok) {
            mmid_mxfp4_scan_and_tiles<32, true, true><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, nullptr, nullptr, ne02);
        } else {
            mmid_mxfp4_scan_and_tiles<32, true, false><<<1, nthr, 0, stream>>>(
                counts, bounds, cursor, d_n_tiles, tile_expert, tile_col0, tile_expert2, tile_col02, ne02);
        }

        mmid_mxfp4_scatter<<<cblocks, 256, 0, stream>>>(
            (const int32_t *) ids->data, si1, ne02, ne11, n_used, n_assign, cursor, ids_src1, ids_dst);
    }

    // On meta-cache hit (down_exps, ne11 == n_used), ids_src1 still holds skipped slot indices in [n_valid, n_assign),
    // while ids_dst[0..n_valid) holds tok * n_used + slot matching down_exps's expected ids_src1.
    mmid_mxfp4_zero_skipped<<<std::max(1, std::min(128, n_assign)), 128, 0, stream>>>(
        d_n_skip, ids_src1, (float *) dst->data, ne01, n_used, n_assign, sd1, sd2);

    const int32_t * act_ids_src1 = meta_cache_hit ? ids_dst : ids_src1;
    static const bool unique_act_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_UNIQUE_ACT", true);
    // Keep INDIRECT_X template instantiations focused on the default non-PRMT, NT128-tail, non-unified paths.
    const bool use_unique_act = unique_act_enabled && (ne11 == 1) && !meta_cache_hit &&
                                (n_tokens <= 65535) && !unified_ok && !eff_prmt &&
                                tn16_use_nt128 && (tile_mode != 24) && (tile_mode != 124);

    ggml_cuda_pool_alloc<half2> xh_pool(ctx.pool());
    ggml_cuda_pool_alloc<float> xs_pool(ctx.pool());
    const half2 * xh_ptr = fused_act_xh;
    const float * xs_ptr = fused_act_xs;
    if (!use_fused_act) {
        const size_t n_act_rows = use_unique_act ? (size_t) n_tokens : (size_t) n_assign;
        xh_pool.alloc(n_act_rows * nkb64 * 32);
        xs_pool.alloc(n_act_rows * nkb64 * 2);
        xh_ptr = xh_pool.get();
        xs_ptr = xs_pool.get();
        if (use_unique_act) {
            const dim3 cgrid((nkb64 + 3) / 4, n_tokens, 1);
            if (k64norm) {
                if (src1_align8) {
                    mmid_mxfp4_convert_act_rows<true, true><<<cgrid, 128, 0, stream>>>(
                        (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
                } else {
                    mmid_mxfp4_convert_act_rows<false, true><<<cgrid, 128, 0, stream>>>(
                        (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
                }
            } else {
                if (src1_align8) {
                    mmid_mxfp4_convert_act_rows<true, false><<<cgrid, 128, 0, stream>>>(
                        (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
                } else {
                    mmid_mxfp4_convert_act_rows<false, false><<<cgrid, 128, 0, stream>>>(
                        (const float *) src1->data, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
                }
            }
        } else if (k64norm) {
            if (src1_align8) {
                mmid_mxfp4_convert_act_sorted<true, true><<<n_assign, 128, 0, stream>>>(
                    (const float *) src1->data, act_ids_src1, bounds + ne02, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
            } else {
                mmid_mxfp4_convert_act_sorted<false, true><<<n_assign, 128, 0, stream>>>(
                    (const float *) src1->data, act_ids_src1, bounds + ne02, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
            }
        } else {
            if (src1_align8) {
                mmid_mxfp4_convert_act_sorted<true, false><<<n_assign, 128, 0, stream>>>(
                    (const float *) src1->data, act_ids_src1, bounds + ne02, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
            } else {
                mmid_mxfp4_convert_act_sorted<false, false><<<n_assign, 128, 0, stream>>>(
                    (const float *) src1->data, act_ids_src1, bounds + ne02, xh_pool.get(), xs_pool.get(), s11, s12, ne11, nkb64);
            }
        }
    }

    static const bool persist_enabled = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_PERSIST", true);
    static const int  persist_x_env   = getenv("GGML_CUDA_MMID_MXFP4_PERSIST_X") != nullptr ? atoi(getenv("GGML_CUDA_MMID_MXFP4_PERSIST_X")) : 0;
    const int nsm = ggml_cuda_info().devices[dev].nsm;
    const int persist_x = persist_x_env > 0 ? std::min(persist_x_env, 65535) : std::min(2 * (nsm > 0 ? nsm : 56), 65535);
    const int row_tiles      = (ne01 + MMID_MXFP4_TM - 1) / MMID_MXFP4_TM;
    const int row_tiles128   = (ne01 + 127) / 128;
    const int row_tiles_head = ne01 / 128;
    const int row_base_tail  = row_tiles_head * 128;
    const bool use_persist = persist_enabled && (row_tiles <= 65535);
    const auto make_grid = [&](const int t_max, const int m_tiles) -> dim3 {
        if (use_persist) {
            return dim3((unsigned int) m_tiles, (unsigned int) std::min(t_max, persist_x), 1);
        }
        return dim3((unsigned int) t_max, (unsigned int) m_tiles, 1);
    };
    const bool use_tm128_grid = (tile_mode == 32 || tile_mode == 129 || tile_mode == 1324)
        ? (tm128_ok || tm128_hybrid_ok)
        : (tile_mode == 148 && tm128_tn48_enabled && (tm128_ok || tm128_hybrid_ok));
    const int m_tiles1 = use_tm128_grid
        ? (tm128_ok ? row_tiles128 : row_tiles_head)
        : row_tiles;
    const dim3 grid1      = make_grid(t_max1, m_tiles1);
    const dim3 grid1_tail = make_grid(t_max1, 1);

#define LAUNCH_MMID16(TMV, NT, RPT, NJ, PR, K64, FR, HN, IX, SA, GRID, RBASE, DNT, TE, TC) \
    mmid16_mxfp4_gemm_p<NT, RPT, NJ, PR, K64, FR, TMV, HN, IX, SA><<<GRID, NT, 0, stream>>>( \
        (const char *) src0->data, xh_ptr, xs_ptr, (IX) ? ids_src1 : nullptr, ids_dst, bounds, DNT, TE, TC, \
        (float *) dst->data, ne01, n_used, nkb64, src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit, \
        use_persist, RBASE, (SA) ? act_out_xh : nullptr, (SA) ? act_out_xs : nullptr, \
        (SA) ? nkb_down : 0, (SA) ? skip_up_dst : false, (SA) ? false : coalesced_store_enabled)

#define DISPATCH_MMID16_FR(TMV, NT, RPT, NJ, PR, K64, HN, IX, GRID, RBASE, DNT, TE, TC) do { \
        if (fuse_relu_sqr) { LAUNCH_MMID16(TMV, NT, RPT, NJ, PR, K64, true,  HN, IX, false, GRID, RBASE, DNT, TE, TC); } \
        else               { LAUNCH_MMID16(TMV, NT, RPT, NJ, PR, K64, false, HN, IX, false, GRID, RBASE, DNT, TE, TC); } \
    } while (0)

#define DISPATCH_MMID16_K64(TMV, NT, RPT, NJ, PR, HN, IX, GRID, RBASE, DNT, TE, TC) do { \
        if (k64norm) { DISPATCH_MMID16_FR(TMV, NT, RPT, NJ, PR, true,  HN, IX, GRID, RBASE, DNT, TE, TC); } \
        else         { DISPATCH_MMID16_FR(TMV, NT, RPT, NJ, PR, false, HN, IX, GRID, RBASE, DNT, TE, TC); } \
    } while (0)

#define DISPATCH_MMID16_TN32(PR, IX, GRID, DNT, TE, TC) do { \
        if (tm128_ok) { \
            DISPATCH_MMID16_K64(128, 256, 4, 4, PR, false, IX, GRID, 0, DNT, TE, TC); \
        } else if (tm128_hybrid_ok) { \
            DISPATCH_MMID16_K64(128, 256, 4, 4, PR, false, IX, GRID, 0, DNT, TE, TC); \
            DISPATCH_MMID16_K64(64,  128, 4, 4, PR, false, IX, grid1_tail, row_base_tail, DNT, TE, TC); \
        } else { \
            DISPATCH_MMID16_K64(64,  128, 4, 4, PR, false, IX, GRID, 0, DNT, TE, TC); \
        } \
    } while (0)

#define DISPATCH_MMID16_TN32_SA(IX, GRID, DNT, TE, TC) do { \
        if (tm128_ok) { \
            LAUNCH_MMID16(128, 256, 4, 4, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
        } else if (tm128_hybrid_ok) { \
            LAUNCH_MMID16(128, 256, 4, 4, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
            LAUNCH_MMID16(64,  128, 4, 4, false, true, true, false, IX, true, grid1_tail, row_base_tail, DNT, TE, TC); \
        } else { \
            LAUNCH_MMID16(64,  128, 4, 4, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
        } \
    } while (0)

#define DISPATCH_MMID16_TN48(PR, IX, GRID, DNT, TE, TC) do { \
        if (tm128_tn48_enabled && tm128_ok) { \
            DISPATCH_MMID16_K64(128, 384, 4, 4, PR, false, IX, GRID, 0, DNT, TE, TC); \
        } else if (tm128_tn48_enabled && tm128_hybrid_ok) { \
            DISPATCH_MMID16_K64(128, 384, 4, 4, PR, false, IX, GRID, 0, DNT, TE, TC); \
            DISPATCH_MMID16_K64(64,  192, 4, 4, PR, false, IX, grid1_tail, row_base_tail, DNT, TE, TC); \
        } else { \
            DISPATCH_MMID16_K64(64,  192, 4, 4, PR, false, IX, GRID, 0, DNT, TE, TC); \
        } \
    } while (0)

#define DISPATCH_MMID16_TN24(PR, IX, GRID, GTAIL, DNT, TE, TC) do { \
        if (use_tn24_tm128 && tm128_ok) { \
            DISPATCH_MMID16_K64(128, 256, 4, 3, PR, false, IX, GRID, 0, DNT, TE, TC); \
        } else if (use_tn24_tm128 && tm128_hybrid_ok) { \
            DISPATCH_MMID16_K64(128, 256, 4, 3, PR, false, IX, GRID, 0, DNT, TE, TC); \
            DISPATCH_MMID16_K64(64,  128, 4, 3, PR, false, IX, GTAIL, row_base_tail, DNT, TE, TC); \
        } else { \
            DISPATCH_MMID16_K64(64,  128, 4, 3, PR, false, IX, GRID, 0, DNT, TE, TC); \
        } \
    } while (0)

#define DISPATCH_MMID16_TN24_SA(IX, GRID, GTAIL, DNT, TE, TC) do { \
        if (use_tn24_tm128 && tm128_ok) { \
            LAUNCH_MMID16(128, 256, 4, 3, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
        } else if (use_tn24_tm128 && tm128_hybrid_ok) { \
            LAUNCH_MMID16(128, 256, 4, 3, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
            LAUNCH_MMID16(64,  128, 4, 3, false, true, true, false, IX, true, GTAIL, row_base_tail, DNT, TE, TC); \
        } else { \
            LAUNCH_MMID16(64,  128, 4, 3, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
        } \
    } while (0)

#define DISPATCH_MMID16_TN32_U(PR, GRID, DNT, TE, TC) \
    DISPATCH_MMID16_K64(128, 256, 4, 4, PR, true, false, GRID, 0, DNT, TE, TC)

#define DISPATCH_MMID16_TN16(PR, GRID, DNT, TE, TC) do { \
        if (tn16_use_nt128) { DISPATCH_MMID16_K64(64, 128, 4, 2, PR, false, false, GRID, 0, DNT, TE, TC); } \
        else                { DISPATCH_MMID16_K64(64, 64,  4, 4, PR, false, false, GRID, 0, DNT, TE, TC); } \
    } while (0)

#define DISPATCH_MMID16_TN16_IX(GRID, DNT, TE, TC) \
    DISPATCH_MMID16_K64(64, 128, 4, 2, false, false, true, GRID, 0, DNT, TE, TC)

#define DISPATCH_MMID16_TN16_SA(IX, GRID, DNT, TE, TC) \
    LAUNCH_MMID16(64, 128, 4, 2, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC)

#define DISPATCH_MMID16_TN16_TM128(IX, GRID, GTAIL, DNT, TE, TC) do { \
        if (tm128_ok) { \
            DISPATCH_MMID16_K64(128, 256, 4, 2, false, false, IX, GRID, 0, DNT, TE, TC); \
        } else { \
            DISPATCH_MMID16_K64(128, 256, 4, 2, false, false, IX, GRID, 0, DNT, TE, TC); \
            DISPATCH_MMID16_K64(64,  128, 4, 2, false, false, IX, GTAIL, row_base_tail, DNT, TE, TC); \
        } \
    } while (0)

#define DISPATCH_MMID16_TN16_TM128_SA(IX, GRID, GTAIL, DNT, TE, TC) do { \
        if (tm128_ok) { \
            LAUNCH_MMID16(128, 256, 4, 2, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
        } else { \
            LAUNCH_MMID16(128, 256, 4, 2, false, true, true, false, IX, true, GRID, 0, DNT, TE, TC); \
            LAUNCH_MMID16(64,  128, 4, 2, false, true, true, false, IX, true, GTAIL, row_base_tail, DNT, TE, TC); \
        } \
    } while (0)

    if (is_planar) {
#define LAUNCH_PMX4_GEMM(TMV, NT, RPT, NJ, FR, IX, SA, GRID, RBASE, DNT, TE, TC) \
        mmid16_mxfp4_gemm_p<NT, RPT, NJ, false, true, FR, TMV, false, IX, SA, true><<<GRID, NT, 0, stream>>>( \
            (const char *) src0->data, xh_ptr, xs_ptr, (IX) ? ids_src1 : nullptr, ids_dst, bounds, DNT, TE, TC, \
            (float *) dst->data, ne01, n_used, nkb64, src0->nb[1], src0->nb[2], sd1, sd2, inv_limit, limit, \
            use_persist, RBASE, (SA) ? act_out_xh : nullptr, (SA) ? act_out_xs : nullptr, \
            (SA) ? nkb_down : 0, (SA) ? skip_up_dst : false, (SA) ? false : coalesced_store_enabled)

#define DISPATCH_PMX4_FR(TMV, NT, RPT, NJ, IX, GRID, RBASE, DNT, TE, TC) do { \
            if (fuse_relu_sqr) { LAUNCH_PMX4_GEMM(TMV, NT, RPT, NJ, true,  IX, false, GRID, RBASE, DNT, TE, TC); } \
            else               { LAUNCH_PMX4_GEMM(TMV, NT, RPT, NJ, false, IX, false, GRID, RBASE, DNT, TE, TC); } \
        } while (0)

#define DISPATCH_PMX4_TN32(IX, GRID, DNT, TE, TC) do { \
            if (tm128_ok) { \
                DISPATCH_PMX4_FR(128, 256, 4, 4, IX, GRID, 0, DNT, TE, TC); \
            } else if (tm128_hybrid_ok) { \
                DISPATCH_PMX4_FR(128, 256, 4, 4, IX, GRID, 0, DNT, TE, TC); \
                DISPATCH_PMX4_FR(64,  128, 4, 4, IX, grid1_tail, row_base_tail, DNT, TE, TC); \
            } else { \
                DISPATCH_PMX4_FR(64,  128, 4, 4, IX, GRID, 0, DNT, TE, TC); \
            } \
        } while (0)

#define DISPATCH_PMX4_TN32_SA(IX, GRID, DNT, TE, TC) do { \
            if (tm128_ok) { \
                LAUNCH_PMX4_GEMM(128, 256, 4, 4, true, IX, true, GRID, 0, DNT, TE, TC); \
            } else if (tm128_hybrid_ok) { \
                LAUNCH_PMX4_GEMM(128, 256, 4, 4, true, IX, true, GRID, 0, DNT, TE, TC); \
                LAUNCH_PMX4_GEMM(64,  128, 4, 4, true, IX, true, grid1_tail, row_base_tail, DNT, TE, TC); \
            } else { \
                LAUNCH_PMX4_GEMM(64,  128, 4, 4, true, IX, true, GRID, 0, DNT, TE, TC); \
            } \
        } while (0)

#define DISPATCH_PMX4_TN48(IX, GRID, DNT, TE, TC) do { \
            if (tm128_tn48_enabled && tm128_ok) { \
                DISPATCH_PMX4_FR(128, 384, 4, 4, IX, GRID, 0, DNT, TE, TC); \
            } else if (tm128_tn48_enabled && tm128_hybrid_ok) { \
                DISPATCH_PMX4_FR(128, 384, 4, 4, IX, GRID, 0, DNT, TE, TC); \
                DISPATCH_PMX4_FR(64,  192, 4, 4, IX, grid1_tail, row_base_tail, DNT, TE, TC); \
            } else { \
                DISPATCH_PMX4_FR(64,  192, 4, 4, IX, GRID, 0, DNT, TE, TC); \
            } \
        } while (0)

#define DISPATCH_PMX4_TN24(IX, GRID, GTAIL, DNT, TE, TC) do { \
            if (use_tn24_tm128 && tm128_ok) { \
                DISPATCH_PMX4_FR(128, 256, 4, 3, IX, GRID, 0, DNT, TE, TC); \
            } else if (use_tn24_tm128 && tm128_hybrid_ok) { \
                DISPATCH_PMX4_FR(128, 256, 4, 3, IX, GRID, 0, DNT, TE, TC); \
                DISPATCH_PMX4_FR(64,  128, 4, 3, IX, GTAIL, row_base_tail, DNT, TE, TC); \
            } else { \
                DISPATCH_PMX4_FR(64,  128, 4, 3, IX, GRID, 0, DNT, TE, TC); \
            } \
        } while (0)

#define DISPATCH_PMX4_TN24_SA(IX, GRID, GTAIL, DNT, TE, TC) do { \
            if (use_tn24_tm128 && tm128_ok) { \
                LAUNCH_PMX4_GEMM(128, 256, 4, 3, true, IX, true, GRID, 0, DNT, TE, TC); \
            } else if (use_tn24_tm128 && tm128_hybrid_ok) { \
                LAUNCH_PMX4_GEMM(128, 256, 4, 3, true, IX, true, GRID, 0, DNT, TE, TC); \
                LAUNCH_PMX4_GEMM(64,  128, 4, 3, true, IX, true, GTAIL, row_base_tail, DNT, TE, TC); \
            } else { \
                LAUNCH_PMX4_GEMM(64,  128, 4, 3, true, IX, true, GRID, 0, DNT, TE, TC); \
            } \
        } while (0)

#define DISPATCH_PMX4_TN16(IX, GRID, DNT, TE, TC) \
        DISPATCH_PMX4_FR(64, 128, 4, 2, IX, GRID, 0, DNT, TE, TC)

#define DISPATCH_PMX4_TN16_SA(IX, GRID, DNT, TE, TC) \
        LAUNCH_PMX4_GEMM(64, 128, 4, 2, true, IX, true, GRID, 0, DNT, TE, TC)

#define DISPATCH_PMX4_TN16_TM128(IX, GRID, GTAIL, DNT, TE, TC) do { \
            if (tm128_ok) { \
                DISPATCH_PMX4_FR(128, 256, 4, 2, IX, GRID, 0, DNT, TE, TC); \
            } else { \
                DISPATCH_PMX4_FR(128, 256, 4, 2, IX, GRID, 0, DNT, TE, TC); \
                DISPATCH_PMX4_FR(64,  128, 4, 2, IX, GTAIL, row_base_tail, DNT, TE, TC); \
            } \
        } while (0)

#define DISPATCH_PMX4_TN16_TM128_SA(IX, GRID, GTAIL, DNT, TE, TC) do { \
            if (tm128_ok) { \
                LAUNCH_PMX4_GEMM(128, 256, 4, 2, true, IX, true, GRID, 0, DNT, TE, TC); \
            } else { \
                LAUNCH_PMX4_GEMM(128, 256, 4, 2, true, IX, true, GRID, 0, DNT, TE, TC); \
                LAUNCH_PMX4_GEMM(64,  128, 4, 2, true, IX, true, GTAIL, row_base_tail, DNT, TE, TC); \
            } \
        } while (0)

        if (tile_mode == 16) {
            if (store_act) {
                if (use_unique_act) { DISPATCH_PMX4_TN16_SA(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
                else                { DISPATCH_PMX4_TN16_SA(false, grid1, d_n_tiles, tile_expert, tile_col0); }
            } else if (use_unique_act) { DISPATCH_PMX4_TN16(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
            else                       { DISPATCH_PMX4_TN16(false, grid1, d_n_tiles, tile_expert, tile_col0); }
        } else if (tile_mode == 32) {
            if (store_act) {
                if (use_unique_act) { DISPATCH_PMX4_TN32_SA(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
                else                { DISPATCH_PMX4_TN32_SA(false, grid1, d_n_tiles, tile_expert, tile_col0); }
            } else if (use_unique_act) { DISPATCH_PMX4_TN32(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
            else                       { DISPATCH_PMX4_TN32(false, grid1, d_n_tiles, tile_expert, tile_col0); }
        } else if (tile_mode == 148) {
            const dim3 grid2 = make_grid(t_max2, row_tiles);
            if (use_unique_act) {
                if (n_assign >= 17) {
                    DISPATCH_PMX4_TN48(true, grid1, d_n_tiles + 0, tile_expert, tile_col0);
                }
                DISPATCH_PMX4_TN16(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
            } else {
                if (n_assign >= 17) {
                    DISPATCH_PMX4_TN48(false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
                }
                DISPATCH_PMX4_TN16(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
            }
        } else if (tile_mode == 1324) {
            const bool use_tn24_tm128 = tn24_tm128_enabled && (tm128_ok || tm128_hybrid_ok);
            const int  m_tiles2       = use_tn24_tm128 ? (tm128_ok ? row_tiles128 : row_tiles_head) : row_tiles;
            const dim3 grid2          = make_grid(t_max2, m_tiles2);
            const dim3 grid2_tail     = make_grid(t_max2, 1);
            const bool use_tn16_tm128 = tn16_tm128_enabled && (tm128_ok || tm128_hybrid_ok);
            const int  m_tiles3       = use_tn16_tm128 ? (tm128_ok ? row_tiles128 : row_tiles_head) : row_tiles;
            const dim3 grid3          = make_grid(t_max3, m_tiles3);
            const dim3 grid3_tail     = make_grid(t_max3, 1);
            if (store_act) {
                if (use_unique_act) {
                    if (n_assign >= 25) { DISPATCH_PMX4_TN32_SA(true, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                    if (n_assign >= 17) { DISPATCH_PMX4_TN24_SA(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                    if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128_SA(true, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03); }
                    else                { DISPATCH_PMX4_TN16_SA(true, grid3, d_n_tiles + 2, tile_expert3, tile_col03); }
                } else {
                    if (n_assign >= 25) { DISPATCH_PMX4_TN32_SA(false, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                    if (n_assign >= 17) { DISPATCH_PMX4_TN24_SA(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                    if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128_SA(false, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03); }
                    else                { DISPATCH_PMX4_TN16_SA(false, grid3, d_n_tiles + 2, tile_expert3, tile_col03); }
                }
            } else if (use_unique_act) {
                if (n_assign >= 25) { DISPATCH_PMX4_TN32(true, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                if (n_assign >= 17) { DISPATCH_PMX4_TN24(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128(true, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03); }
                else                { DISPATCH_PMX4_TN16(true, grid3, d_n_tiles + 2, tile_expert3, tile_col03); }
            } else {
                if (n_assign >= 25) { DISPATCH_PMX4_TN32(false, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                if (n_assign >= 17) { DISPATCH_PMX4_TN24(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128(false, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03); }
                else                { DISPATCH_PMX4_TN16(false, grid3, d_n_tiles + 2, tile_expert3, tile_col03); }
            }
        } else {
            const bool use_tn16_tm128 = tn16_tm128_enabled && (tm128_ok || tm128_hybrid_ok);
            const int  m_tiles2       = use_tn16_tm128 ? (tm128_ok ? row_tiles128 : row_tiles_head) : row_tiles;
            const dim3 grid2          = make_grid(t_max2, m_tiles2);
            const dim3 grid2_tail     = make_grid(t_max2, 1);
            const dim3 grid3_sm       = pmx4_small_m ? make_grid(t_max3, row_tiles) : dim3(1, 1, 1);

#define LAUNCH_PMX4_SMALLM(FR, IX, SA) \
            pmx4_prefill_small_m_kernel<FR, IX, SA><<<grid3_sm, 128, 0, stream>>>( \
                (const char *) src0->data, xh_ptr, xs_ptr, (IX) ? ids_src1 : nullptr, ids_dst, bounds, \
                d_n_tiles + 2, tile_expert3, tile_col03, (float *) dst->data, \
                ne01, n_used, nkb64, src0->nb[2], sd1, sd2, inv_limit, limit, use_persist, \
                (SA) ? act_out_xh : nullptr, (SA) ? act_out_xs : nullptr, \
                (SA) ? nkb_down : 0, (SA) ? skip_up_dst : false)

            if (store_act) {
                if (use_unique_act) {
                    if (n_assign >= 17) { DISPATCH_PMX4_TN32_SA(true, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                    if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128_SA(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                    else                { DISPATCH_PMX4_TN16_SA(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02); }
                    if (pmx4_small_m)   { LAUNCH_PMX4_SMALLM(true, true, true); }
                } else {
                    if (n_assign >= 17) { DISPATCH_PMX4_TN32_SA(false, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                    if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128_SA(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                    else                { DISPATCH_PMX4_TN16_SA(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02); }
                    if (pmx4_small_m)   { LAUNCH_PMX4_SMALLM(true, false, true); }
                }
            } else if (use_unique_act) {
                if (n_assign >= 17) { DISPATCH_PMX4_TN32(true, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                else                { DISPATCH_PMX4_TN16(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02); }
                if (pmx4_small_m) {
                    if (fuse_relu_sqr) { LAUNCH_PMX4_SMALLM(true,  true, false); }
                    else               { LAUNCH_PMX4_SMALLM(false, true, false); }
                }
            } else {
                if (n_assign >= 17) { DISPATCH_PMX4_TN32(false, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
                if (use_tn16_tm128) { DISPATCH_PMX4_TN16_TM128(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02); }
                else                { DISPATCH_PMX4_TN16(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02); }
                if (pmx4_small_m) {
                    if (fuse_relu_sqr) { LAUNCH_PMX4_SMALLM(true,  false, false); }
                    else               { LAUNCH_PMX4_SMALLM(false, false, false); }
                }
            }
#undef LAUNCH_PMX4_SMALLM
        }

#undef DISPATCH_PMX4_TN16_TM128_SA
#undef DISPATCH_PMX4_TN16_TM128
#undef DISPATCH_PMX4_TN16_SA
#undef DISPATCH_PMX4_TN16
#undef DISPATCH_PMX4_TN24_SA
#undef DISPATCH_PMX4_TN24
#undef DISPATCH_PMX4_TN48
#undef DISPATCH_PMX4_TN32_SA
#undef DISPATCH_PMX4_TN32
#undef DISPATCH_PMX4_FR
#undef LAUNCH_PMX4_GEMM
    } else if (tile_mode == 16) {
        if (store_act) {
            if (use_unique_act) { DISPATCH_MMID16_TN16_SA(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
            else                { DISPATCH_MMID16_TN16_SA(false, grid1, d_n_tiles, tile_expert, tile_col0); }
        } else if (use_prmt)       { DISPATCH_MMID16_TN16(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
        else if (use_unique_act)   { DISPATCH_MMID16_TN16_IX(    grid1, d_n_tiles, tile_expert, tile_col0); }
        else                       { DISPATCH_MMID16_TN16(false, grid1, d_n_tiles, tile_expert, tile_col0); }
    } else if (tile_mode == 24) {
        if (use_prmt) { DISPATCH_MMID16_K64(64, 128, 4, 3, true,  false, false, grid1, 0, d_n_tiles, tile_expert, tile_col0); }
        else          { DISPATCH_MMID16_K64(64, 128, 4, 3, false, false, false, grid1, 0, d_n_tiles, tile_expert, tile_col0); }
    } else if (tile_mode == 32) {
        if (store_act) {
            if (use_unique_act) { DISPATCH_MMID16_TN32_SA(true,  grid1, d_n_tiles, tile_expert, tile_col0); }
            else                { DISPATCH_MMID16_TN32_SA(false, grid1, d_n_tiles, tile_expert, tile_col0); }
        } else if (use_prmt)       { DISPATCH_MMID16_TN32(true,  false, grid1, d_n_tiles, tile_expert, tile_col0); }
        else if (use_unique_act)   { DISPATCH_MMID16_TN32(false, true,  grid1, d_n_tiles, tile_expert, tile_col0); }
        else                       { DISPATCH_MMID16_TN32(false, false, grid1, d_n_tiles, tile_expert, tile_col0); }
    } else if (tile_mode == 124) {
        const dim3 grid2 = make_grid(t_max2, row_tiles);
        if (use_prmt) {
            if (n_assign >= 17) {
                DISPATCH_MMID16_K64(64, 128, 4, 3, true, false, false, grid1, 0, d_n_tiles + 0, tile_expert, tile_col0);
            }
            DISPATCH_MMID16_TN16(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
        } else {
            if (n_assign >= 17) {
                DISPATCH_MMID16_K64(64, 128, 4, 3, false, false, false, grid1, 0, d_n_tiles + 0, tile_expert, tile_col0);
            }
            DISPATCH_MMID16_TN16(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
        }
    } else if (tile_mode == 148) {
        const dim3 grid2 = make_grid(t_max2, row_tiles);
        if (use_prmt) {
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN48(true, false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            DISPATCH_MMID16_TN16(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
        } else if (use_unique_act) {
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN48(false, true, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            DISPATCH_MMID16_TN16_IX(grid2, d_n_tiles + 1, tile_expert2, tile_col02);
        } else {
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN48(false, false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            DISPATCH_MMID16_TN16(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
        }
    } else if (tile_mode == 1324) {
        const bool use_tn24_tm128 = tn24_tm128_enabled && (tm128_ok || tm128_hybrid_ok);
        const int  m_tiles2       = use_tn24_tm128
            ? (tm128_ok ? row_tiles128 : row_tiles_head)
            : row_tiles;
        const dim3 grid2          = make_grid(t_max2, m_tiles2);
        const dim3 grid2_tail     = make_grid(t_max2, 1);
        const bool use_tn16_tm128 = tn16_tm128_enabled && tn16_use_nt128 && !use_prmt && (tm128_ok || tm128_hybrid_ok);
        const int  m_tiles3       = use_tn16_tm128
            ? (tm128_ok ? row_tiles128 : row_tiles_head)
            : row_tiles;
        const dim3 grid3          = make_grid(t_max3, m_tiles3);
        const dim3 grid3_tail     = make_grid(t_max3, 1);
        if (store_act) {
            if (use_unique_act) {
                if (n_assign >= 25) {
                    DISPATCH_MMID16_TN32_SA(true, grid1, d_n_tiles + 0, tile_expert, tile_col0);
                }
                if (n_assign >= 17) {
                    DISPATCH_MMID16_TN24_SA(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
                }
                if (use_tn16_tm128) {
                    DISPATCH_MMID16_TN16_TM128_SA(true, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03);
                } else {
                    DISPATCH_MMID16_TN16_SA(true, grid3, d_n_tiles + 2, tile_expert3, tile_col03);
                }
            } else {
                if (n_assign >= 25) {
                    DISPATCH_MMID16_TN32_SA(false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
                }
                if (n_assign >= 17) {
                    DISPATCH_MMID16_TN24_SA(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
                }
                if (use_tn16_tm128) {
                    DISPATCH_MMID16_TN16_TM128_SA(false, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03);
                } else {
                    DISPATCH_MMID16_TN16_SA(false, grid3, d_n_tiles + 2, tile_expert3, tile_col03);
                }
            }
        } else if (use_prmt) {
            if (n_assign >= 25) {
                DISPATCH_MMID16_TN32(true, false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN24(true, false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
            }
            DISPATCH_MMID16_TN16(true, grid3, d_n_tiles + 2, tile_expert3, tile_col03);
        } else if (use_unique_act) {
            if (n_assign >= 25) {
                DISPATCH_MMID16_TN32(false, true, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN24(false, true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
            }
            if (use_tn16_tm128) {
                DISPATCH_MMID16_TN16_TM128(true, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03);
            } else {
                DISPATCH_MMID16_TN16_IX(grid3, d_n_tiles + 2, tile_expert3, tile_col03);
            }
        } else {
            if (n_assign >= 25) {
                DISPATCH_MMID16_TN32(false, false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN24(false, false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
            }
            if (use_tn16_tm128) {
                DISPATCH_MMID16_TN16_TM128(false, grid3, grid3_tail, d_n_tiles + 2, tile_expert3, tile_col03);
            } else {
                DISPATCH_MMID16_TN16(false, grid3, d_n_tiles + 2, tile_expert3, tile_col03);
            }
        }
    } else if (unified_ok) {
        if (use_prmt) { DISPATCH_MMID16_TN32_U(true,  grid1, d_n_tiles + 0, tile_expert, tile_col0); }
        else          { DISPATCH_MMID16_TN32_U(false, grid1, d_n_tiles + 0, tile_expert, tile_col0); }
    } else {
        const bool use_tn16_tm128 = tn16_tm128_enabled && tn16_use_nt128 && !use_prmt && (tm128_ok || tm128_hybrid_ok);
        const int  m_tiles2       = use_tn16_tm128
            ? (tm128_ok ? row_tiles128 : row_tiles_head)
            : row_tiles;
        const dim3 grid2      = make_grid(t_max2, m_tiles2);
        const dim3 grid2_tail = make_grid(t_max2, 1);
        if (store_act) {
            if (use_unique_act) {
                if (n_assign >= 17) {
                    DISPATCH_MMID16_TN32_SA(true, grid1, d_n_tiles + 0, tile_expert, tile_col0);
                }
                if (use_tn16_tm128) {
                    DISPATCH_MMID16_TN16_TM128_SA(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
                } else {
                    DISPATCH_MMID16_TN16_SA(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
                }
            } else {
                if (n_assign >= 17) {
                    DISPATCH_MMID16_TN32_SA(false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
                }
                if (use_tn16_tm128) {
                    DISPATCH_MMID16_TN16_TM128_SA(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
                } else {
                    DISPATCH_MMID16_TN16_SA(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
                }
            }
        } else if (use_prmt) {
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN32(true, false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            DISPATCH_MMID16_TN16(true, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
        } else if (use_unique_act) {
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN32(false, true, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            if (use_tn16_tm128) {
                DISPATCH_MMID16_TN16_TM128(true, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
            } else {
                DISPATCH_MMID16_TN16_IX(grid2, d_n_tiles + 1, tile_expert2, tile_col02);
            }
        } else {
            if (n_assign >= 17) {
                DISPATCH_MMID16_TN32(false, false, grid1, d_n_tiles + 0, tile_expert, tile_col0);
            }
            if (use_tn16_tm128) {
                DISPATCH_MMID16_TN16_TM128(false, grid2, grid2_tail, d_n_tiles + 1, tile_expert2, tile_col02);
            } else {
                DISPATCH_MMID16_TN16(false, grid2, d_n_tiles + 1, tile_expert2, tile_col02);
            }
        }
    }

#undef DISPATCH_MMID16_TN16_TM128_SA
#undef DISPATCH_MMID16_TN16_TM128
#undef DISPATCH_MMID16_TN16_SA
#undef DISPATCH_MMID16_TN16_IX
#undef DISPATCH_MMID16_TN16
#undef DISPATCH_MMID16_TN32_U
#undef DISPATCH_MMID16_TN24_SA
#undef DISPATCH_MMID16_TN24
#undef DISPATCH_MMID16_TN48
#undef DISPATCH_MMID16_TN32_SA
#undef DISPATCH_MMID16_TN32
#undef DISPATCH_MMID16_K64
#undef DISPATCH_MMID16_FR
#undef LAUNCH_MMID16
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mmid_mxfp4_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(src0 != nullptr && src1 != nullptr && ids != nullptr && dst != nullptr);
    GGML_ASSERT(src0->data != nullptr && src1->data != nullptr && ids->data != nullptr && dst->data != nullptr);
    GGML_ASSERT(ggml_cuda_mmid_mxfp4_sm60_supported(src0, src1, ids, dst));

    if (ggml_cuda_pmx4_is_planar(src0)) {
        if (dst->ne[2] <= MMID_MXFP4_VEC_MAX_T) {
            launch_pmx4_decode(ctx, src0, src1, ids, dst);
        } else if ((src0->ne[0] % 64) != 0) {
            launch_pmx4_decode_sliced(ctx, src0, src1, ids, dst);
        } else {
            launch_mmid16_mxfp4_gemm(ctx, src0, src1, ids, dst, /*use_prmt=*/ false);
        }
        return;
    }

    static const bool use_prmt = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_PRMT", false);
    if (dst->ne[2] <= MMID_MXFP4_VEC_MAX_T) {
        launch_mmvq_mxfp4_sm60(ctx, src0, src1, ids, dst, use_prmt);
    } else {
        launch_mmid16_mxfp4_gemm(ctx, src0, src1, ids, dst, use_prmt);
    }
}

bool ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(
        const ggml_tensor * mm,
        const ggml_tensor * out,
        const ggml_tensor * scale_in,
        const ggml_tensor * scale_out) {
    static const bool enabled = mxfp4_env_enabled("GGML_CUDA_MMID16_RELU_SQR", true);
    if (!enabled) {
        return false;
    }
    if (mm == nullptr || out == nullptr || mm->op != GGML_OP_MUL_MAT_ID || out->op != GGML_OP_SQR) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    if (mm->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(mm, out) || !ggml_are_same_stride(mm, out)) {
        return false;
    }
    if ((scale_in == nullptr) != (scale_out == nullptr)) {
        return false;
    }
    if (scale_in != nullptr) {
        if (scale_in->op != GGML_OP_SCALE || scale_out->op != GGML_OP_SCALE ||
                scale_in->type != GGML_TYPE_F32 || scale_out->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(mm, scale_in) || !ggml_are_same_shape(mm, scale_out)) {
            return false;
        }
        const float inv_limit = ggml_get_op_params_f32(scale_in, 0);
        const float bias_in   = ggml_get_op_params_f32(scale_in, 1);
        const float limit     = ggml_get_op_params_f32(scale_out, 0);
        const float bias_out  = ggml_get_op_params_f32(scale_out, 1);
        if (!(inv_limit > 0.0f) || !(limit > 0.0f) ||
                !std::isfinite(inv_limit) || !std::isfinite(limit) ||
                bias_in != 0.0f || bias_out != 0.0f) {
            return false;
        }
    }
    if (out->data != nullptr) {
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
            if (a == nullptr || a->data == nullptr || b == nullptr || b->data == nullptr) {
                return false;
            }
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
            const uintptr_t a1 = a0 + ggml_nbytes(a);
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
            const uintptr_t b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (overlaps(out, mm->src[0]) || overlaps(out, mm->src[1]) || overlaps(out, mm->src[2])) {
            return false;
        }
    }
    return ggml_cuda_mmid_mxfp4_sm60_supported(mm->src[0], mm->src[1], mm->src[2], out);
}

void ggml_cuda_mmid_mxfp4_sm60_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm,
        ggml_tensor * out,
        const ggml_tensor * scale_in,
        const ggml_tensor * scale_out) {
    GGML_ASSERT(ggml_cuda_mmid_mxfp4_sm60_should_fuse_relu_sqr(mm, out, scale_in, scale_out));
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    GGML_ASSERT(src0->data != nullptr && src1->data != nullptr && ids->data != nullptr && out->data != nullptr);

    const float inv_limit = scale_in  != nullptr ? ggml_get_op_params_f32(scale_in,  0) : 0.0f;
    const float limit     = scale_out != nullptr ? ggml_get_op_params_f32(scale_out, 0) : 0.0f;

    if (ggml_cuda_pmx4_is_planar(src0)) {
        if (out->ne[2] <= MMID_MXFP4_VEC_MAX_T) {
            launch_pmx4_decode(ctx, src0, src1, ids, out, /*fuse_relu_sqr=*/ true, inv_limit, limit);
        } else if ((src0->ne[0] % 64) != 0) {
            launch_pmx4_decode_sliced(ctx, src0, src1, ids, out, /*fuse_relu_sqr=*/ true, inv_limit, limit);
        } else {
            launch_mmid16_mxfp4_gemm(ctx, src0, src1, ids, out, /*use_prmt=*/ false, /*fuse_relu_sqr=*/ true, inv_limit, limit);
        }
        return;
    }

    static const bool use_prmt = mxfp4_env_enabled("GGML_CUDA_MMID_MXFP4_PRMT", false);
    if (out->ne[2] <= MMID_MXFP4_VEC_MAX_T) {
        launch_mmvq_mxfp4_sm60(ctx, src0, src1, ids, out, use_prmt, /*fuse_relu_sqr=*/ true, inv_limit, limit);
    } else {
        launch_mmid16_mxfp4_gemm(ctx, src0, src1, ids, out, use_prmt, /*fuse_relu_sqr=*/ true, inv_limit, limit);
    }
}

bool ggml_cuda_mul_mat_id_mxfp4_weighted_red_supported(
        const ggml_tensor * down_node,
        const ggml_tensor * probs_node,
        const ggml_tensor * dst_node,
        const int cc) {
    static const bool fuse_wred  = mxfp4_env_enabled("GGML_CUDA_PMX4_FUSE_WRED", true);
    static const bool debug_pmx4 = mxfp4_env_enabled("GGML_CUDA_PMX4_DEBUG", false);
    static std::atomic<int> wred_reject_logged { 0 };
    static std::atomic<int> wred_hit_logged    { 0 };

    if (!fuse_wred) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (down_node == nullptr || probs_node == nullptr || dst_node == nullptr) {
        return false;
    }
    if (down_node->op != GGML_OP_MUL_MAT_ID || down_node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src0 = down_node->src[0];
    const ggml_tensor * src1 = down_node->src[1];
    const ggml_tensor * ids  = down_node->src[2];
    if (src0 == nullptr || src0->type != GGML_TYPE_MXFP4) {
        return false;
    }
    // Skip prefill silently so GGML_CUDA_PMX4_DEBUG only reports decode-time (T <= 8) rejects.
    if (ids != nullptr && ids->ne[1] > MMID_MXFP4_VEC_MAX_T) {
        return false;
    }

    auto reject = [&](const char * reason) -> bool {
        if (debug_pmx4 && wred_reject_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            fprintf(stderr,
                "pmx4-debug: wred_reject reason=%s down=%s[%lld,%lld,%lld,%lld] "
                "src0[%lld,%lld,%lld] ids[%lld,%lld] "
                "probs=%s[%lld,%lld,%lld,%lld] nb=(%zu,%zu,%zu) "
                "dst=%s[%lld,%lld,%lld,%lld] nb=(%zu,%zu,%zu) "
                "ptrs(src1=%p,ids=%p,probs=%p,dst=%p)\n",
                reason,
                down_node->name, (long long) down_node->ne[0], (long long) down_node->ne[1],
                (long long) down_node->ne[2], (long long) down_node->ne[3],
                (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
                ids ? (long long) ids->ne[0] : -1LL, ids ? (long long) ids->ne[1] : -1LL,
                probs_node->name, (long long) probs_node->ne[0], (long long) probs_node->ne[1],
                (long long) probs_node->ne[2], (long long) probs_node->ne[3],
                probs_node->nb[0], probs_node->nb[1], probs_node->nb[2],
                dst_node->name, (long long) dst_node->ne[0], (long long) dst_node->ne[1],
                (long long) dst_node->ne[2], (long long) dst_node->ne[3],
                dst_node->nb[0], dst_node->nb[1], dst_node->nb[2],
                src1 ? src1->data : nullptr, ids ? ids->data : nullptr,
                probs_node->data, dst_node->data);
        }
        return false;
    };

    if (!ggml_cuda_pmx4_is_planar(src0)) {
        return reject("not_planar");
    }
    if (ggml_get_src_scale(down_node, 0) != nullptr) {
        return reject("src_scale");
    }
    if (src1 == nullptr || ids == nullptr) {
        return reject("null_src");
    }
    if (src1->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || probs_node->type != GGML_TYPE_F32 ||
            dst_node->type != GGML_TYPE_F32) {
        return reject("types");
    }
    const int64_t ne00     = src0->ne[0];
    const int64_t ne01     = src0->ne[1];
    const int64_t ne02     = src0->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if (ne00 <= 0 || (ne00 % QK_MXFP4) != 0 || src1->ne[0] != ne00) {
        return reject("ne00");
    }
    if (ne01 <= 0 || down_node->ne[0] != ne01) {
        return reject("ne01");
    }
    if (ne02 <= 0 || ne02 > MMID_MXFP4_MAX_EXP) {
        return reject("ne02");
    }
    if (n_used <= 0 || n_used > MMID_MXFP4_MAX_USED ||
            n_tokens <= 0 || n_tokens > MMID_MXFP4_VEC_MAX_T) {
        return reject("n_used_or_tokens");
    }
    if (src1->ne[2] != n_tokens || down_node->ne[2] != n_tokens || down_node->ne[1] != n_used) {
        return reject("shape_match");
    }
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) {
        return reject("src1_ne1");
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || down_node->ne[3] != 1 ||
            ids->ne[2] != 1 || ids->ne[3] != 1) {
        return reject("ne3");
    }
    const size_t min_nb01 = (size_t) (ne00 / QK_MXFP4) * sizeof(block_mxfp4);
    if (src0->nb[0] != sizeof(block_mxfp4) || src0->nb[1] != min_nb01 ||
            src0->nb[2] != (size_t) ne01 * min_nb01 || (src0->nb[2] % 16) != 0 ||
            (reinterpret_cast<uintptr_t>(src0->data) % 16) != 0) {
        return reject("src0_layout");
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
            (src1->nb[2] % sizeof(float)) != 0 || (reinterpret_cast<uintptr_t>(src1->data) % 4) != 0) {
        return reject("src1_layout");
    }
    if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            (reinterpret_cast<uintptr_t>(ids->data) % 4) != 0) {
        return reject("ids_layout");
    }
    int64_t p_s_slot = 0, p_s_tok = 0;
    if (!pmx4_extract_probs_strides(probs_node, n_used, n_tokens, p_s_slot, p_s_tok)) {
        return reject("probs_strides");
    }
    int64_t dst_stride = 0;
    size_t  dst_stride_bytes = 0;
    if (!pmx4_extract_wred_dst_stride(dst_node, ne01, n_tokens, dst_stride, dst_stride_bytes)) {
        return reject("dst_stride");
    }
    if (dst_node->data != nullptr) {
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
            if (a == nullptr || a->data == nullptr || b == nullptr || b->data == nullptr) {
                return false;
            }
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
            const uintptr_t a1 = a0 + ggml_nbytes(a);
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
            const uintptr_t b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (overlaps(dst_node, src0))       { return reject("overlap_src0"); }
        if (overlaps(dst_node, src1))       { return reject("overlap_src1"); }
        if (overlaps(dst_node, ids))        { return reject("overlap_ids"); }
        if (overlaps(dst_node, probs_node)) { return reject("overlap_probs"); }
    }
    if (debug_pmx4 && wred_hit_logged.fetch_add(1, std::memory_order_relaxed) < 2) {
        fprintf(stderr,
            "pmx4-debug: wred_hit down=%s[%lld,%lld,%lld] src0[%lld,%lld,%lld] dst=%s[%lld,%lld]\n",
            down_node->name, (long long) down_node->ne[0], (long long) down_node->ne[1], (long long) down_node->ne[2],
            (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
            dst_node->name, (long long) dst_node->ne[0], (long long) dst_node->ne[1]);
    }
    return true;
}

void ggml_cuda_mul_mat_id_mxfp4_weighted_red(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_node,
        const ggml_tensor * probs_node,
        ggml_tensor * dst_node) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    GGML_ASSERT(ggml_cuda_mul_mat_id_mxfp4_weighted_red_supported(down_node, probs_node, dst_node, cc));
    const ggml_tensor * src0 = down_node->src[0];
    const ggml_tensor * src1 = down_node->src[1];
    const ggml_tensor * ids  = down_node->src[2];
    GGML_ASSERT(src0->data != nullptr && src1->data != nullptr && ids->data != nullptr &&
                probs_node->data != nullptr && dst_node->data != nullptr);

    launch_pmx4_decode(ctx, src0, src1, ids, dst_node, /*fuse_relu_sqr=*/ false, 0.0f, 0.0f, probs_node);
}
