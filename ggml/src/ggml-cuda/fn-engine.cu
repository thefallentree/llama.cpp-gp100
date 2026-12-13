#include "fn-engine.cuh"
#include "convert.cuh"
#include "fattn-sel.cuh"
#ifndef FN_STANDALONE
#include "binbcast.cuh"
#include "moe-weighted-reduction.cuh"
#endif

#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

#define FN_QK 32 // weights per Q8_0 block

// Geometry by row width (TPR = columns/16): rows of up to 2560 columns in blocks of 160 threads, several rows per
// block when they are narrower; 3072 and 6144 columns in blocks of 192 and 384 threads. Rows of 10240 and 5120
// columns are read as four or two parts of 2560 (S = 4 / 2, see fn_dense_p8).
// R rows per tile: 8, or 4 where 8 rows of T tokens exceed the registers, the 48 KB of shared memory of a block or
// the R*T/2 gathering threads a row has. BPS: blocks per SM; minBlocksPerMultiprocessor caps the registers so that
// nsm*BPS blocks are resident together, and is chosen so that no instantiation spills under that cap
// (cuobjdump --dump-resource-usage). A tight cap without a spill still costs: T = 3 in 64 registers (BPS 6) was
// 11-19% slower than in 96 (BPS 4).
//                     T  R20 B20 R40 B40 R160 B160 R192 B192 R384 B384 R16 B16 R32 B32 R128 B128
#define FN_DENSE_TABLE(X)                                                                           \
                    X(1,  8,  7,  8,  7,  8,   8,   8,   6,   8,   3,  8,  8,  8,  8,  8,  10)      \
                    X(2,  8,  6,  8,  6,  8,   6,   8,   5,   8,   2,  8,  7,  8,  7,  8,   7)      \
                    X(3,  8,  5,  8,  5,  8,   4,   8,   4,   8,   2,  8,  6,  8,  6,  8,   5)      \
                    X(4,  8,  4,  8,  4,  8,   4,   8,   3,   8,   2,  8,  5,  8,  5,  8,   5)      \
                    X(5,  8,  4,  8,  4,  8,   4,   8,   3,   8,   1,  4,  5,  8,  5,  8,   4)      \
                    X(6,  4,  4,  8,  3,  8,   3,   8,   2,   4,   1,  4,  4,  8,  4,  8,   4)      \
                    X(7,  4,  3,  4,  3,  4,   3,   4,   2,   4,   1,  4,  4,  4,  4,  4,   4)      \
                    X(8,  4,  3,  4,  3,  4,   3,   4,   2,   4,   1,  4,  4,  4,  4,  4,   4)

// the same for the P4 mat-vec (half the bytes per row: fewer registers for the rows in flight, and it is bound by its
// instructions rather than by the bytes at T >= 2, so its occupancy pays more). Measured on a P100, see the P4
// notes of fn_dense_p8 (FN_DENSE_TABLE_P4 may be given to the standalone bench with -D).
#ifndef FN_DENSE_TABLE_P4
#define FN_DENSE_TABLE_P4(X)                                                                        \
                    X(1,  8,  7,  8,  7,  8,   8,   8,   6,   8,   3,  8,  8,  8,  8,  8,  10)      \
                    X(2,  8,  6,  8,  6,  8,   6,   8,   5,   8,   2,  8,  7,  8,  7,  8,   7)      \
                    X(3,  8,  5,  8,  5,  8,   4,  8,   4,   8,   2,  8,  6,  8,  6,  8,   5)      \
                    X(4,  8,  4,  8,  4,  8,   4,  8,   3,   8,   2,  8,  5,  8,  5,  8,   5)      \
                    X(5,  8,  4,  8,  4,  8,   4,  8,   3,   8,   1,  4,  5,  8,  5,  8,   4)      \
                    X(6,  4,  4,  8,  3,  8,   3,  8,   2,   4,   1,  4,  4,  8,  4,  8,   4)      \
                    X(7,  4,  3,  4,  3,  4,   3,   4,   2,   4,   1,  4,  4,  4,  4,  4,   4)      \
                    X(8,  4,  3,  4,  3,  4,   3,   4,   2,   4,   1,  4,  4,  4,  4,  4,   4)
#endif

struct fn_dense_geom {
    int tpr; // threads per row (of a part)
    int s;   // parts of a row
    int g;   // row groups of a block
    int r;   // rows per group and tile
    int bps;
};

static bool fn_dense_t78_smem_enabled() {
    static const bool on = getenv("GGML_CUDA_FN_DENSE_T78_SMEM") != nullptr && atoi(getenv("GGML_CUDA_FN_DENSE_T78_SMEM")) != 0;
    return on;
}

// the row widths the mat-vec is instantiated for; r and bps by the token count and the code width
static bool fn_dense_geometry(const int64_t cols, fn_dense_geom * gm = nullptr, const int nt = 1, const bool q4 = false) {
    const int s   = (cols/16 == 640 || cols/16 == 512) ? 4 : (cols/16 == 320 || cols/16 == 256) ? 2 : 1; // rows of 10240/8192 or 5120/4096 columns: parts of 2560/2048
    const int tpr = (int) (cols/(16*s));
    if (cols % (16*s) != 0 ||
        (tpr != 16 && tpr != 20 && tpr != 32 && tpr != 40 && tpr != 128 && tpr != 160 && tpr != 192 && tpr != 384)) {
        return false;
    }
    if (gm != nullptr) {
        gm->tpr = tpr;
        gm->s   = s;
        gm->g   = (tpr == 16 || tpr == 20) ? 8 : (tpr == 32 || tpr == 40) ? 4 : 1;
#define FN_ROW(N, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128)                 \
            case N:                                                                                                   \
                gm->r   = tpr == 16 ? R16 : tpr == 20 ? R20 : tpr == 32 ? R32 : tpr == 40 ? R40 :                     \
                          tpr == 128 ? R128 : tpr == 160 ? R160 : tpr == 192 ? R192 : R384;                           \
                gm->bps = tpr == 16 ? B16 : tpr == 20 ? B20 : tpr == 32 ? B32 : tpr == 40 ? B40 :                     \
                          tpr == 128 ? B128 : tpr == 160 ? B160 : tpr == 192 ? B192 : B384;                           \
                break;
        if (q4) {
            switch (nt) {
                FN_DENSE_TABLE_P4(FN_ROW)
                default:
                    return false;
            }
        } else {
            switch (nt) {
                FN_DENSE_TABLE(FN_ROW)
                default:
                    return false;
            }
            if (tpr == 128 && (nt == 7 || nt == 8) && fn_dense_t78_smem_enabled()) {
                gm->r   = 8;
                gm->bps = 4;
            }
        }
#undef FN_ROW
    }
    return true;
}

// the largest tile of a row width: the rows of a matrix must be a multiple of it
static int fn_dense_tile_rows(const int64_t cols) {
    return (cols == 256 || cols == 320) ? 64 : (cols == 512 || cols == 640) ? 32 : 8;
}


#ifndef FN_STANDALONE

static bool fn_debug();

// ---------------------------------------------------------------------------------------------------------------
// planar weights: the registry

struct fn_plane_entry {
    ggml_cuda_fn_plane plane;
    int                device;
};

static std::mutex                                        g_fn_mutex;
static std::unordered_map<const void *, fn_plane_entry> g_fn_planes;
static std::atomic<int>                                  g_fn_n_planes { 0 };

// A small F32 matrix (the router of a MoE layer) gets planar Q8 copies of its own, by the data of the tensor: codes,
// then the scale plane. Its mat-vec then is two segments of the launch that reads the same vector: the copy and the
// copy of what the first one left out (with 8 bits alone the routing changed enough to cost 0.0009 of KLD).
struct fn_copy_entry {
    char *  w         = nullptr;
    float * rowscale  = nullptr;
    char *  w2        = nullptr;
    float * rowscale2 = nullptr;
    int     device    = 0;
};
static std::unordered_map<const void *, fn_copy_entry> g_fn_copies;
static std::atomic<int>                                 g_fn_n_copies { 0 };

// The copies of a device are carved from a few large allocations: a device allocation of their own size (1.4 MB)
// took 2 MB each. They are freed when the device has no copy left.
#define FN_COPY_CHUNK ((size_t) 32 << 20)
struct fn_copy_arena {
    std::vector<char *> chunks;
    size_t              used = FN_COPY_CHUNK; // of the last chunk
};
static fn_copy_arena g_fn_copy_arena[GGML_CUDA_MAX_DEVICES];

// under g_fn_mutex; null if the device has no memory left
static char * fn_copy_alloc(const int device, size_t size) {
    fn_copy_arena & a = g_fn_copy_arena[device];
    size = (size + 255) & ~(size_t) 255;
    GGML_ASSERT(size <= FN_COPY_CHUNK);
    if (a.used + size > FN_COPY_CHUNK) {
        char * chunk = nullptr;
        if (cudaMalloc((void **) &chunk, FN_COPY_CHUNK) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        a.chunks.push_back(chunk);
        a.used = 0;
    }
    char * p = a.chunks.back() + a.used;
    a.used += size;
    return p;
}

static bool fn_router_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_ROUTER") == nullptr || atoi(getenv("GGML_CUDA_FN_ROUTER")) != 0;
    return enabled;
}

static bool fn_p6_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN_P6") == nullptr || atoi(getenv("GGML_CUDA_FN_P6")) != 0;
    return enabled;
}

bool ggml_cuda_fn_enabled() {
    static const bool enabled = getenv("GGML_CUDA_FN") == nullptr || atoi(getenv("GGML_CUDA_FN")) != 0;
    return enabled;
}

bool ggml_cuda_fn_planar(const ggml_tensor * t, ggml_cuda_fn_plane * plane) {
    if (g_fn_n_planes.load(std::memory_order_relaxed) == 0 ||
        (t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q4_0 && t->type != GGML_TYPE_Q4_16 && t->type != GGML_TYPE_Q6_K) ||
        t->data == nullptr) {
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

// the planar weights that a MUL_MAT with these weights reads: the tensor itself (Q8_0, repacked) or its copy (F32)
static bool fn_plane_of(const ggml_tensor * t, const char ** w, ggml_cuda_fn_plane * plane) {
    if (ggml_cuda_fn_planar(t, plane)) {
        *w = (const char *) t->data;
        return true;
    }
    if (t->type != GGML_TYPE_F32 || t->data == nullptr || g_fn_n_copies.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fn_mutex);
    const auto it = g_fn_copies.find(t->data);
    if (it == g_fn_copies.end()) {
        return false;
    }
    *w              = it->second.w;
    *plane          = ggml_cuda_fn_plane{};
    plane->rowscale = it->second.rowscale;
    return true;
}

// the second copy of a router: its output is added to the first one's
static bool fn_plane_rest(const ggml_tensor * t, const char ** w, ggml_cuda_fn_plane * plane) {
    if (t->type != GGML_TYPE_F32 || t->data == nullptr || g_fn_n_copies.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fn_mutex);
    const auto it = g_fn_copies.find(t->data);
    if (it == g_fn_copies.end() || it->second.w2 == nullptr) {
        return false;
    }
    *w              = it->second.w2;
    *plane          = ggml_cuda_fn_plane{};
    plane->rowscale = it->second.rowscale2;
    return true;
}

void ggml_cuda_fn_planes_release(const void * base, const size_t size) {
    if (g_fn_n_planes.load(std::memory_order_relaxed) == 0 && g_fn_n_copies.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_fn_mutex);
    bool erased = false;
    for (auto it = g_fn_copies.begin(); it != g_fn_copies.end();) {
        const char * p = (const char *) it->first;
        if (p >= (const char *) base && p < (const char *) base + size) {
            it     = g_fn_copies.erase(it);
            erased = true;
        } else {
            ++it;
        }
    }
    g_fn_n_copies.store((int) g_fn_copies.size(), std::memory_order_relaxed);
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES && erased; ++dev) {
        bool live = false;
        for (const auto & kv : g_fn_copies) {
            live = live || kv.second.device == dev;
        }
        fn_copy_arena & a = g_fn_copy_arena[dev];
        if (!live && !a.chunks.empty()) {
            ggml_cuda_set_device(dev);
            for (char * chunk : a.chunks) {
                cudaFree(chunk);
            }
            a.chunks.clear();
            a.used = FN_COPY_CHUNK;
        }
    }
    for (auto it = g_fn_planes.begin(); it != g_fn_planes.end();) {
        const char * p = (const char *) it->first;
        if (p >= (const char *) base && p < (const char *) base + size) {
            if (it->second.plane.rowscale != nullptr) {
                ggml_cuda_set_device(it->second.device);
                cudaFree(it->second.plane.rowscale);
            }
            it = g_fn_planes.erase(it);
        } else {
            ++it;
        }
    }
    g_fn_n_planes.store((int) g_fn_planes.size(), std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------------------------
// planar weights: the repack

// The repack works in the tensor's own memory with a small temporary: the tensors of a model that fills the device
// leave no room for a copy of the largest of them.

// the block scales of `src` (Q8_0 or Q4_0 blocks of bs bytes, the scale first) to `d`, one thread per block
static __global__ void fn_p8_scales(const char * __restrict__ src, const int64_t nblk, const int bs, half * __restrict__ d) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < nblk) {
        d[i] = *(const half *) (src + i*bs);
    }
}

// the largest block scale of each row; one warp per row
static __global__ void fn_p8_rowmax(const half * __restrict__ d, const int nb, float * __restrict__ rowscale) {
    const half * row = d + (size_t) blockIdx.x*nb;
    float m = 0.0f;
    for (int b = threadIdx.x; b < nb; b += WARP_SIZE) {
        m = fmaxf(m, fabsf(__half2float(row[b])));
    }
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if (threadIdx.x == 0) {
        rowscale[blockIdx.x] = m;
    }
}

// one thread per Q8_0 block of `src` (a copy of n blocks of the tensor): its quants go to the code plane
static __global__ void fn_p8_repack(const char * __restrict__ src, const int64_t n, char * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint16_t * q   = (const uint16_t *) (src + i*(FN_QK + 2) + 2); // the blocks are 2-byte aligned
    uint32_t *       out = (uint32_t *) (dst + i*FN_QK);
#pragma unroll
    for (int k = 0; k < FN_QK/4; ++k) {
        out[k] = ((uint32_t) q[2*k] | ((uint32_t) q[2*k + 1] << 16)) ^ 0x80808080u;
    }
}

// one thread per Q4_0 block of `src` (a copy of n blocks): its 32 nibbles (byte j: weight j low, weight j + 16 high)
// to the P4 code plane, 16 bytes per block: of the 8 bytes of each group of 16 columns, byte b of a word holds the
// group's column b (low) and b + 4 (high), see ggml_cuda_fn_plane
static __global__ void fn_p4_repack(const char * __restrict__ src, const int64_t n, char * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint8_t * qs = (const uint8_t *) (src + i*(FN_QK/2 + 2) + 2);
    uint8_t q[FN_QK];
#pragma unroll
    for (int j = 0; j < FN_QK/2; ++j) {
        q[j]          = qs[j] & 0x0f;
        q[j + FN_QK/2] = qs[j] >> 4;
    }
    uint32_t * out = (uint32_t *) (dst + i*(FN_QK/2));
#pragma unroll
    for (int w = 0; w < FN_QK/8; ++w) { // a word per 8 columns
        const uint8_t * c = q + 8*w;
        out[w] = (uint32_t) (c[0] | (c[4] << 4)) | ((uint32_t) (c[1] | (c[5] << 4)) << 8) |
                 ((uint32_t) (c[2] | (c[6] << 4)) << 16) | ((uint32_t) (c[3] | (c[7] << 4)) << 24);
    }
}

// one thread per Q4_16 block of `src` (a copy of n blocks): its 8 code bytes are in the planar order already
static __global__ void fn_p4s16_repack(const char * __restrict__ src, const int64_t n, char * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint16_t * s = (const uint16_t *) (src + i*(QK4_16/2 + 2) + 2); // the blocks are 2-byte aligned
    uint32_t *       o = (uint32_t *) (dst + i*(QK4_16/2));
    o[0] = (uint32_t) s[0] | ((uint32_t) s[1] << 16);
    o[1] = (uint32_t) s[2] | ((uint32_t) s[3] << 16);
}

// one thread per Q6_K super-block (210 B, 256 weights) of `src`: scatters low nibbles (128 B) into dst_ql,
// high 2-bit crumbs (64 B) into dst_qh, signed int8 scales (16 B) into dst_sc, and fp16 super-block scale (2 B) into dst_d.
// Within each 16-column group g16, pairs (2p, 2p + 1) are half2-interleaved so LOP3 + HSUB2 decodes directly to 8 half2s.
static __global__ void __launch_bounds__(256)
fn_p6_repack_chunk(const char * __restrict__ src, const int64_t n,
                   uint2 * __restrict__ dst_ql, uint32_t * __restrict__ dst_qh,
                   int8_t * __restrict__ dst_sc, half * __restrict__ dst_d) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint8_t * blk = (const uint8_t *) src + i*210;
    const uint8_t * ql  = blk;
    const uint8_t * qh  = blk + 128;
    const int8_t *  sc  = (const int8_t *) (blk + 192);
    dst_d[i] = *(const half *) (blk + 208);
    for (int g16 = 0; g16 < 16; ++g16) {
        dst_sc[i*16 + g16] = sc[g16];
        const int n128   = g16 >> 3;
        const int sub    = g16 & 7;
        const int q4     = sub >> 1;
        const int h      = sub & 1;
        const int ql_off = 64*n128 + 32*(q4 & 1) + 16*h;
        const int ql_sh  = 4*(q4 >> 1);
        const int qh_off = 32*n128 + 16*h;
        const int qh_sh  = 2*q4;
        uint32_t ql_x = 0, ql_y = 0, qh_w = 0;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t l0 = (ql[ql_off + 2*p + 0] >> ql_sh) & 0x0fu;
            const uint32_t l1 = (ql[ql_off + 2*p + 1] >> ql_sh) & 0x0fu;
            const uint32_t h0 = (qh[qh_off + 2*p + 0] >> qh_sh) & 0x03u;
            const uint32_t h1 = (qh[qh_off + 2*p + 1] >> qh_sh) & 0x03u;
            const uint32_t lw = l0 | (l1 << 16);
            if (p < 4) {
                ql_x |= lw << (4*p);
            } else {
                ql_y |= lw << (4*(p - 4));
            }
            qh_w |= (h0 | (h1 << 16)) << (2*p);
        }
        dst_ql[i*16 + g16] = make_uint2(ql_x, ql_y);
        dst_qh[i*16 + g16] = qh_w;
    }
}

// the scale plane: the block scales relative to their row's
static __global__ void fn_p8_repack_scales(const half * __restrict__ d, const int nb, const int64_t nblk,
                                           const float * __restrict__ rowscale, half * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nblk) {
        return;
    }
    const float rs = rowscale[i / nb];
    dst[i] = __float2half(rs > 0.0f ? __half2float(d[i])/rs : 0.0f);
}

// F32 rows to the planar layout, one thread per block of FN_QK weights: its scale as Q8_0 has it (max/127 as fp16)
// and the codes round(w/scale) + 128. With `prev` (the planar copy of the same rows, nb blocks per row) the rows are
// what that copy left out.
static __global__ void fn_f32_p8(const float * __restrict__ w, const int64_t nblk, half * __restrict__ d, char * __restrict__ codes,
                                 const char * __restrict__ prev, const float * __restrict__ prev_rowscale, const int nb) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nblk) {
        return;
    }
    float x[FN_QK];
    for (int k = 0; k < FN_QK; ++k) {
        x[k] = w[i*FN_QK + k];
    }
    if (prev != nullptr) {
        const float s = __half2float(((const half *) (prev + nblk*FN_QK))[i])*prev_rowscale[i / nb];
        for (int k = 0; k < FN_QK; ++k) {
            x[k] -= s*(float) ((int) (unsigned char) prev[i*FN_QK + k] - 128);
        }
    }
    float amax = 0.0f;
    for (int k = 0; k < FN_QK; ++k) {
        amax = fmaxf(amax, fabsf(x[k]));
    }
    const half  dh = __float2half(amax/127.0f);
    const float df = __half2float(dh);
    const float id = df > 0.0f ? 1.0f/df : 0.0f;
    d[i] = dh;
    uint32_t * out = (uint32_t *) (codes + i*FN_QK);
    for (int k = 0; k < FN_QK/4; ++k) {
        uint32_t v = 0;
        for (int j = 0; j < 4; ++j) {
            const int q = max(-127, min(127, (int) roundf(x[4*k + j]*id)));
            v |= (uint32_t) ((q + 128) & 0xff) << (8*j);
        }
        out[k] = v;
    }
}

// Node i is the MUL_MAT of a MoE router: a small F32 matrix whose logits go to the softmax of the routing. Its
// neighbours may be the MUL_MATs that ggml_cuda_fn_reorder moved behind it.
static bool fn_router_like(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (!fn_router_enabled() || node->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    fn_dense_geom gm;
    if (w->type != GGML_TYPE_F32 || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] > 1024 || w->ne[0] % FN_QK != 0 ||
        !fn_dense_geometry(w->ne[0], &gm) || gm.s != 1 || w->ne[1] % fn_dense_tile_rows(w->ne[0]) != 0 ||
        x->type != GGML_TYPE_F32 || x->ne[1] > FN_MAX_T || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    // behind it at most the other segments of its launch
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 5); ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SOFT_MAX && cgraph->nodes[j]->src[0] == node) {
            return true;
        }
    }
    return false;
}

// the planar copies of the routers that the graph reads on this device
static void fn_copies_optimize(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    bool         synced = false;
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!fn_router_like(cgraph, i)) {
            continue;
        }
        const ggml_tensor * w = cgraph->nodes[i]->src[0];
        if (w->data == nullptr || w->buffer == nullptr || w->view_src != nullptr || !ggml_is_contiguous(w) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx.device)) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(g_fn_mutex);
            if (g_fn_copies.count(w->data) != 0) {
                continue;
            }
        }
        if (!synced) {
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            synced = true;
        }
        const int64_t rows = w->ne[1];
        const int     nb   = (int) (w->ne[0]/FN_QK);
        const int64_t nblk = rows*nb;
        fn_copy_entry e;
        e.device = ctx.device;
        half *       dtmp  = nullptr;
        const size_t nbyte = nblk*FN_QK + nblk*sizeof(half);
        {
            std::lock_guard<std::mutex> lock(g_fn_mutex);
            char * mem = fn_copy_alloc(ctx.device, 2*nbyte + 2*rows*sizeof(float));
            if (mem == nullptr) {
                return; // no memory left: the routers stay F32
            }
            e.w         = mem;
            e.w2        = mem + nbyte;
            e.rowscale  = (float *) (mem + 2*nbyte);
            e.rowscale2 = e.rowscale + rows;
        }
        CUDA_CHECK(cudaMalloc((void **) &dtmp, nblk*sizeof(half)));
        const unsigned grid = (unsigned) ((nblk + 255)/256);
        fn_f32_p8<<<grid, 256, 0, stream>>>((const float *) w->data, nblk, dtmp, e.w, nullptr, nullptr, nb);
        fn_p8_rowmax<<<(unsigned) rows, WARP_SIZE, 0, stream>>>(dtmp, nb, e.rowscale);
        fn_p8_repack_scales<<<grid, 256, 0, stream>>>(dtmp, nb, nblk, e.rowscale, (half *) (e.w + nblk*FN_QK));
        fn_f32_p8<<<grid, 256, 0, stream>>>((const float *) w->data, nblk, dtmp, e.w2, e.w, e.rowscale, nb);
        fn_p8_rowmax<<<(unsigned) rows, WARP_SIZE, 0, stream>>>(dtmp, nb, e.rowscale2);
        fn_p8_repack_scales<<<grid, 256, 0, stream>>>(dtmp, nb, nblk, e.rowscale2, (half *) (e.w2 + nblk*FN_QK));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(dtmp));

        std::lock_guard<std::mutex> lock(g_fn_mutex);
        g_fn_copies[w->data] = e;
        g_fn_n_copies.store((int) g_fn_copies.size(), std::memory_order_relaxed);
    }
}

// True iff every graph node reading w's memory reads w directly as MUL_MAT src[0] (guards tied embeddings read by GET_ROWS, views, etc.)
static bool fn_all_consumers_mul_mat_src0(const ggml_cgraph * cgraph, const ggml_tensor * w) {
    const char * wb = (const char *) w->data;
    const char * we = wb + ggml_nbytes(w);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * nd = cgraph->nodes[i];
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
    if (node->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    // Q4_0 and Q4_16 weights as P4 (GGML_CUDA_FN_P4=0: they stay with the generic mat-vec, Q4_16 with cuBLAS)
    static const bool p4 = getenv("GGML_CUDA_FN_P4") == nullptr || atoi(getenv("GGML_CUDA_FN_P4")) != 0;
    const bool        p6 = fn_p6_enabled() && w->type == GGML_TYPE_Q6_K;
    // only weights in this device's own memory (not host memory, not the tensors of a tensor-split meta device)
    if ((w->type != GGML_TYPE_Q8_0 && !p6 && !(p4 && (w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q4_16))) ||
        w->data == nullptr || w->buffer == nullptr || w->view_src != nullptr ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
        !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    const int64_t cols = w->ne[0];
    const int64_t rows = w->ne[1];
    if (p6) {
        return ((uintptr_t) w->data) % 16 == 0 && cols >= 256 && cols <= 32768 && cols % 256 == 0 &&
               rows >= 1 && rows*cols < ((int64_t) 1 << 31);
    }
    fn_dense_geom gm;
    // the row widths and tile heights the mat-vec is instantiated for (allow 4-row inject tail on 4-part HC down_inject)
    if (cols % FN_QK != 0 || !fn_dense_geometry(cols, &gm) || rows*cols >= ((int64_t) 1 << 31)) {
        return false;
    }
    const int tile_rows = fn_dense_tile_rows(cols);
    const bool row_ok = rows % tile_rows == 0 ||
        (w->type == GGML_TYPE_Q8_0 && gm.s == 4 && rows > 4 && (rows - 4) % tile_rows == 0);
    return row_ok;
}

void ggml_cuda_fn_planes_optimize(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_fn_enabled()) {
        return;
    }
    if (ctx.fn_hc_inj_buf == nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc((void **) &ctx.fn_hc_inj_buf, FN_MAX_T*4*sizeof(float)));
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A) {
        fn_copies_optimize(ctx, cgraph);
    }
    bool         synced = false;
    cudaStream_t stream = ctx.stream();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!fn_planar_eligible(ctx, node)) {
            continue;
        }
        ggml_tensor * w = node->src[0];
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
        if (w->type == GGML_TYPE_Q6_K) {
            const int     nsb    = (int) (w->ne[0]/256);
            const int64_t nblk   = rows*nsb;
            const size_t  nbytes = ggml_nbytes(w);
            GGML_ASSERT(nbytes == (size_t) nblk*210);

            const int64_t chunk    = std::min<int64_t>(nblk, 1 << 16);
            char *        tmp      = nullptr;
            char *        tail_tmp = nullptr;
            if (cudaMalloc((void **) &tail_tmp, (size_t) nblk*82) != cudaSuccess ||
                cudaMalloc((void **) &tmp,      (size_t) chunk*210) != cudaSuccess) {
                (void) cudaGetLastError();
                if (tmp != nullptr)      { cudaFree(tmp); }
                if (tail_tmp != nullptr) { cudaFree(tail_tmp); }
                continue;
            }
            uint32_t * qh_tmp = (uint32_t *) tail_tmp;
            int8_t *   sc_tmp = (int8_t *)   (tail_tmp + (size_t) nblk*64);
            half *     d_tmp  = (half *)     (tail_tmp + (size_t) nblk*80);
            for (int64_t b0 = 0; b0 < nblk; b0 += chunk) {
                const int64_t n = std::min(chunk, nblk - b0);
                CUDA_CHECK(cudaMemcpyAsync(tmp, (const char *) w->data + (size_t) b0*210, (size_t) n*210, cudaMemcpyDeviceToDevice, stream));
                fn_p6_repack_chunk<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>(
                    tmp, n, (uint2 *) ((char *) w->data + (size_t) b0*128),
                    qh_tmp + b0*16, sc_tmp + b0*16, d_tmp + b0);
            }
            CUDA_CHECK(cudaMemcpyAsync((char *) w->data + (size_t) nblk*128, tail_tmp, (size_t) nblk*82, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(tmp));
            CUDA_CHECK(cudaFree(tail_tmp));

            fn_plane_entry ep6;
            ep6.device          = ctx.device;
            ep6.plane.rowscale  = nullptr;
            ep6.plane.p6        = true;
            ep6.plane.tail_rows = 0;
            if (fn_debug()) {
                fprintf(stderr, "fn-debug: planar %s %s [%lld x %lld] on device %d (P6)\n",
                        ggml_type_name(w->type), w->name, (long long) w->ne[0], (long long) w->ne[1], ctx.device);
            }
            std::lock_guard<std::mutex> lock(g_fn_mutex);
            g_fn_planes[w->data] = ep6;
            g_fn_n_planes.store((int) g_fn_planes.size(), std::memory_order_relaxed);
            continue;
        }
        const bool    q4     = w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q4_16;
        const bool    s16    = w->type == GGML_TYPE_Q4_16;
        const int     qk     = s16 ? QK4_16 : FN_QK;  // weights per block
        const int     nb     = (int) (w->ne[0]/qk);
        const size_t  nbytes = ggml_nbytes(w);
        const int     cb     = q4 ? qk/2 : qk;        // code bytes per block
        const int     bs     = cb + 2;                // bytes per block
        GGML_ASSERT(nbytes == (size_t) rows*nb*bs);

        fn_plane_entry e;
        e.device          = ctx.device;
        e.plane.q4        = q4;
        e.plane.s16       = s16;
        const int trow    = fn_dense_tile_rows(w->ne[0]);
        e.plane.tail_rows = (rows % trow != 0) ? (int) (rows % trow) : 0;
        const int64_t nblk  = rows*nb;
        const int64_t chunk = std::min<int64_t>(nblk, 1 << 19); // blocks per pass
        char * tmp  = nullptr;
        half * dtmp = nullptr;
        CUDA_CHECK(cudaMalloc((void **) &e.plane.rowscale, rows*sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **) &dtmp, nblk*sizeof(half)));
        CUDA_CHECK(cudaMalloc((void **) &tmp, chunk*bs));
        fn_p8_scales<<<(unsigned) ((nblk + 255)/256), 256, 0, stream>>>((const char *) w->data, nblk, bs, dtmp);
        fn_p8_rowmax<<<(unsigned) rows, WARP_SIZE, 0, stream>>>(dtmp, nb, e.plane.rowscale);
        // the codes of a pass land on blocks that earlier passes consumed or that are in the copy
        for (int64_t b0 = 0; b0 < nblk; b0 += chunk) {
            const int64_t n = std::min(chunk, nblk - b0);
            CUDA_CHECK(cudaMemcpyAsync(tmp, (const char *) w->data + b0*bs, n*bs, cudaMemcpyDeviceToDevice, stream));
            if (s16) {
                fn_p4s16_repack<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>(tmp, n, (char *) w->data + b0*cb);
            } else if (q4) {
                fn_p4_repack<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>(tmp, n, (char *) w->data + b0*cb);
            } else {
                fn_p8_repack<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>(tmp, n, (char *) w->data + b0*cb);
            }
        }
        fn_p8_repack_scales<<<(unsigned) ((nblk + 255)/256), 256, 0, stream>>>(dtmp, nb, nblk, e.plane.rowscale,
                                                                               (half *) ((char *) w->data + nblk*cb));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp));
        CUDA_CHECK(cudaFree(dtmp));

        if (fn_debug()) {
            fprintf(stderr, "fn-debug: planar %s %s [%lld x %lld] on device %d%s\n", ggml_type_name(w->type), w->name,
                    (long long) w->ne[0], (long long) w->ne[1], ctx.device, s16 ? " (scale per 16)" : "");
        }
        std::lock_guard<std::mutex> lock(g_fn_mutex);
        g_fn_planes[w->data] = e;
        g_fn_n_planes.store((int) g_fn_planes.size(), std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// planar weights: dequantize (prompt batches)

// 16 dequantized values (integer q, scale s) as 16-byte stores: a thread's 16 outputs are 32 B (half/bf16) or 64 B
// (float) contiguous, so scalar 2-byte stores made every warp store touch 32 sectors for 64 B of data (66-77 GB/s).
// The same float products and the same conversions as before, only packed: the output is bit-identical.
static __device__ __forceinline__ uint32_t fn_pack2(const half a, const half b) {
    return (uint32_t) __half_as_ushort(a) | ((uint32_t) __half_as_ushort(b) << 16);
}
static __device__ __forceinline__ uint32_t fn_pack2(const nv_bfloat16 a, const nv_bfloat16 b) {
    return (uint32_t) __bfloat16_as_ushort(a) | ((uint32_t) __bfloat16_as_ushort(b) << 16);
}

template <typename dst_t>
static __device__ __forceinline__ void fn_store16(dst_t * __restrict__ yo, const float s, const int (&q)[16]) {
    if constexpr (sizeof(dst_t) == 4) {
        float4 * y4 = (float4 *) yo;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            y4[v] = make_float4(s*(float) q[4*v], s*(float) q[4*v + 1], s*(float) q[4*v + 2], s*(float) q[4*v + 3]);
        }
    } else {
        uint4 * y4 = (uint4 *) yo;
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            uint32_t p[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                p[h] = fn_pack2(ggml_cuda_cast<dst_t>(s*(float) q[8*v + 2*h]), ggml_cuda_cast<dst_t>(s*(float) q[8*v + 2*h + 1]));
            }
            y4[v] = make_uint4(p[0], p[1], p[2], p[3]);
        }
    }
}

template <typename dst_t>
static __global__ void fn_p8_dequantize(const uint4 * __restrict__ W, const half * __restrict__ D,
                                        const float * __restrict__ rowscale, const int tpr, const uint3 tpr_fdv,
                                        const int64_t n16, dst_t * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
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
        k = (int) (i - r*tpr);
    }
    const uint4   v = W[i];
    const float   s = __half2float(D[r*(tpr/2) + (k >> 1)])*rowscale[r];
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    int q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j] = (int) ((w[j / 4] >> (8*(j % 4))) & 0xff) - 128;
    }
    fn_store16<dst_t>(y + i*16, s, q);
}

// the P4 layout: a word's low nibbles are its columns 0-3, its high nibbles 4-7; SB: the columns a scale covers
template <typename dst_t, int SB>
static __global__ void fn_p4_dequantize(const uint2 * __restrict__ W, const half * __restrict__ D,
                                        const float * __restrict__ rowscale, const int tpr, const uint3 tpr_fdv,
                                        const int64_t n16, dst_t * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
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
        k = (int) (i - r*tpr);
    }
    const uint2   v = W[i];
    const float   s = __half2float(D[r*(tpr*16/SB) + k*16/SB])*rowscale[r];
    const uint32_t w[2] = { v.x, v.y };
    int q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c = j % 8;
        q[j] = (int) ((w[j / 8] >> (8*(c % 4) + 4*(c / 4))) & 0xf) - 8;
    }
    fn_store16<dst_t>(y + i*16, s, q);
}

template <typename dst_t>
static __global__ void __launch_bounds__(256)
fn_p6_dequantize(const uint2 * __restrict__ QL, const uint32_t * __restrict__ QH,
                 const int8_t * __restrict__ SC, const half * __restrict__ D,
                 const int tpr, const uint3 tpr_fdv, const int64_t n16, dst_t * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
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
        k = (int) (i - r*tpr);
    }
    const uint2    v_ql = QL[i];
    const uint32_t v_qh = QH[i];
    const float    s    = __half2float(D[r*(tpr >> 4) + (k >> 4)])*(float) SC[i];
    int q[16];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t ql_w = (p < 4 ? v_ql.x : v_ql.y) >> (4*(p & 3));
        const uint32_t qh_w = v_qh >> (2*p);
        q[2*p + 0] = (int) ((ql_w & 0x0fu) | ((qh_w & 0x03u) << 4)) - 32;
        q[2*p + 1] = (int) (((ql_w >> 16) & 0x0fu) | (((qh_w >> 16) & 0x03u) << 4)) - 32;
    }
    fn_store16<dst_t>(y + i*16, s, q);
}

void ggml_cuda_fn_dequantize(const ggml_tensor * src0, void * dst, const ggml_type dst_type, cudaStream_t stream) {
    ggml_cuda_fn_plane plane;
    GGML_ASSERT(ggml_cuda_fn_planar(src0, &plane));
    const int64_t rows    = src0->ne[1];
    const int64_t cols    = src0->ne[0];
    const int     tpr     = (int) (cols/16);
    const uint3   tpr_fdv = init_fastdiv_values((uint32_t) tpr);
    const int64_t n16     = rows*tpr;
    const unsigned grid   = (unsigned) ((n16 + 255)/256);
    if (plane.p6) {
        const int64_t    nblk = rows*(cols/256);
        const char *     base = (const char *) src0->data;
        const uint2 *    QL   = (const uint2 *)    base;
        const uint32_t * QH   = (const uint32_t *) (base + (size_t) nblk*128);
        const int8_t *   SC   = (const int8_t *)   (base + (size_t) nblk*192);
        const half *     Dp   = (const half *)     (base + (size_t) nblk*208);
        switch (dst_type) {
            case GGML_TYPE_F16:
                fn_p6_dequantize<half><<<grid, 256, 0, stream>>>(QL, QH, SC, Dp, tpr, tpr_fdv, n16, (half *) dst);
                break;
            case GGML_TYPE_BF16:
                fn_p6_dequantize<nv_bfloat16><<<grid, 256, 0, stream>>>(QL, QH, SC, Dp, tpr, tpr_fdv, n16, (nv_bfloat16 *) dst);
                break;
            case GGML_TYPE_F32:
                fn_p6_dequantize<float><<<grid, 256, 0, stream>>>(QL, QH, SC, Dp, tpr, tpr_fdv, n16, (float *) dst);
                break;
            default:
                GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const half * D = (const half *) ((const char *) src0->data + (plane.q4 ? rows*cols/2 : rows*cols));
    if (plane.q4) {
        const uint2 * W = (const uint2 *) src0->data;
#define FN_P4_DEQ(T, SB) fn_p4_dequantize<T, SB><<<grid, 256, 0, stream>>>(W, D, plane.rowscale, tpr, tpr_fdv, n16, (T *) dst)
        switch (dst_type) {
            case GGML_TYPE_F16:
                if (plane.s16) { FN_P4_DEQ(half, 16); } else { FN_P4_DEQ(half, 32); }
                break;
            case GGML_TYPE_BF16:
                if (plane.s16) { FN_P4_DEQ(nv_bfloat16, 16); } else { FN_P4_DEQ(nv_bfloat16, 32); }
                break;
            case GGML_TYPE_F32:
                if (plane.s16) { FN_P4_DEQ(float, 16); } else { FN_P4_DEQ(float, 32); }
                break;
            default:
                GGML_ABORT("fatal error");
        }
#undef FN_P4_DEQ
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const uint4 * W = (const uint4 *) src0->data;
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
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // FN_STANDALONE

// ---------------------------------------------------------------------------------------------------------------
// activations: fp32 -> fp16, one scale per token
//
// X = x*gain/amax, with gain = 400/n: a row sum of n products of weights up to 127 then stays below 50.8K, inside
// fp16, whatever the values. amax is the largest magnitude of the token's vector, or any bound of it: the values
// are floating point, a loose bound costs no precision.
// A vector is converted once, by the kernel that produces it where that kernel sees the whole vector (the norm of
// the hyper-connection read) or knows a bound (its gated sum), otherwise by fn_act_h16. Converting in the mat-vec
// itself costs more than it saves: each of its blocks would convert the whole vector again.
#define FN_ACT_TPB 256

static __global__ void fn_act_h16(const float * __restrict__ x, const int64_t stride_t, const int n, const float gain,
                                  half * __restrict__ X, float * __restrict__ xscale) {
    __shared__ float s_red[FN_ACT_TPB/WARP_SIZE];
    const float * xt = x + blockIdx.x*stride_t;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n; i += FN_ACT_TPB) {
        m = fmaxf(m, fabsf(xt[i]));
    }
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        s_red[threadIdx.x / WARP_SIZE] = m;
    }
    __syncthreads();
    m = 0.0f;
#pragma unroll
    for (int w = 0; w < FN_ACT_TPB/WARP_SIZE; ++w) {
        m = fmaxf(m, s_red[w]);
    }
    const float s = m > 0.0f ? gain/m : 0.0f;
    half * Xt = X + (int64_t) blockIdx.x*n;
    for (int i = threadIdx.x; i < n; i += FN_ACT_TPB) {
        Xt[i] = __float2half_rn(xt[i]*s);
    }
    if (threadIdx.x == 0) {
        xscale[blockIdx.x] = m > 0.0f ? m/gain : 0.0f;
    }
}

static float fn_gain(const int64_t n) {
    return 400.0f/(float) n;
}

#ifndef FN_STANDALONE

// GGML_CUDA_FN_DEBUG: why a fused pattern was declined, and the conversions that no producer folded
static bool fn_debug() {
    static const bool on = getenv("GGML_CUDA_FN_DEBUG") != nullptr;
    return on;
}

// The fp16 activations of the vectors that mat-vecs read, keyed by the tensor (ggml_backend_cuda_context::fn_act).
// A slot is [FN_MAX_T*n halves][FN_MAX_T floats]. Slots are an optimization only: a mat-vec that finds none converts
// its input with fn_act_h16.
typedef ggml_backend_cuda_context::fn_act_slot fn_act_slot;

static half * fn_act_X(const fn_act_slot & s) {
    return (half *) s.mem;
}

static float * fn_act_xs(const fn_act_slot & s) {
    return (float *) (s.mem + (size_t) FN_MAX_T*s.n*sizeof(half));
}

static fn_act_slot * fn_act_find(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const int n, const int nt) {
    for (auto & s : ctx.fn_act) {
        if (s.mem != nullptr && s.key == key && s.n == n && s.nt == nt) {
            s.last_use = ++ctx.fn_act_clock;
            return &s;
        }
    }
    return nullptr;
}

// the least recently used slot, for the producer of key's vector to fill; full: the activations will be there
// when the producer has run, otherwise only the scales (the activations follow, see fn_hc_up)
static fn_act_slot & fn_act_put(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const int n, const int nt, const bool full) {
    fn_act_slot * s = &ctx.fn_act[0];
    for (auto & c : ctx.fn_act) {
        if (c.key == key) {
            s = &c;
            break;
        }
        if (c.last_use < s->last_use) {
            s = &c;
        }
    }
    const size_t need = (size_t) FN_MAX_T*n*sizeof(half) + FN_MAX_T*sizeof(float);
    if (need > s->cap) {
        ctx.retire_mem(s->mem, s->cap);
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc((void **) &s->mem, need));
        s->cap = need;
    }
    s->key      = key;
    s->n        = n;
    s->nt       = nt;
    s->full     = full;
    s->last_use = ++ctx.fn_act_clock;
    return *s;
}

// the activations of src1 = nt vectors of n floats at x, stride_t apart
static const fn_act_slot & fn_act_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const float * x,
                                      const int64_t stride_t, const int n, const int nt) {
    fn_act_slot * f = fn_act_find(ctx, src1, n, nt);
    if (f != nullptr && f->full) {
        return *f;
    }
    fn_act_slot & s = fn_act_put(ctx, src1, n, nt, true);
    if (fn_debug()) {
        static std::atomic<int> n_msg { 0 };
        if (n_msg.fetch_add(1) < 2000) {
            fprintf(stderr, "fn-debug: act_h16 for %s (%s) n %d nt %d\n", src1->name, ggml_op_name(src1->op), n, nt);
        }
    }
    fn_act_h16<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>(x, stride_t, n, fn_gain(n), fn_act_X(s), fn_act_xs(s));
    CUDA_CHECK(cudaGetLastError());
    return s;
}

#endif // FN_STANDALONE

// ---------------------------------------------------------------------------------------------------------------
// the dense mat-vec

static __device__ __forceinline__ half2 fn_h2(const int v) { return *(const half2 *) &v; }
static __device__ __forceinline__ int   fn_i2(const half2 v) { return *(const int *) &v; }

// 16 biased quants -> 8 half2 of exact signed weights: a byte under the exponent byte 0x64 is the half 1024 + byte
static __device__ __forceinline__ void fn_p8_decode(const uint4 v, const half2 magic, half2 * w) {
    w[0] = __hsub2(fn_h2(__byte_perm(v.x, 0x64646464, 0x4140)), magic);
    w[1] = __hsub2(fn_h2(__byte_perm(v.x, 0x64646464, 0x4342)), magic);
    w[2] = __hsub2(fn_h2(__byte_perm(v.y, 0x64646464, 0x4140)), magic);
    w[3] = __hsub2(fn_h2(__byte_perm(v.y, 0x64646464, 0x4342)), magic);
    w[4] = __hsub2(fn_h2(__byte_perm(v.z, 0x64646464, 0x4140)), magic);
    w[5] = __hsub2(fn_h2(__byte_perm(v.z, 0x64646464, 0x4342)), magic);
    w[6] = __hsub2(fn_h2(__byte_perm(v.w, 0x64646464, 0x4140)), magic);
    w[7] = __hsub2(fn_h2(__byte_perm(v.w, 0x64646464, 0x4342)), magic);
}

// 16 biased nibbles (8 bytes: byte b of a word holds column b low and column b + 4 high) -> 8 half2 of exact signed
// weights: the low and the high nibbles of a word, each as a word of bytes, decode as P8 does (magic 1024 + 8)
static __device__ __forceinline__ void fn_p4_decode(const uint2 v, const half2 magic, half2 * w) {
    const uint32_t lo0 = v.x & 0x0f0f0f0fu;
    const uint32_t hi0 = (v.x >> 4) & 0x0f0f0f0fu;
    const uint32_t lo1 = v.y & 0x0f0f0f0fu;
    const uint32_t hi1 = (v.y >> 4) & 0x0f0f0f0fu;
    w[0] = __hsub2(fn_h2(__byte_perm(lo0, 0x64646464, 0x4140)), magic);
    w[1] = __hsub2(fn_h2(__byte_perm(lo0, 0x64646464, 0x4342)), magic);
    w[2] = __hsub2(fn_h2(__byte_perm(hi0, 0x64646464, 0x4140)), magic);
    w[3] = __hsub2(fn_h2(__byte_perm(hi0, 0x64646464, 0x4342)), magic);
    w[4] = __hsub2(fn_h2(__byte_perm(lo1, 0x64646464, 0x4140)), magic);
    w[5] = __hsub2(fn_h2(__byte_perm(lo1, 0x64646464, 0x4342)), magic);
    w[6] = __hsub2(fn_h2(__byte_perm(hi1, 0x64646464, 0x4140)), magic);
    w[7] = __hsub2(fn_h2(__byte_perm(hi1, 0x64646464, 0x4342)), magic);
}

// 16 half2-interleaved 6-bit quants (8 B low nibbles + 4 B high crumbs) -> 8 half2 of exact signed weights (magic 1024 + 32)
static __device__ __forceinline__ void fn_p6_decode(const uint2 v_ql, const uint32_t v_qh, const half2 magic, half2 * w) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(v_ql.x),       "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(v_ql.x >>  4), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t2) : "r"(v_ql.x >>  8), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t3) : "r"(v_ql.x >> 12), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t4) : "r"(v_ql.y),       "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t5) : "r"(v_ql.y >>  4), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t6) : "r"(v_ql.y >>  8), "n"(0x000f000f), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t7) : "r"(v_ql.y >> 12), "n"(0x000f000f), "n"(0x64006400));

    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u0) : "r"(v_qh <<  4), "n"(0x00300030), "r"(t0));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u1) : "r"(v_qh <<  2), "n"(0x00300030), "r"(t1));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u2) : "r"(v_qh),       "n"(0x00300030), "r"(t2));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u3) : "r"(v_qh >>  2), "n"(0x00300030), "r"(t3));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u4) : "r"(v_qh >>  4), "n"(0x00300030), "r"(t4));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u5) : "r"(v_qh >>  6), "n"(0x00300030), "r"(t5));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u6) : "r"(v_qh >>  8), "n"(0x00300030), "r"(t6));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(u7) : "r"(v_qh >> 10), "n"(0x00300030), "r"(t7));

    w[0] = __hsub2(fn_h2(u0), magic);
    w[1] = __hsub2(fn_h2(u1), magic);
    w[2] = __hsub2(fn_h2(u2), magic);
    w[3] = __hsub2(fn_h2(u3), magic);
    w[4] = __hsub2(fn_h2(u4), magic);
    w[5] = __hsub2(fn_h2(u5), magic);
    w[6] = __hsub2(fn_h2(u6), magic);
    w[7] = __hsub2(fn_h2(u7), magic);
}

// a thread's 16 columns of a row by the code width Q: 16 bytes of P8, 8 of P4; sblk: the columns a block scale
// covers (Q = 5: P4 with a scale per 16 columns, a Q4_16 tensor)
template <int Q> struct fn_wq;
template <> struct fn_wq<8> {
    typedef uint4 vec;
    static constexpr int   bytes = 16;
    static constexpr int   sblk  = 32;
    static constexpr float magic = 1152.0f; // 1024 + 128
    static __device__ __forceinline__ void decode(const vec v, const half2 m, half2 * w) { fn_p8_decode(v, m, w); }
};
template <> struct fn_wq<4> {
    typedef uint2 vec;
    static constexpr int   bytes = 8;
    static constexpr int   sblk  = 32;
    static constexpr float magic = 1032.0f; // 1024 + 8
    static __device__ __forceinline__ void decode(const vec v, const half2 m, half2 * w) { fn_p4_decode(v, m, w); }
};
template <> struct fn_wq<5> {
    typedef uint2 vec;
    static constexpr int   bytes = 8;
    static constexpr int   sblk  = 16;
    static constexpr float magic = 1032.0f;
    static __device__ __forceinline__ void decode(const vec v, const half2 m, half2 * w) { fn_p4_decode(v, m, w); }
};
template <> struct fn_wq<9> { // mixed: never decoded as such (the kernel takes the segment's width)
    typedef uint2 vec;
    static constexpr int   bytes = 8;
    static constexpr int   sblk  = 32;
    static constexpr float magic = 0.0f;
    static __device__ __forceinline__ void decode(const vec, const half2, half2 *) {}
};

// The 16 columns of one thread for T tokens, as 8 half2 each; the tokens are xstride half2 apart. They are loaded
// as words: built from floats in registers, the compiler keeps the two halves of a pair apart and packs them again
// at every use, which takes twice the registers.
template <int T>
static __device__ __forceinline__ void fn_load_act(const half2 * __restrict__ X, const int xstride, const int k, half2 a[T][8]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int4 * ap = (const int4 *) (X + (int64_t) t*xstride + k*8);
        const int4 a0 = ap[0];
        const int4 a1 = ap[1];
        a[t][0] = fn_h2(a0.x); a[t][1] = fn_h2(a0.y); a[t][2] = fn_h2(a0.z); a[t][3] = fn_h2(a0.w);
        a[t][4] = fn_h2(a1.x); a[t][5] = fn_h2(a1.y); a[t][6] = fn_h2(a1.z); a[t][7] = fn_h2(a1.w);
    }
}

// the scaled partial dot product of one thread's 16 columns of one row, per token
template <int T, int Q = 8>
static __device__ __forceinline__ void fn_dot16(const typename fn_wq<Q>::vec v, const half d, const half2 magic, const half2 a[T][8], half * s) {
    half2 w[8];
    fn_wq<Q>::decode(v, magic, w);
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

// The sum of the n partial pairs of one row (n a multiple of 4). A loop: a few threads of the block run this while
// the others wait, and unrolled it is kilobytes of code that an SM fetches on every launch of the kernel (the fetch
// of code that only a warp or two execute is not hidden behind other warps: about 0.3 us per KB).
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

// the sum of a few partial pairs
static __device__ __forceinline__ float2 fn_gather_few(const int * __restrict__ pp, const int n) {
    half2 c = fn_h2(pp[0]);
#pragma unroll
    for (int j = 1; j < n; ++j) {
        c = __hadd2(c, fn_h2(pp[j]));
    }
    return __half22float2(c);
}

#define FN_EPI_NONE 0
#define FN_EPI_SILU 1 // silu(es*y + eb)

static __device__ __forceinline__ float fn_epilogue(const float y, const int epi, const float es, const float eb) {
    if (epi == FN_EPI_SILU) {
        const float z = es*y + eb;
        return z/(1.0f + expf(-z));
    }
    return y;
}

// A launch computes up to FN_MAX_SEG mat-vecs of one geometry (segments), e.g. the projections that read the same
// vector: a launch has a fixed cost of several microseconds (its code and the activations reach every SM again),
// more than the mat-vec of a small matrix takes. Each block serves one segment.
#define FN_MAX_SEG 5

struct fn_dense_seg {
    const char *  W;          // the codes of the segment's part of the first row (16 or 8 bytes per 16 columns)
    const half *  D;          // the block scales, likewise
    const float * rowscale;
    const half2 * X;          // the activations of the tokens, xstride half2 apart
    const float * xscale;     // [T]
    float *       dst;        // [T][dst_stride]
    int           xstride;
    int           dst_stride;
    int           ntiles;
    int           block_end;  // the segment's blocks: from the block_end of the segment before to this one
    int           q;          // the code width of the segment (8, 4, 5), read by the mixed kernel only
};

struct fn_dense_job {
    fn_dense_seg seg[FN_MAX_SEG];
};

// the tiles of a block: the rows of the tile loaded, the partial sums of the thread's 16 columns, gathered per row
// through shared memory (fn_dense_p8 below). Q: the code width of the segment, 8 (P8) or 4 (P4)
template <int T, int R, int TPR, int G, int S, int Q, int NPG, int NSP, bool WRED>
static __device__ __forceinline__ void fn_dense_tiles(const fn_dense_job & job, volatile int & si_mem, const int b0, const int nb,
                                                      const int ntiles, const int g, const int k, const half2 a[T][8],
                                                      const bool gather, const int p, const int gg, const int vr0, const int vr1,
                                                      const int vt0, const int vt1, const float xs0, const float xs1,
                                                      int (&s_part)[NPG][NSP | 1]) {
    constexpr int NT = G*TPR;
    typedef typename fn_wq<Q>::vec vec;
    const int   tid   = threadIdx.x;
    const half2 magic = __float2half2_rn(fn_wq<Q>::magic);
    for (int tile = blockIdx.x - b0; tile < ntiles; tile += nb) {
        const fn_dense_seg & sg = job.seg[si_mem];
        // row (r, g) of the tile is tile*G*R + r*G + g: consecutive rows for consecutive g
        constexpr int SBK = fn_wq<Q>::sblk/16; // threads per block scale
        const vec *  wr = (const vec *) sg.W + (size_t) tile*(R*NT*S) + g*(TPR*S) + k;
        const half * dr = sg.D + (size_t) tile*(R*NT*S/SBK) + g*(TPR*S/SBK) + k/SBK;
        vec  v[R];
        half d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(wr + r*(NT*S));
            d[r] = dr[r*(NT*S/SBK)];
        }
        // the row scales are loaded with the weights: a load issued by the gathering threads after the barrier
        // would make the whole block wait for it
        float rs0 = 0.0f, rs1 = 0.0f;
        if (gather) {
            rs0 = sg.rowscale[tile*(G*R) + vr0];
            rs1 = sg.rowscale[tile*(G*R) + vr1];
        }
        // in two halves of the rows: the partial sums of all rows next to the words of the rows still to come would
        // not fit the registers
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            half s[(R/2)*T];
#pragma unroll
            for (int r = 0; r < R/2; ++r) {
                fn_dot16<T, Q>(v[h*(R/2) + r], d[h*(R/2) + r], magic, a, s + r*T);
            }
            int pr[NPG/2];
#pragma unroll
            for (int q = 0; q < NPG/2; ++q) {
                pr[q] = fn_i2(__halves2half2(s[2*q], s[2*q + 1]));
            }
            if (WRED) {
                // A serial sum over the row's threads would be several hundred instructions of one warp, which has
                // to compete for them with the warps of the other blocks of the SM while the rest of its block waits.
#pragma unroll
                for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
#pragma unroll
                    for (int q = 0; q < NPG/2; ++q) {
                        pr[q] = fn_i2(__hadd2(fn_h2(pr[q]), fn_h2(__shfl_xor_sync(0xffffffff, pr[q], off))));
                    }
                }
                if (tid % WARP_SIZE == 0) {
#pragma unroll
                    for (int q = 0; q < NPG/2; ++q) {
                        s_part[h*(NPG/2) + q][tid/WARP_SIZE] = pr[q];
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < NPG/2; ++q) {
                    s_part[h*(NPG/2) + q][tid] = pr[q];
                }
            }
        }
        __syncthreads();
        if (gather) {
            const fn_dense_seg & so = job.seg[si_mem];
            const float2 f = WRED ? fn_gather_few(&s_part[p][0], NSP) : fn_gather(&s_part[p][gg*TPR], TPR);
            so.dst[vt0*so.dst_stride + tile*(G*R) + vr0] = f.x*rs0*xs0;
            so.dst[vt1*so.dst_stride + tile*(G*R) + vr1] = f.y*rs1*xs1;
        }
        __syncthreads();
    }
}

// y[t][row] = sum_c W[row][c] x[t][c], for T tokens.
//   block: G rows x TPR threads; thread (g, k) owns columns [16k, 16k + 16) of the rows g, g + G, ... of a tile
//   tile:  G*R rows; block b of a segment's n blocks loops over its tiles b, b + n, ...
//   S:     the rows of W are S parts of 16*TPR columns wide and the segment is one of the parts (S = 1: the row)
// A thread's R*T partial sums go to shared memory two per word; thread (g, p) then sums pair p over row g's threads.
// The geometry is compile-time: with it as kernel arguments the index arithmetic (XMAD chains for every load and
// store) doubled the instruction count and the kernel ran at half the speed.
// Q: the code width of the launch's segments, 8 (P8), 4 (P4), 5 (P4 with a scale per 16) - or 9: mixed, the width
// read from the segment (a launch of mat-vecs that read one vector but differ in width, e.g. a Q4_16 attn_qkv with
// the Q8_0 alpha/beta; one more launch per layer otherwise). The mixed kernel holds all three tile loops and costs
// registers (a spill of 8 bytes in some instantiations), so launches of one width take the specialized kernels.
// P4 (measured on a P100 with runs/fn-m2/k/eng3.cu, the P8 table): qkv/2 [5120 x 2560] T1 27.2 -> 16.8 us, T3 29.6 ->
// 21.7, T5 31.7 -> 27.8; attn_q/2 [6144 x 2560] T1 32.0 -> 19.3, T3 34.4 -> 24.6; ssm_out/2 T3 18.6 -> 14.7. P8 streams
// at 470-520 GB/s; P4 reads half the bytes but its decode (11 instructions per word: two masks, a shift, four PRMT, four
// HSUB2) and the per-token FMAs make it instruction-bound from T = 2 (T3: 340 GB/s, ~45% of the issue rate).
template <int T, int R, int TPR, int G, int BPS, int S, int Q>
static __global__ void __launch_bounds__(G*TPR, BPS)
fn_dense_p8(const fn_dense_job job) {
#if defined(FP16_AVAILABLE)
    constexpr int  NT   = G*TPR;
    constexpr int  NPG  = R*T/2;
    static_assert(G * NPG <= NT, "fn_dense_p8 gather threads exceed block size");
    // A row group of whole warps: the warps reduce their partial sums with shuffles and thread (0, p) sums pair p
    // over the warps. Otherwise the threads store their partial sums and thread (g, p) sums pair p over the threads
    // of row group g.
    constexpr bool WRED = G == 1 && TPR % WARP_SIZE == 0;
    constexpr int  NSP  = WRED ? TPR/WARP_SIZE : NT;
    // The rows are an odd number of words long: shared memory has 32 four-byte banks, and the gathering threads of
    // a warp, which read the same position of consecutive rows, would otherwise all hit one bank.
    __shared__ int s_part[NPG][NSP | 1];
    const int tid = threadIdx.x;
    const int g   = tid/TPR;
    const int k   = tid - g*TPR;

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
    // The segment's pointers are read from the kernel arguments where they are used, like the arguments of a kernel
    // without segments. Its index is read from memory for that: the pointers of a segment the compiler knows are
    // loop invariants, which it keeps in registers that the tile loop does not have.
    volatile int si_mem = si;

    half2 a[T][8];
    fn_load_act<T>(job.seg[si].X, job.seg[si].xstride, k, a);

    // the threads that gather: pair p of row group gg, i.e. the values (2p, 2p + 1) = (row step, token)
    const bool gather = tid < G*NPG;
    const int  gg     = tid/NPG;
    const int  p      = tid - gg*NPG;
    const int  vr0    = ((2*p)/T)*G + gg;      // row within the tile, token of the pair's two values
    const int  vr1    = ((2*p + 1)/T)*G + gg;
    const int  vt0    = (2*p) % T;
    const int  vt1    = (2*p + 1) % T;
    float xs0 = 0.0f, xs1 = 0.0f;
    if (gather) {
        xs0 = job.seg[si].xscale[vt0];
        xs1 = job.seg[si].xscale[vt1];
    }

    if (Q == 9) {
        const int q = job.seg[si].q;
        if (q == 8) {
            fn_dense_tiles<T, R, TPR, G, S, 8, NPG, NSP, WRED>(job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else if (q == 4) {
            fn_dense_tiles<T, R, TPR, G, S, 4, NPG, NSP, WRED>(job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        } else {
            fn_dense_tiles<T, R, TPR, G, S, 5, NPG, NSP, WRED>(job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
        }
    } else {
        fn_dense_tiles<T, R, TPR, G, S, Q, NPG, NSP, WRED>(job, si_mem, b0, nb, ntiles, g, k, a, gather, p, gg, vr0, vr1, vt0, vt1, xs0, xs1, s_part);
    }
#else
    GGML_UNUSED_VARS(job);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// W4-K5 (GGML_CUDA_FN_DENSE_T78_SMEM=1): restores R = 8, BPS = 4 at T = 7..8 for P8 TPR = 128 by holding tokens 0..3
// in registers (32 regs) and tokens 4..6 in bank-conflict-free SoA shared memory (12 KB <= 16 KB/CTA -> 4 CTAs/SM),
// reading token 7 (at T = 8) via L1/Tex __ldg. Eliminates half the tile iterations and barriers with STACK = 0.
template <int T, int R, int TPR, int BPS, int S>
static __global__ void __launch_bounds__(TPR, BPS)
fn_dense_p8_smem(const fn_dense_job job) {
#if defined(FP16_AVAILABLE)
    static_assert((T == 7 || T == 8) && R == 8 && TPR == 128, "fn_dense_p8_smem expects T=7..8, R=8, TPR=128");
    constexpr int NT     = TPR;
    constexpr int NPG    = R * T / 2;
    constexpr int NSP    = TPR / WARP_SIZE;
    constexpr int T_REG  = 4;
    constexpr int T_SMEM = 3; // tokens 4..6 -> 3 * 8 * 128 * 4 = 12,288 B (+ 640 B s_part = 12,928 B <= 16 KB -> BPS=4)

    __shared__ uint32_t s_a[T_SMEM][8][TPR];
    __shared__ int      s_part[NPG][NSP | 1];

    const int tid = threadIdx.x;
    const int k   = tid;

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

    half2 a_lo[T_REG][8];
    fn_load_act<T_REG>(job.seg[si].X, job.seg[si].xstride, k, a_lo);
#pragma unroll
    for (int m = 0; m < T_SMEM; ++m) {
        const int4 * ap = (const int4 *) (job.seg[si].X + (int64_t) (T_REG + m) * job.seg[si].xstride + k * 8);
        const int4 a0 = ap[0];
        const int4 a1 = ap[1];
        s_a[m][0][k] = (uint32_t) a0.x; s_a[m][1][k] = (uint32_t) a0.y;
        s_a[m][2][k] = (uint32_t) a0.z; s_a[m][3][k] = (uint32_t) a0.w;
        s_a[m][4][k] = (uint32_t) a1.x; s_a[m][5][k] = (uint32_t) a1.y;
        s_a[m][6][k] = (uint32_t) a1.z; s_a[m][7][k] = (uint32_t) a1.w;
    }

    const bool gather = tid < NPG;
    const int  p      = tid;
    const int  vr0    = (2 * p) / T;
    const int  vr1    = (2 * p + 1) / T;
    const int  vt0    = (2 * p) % T;
    const int  vt1    = (2 * p + 1) % T;
    float xs0 = 0.0f, xs1 = 0.0f;
    if (gather) {
        xs0 = job.seg[si].xscale[vt0];
        xs1 = job.seg[si].xscale[vt1];
    }

    const half2 magic = __float2half2_rn(fn_wq<8>::magic);
    for (int tile = blockIdx.x - b0; tile < ntiles; tile += nb) {
        const fn_dense_seg & sg = job.seg[si_mem];
        constexpr int SBK = fn_wq<8>::sblk / 16;
        const uint4 * wr = (const uint4 *) sg.W + (size_t) tile * (R * NT * S) + k;
        const half *  dr = sg.D + (size_t) tile * (R * NT * S / SBK) + k / SBK;
        uint4 v[R];
        half  d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(wr + r * (NT * S));
            d[r] = dr[r * (NT * S / SBK)];
        }
        float rs0 = 0.0f, rs1 = 0.0f;
        if (gather) {
            rs0 = sg.rowscale[tile * R + vr0];
            rs1 = sg.rowscale[tile * R + vr1];
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            half s[(R / 2) * T];
#pragma unroll
            for (int r = 0; r < R / 2; ++r) {
                half2 w[8];
                fn_wq<8>::decode(v[h * (R / 2) + r], magic, w);
                const half drh = d[h * (R / 2) + r];
#pragma unroll
                for (int t = 0; t < T_REG; ++t) {
                    half2 acc = __hmul2(w[0], a_lo[t][0]);
#pragma unroll
                    for (int c = 1; c < 8; ++c) {
                        acc = __hfma2(w[c], a_lo[t][c], acc);
                    }
                    s[r * T + t] = __hmul(__hadd(__low2half(acc), __high2half(acc)), drh);
                }
#pragma unroll
                for (int m = 0; m < T_SMEM; ++m) {
                    half2 acc = __hmul2(w[0], fn_h2((int) s_a[m][0][k]));
#pragma unroll
                    for (int c = 1; c < 8; ++c) {
                        acc = __hfma2(w[c], fn_h2((int) s_a[m][c][k]), acc);
                    }
                    s[r * T + T_REG + m] = __hmul(__hadd(__low2half(acc), __high2half(acc)), drh);
                }
                if constexpr (T == 8) {
                    const int4 * ap7 = (const int4 *) (sg.X + (int64_t) 7 * sg.xstride + k * 8);
                    const int4 a0 = __ldg(ap7 + 0);
                    const int4 a1 = __ldg(ap7 + 1);
                    half2 acc = __hmul2(w[0], fn_h2(a0.x));
                    acc = __hfma2(w[1], fn_h2(a0.y), acc);
                    acc = __hfma2(w[2], fn_h2(a0.z), acc);
                    acc = __hfma2(w[3], fn_h2(a0.w), acc);
                    acc = __hfma2(w[4], fn_h2(a1.x), acc);
                    acc = __hfma2(w[5], fn_h2(a1.y), acc);
                    acc = __hfma2(w[6], fn_h2(a1.z), acc);
                    acc = __hfma2(w[7], fn_h2(a1.w), acc);
                    s[r * T + 7] = __hmul(__hadd(__low2half(acc), __high2half(acc)), drh);
                }
            }
            int pr[NPG / 2];
#pragma unroll
            for (int q = 0; q < NPG / 2; ++q) {
                pr[q] = fn_i2(__halves2half2(s[2 * q], s[2 * q + 1]));
            }
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
#pragma unroll
                for (int q = 0; q < NPG / 2; ++q) {
                    pr[q] = fn_i2(__hadd2(fn_h2(pr[q]), fn_h2(__shfl_xor_sync(0xffffffff, pr[q], off))));
                }
            }
            if (tid % WARP_SIZE == 0) {
#pragma unroll
                for (int q = 0; q < NPG / 2; ++q) {
                    s_part[h * (NPG / 2) + q][tid / WARP_SIZE] = pr[q];
                }
            }
        }
        __syncthreads();
        if (gather) {
            const fn_dense_seg & so = job.seg[si_mem];
            const float2 f = fn_gather_few(&s_part[p][0], NSP);
            so.dst[vt0 * so.dst_stride + tile * R + vr0] = f.x * rs0 * xs0;
            so.dst[vt1 * so.dst_stride + tile * R + vr1] = f.y * rs1 * xs1;
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(job);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int N, int R, int TPR, int BPS, int Q>
static void fn_dense_launch_seg(const int s, const int grid, cudaStream_t stream, const fn_dense_job & job) {
    if constexpr (Q == 8 && TPR == 128 && (N == 7 || N == 8)) {
        if (fn_dense_t78_smem_enabled()) {
            if (s == 1) {
                fn_dense_p8_smem<N, 8, 128, 4, 1><<<grid, 128, 0, stream>>>(job);
            } else if (s == 2) {
                fn_dense_p8_smem<N, 8, 128, 4, 2><<<grid, 128, 0, stream>>>(job);
            } else {
                fn_dense_p8_smem<N, 8, 128, 4, 4><<<grid, 128, 0, stream>>>(job);
            }
            return;
        }
    }
    if (s == 1) {
        fn_dense_p8<N, R, TPR, 1, BPS, 1, Q><<<grid, TPR, 0, stream>>>(job);
    } else if (s == 2) {
        fn_dense_p8<N, R, TPR, 1, BPS, 2, Q><<<grid, TPR, 0, stream>>>(job);
    } else {
        fn_dense_p8<N, R, TPR, 1, BPS, 4, Q><<<grid, TPR, 0, stream>>>(job);
    }
}

#define FN_DENSE_DEFINE_LAUNCH(name, table, Q)                                                                        \
static void name(const int nt, const fn_dense_geom & gm, const fn_dense_job & job, const int grid, cudaStream_t stream) { \
    GGML_ASSERT(gm.s == 1 || gm.tpr == 128 || gm.tpr == 160);                                                         \
    switch (nt) {                                                                                                     \
        table(FN_DENSE_ROW_CASE_##Q)                                                                                  \
        default:                                                                                                      \
            GGML_ABORT("fatal error");                                                                                \
    }                                                                                                                 \
    CUDA_CHECK(cudaGetLastError());                                                                                   \
}

#define FN_DENSE_ROW_DISPATCH(N, Q, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128) \
        case N:                                                                                                       \
            switch (gm.tpr) {                                                                                         \
                case  16: fn_dense_p8<N, R16,   16, 8, B16,  1, Q><<<grid, 8*16, 0, stream>>>(job); break;            \
                case  20: fn_dense_p8<N, R20,   20, 8, B20,  1, Q><<<grid, 8*20, 0, stream>>>(job); break;            \
                case  32: fn_dense_p8<N, R32,   32, 4, B32,  1, Q><<<grid, 4*32, 0, stream>>>(job); break;            \
                case  40: fn_dense_p8<N, R40,   40, 4, B40,  1, Q><<<grid, 4*40, 0, stream>>>(job); break;            \
                case 128: fn_dense_launch_seg<N, R128, 128, B128, Q>(gm.s, grid, stream, job); break;                 \
                case 160: fn_dense_launch_seg<N, R160, 160, B160, Q>(gm.s, grid, stream, job); break;                 \
                case 192: fn_dense_p8<N, R192, 192, 1, B192, 1, Q><<<grid, 192, 0, stream>>>(job); break;             \
                default:  fn_dense_p8<N, R384, 384, 1, B384, 1, Q><<<grid, 384, 0, stream>>>(job); break;             \
            }                                                                                                         \
            break;

#define FN_DENSE_ROW_CASE_8(N, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128) \
    FN_DENSE_ROW_DISPATCH(N, 8, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128)
#define FN_DENSE_ROW_CASE_4(N, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128) \
    FN_DENSE_ROW_DISPATCH(N, 4, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128)
#define FN_DENSE_ROW_CASE_5(N, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128) \
    FN_DENSE_ROW_DISPATCH(N, 5, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128)
#define FN_DENSE_ROW_CASE_9(N, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128) \
    FN_DENSE_ROW_DISPATCH(N, 9, R20, B20, R40, B40, R160, B160, R192, B192, R384, B384, R16, B16, R32, B32, R128, B128)

FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p8,    FN_DENSE_TABLE,    8)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p4,    FN_DENSE_TABLE_P4, 4)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_p4s16, FN_DENSE_TABLE_P4, 5)
FN_DENSE_DEFINE_LAUNCH(fn_dense_launch_mixed, FN_DENSE_TABLE_P4, 9)

#undef FN_DENSE_ROW_CASE_9
#undef FN_DENSE_ROW_CASE_5
#undef FN_DENSE_ROW_CASE_4
#undef FN_DENSE_ROW_CASE_8
#undef FN_DENSE_ROW_DISPATCH
#undef FN_DENSE_DEFINE_LAUNCH

static void fn_dense_launch(const int nt, const fn_dense_geom & gm, const fn_dense_job & job, const int grid, const int q, cudaStream_t stream) {
    if (q == 9) {
        fn_dense_launch_mixed(nt, gm, job, grid, stream);
    } else if (q == 5) {
        fn_dense_launch_p4s16(nt, gm, job, grid, stream);
    } else if (q == 4) {
        fn_dense_launch_p4(nt, gm, job, grid, stream);
    } else {
        fn_dense_launch_p8(nt, gm, job, grid, stream);
    }
}

// one mat-vec of a launch
struct fn_dense_part {
    const char *  w;          // planar weights [w_rows x cols]
    int64_t       rows, cols;
    int64_t       w_rows;     // total repacked rows in w (rows + tail_rows)
    const float * rowscale;
    int           q = 8;      // the code width: 8 (P8), 4 (P4), 5 (P4 with a scale per 16 columns)
    int           part;       // which of the row's parts (S > 1)
    const half *  X;          // activations: [T][xstride halves]
    int           xstride;
    const float * xscale;
    float *       dst;
    int           dst_stride;
};

// n mat-vecs of the same row width and code width in one launch
static void fn_dense_q(const int nt, const fn_dense_part * parts, const int n, const int nsm, cudaStream_t stream) {
    GGML_ASSERT(n >= 1 && n <= FN_MAX_SEG);
    int q = parts[0].q;
    for (int i = 1; i < n; ++i) {
        if (parts[i].q != parts[0].q) {
            q = 9; // mixed widths: the kernel that reads the width per segment
        }
    }
    fn_dense_geom gm;
    GGML_ASSERT(fn_dense_geometry(parts[0].cols, &gm, nt, q != 8));
    const int tile_rows = gm.g*gm.r;
    int ntiles[FN_MAX_SEG];
    int total = 0;
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(parts[i].cols == parts[0].cols && parts[i].rows % tile_rows == 0 && parts[i].part < gm.s);
        ntiles[i] = (int) (parts[i].rows/tile_rows);
        total    += ntiles[i];
    }
    // the blocks of a segment by its share of the tiles, at least one
#ifdef FN_STANDALONE
    extern int g_fn_grid_max;
    const int grid = std::max(n, std::min(total, g_fn_grid_max > 0 ? g_fn_grid_max : nsm*gm.bps));
#else
    const int grid = std::max(n, std::min(total, nsm*gm.bps));
#endif
    int nb[FN_MAX_SEG];
    int used = 0;
    for (int i = 0; i < n; ++i) {
        nb[i] = std::min(ntiles[i], std::max(1, (int) ((int64_t) grid*ntiles[i]/total)));
        used += nb[i];
    }
    while (used != grid) {
        // one block more where a block has the most tiles, one less where it has the fewest
        int best = -1;
        for (int i = 0; i < n; ++i) {
            if (used < grid ? nb[i] >= ntiles[i] : nb[i] <= 1) {
                continue;
            }
            if (best < 0 || (used < grid ? (int64_t) ntiles[i]*nb[best] > (int64_t) ntiles[best]*nb[i]
                                         : (int64_t) ntiles[i]*nb[best] < (int64_t) ntiles[best]*nb[i])) {
                best = i;
            }
        }
        GGML_ASSERT(best >= 0);
        nb[best] += used < grid ? 1 : -1;
        used     += used < grid ? 1 : -1;
    }
    fn_dense_job job;
    int end = 0;
    for (int i = 0; i < FN_MAX_SEG; ++i) {
        fn_dense_seg & sg = job.seg[i];
        if (i >= n) {
            sg = job.seg[n - 1];
            sg.ntiles    = 0;
            sg.block_end = grid;
            continue;
        }
        const fn_dense_part & pt  = parts[i];
        const int             wb  = pt.q == 8 ? fn_wq<8>::bytes : fn_wq<4>::bytes; // per 16 columns
        const int             sbk = pt.q == 5 ? 1 : 2;                              // threads per block scale
        end += nb[i];
        sg.W          = pt.w + (size_t) pt.part*gm.tpr*wb;
        sg.D          = (const half *) (pt.w + pt.w_rows*pt.cols*wb/16) + (size_t) pt.part*(gm.tpr/sbk);
        sg.q          = pt.q;
        sg.rowscale   = pt.rowscale;
        sg.X          = (const half2 *) pt.X;
        sg.xscale     = pt.xscale;
        sg.dst        = pt.dst;
        sg.xstride    = pt.xstride/2;
        sg.dst_stride = pt.dst_stride;
        sg.ntiles     = ntiles[i];
        sg.block_end  = end;
    }
    fn_dense_launch(nt, gm, job, grid, q, stream);
}

// n mat-vecs of the same row width in one launch, of one code width (the specialized kernels) or of several (the
// mixed kernel; GGML_CUDA_FN_MIXED=0 launches once per width instead)
static void fn_dense(const int nt, const fn_dense_part * parts, const int n, const int nsm, cudaStream_t stream) {
    GGML_ASSERT(n >= 1 && n <= FN_MAX_SEG);
    static const bool mixed = getenv("GGML_CUDA_FN_MIXED") == nullptr || atoi(getenv("GGML_CUDA_FN_MIXED")) != 0;
    if (mixed) {
        fn_dense_q(nt, parts, n, nsm, stream);
        return;
    }
    fn_dense_part group[FN_MAX_SEG];
    static const int widths[3] = { 8, 4, 5 };
    for (int pass = 0; pass < 3; ++pass) {
        int m = 0;
        for (int i = 0; i < n; ++i) {
            if (parts[i].q == widths[pass]) {
                group[m++] = parts[i];
            }
        }
        if (m == n) {
            fn_dense_q(nt, parts, n, nsm, stream);
            return;
        }
        if (m > 0) {
            fn_dense_q(nt, group, m, nsm, stream);
        }
    }
}

// out[t][i] = epilogue(sum over the np parts of parts[p][t][i]), one block per token: as floats, and as fp16
// activations with their scale if X is not null. A thread's U values of all parts are loaded together: summed as
// they arrive, a value is a chain of np memory latencies, and the kernel is a few such chains long (7.5 us for
// 320 values of 4 parts).
#define FN_SUM_U 4
static __global__ void fn_sum_parts(const float * __restrict__ parts, const int np, const int n, const int epi, const float es,
                                    const float eb, float * __restrict__ dst, const int dst_stride, const float gain,
                                    half * __restrict__ X, float * __restrict__ xscale) {
    constexpr int U = FN_SUM_U;
    __shared__ float s_red[FN_ACT_TPB/WARP_SIZE];
    const int t  = blockIdx.x;
    const int nt = gridDim.x;
    float m = 0.0f;
    float keep[U]; // the values of the first U*FN_ACT_TPB, which are all of them for the activations of a read
    for (int i0 = 0; i0 < n; i0 += U*FN_ACT_TPB) {
        float v[U][FN_MAX_SEG];
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int q = 0; q < FN_MAX_SEG; ++q) {
                const int i = i0 + threadIdx.x + u*FN_ACT_TPB;
                v[u][q] = q < np && i < n ? parts[((int64_t) q*nt + t)*n + i] : 0.0f;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + threadIdx.x + u*FN_ACT_TPB;
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < FN_MAX_SEG; ++q) {
                if (q < np) {
                    a += v[u][q];
                }
            }
            a = fn_epilogue(a, epi, es, eb);
            if (i0 == 0) {
                keep[u] = a;
            }
            if (i < n) {
                dst[t*dst_stride + i] = a;
                m = fmaxf(m, fabsf(a));
            }
        }
    }
    if (X == nullptr) {
        return;
    }
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        s_red[threadIdx.x / WARP_SIZE] = m;
    }
    __syncthreads();
    m = 0.0f;
#pragma unroll
    for (int w = 0; w < FN_ACT_TPB/WARP_SIZE; ++w) {
        m = fmaxf(m, s_red[w]);
    }
    const float sc = m > 0.0f ? gain/m : 0.0f;
    if (n <= U*FN_ACT_TPB) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = threadIdx.x + u*FN_ACT_TPB;
            if (i < n) {
                X[(int64_t) t*n + i] = __float2half_rn(keep[u]*sc);
            }
        }
    } else {
        for (int i = threadIdx.x; i < n; i += FN_ACT_TPB) {
            X[(int64_t) t*n + i] = __float2half_rn(dst[t*dst_stride + i]*sc);
        }
    }
    if (threadIdx.x == 0) {
        xscale[t] = m > 0.0f ? m/gain : 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Planar Q6_K ("P6") mat-vec (T = 1..FN_MAX_T)

template <int T, int R, int TPR, int G, int BPS>
static __global__ void __launch_bounds__(G*TPR, BPS)
fn_mv_p6(const uint2 * __restrict__ QL, const uint32_t * __restrict__ QH,
         const int8_t * __restrict__ SC, const half * __restrict__ D,
         const half2 * __restrict__ X, const int xstride, const float * __restrict__ xscale,
         float * __restrict__ dst, const int dst_stride, const int rows, const int ntiles) {
#if defined(FP16_AVAILABLE)
    constexpr int NW = TPR >= WARP_SIZE ? TPR/WARP_SIZE : 1;
    __shared__ float s_part[TPR > WARP_SIZE ? G*R*T : 1][(NW | 1)];

    const int tid = threadIdx.x;
    const int g   = tid / TPR;
    const int k   = tid - g*TPR;
    const int nsb = TPR >> 4;

    half2 a[T][8];
    fn_load_act<T>(X, xstride, k, a);

    float xs_all[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        xs_all[t] = 0.0f;
    }
    if constexpr (TPR <= WARP_SIZE) {
        if (k == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                xs_all[t] = xscale[t];
            }
        }
    }
    const bool  gather = (TPR > WARP_SIZE) && (tid < G*R*T);
    const int   gg     = gather ? tid / (R*T) : 0;
    const int   rem    = gather ? tid - gg*(R*T) : 0;
    const int   vr     = rem / T;
    const int   vt     = rem - vr*T;
    const float xs_g   = gather ? xscale[vt] : 0.0f;

    const half2 magic = __float2half2_rn(1056.0f);

    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int row_base = tile*(G*R) + g;
        uint2    v_ql[R];
        uint32_t v_qh[R];
        int8_t   v_sc[R];
        half     v_d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int    row = row_base + r*G;
            const int    rc  = row < rows ? row : rows - 1;
            const size_t idx = (size_t) rc*TPR + k;
            v_ql[r] = __ldg(QL + idx);
            v_qh[r] = __ldg(QH + idx);
            v_sc[r] = __ldg(SC + idx);
            v_d[r]  = __ldg(D  + (size_t) rc*nsb + (k >> 4));
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            half2 w[8];
            fn_p6_decode(v_ql[r], v_qh[r], magic, w);
            const float ds = __half2float(v_d[r])*(float) v_sc[r];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                half2 acc = __hmul2(w[0], a[t][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    acc = __hfma2(w[c], a[t][c], acc);
                }
                float dot = __half2float(__hadd(__low2half(acc), __high2half(acc)))*ds;
                if constexpr (TPR <= WARP_SIZE) {
#pragma unroll
                    for (int off = TPR/2; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffff, dot, off);
                    }
                    const int row = row_base + r*G;
                    if (k == 0 && row < rows) {
                        dst[(size_t) t*dst_stride + row] = dot*xs_all[t];
                    }
                } else {
#pragma unroll
                    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffff, dot, off);
                    }
                    if ((k & (WARP_SIZE - 1)) == 0) {
                        s_part[(g*R + r)*T + t][k / WARP_SIZE] = dot;
                    }
                }
            }
        }

        if constexpr (TPR > WARP_SIZE) {
            __syncthreads();
            if (gather) {
                const int row = tile*(G*R) + vr*G + gg;
                if (row < rows) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) {
                        sum += s_part[tid][w];
                    }
                    dst[(size_t) vt*dst_stride + row] = sum*xs_g;
                }
            }
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(QL, QH, SC, D, X, xstride, xscale, dst, dst_stride, rows, ntiles);
    NO_DEVICE_CODE;
#endif
}

template <int T>
static __global__ void __launch_bounds__(128, 4)
fn_mv_p6_loop(const uint2 * __restrict__ QL, const uint32_t * __restrict__ QH,
              const int8_t * __restrict__ SC, const half * __restrict__ D,
              const half2 * __restrict__ X, const int xstride, const float * __restrict__ xscale,
              float * __restrict__ dst, const int dst_stride, const int rows, const int tpr, const int ntiles) {
#if defined(FP16_AVAILABLE)
    constexpr int R  = 4;
    constexpr int NW = 4;
    __shared__ float s_part[R*T][NW | 1];

    const int   tid   = threadIdx.x;
    const int   nsb   = tpr >> 4;
    const half2 magic = __float2half2_rn(1056.0f);
    const float xs_g  = tid < R*T ? xscale[tid % T] : 0.0f;

    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int row_base = tile*R;
        float sumf[R][T] = {{0.0f}};

        for (int k = tid; k < tpr; k += 128) {
            uint2    v_ql[R];
            uint32_t v_qh[R];
            int8_t   v_sc[R];
            half     v_d[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int    rc  = row_base + r < rows ? row_base + r : rows - 1;
                const size_t idx = (size_t) rc*tpr + k;
                v_ql[r] = __ldg(QL + idx);
                v_qh[r] = __ldg(QH + idx);
                v_sc[r] = __ldg(SC + idx);
                v_d[r]  = __ldg(D  + (size_t) rc*nsb + (k >> 4));
            }
            half2 w[R][8];
            float ds[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                fn_p6_decode(v_ql[r], v_qh[r], magic, w[r]);
                ds[r] = __half2float(v_d[r])*(float) v_sc[r];
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 * ap = (const int4 *) (X + (int64_t) t*xstride + k*8);
                const int4 a0 = ap[0];
                const int4 a1 = ap[1];
                const half2 at[8] = {
                    fn_h2(a0.x), fn_h2(a0.y), fn_h2(a0.z), fn_h2(a0.w),
                    fn_h2(a1.x), fn_h2(a1.y), fn_h2(a1.z), fn_h2(a1.w)
                };
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    half2 acc = __hmul2(w[r][0], at[0]);
#pragma unroll
                    for (int c = 1; c < 8; ++c) {
                        acc = __hfma2(w[r][c], at[c], acc);
                    }
                    sumf[r][t] += __half2float(__hadd(__low2half(acc), __high2half(acc)))*ds[r];
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = sumf[r][t];
#pragma unroll
                for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffff, v, off);
                }
                if ((tid & (WARP_SIZE - 1)) == 0) {
                    s_part[r*T + t][tid / WARP_SIZE] = v;
                }
            }
        }
        __syncthreads();
        if (tid < R*T) {
            const int row = row_base + tid / T;
            if (row < rows) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    s += s_part[tid][w];
                }
                dst[(size_t) (tid % T)*dst_stride + row] = s*xs_g;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(QL, QH, SC, D, X, xstride, xscale, dst, dst_stride, rows, tpr, ntiles);
    NO_DEVICE_CODE;
#endif
}

#ifndef FN_STANDALONE

template <int T, int R, int BPS128, int BPS256>
static void fn_p6_launch_t(const char * w_base, const int rows, const int cols, const fn_act_slot & x,
                           float * dst, const int dst_stride, const int nsm, cudaStream_t stream) {
    const int64_t    nblk = (int64_t) rows*(cols/256);
    const uint2 *    QL   = (const uint2 *)    w_base;
    const uint32_t * QH   = (const uint32_t *) (w_base + (size_t) nblk*128);
    const int8_t *   SC   = (const int8_t *)   (w_base + (size_t) nblk*192);
    const half *     Dp   = (const half *)     (w_base + (size_t) nblk*208);
    const half2 *    Xp   = (const half2 *)    fn_act_X(x);
    const float *    xsp  = fn_act_xs(x);
    const int        xstr = x.n/2;
    const int        tpr  = cols/16;

    switch (tpr) {
        case 16: {
            const int ntiles = (rows + 8*R - 1)/(8*R);
            const int grid   = std::max(1, std::min(ntiles, nsm*BPS128));
            fn_mv_p6<T, R, 16, 8, BPS128><<<grid, 128, 0, stream>>>(QL, QH, SC, Dp, Xp, xstr, xsp, dst, dst_stride, rows, ntiles);
            break;
        }
        case 32: {
            const int ntiles = (rows + 4*R - 1)/(4*R);
            const int grid   = std::max(1, std::min(ntiles, nsm*BPS128));
            fn_mv_p6<T, R, 32, 4, BPS128><<<grid, 128, 0, stream>>>(QL, QH, SC, Dp, Xp, xstr, xsp, dst, dst_stride, rows, ntiles);
            break;
        }
        case 64: {
            const int ntiles = (rows + 2*R - 1)/(2*R);
            const int grid   = std::max(1, std::min(ntiles, nsm*BPS128));
            fn_mv_p6<T, R, 64, 2, BPS128><<<grid, 128, 0, stream>>>(QL, QH, SC, Dp, Xp, xstr, xsp, dst, dst_stride, rows, ntiles);
            break;
        }
        case 128: {
            const int ntiles = (rows + R - 1)/R;
            const int grid   = std::max(1, std::min(ntiles, nsm*BPS128));
            fn_mv_p6<T, R, 128, 1, BPS128><<<grid, 128, 0, stream>>>(QL, QH, SC, Dp, Xp, xstr, xsp, dst, dst_stride, rows, ntiles);
            break;
        }
        case 256: {
            const int ntiles = (rows + R - 1)/R;
            const int grid   = std::max(1, std::min(ntiles, nsm*BPS256));
            fn_mv_p6<T, R, 256, 1, BPS256><<<grid, 256, 0, stream>>>(QL, QH, SC, Dp, Xp, xstr, xsp, dst, dst_stride, rows, ntiles);
            break;
        }
        default: {
            const int ntiles = (rows + 3)/4;
            const int grid   = std::max(1, std::min(ntiles, nsm*4));
            fn_mv_p6_loop<T><<<grid, 128, 0, stream>>>(QL, QH, SC, Dp, Xp, xstr, xsp, dst, dst_stride, rows, tpr, ntiles);
            break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void fn_p6_dispatch(const int nt, const char * w_base, const int rows, const int cols, const fn_act_slot & x,
                           float * dst, const int dst_stride, const int nsm, cudaStream_t stream) {
    switch (nt) {
        case 1: fn_p6_launch_t<1, 8, 6, 3>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 2: fn_p6_launch_t<2, 8, 5, 2>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 3: fn_p6_launch_t<3, 8, 4, 2>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 4: fn_p6_launch_t<4, 8, 4, 2>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 5: fn_p6_launch_t<5, 4, 4, 2>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 6: fn_p6_launch_t<6, 4, 3, 1>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 7: fn_p6_launch_t<7, 4, 3, 1>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        case 8: fn_p6_launch_t<8, 4, 3, 1>(w_base, rows, cols, x, dst, dst_stride, nsm, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MUL_MAT

// codes: the planar weights where they are a copy (fn_plane_of), the tensor's own data otherwise
static fn_dense_part fn_dense_part_of(const ggml_tensor * w, const ggml_cuda_fn_plane & plane, const int part,
                                      const fn_act_slot & x, float * dst, const int64_t dst_stride, const char * codes = nullptr) {
    fn_dense_part pt;
    pt.w          = codes != nullptr ? codes : (const char *) w->data;
    pt.w_rows     = w->ne[1];
    pt.rows       = w->ne[1] - plane.tail_rows;
    pt.cols       = w->ne[0];
    pt.rowscale   = plane.rowscale;
    pt.q          = plane.q4 ? (plane.s16 ? 5 : 4) : 8;
    pt.part       = part;
    pt.X          = fn_act_X(x);
    pt.xstride    = x.n;
    pt.xscale     = fn_act_xs(x);
    pt.dst        = dst;
    pt.dst_stride = (int) dst_stride;
    return pt;
}

// The mat-vec of a matrix whose rows are several parts wide: one segment per part, then the sum of their outputs.
// x: activations of the nt vectors of all columns. Xo, xso (may be null): the output as activations.
static void fn_dense_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const fn_act_slot & x, const int nt,
                          const int epi, const float es, const float eb, float * dst, const int64_t dst_stride,
                          half * Xo, float * xso) {
    ggml_cuda_fn_plane plane;
    fn_dense_geom      gm;
    GGML_ASSERT(ggml_cuda_fn_planar(w, &plane) && fn_dense_geometry(w->ne[0], &gm, nt) && gm.s <= FN_MAX_SEG);
    const int rows = (int) (w->ne[1] - plane.tail_rows);
    GGML_ASSERT(x.n == w->ne[0]);
    ggml_cuda_pool_alloc<float> parts(ctx.pool(), (size_t) gm.s*nt*rows);
    fn_dense_part pt[FN_MAX_SEG];
    for (int c = 0; c < gm.s; ++c) {
        pt[c]   = fn_dense_part_of(w, plane, c, x, parts.get() + (size_t) c*nt*rows, rows);
        pt[c].X = fn_act_X(x) + (size_t) c*(x.n/gm.s);
    }
    fn_dense(nt, pt, gm.s, ggml_cuda_info().devices[ctx.device].nsm, ctx.stream());
    fn_sum_parts<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>(parts.get(), gm.s, rows, epi, es, eb, dst, (int) dst_stride,
                                                     fn_gain(rows), Xo, xso);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_fn_mul_mat_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    fn_dense_geom      gm;
    ggml_cuda_fn_plane plane;
    const char *       codes = nullptr;
    if (!fn_plane_of(src0, &codes, &plane) || plane.tail_rows != 0) {
        return false;
    }
    // a copy is for decode windows only: a wider batch reads the F32 weights
    if (src0->type == GGML_TYPE_F32 && src1->ne[1] > FN_MAX_T) {
        return false;
    }
    // a batch of vectors beyond ne[1] (the hyper-connection streams of a token) is one 2D batch when both sides are
    // contiguous: the weights are not batched, so every vector multiplies the same matrix
    const int64_t n_vec = src1->ne[1]*src1->ne[2]*src1->ne[3];
    const bool    flat  = src1->ne[2] == 1 && src1->ne[3] == 1 ? true : ggml_is_contiguous(src1) && src0->ne[2] == 1 && src0->ne[3] == 1;
    if (plane.p6) {
        return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
               n_vec <= 4*FN_MAX_T && flat && dst->ne[2] == src1->ne[2] && dst->ne[3] == src1->ne[3] &&
               src1->nb[0] == sizeof(float) && src1->ne[0] == src0->ne[0] && ggml_is_contiguous(dst) &&
               src0->ne[0] >= 256 && src0->ne[0] <= 32768 && src0->ne[0] % 256 == 0;
    }
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           n_vec <= 4*FN_MAX_T && flat && dst->ne[2] == src1->ne[2] && dst->ne[3] == src1->ne[3] &&
           src1->nb[0] == sizeof(float) && src1->ne[0] == src0->ne[0] && ggml_is_contiguous(dst) &&
           fn_dense_geometry(src0->ne[0], &gm);
}

// The segment of a router's second copy, if node is a router's MUL_MAT. Its output goes to a buffer of the context
// that the routing kernel adds to the node's (ggml_cuda_fn_router_rest); returns the number of segments (0 or 1).
static int fn_router_rest(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const fn_act_slot & x, fn_dense_part * pt) {
    ggml_cuda_fn_plane plane;
    const char *       codes = nullptr;
    if (!fn_plane_rest(node->src[0], &codes, &plane)) {
        return 0;
    }
    const int64_t rows = node->src[0]->ne[1];
    if (ctx.fn_router_mem == nullptr || ctx.fn_router_rows < rows) {
        ggml_cuda_set_device(ctx.device);
        if (ctx.fn_router_mem != nullptr) {
            ctx.retired_mem.push_back(ctx.fn_router_mem); // captured graphs may still write it
        }
        CUDA_CHECK(cudaMalloc((void **) &ctx.fn_router_mem, (size_t) FN_MAX_T*rows*sizeof(float)));
        ctx.fn_router_rows = rows;
    }
    *pt = fn_dense_part_of(node->src[0], plane, 0, x, ctx.fn_router_mem, rows, codes);
    ctx.fn_router_node = node;
    return 1;
}

const float * ggml_cuda_fn_router_rest(ggml_backend_cuda_context & ctx, const ggml_tensor * logits) {
    return ctx.fn_router_node == logits ? ctx.fn_router_mem : nullptr;
}

void ggml_cuda_fn_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_fn_plane plane;
    fn_dense_geom      gm;
    const char *       codes = nullptr;
    GGML_ASSERT(fn_plane_of(src0, &codes, &plane));
    const int     cols  = (int) src0->ne[0];
    const int     nsm   = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t s1    = src1->nb[1]/sizeof(float);
    const int64_t sd    = dst->nb[1]/sizeof(float);
    const int64_t n_vec = src1->ne[1]*src1->ne[2]*src1->ne[3]; // contiguous beyond ne[1], see ggml_cuda_fn_mul_mat_supported

    if (plane.p6) {
        const int rows = (int) src0->ne[1];
        if (n_vec <= FN_MAX_T) {
            const int    nt = (int) n_vec;
            const auto & x  = fn_act_get(ctx, src1, (const float *) src1->data, s1, cols, nt);
            fn_p6_dispatch(nt, codes, rows, cols, x, (float *) dst->data, (int) sd, nsm, ctx.stream());
            return;
        }
        fn_act_slot x;
        ggml_cuda_pool_alloc<char> xm(ctx.pool(), (size_t) FN_MAX_T*cols*sizeof(half) + FN_MAX_T*sizeof(float));
        x.mem = xm.get();
        x.n   = cols;
        for (int64_t c0 = 0; c0 < n_vec; c0 += FN_MAX_T) {
            const int nt = (int) std::min<int64_t>(FN_MAX_T, n_vec - c0);
            fn_act_h16<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>((const float *) src1->data + c0*s1, s1, cols, fn_gain(cols), fn_act_X(x), fn_act_xs(x));
            fn_p6_dispatch(nt, codes, rows, cols, x, (float *) dst->data + c0*sd, (int) sd, nsm, ctx.stream());
        }
        return;
    }

    GGML_ASSERT(fn_dense_geometry(src0->ne[0], &gm));

    if (n_vec <= FN_MAX_T) {
        const int    nt = (int) n_vec;
        const auto & x  = fn_act_get(ctx, src1, (const float *) src1->data, s1, cols, nt);
        if (gm.s > 1) {
            fn_dense_wide(ctx, src0, x, nt, FN_EPI_NONE, 0.0f, 0.0f, (float *) dst->data, sd, nullptr, nullptr);
            return;
        }
        fn_dense_part pt[2] = { fn_dense_part_of(src0, plane, 0, x, (float *) dst->data, sd, codes) };
        fn_dense(nt, pt, 1 + fn_router_rest(ctx, dst, x, pt + 1), nsm, ctx.stream());
        return;
    }
    // wider batches in passes; their activations are not kept
    fn_act_slot x;
    ggml_cuda_pool_alloc<char> xm(ctx.pool(), (size_t) FN_MAX_T*cols*sizeof(half) + FN_MAX_T*sizeof(float));
    x.mem = xm.get();
    x.n   = cols;
    for (int64_t c0 = 0; c0 < n_vec; c0 += FN_MAX_T) {
        const int nt = (int) std::min<int64_t>(FN_MAX_T, n_vec - c0);
        fn_act_h16<<<nt, FN_ACT_TPB, 0, ctx.stream()>>>((const float *) src1->data + c0*s1, s1, cols, fn_gain(cols), fn_act_X(x), fn_act_xs(x));
        if (gm.s > 1) {
            fn_dense_wide(ctx, src0, x, nt, FN_EPI_NONE, 0.0f, 0.0f, (float *) dst->data + c0*sd, sd, nullptr, nullptr);
            continue;
        }
        const fn_dense_part pt = fn_dense_part_of(src0, plane, 0, x, (float *) dst->data + c0*sd, sd);
        fn_dense(nt, &pt, 1, nsm, ctx.stream());
    }
}

// Consecutive MUL_MAT nodes from node i that read the same vector with planar weights of the same row width: they
// are one launch. Returns their number, 0 if there are less than two.
int ggml_cuda_fn_mul_mat_run_match(const ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_fn_enabled()) {
        return 0;
    }
    const ggml_tensor * first = cgraph->nodes[i];
    int n     = 0;
    int n_seg = 0; // a router is two
    while (i + n < cgraph->n_nodes) {
        const ggml_tensor * node = cgraph->nodes[i + n];
        fn_dense_geom      gm;
        ggml_cuda_fn_plane plane;
        const char *       codes = nullptr;
        if (node->op != GGML_OP_MUL_MAT || node->src[1] != first->src[1] || node->src[0]->ne[0] != first->src[0]->ne[0] ||
            node->src[1]->ne[1] > FN_MAX_T || node->flags != first->flags || ggml_is_empty(node) ||
            !fn_plane_of(node->src[0], &codes, &plane) || plane.p6 ||
            !ggml_cuda_fn_mul_mat_supported(node->src[0], node->src[1], node) ||
            !fn_dense_geometry(node->src[0]->ne[0], &gm) || gm.s != 1) {
            break;
        }
        const int segs = fn_plane_rest(node->src[0], &codes, &plane) ? 2 : 1;
        if (n_seg + segs > FN_MAX_SEG) {
            break;
        }
        n_seg += segs;
        ++n;
    }
    return n >= 2 ? n : 0;
}

void ggml_cuda_fn_mul_mat_run(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    const ggml_tensor * src1 = nodes[0]->src[1];
    const int    nt = (int) src1->ne[1];
    const auto & x  = fn_act_get(ctx, src1, (const float *) src1->data, src1->nb[1]/sizeof(float), (int) src1->ne[0], nt);
    fn_dense_part pt[FN_MAX_SEG + 1];
    int n_seg = 0;
    for (int j = 0; j < n; ++j) {
        ggml_cuda_fn_plane plane;
        const char *       codes = nullptr;
        GGML_ASSERT(fn_plane_of(nodes[j]->src[0], &codes, &plane) && n_seg < FN_MAX_SEG);
        pt[n_seg++] = fn_dense_part_of(nodes[j]->src[0], plane, 0, x, (float *) nodes[j]->data, nodes[j]->nb[1]/sizeof(float), codes);
        n_seg += fn_router_rest(ctx, nodes[j], x, pt + n_seg);
    }
    GGML_ASSERT(n_seg <= FN_MAX_SEG);
    fn_dense(nt, pt, n_seg, ggml_cuda_info().devices[ctx.device].nsm, ctx.stream());
}

// graph_optimize: the MUL_MAT nodes that read the same vector become neighbours (a later one moves up behind the
// first: all it needs is that vector), so that ggml_cuda_fn_mul_mat_run_match finds them.
void ggml_cuda_fn_reorder(ggml_cgraph * cgraph) {
    if (!ggml_cuda_fn_enabled()) {
        return;
    }
    const int max_dist = 96;
    auto candidate = [](const ggml_tensor * node) {
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        return node->op == GGML_OP_MUL_MAT && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q4_16) && w->ne[2] == 1 && w->ne[3] == 1 &&
               x->type == GGML_TYPE_F32 && x->ne[1] <= FN_MAX_T && x->ne[2] == 1 && x->ne[3] == 1 &&
               fn_dense_geometry(w->ne[0]) && w->ne[0]/16 != 640 && w->ne[0]/16 != 512;
    };
    // A router takes the shared expert's gate and up into its launch. Not in a prompt graph, where only the last
    // layer is decode-sized: its order would differ from the graph the allocation was reserved with.
    bool routers = true;
    for (int i = 0; i < cgraph->n_nodes && routers; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        routers = node->op != GGML_OP_MUL_MAT_ID || node->src[2]->ne[1] <= FN_MAX_T;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!candidate(cgraph->nodes[i]) && !(routers && fn_router_like(cgraph, i))) {
            continue;
        }
        const ggml_tensor * first = cgraph->nodes[i];
        int n = 1;
        while (i + n < cgraph->n_nodes && n < FN_MAX_SEG && candidate(cgraph->nodes[i + n]) &&
               cgraph->nodes[i + n]->src[1] == first->src[1] && cgraph->nodes[i + n]->src[0]->ne[0] == first->src[0]->ne[0]) {
            ++n;
        }
        for (int j = i + n; j < cgraph->n_nodes && j <= i + max_dist && n < FN_MAX_SEG; ++j) {
            ggml_tensor * node = cgraph->nodes[j];
            if (!candidate(node) || node->src[1] != first->src[1] || node->src[0]->ne[0] != first->src[0]->ne[0]) {
                continue;
            }
            for (int q = j; q > i + n; --q) {
                cgraph->nodes[q] = cgraph->nodes[q - 1];
            }
            cgraph->nodes[i + n] = node;
            ++n;
        }
        i += n - 1;
    }
}

#endif // FN_STANDALONE

// ---------------------------------------------------------------------------------------------------------------
// the hyper-connection read (see hc-mix.cuh for the math), planar weights
//   norm: one block per token; thread i owns the values [4i, 4i + 4) of the four streams, in registers. It also
//         writes the fp16 activations of xn for the down mat-vec and the scale of the read's output for the up kernel
//   down: the dense mat-vec, a segment per stream (a block then loads the activations of one stream, not of all
//         four: they were as many bytes as the weights), and the sum of the four with the SiLU, as activations
//   up:   the dense mat-vec with the rows of a tile taken from all four streams, so that the block that computes a
//         column's four gates also sums them; it writes the output as fp32 and as fp16 activations

#define FN_HC         4    // streams
#define FN_HCN_MAX_NW 32   // warps of a norm block: n_embd <= 4096

// what the norm writes besides xn (any of them may be null)
struct fn_hc_norm_out {
    half *  X;          // fp16 activations of xn: [nt][hc*n_embd]
    float * xs;         // their scales: [nt]
    float * xs_mixed;   // the scales of the read's output: [nt]
    float   mix_scale;  // |scale of the read| / gain of its output
};

// Block-wide reductions of N values per thread, for blocks of up to FN_HCN_MAX_NW warps: the warps reduce, the
// first warp reduces their results, one thread applies `fin` to each total and every thread reads the results.
//   - a thread that summed the warp results itself would do one shared-memory load per warp and value: with 20
//     warps that kept the load/store units of the SM busy for most of the kernel;
//   - what follows a reduction is mostly divisions, square roots and exponentials of the totals, which the SM
//     computes on 16 units: done by every thread they cost more than the reduction.
// s_w: [N][FN_HCN_MAX_NW], s_tot: [N]; two barriers.
template <int N, bool is_max, typename F>
static __device__ __forceinline__ void fn_block_reduce(float v[N], float (* s_w)[FN_HCN_MAX_NW], float * s_tot, const F fin) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int nw   = blockDim.x / WARP_SIZE;
#pragma unroll
    for (int c = 0; c < N; ++c) {
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffff, v[c], off);
            v[c] = is_max ? fmaxf(v[c], o) : v[c] + o;
        }
        if (lane == 0) {
            s_w[c][warp] = v[c];
        }
    }
    __syncthreads();
    if (warp == 0) {
        float x[N];
#pragma unroll
        for (int c = 0; c < N; ++c) {
            x[c] = lane < nw ? s_w[c][lane] : 0.0f; // the maxima are of magnitudes
#pragma unroll
            for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                const float o = __shfl_xor_sync(0xffffffff, x[c], off);
                x[c] = is_max ? fmaxf(x[c], o) : x[c] + o;
            }
        }
        if (lane == 0) {
            fin(x);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                s_tot[c] = x[c];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < N; ++c) {
        v[c] = s_tot[c];
    }
}

// r[c]: this thread's four values of stream c, g[c]: their norm weights (the caller loads them with its other
// inputs: a load issued after the barriers below would add its latency to the kernel).
// xn = r*w_norm*rsqrt(mean(r^2) + eps) over each stream of the token.
static __device__ __forceinline__ void fn_hc_norm_part(const float4 r[FN_HC], const float4 g[FN_HC], const int n_embd,
                                                       const float eps, float * xn_t, const int64_t sxn_c,
                                                       const fn_hc_norm_out o, const int t,
                                                       float (* s_w)[FN_HCN_MAX_NW], float * s_tot) {
    const int i = threadIdx.x;
    float ss[FN_HC];
#pragma unroll
    for (int c = 0; c < FN_HC; ++c) {
        ss[c] = r[c].x*r[c].x + r[c].y*r[c].y + r[c].z*r[c].z + r[c].w*r[c].w;
    }
    // the totals become the factors rsqrt(mean + eps)
    fn_block_reduce<FN_HC, false>(ss, s_w, s_tot, [=](float * x) {
#pragma unroll
        for (int c = 0; c < FN_HC; ++c) {
            x[c] = rsqrtf(x[c]/n_embd + eps);
        }
    });
    float4 v[FN_HC];
    float  mx[2] = { 0.0f, 0.0f };                       // max |xn|, max over d of sum over the streams of |xn|
    float4 b     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < FN_HC; ++c) {
        v[c] = make_float4(r[c].x*g[c].x*ss[c], r[c].y*g[c].y*ss[c], r[c].z*g[c].z*ss[c], r[c].w*g[c].w*ss[c]);
        *(float4 *) (xn_t + c*sxn_c + 4*i) = v[c];
        b = make_float4(b.x + fabsf(v[c].x), b.y + fabsf(v[c].y), b.z + fabsf(v[c].z), b.w + fabsf(v[c].w));
        mx[0] = fmaxf(mx[0], fmaxf(fmaxf(fabsf(v[c].x), fabsf(v[c].y)), fmaxf(fabsf(v[c].z), fabsf(v[c].w))));
    }
    if (o.xs == nullptr) {
        return;
    }
    mx[1] = fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w));
    // The down mat-vec reads the four streams of a token as one vector of hc*n_embd values. The maximum becomes the
    // factor of its activations; the scales are written by the one thread that has the totals.
    const float gain = 400.0f/(FN_HC*n_embd);
    fn_block_reduce<2, true>(mx, s_w, s_tot, [=](float * x) {
        o.xs[t] = x[0] > 0.0f ? x[0]/gain : 0.0f;
        if (o.xs_mixed != nullptr) {
            // |mixed[d]| <= |scale| * sum_c |xn[c][d]|: the gates are sigmoids
            o.xs_mixed[t] = x[1]*o.mix_scale;
        }
        x[0] = x[0] > 0.0f ? gain/x[0] : 0.0f;
    });
    const float sc = mx[0];
#pragma unroll
    for (int c = 0; c < FN_HC; ++c) {
        // 8-byte stores
        const half2 h0 = __floats2half2_rn(v[c].x*sc, v[c].y*sc);
        const half2 h1 = __floats2half2_rn(v[c].z*sc, v[c].w*sc);
        *(uint2 *) (o.X + ((int64_t) t*FN_HC + c)*n_embd + 4*i) = make_uint2((unsigned int) fn_i2(h0), (unsigned int) fn_i2(h1));
    }
}

static __global__ void fn_hc_norm(const float * __restrict__ R, const int64_t sr_c, const int64_t sr_t,
                                  const float * __restrict__ wn, const int n_embd, const float eps,
                                  float * __restrict__ xn, const int64_t sxn_c, const int64_t sxn_t, const fn_hc_norm_out o) {
    __shared__ float s_w[FN_HC][FN_HCN_MAX_NW];
    __shared__ float s_tot[FN_HC];
    const int t = blockIdx.x;
    float4 r[FN_HC], g[FN_HC];
#pragma unroll
    for (int c = 0; c < FN_HC; ++c) {
        r[c] = *(const float4 *) (R + t*sr_t + c*sr_c + 4*threadIdx.x);
        g[c] = *(const float4 *) (wn + (int64_t) c*n_embd + 4*threadIdx.x);
    }
    fn_hc_norm_part(r, g, n_embd, eps, xn + t*sxn_t, sxn_c, o, t, s_w, s_tot);
}

// ---------------------------------------------------------------------------------------------------------------
// The output of a recurrent (gated delta net) layer before its projection:
//   y = rms_norm(x)*w * gate(z), over the 128 values of each head; the gate is a SiLU or a sigmoid
// as floats and as the activations of the projection. One block per token, one warp per head: a lane owns four
// values, the warp sums the squares with shuffles.
#define FN_GDN_HEAD 128

static __device__ __forceinline__ float fn_gate(const float z, const bool silu) {
    const float s = 1.0f/(1.0f + expf(-z));
    return silu ? z*s : s;
}

static __global__ void fn_gdn_out(const float * __restrict__ x, const int64_t sx_t, const float * __restrict__ z, const int64_t sz_t,
                                  const float * __restrict__ w, const float eps, const bool silu, const float gain,
                                  float * __restrict__ y, const int64_t sy_t, half * __restrict__ X, float * __restrict__ xscale) {
    __shared__ float s_w[1][FN_HCN_MAX_NW];
    __shared__ float s_tot[1];
    const int t    = blockIdx.x;
    const int lane = threadIdx.x % WARP_SIZE;
    const int n    = blockDim.x*4;
    const float4 x4 = *(const float4 *) (x + t*sx_t + 4*threadIdx.x);
    const float4 z4 = *(const float4 *) (z + t*sz_t + 4*threadIdx.x);
    const float4 w4 = *(const float4 *) (w + 4*lane);
    float ss = x4.x*x4.x + x4.y*x4.y + x4.z*x4.z + x4.w*x4.w;
#pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, off);
    }
    const float rs = rsqrtf(ss/FN_GDN_HEAD + eps);
    const float4 v = make_float4(x4.x*rs*w4.x*fn_gate(z4.x, silu), x4.y*rs*w4.y*fn_gate(z4.y, silu),
                                 x4.z*rs*w4.z*fn_gate(z4.z, silu), x4.w*rs*w4.w*fn_gate(z4.w, silu));
    *(float4 *) (y + t*sy_t + 4*threadIdx.x) = v;
    float m[1] = { fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) };
    fn_block_reduce<1, true>(m, s_w, s_tot, [=](float * a) {
        xscale[t] = a[0] > 0.0f ? a[0]/gain : 0.0f;
        a[0] = a[0] > 0.0f ? gain/a[0] : 0.0f;
    });
    const float sc = m[0];
    const half2 h0 = __floats2half2_rn(v.x*sc, v.y*sc);
    const half2 h1 = __floats2half2_rn(v.z*sc, v.w*sc);
    *(uint2 *) (X + (int64_t) t*n + 4*threadIdx.x) = make_uint2((unsigned int) fn_i2(h0), (unsigned int) fn_i2(h1));
}

// The input side of a recurrent (gated delta net) layer, from its projections to the inputs of the delta rule:
//   conv:  y[t][c] = silu(sum_j in[t + j][c]*w[c][j]); in: the K - 1 columns of the layer's conv state, then x
//   q, k:  y*rsqrt(mean of the head's y^2 + eps)*norm_scale (the l2 norm over each head)
//   state: the last K - 1 columns of in, once per rollback slot (slot s ends s tokens earlier)
//   gate:  softplus(alpha + dt)*a
// One warp per head; a lane owns four channels, whose window of K - 1 columns it keeps in registers while it steps
// through the tokens. A lane reads its channels of the state before it stores them: the row of a slot may be the
// row that is read. The last block computes the gates.
#define FN_GDN_PRE_SLOTS 8 // n_rs_seq + 1: 3 with MTP n-max 2, 5 with an n-gram drafter of n-max 4 next to it

struct fn_gdn_pre_args {
    const float *   cache;    // the conv state: row rows[0] (crow floats per row), or the state itself if rows is null
    const int32_t * rows;
    int64_t         crow;
    float *         slot[FN_GDN_PRE_SLOTS]; // [C][K - 1] each
    const float *   x;        // [T][C], sx_t apart
    const float *   w;        // [C][K]
    float *         y;        // [T][C], sy_t apart
    float *         q;        // [T][n_head_k][128], sq_t apart
    float *         k;
    const float *   alpha;    // [T][n_gate], sa_t apart
    const float *   dt;       // [n_gate]
    const float *   a;        // [n_gate]
    float *         gate;     // [T][n_gate], sg_t apart
    int             sx_t, sy_t, sq_t, sa_t, sg_t;
    int             nt, n_slots, n_head_k, n_heads, n_gate;
    float           eps, norm_scale;
};

static __device__ __forceinline__ float4 fn_mul4(const float4 a, const float4 b) {
    return make_float4(a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w);
}

static __device__ __forceinline__ float4 fn_fma4(const float4 a, const float4 b, const float4 c) {
    return make_float4(a.x*b.x + c.x, a.y*b.y + c.y, a.z*b.z + c.z, a.w*b.w + c.w);
}

// the window of a lane's four channels as it is stored: three columns per channel
static __device__ __forceinline__ void fn_gdn_pre_store(float * row, const float4 c0, const float4 c1, const float4 c2) {
    *(float4 *) (row + 0) = make_float4(c0.x, c1.x, c2.x, c0.y);
    *(float4 *) (row + 4) = make_float4(c1.y, c2.y, c0.z, c1.z);
    *(float4 *) (row + 8) = make_float4(c2.z, c0.w, c1.w, c2.w);
}

// The inputs of fn_gdn_pre staged at the CONCAT of the conv input, where the graph reads them: x, the state (the
// cache row of a deferred gather or the state itself) and alpha go to a scratch, so that the nodes between the CONCAT
// and the convolution and the outputs of the kernel may reuse their memory.
static __global__ void fn_gdn_pre_stage(const fn_gdn_pre_args a, const int C, float * __restrict__ x_out,
                                        float * __restrict__ st_out, float * __restrict__ alpha_out) {
    const int     e     = blockIdx.x*blockDim.x + threadIdx.x;
    const int     n_x   = a.nt*C;
    const int     n_st  = 3*C;
    const int     n_al  = a.nt*a.n_gate;
    if (e < n_x) {
        const int t = e/C;
        x_out[e] = a.x[t*a.sx_t + (e - t*C)];
    } else if (e < n_x + n_st) {
        const float * state = a.rows != nullptr ? a.cache + (int64_t) a.rows[0]*a.crow : a.cache;
        st_out[e - n_x] = state[e - n_x];
    } else if (e < n_x + n_st + n_al) {
        const int i = e - n_x - n_st;
        const int t = i/a.n_gate;
        alpha_out[i] = a.alpha[t*a.sa_t + (i - t*a.n_gate)];
    }
}

static __global__ void fn_gdn_pre(const fn_gdn_pre_args a) {
    const int lane = threadIdx.x;
    const int h    = blockIdx.x;
    if (h == a.n_heads) {
        for (int e = lane; e < a.nt*a.n_gate; e += WARP_SIZE) {
            const int   t = e/a.n_gate;
            const int   g = e - t*a.n_gate;
            const float v = a.alpha[t*a.sa_t + g] + a.dt[g];
            a.gate[t*a.sg_t + g] = (v > 20.0f ? v : logf(1.0f + expf(v)))*a.a[g];
        }
        return;
    }
    const int     c0    = h*FN_GDN_HEAD + 4*lane;
    const float * state = a.rows != nullptr ? a.cache + (int64_t) a.rows[0]*a.crow : a.cache;
    float4 col0, col1, col2;
    {
        const float4 s0 = *(const float4 *) (state + 3*c0);
        const float4 s1 = *(const float4 *) (state + 3*c0 + 4);
        const float4 s2 = *(const float4 *) (state + 3*c0 + 8);
        col0 = make_float4(s0.x, s0.w, s1.z, s2.y);
        col1 = make_float4(s0.y, s1.x, s1.w, s2.z);
        col2 = make_float4(s0.z, s1.y, s2.x, s2.w);
    }
    float4 tap0, tap1, tap2, tap3;
    {
        const float4 w0 = *(const float4 *) (a.w + 4*c0);
        const float4 w1 = *(const float4 *) (a.w + 4*c0 + 4);
        const float4 w2 = *(const float4 *) (a.w + 4*c0 + 8);
        const float4 w3 = *(const float4 *) (a.w + 4*c0 + 12);
        tap0 = make_float4(w0.x, w1.x, w2.x, w3.x);
        tap1 = make_float4(w0.y, w1.y, w2.y, w3.y);
        tap2 = make_float4(w0.z, w1.z, w2.z, w3.z);
        tap3 = make_float4(w0.w, w1.w, w2.w, w3.w);
    }
    // the slots that end before the first token of this window keep the state that was read
    for (int sl = a.nt; sl < a.n_slots; ++sl) {
        fn_gdn_pre_store(a.slot[sl] + 3*c0, col0, col1, col2);
    }
    const bool is_qk = h < 2*a.n_head_k;
    float * qk = nullptr;
    if (is_qk) {
        qk = (h < a.n_head_k ? a.q + h*FN_GDN_HEAD : a.k + (h - a.n_head_k)*FN_GDN_HEAD) + 4*lane;
    }
    for (int t = 0; t < a.nt; ++t) {
        const float4 xt = *(const float4 *) (a.x + t*a.sx_t + c0);
        float4 v = fn_fma4(xt, tap3, fn_fma4(col2, tap2, fn_fma4(col1, tap1, fn_mul4(col0, tap0))));
        v = make_float4(v.x/(1.0f + expf(-v.x)), v.y/(1.0f + expf(-v.y)), v.z/(1.0f + expf(-v.z)), v.w/(1.0f + expf(-v.w)));
        col0 = col1;
        col1 = col2;
        col2 = xt;
        const int sl = a.nt - 1 - t;
        if (sl < a.n_slots) {
            fn_gdn_pre_store(a.slot[sl] + 3*c0, col0, col1, col2);
        }
        *(float4 *) (a.y + t*a.sy_t + c0) = v;
        if (is_qk) {
            float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
#pragma unroll
            for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
                ss += __shfl_xor_sync(0xffffffff, ss, o);
            }
            const float sc = rsqrtf(ss/FN_GDN_HEAD + a.eps)*a.norm_scale;
            *(float4 *) (qk + t*a.sq_t) = make_float4(v.x*sc, v.y*sc, v.z*sc, v.w*sc);
        }
    }
}

// The output of an attention layer before its projection: y = x*sigmoid(g), as floats and as the activations of the
// projection. g is a view: d values per head, the heads sg_h apart. One block per token, a thread owns four values.
static __global__ void fn_gate_out(const float * __restrict__ x, const int64_t sx_t, const float * __restrict__ g, const int64_t sg_h,
                                   const int64_t sg_t, const int d4, const float gain,
                                   float * __restrict__ y, const int64_t sy_t, half * __restrict__ X, float * __restrict__ xscale) {
    __shared__ float s_w[1][FN_HCN_MAX_NW];
    __shared__ float s_tot[1];
    const int t    = blockIdx.x;
    const int head = threadIdx.x/d4;
    const int n    = blockDim.x*4;
    const float4 x4 = *(const float4 *) (x + t*sx_t + 4*threadIdx.x);
    const float4 g4 = *(const float4 *) (g + t*sg_t + head*sg_h + 4*(threadIdx.x - head*d4));
    const float4 v  = make_float4(x4.x*fn_gate(g4.x, false), x4.y*fn_gate(g4.y, false), x4.z*fn_gate(g4.z, false), x4.w*fn_gate(g4.w, false));
    *(float4 *) (y + t*sy_t + 4*threadIdx.x) = v;
    float m[1] = { fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) };
    fn_block_reduce<1, true>(m, s_w, s_tot, [=](float * a) {
        xscale[t] = a[0] > 0.0f ? a[0]/gain : 0.0f;
        a[0] = a[0] > 0.0f ? gain/a[0] : 0.0f;
    });
    const float sc = m[0];
    const half2 h0 = __floats2half2_rn(v.x*sc, v.y*sc);
    const half2 h1 = __floats2half2_rn(v.z*sc, v.w*sc);
    *(uint2 *) (X + (int64_t) t*n + 4*threadIdx.x) = make_uint2((unsigned int) fn_i2(h0), (unsigned int) fn_i2(h1));
}

// The cells of the selection of a QSA attention layer (qwen4exp build_qsa_sel), as the ops of the graph map them:
// slot j of token t is the cell sel_idx[j] if it is live, a slot of a top block if the block's score is not -inf,
// a tail slot if its cell is not the sentinel n_kv; -1 for a dead slot. Three dependent reads per slot, spread over
// the device.
struct fn_qsa_cells_args {
    const float *   sel_idx;  // the cells as floats (the member table and the cast tail)
    const float *   score;
    const int32_t * top_k;
    int             s_sel, s_score, s_topk;
    int             n_sel, n_top, kpool, n_kv;
};

static __global__ void fn_qsa_cells(const fn_qsa_cells_args a, const int nt, int32_t * cells) {
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e < nt*a.n_sel) {
        const int   t   = e/a.n_sel;
        const int   j   = e - t*a.n_sel;
        const float idx = a.sel_idx[t*a.s_sel + j];
        float live;
        if (j < a.n_top) {
            live = fminf(fmaxf(a.score[t*a.s_score + a.top_k[t*a.s_topk + j/a.kpool]] + 1.0f, 0.0f), 1.0f);
        } else {
            live = fminf(fmaxf((float) a.n_kv - idx, 0.0f), 1.0f);
        }
        const float dump = (float) a.n_kv;
        const int   c    = (int) ((idx - dump)*live + dump);
        cells[e] = c < a.n_kv ? c : -1;
    }
}

// The pooled indexer keys of a QSA attention layer (qwen4exp build_qsa_sel), one block:
//   the raw keys of the new tokens go to their cache rows, then the mean over the kpool member rows of each block
//   to re-pool is taken from the cache.
// The cache rows are f16, or q8_0 (Q8: blocks of 32 as block_q8_0, a thread quantizes one block of a token).
template <bool Q8>
static __global__ void fn_qsa_pool(const float * __restrict__ k_raw, const int64_t sk_t, const int d, const int nt,
                                   const int64_t * __restrict__ k_idxs, char * cache, const int64_t s_cell,
                                   const int32_t * __restrict__ pool_idx, const int kpool, const int n_new, const float scale,
                                   float * __restrict__ out, const int64_t so) {
    if constexpr (Q8) {
        const int nb = d/QK8_0;
        for (int e = threadIdx.x; e < nt*nb; e += blockDim.x) {
            const int t = e/nb;
            const int b = e - t*nb;
            const float * x = k_raw + t*sk_t + b*QK8_0;
            float amax = 0.0f;
            for (int i = 0; i < QK8_0; ++i) {
                amax = fmaxf(amax, fabsf(x[i]));
            }
            const float dq = amax/127.0f;
            const float id = dq != 0.0f ? 1.0f/dq : 0.0f;
            block_q8_0 * blk = (block_q8_0 *) (cache + k_idxs[t]*s_cell) + b;
            blk->d = __float2half(dq);
            for (int i = 0; i < QK8_0; ++i) {
                blk->qs[i] = (int8_t) __float2int_rn(x[i]*id);
            }
        }
    } else {
        for (int e = threadIdx.x; e < nt*d; e += blockDim.x) {
            const int t = e/d;
            const int c = e - t*d;
            ((half *) (cache + k_idxs[t]*s_cell))[c] = __float2half(k_raw[t*sk_t + c]);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_new*d; e += blockDim.x) {
        const int j = e/d;
        const int c = e - j*d;
        float acc = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            const char * row = cache + (int64_t) pool_idx[j*kpool + m]*s_cell;
            if constexpr (Q8) {
                const block_q8_0 * blk = (const block_q8_0 *) row + c/QK8_0;
                acc += __half2float(blk->d)*(float) blk->qs[c - (c/QK8_0)*QK8_0];
            } else {
                acc += __half2float(((const half *) row)[c]);
            }
        }
        out[j*so + c] = acc*scale;
    }
}

// up: mixed[t][d] = scale * sum_c xn[t][c][d] * sigmoid(w_up[c*n_embd + d] . lo[t]).
// Row (g, r) of a tile is stream g % 4 of column d = 8*tile + 2*r + g/4.
// tpr = hc_lr/16 threads per row, 8 rows per step, R = 4 steps per tile.
// Xm (may be null): mixed as fp16 activations, with the scales xs_mixed that the norm derived from xn.
#define FN_HC_UP_G   8
#define FN_HC_UP_R   4
#define FN_HC_UP_TPR 20 // hc_lr = 320

template <int T, int TPR, int BPS>
static __global__ void __launch_bounds__(FN_HC_UP_G*TPR, BPS)
fn_hc_up(const uint4 * __restrict__ W, const half * __restrict__ D, const float * __restrict__ rowscale,
         const half2 * __restrict__ X, const float * __restrict__ xscale, const int n_embd,
         const float scale, const float * __restrict__ xn, const int sxn_c, const int sxn_t,
         float * __restrict__ mixed, const int smx_t, half * __restrict__ Xm, const float * __restrict__ xs_mixed) {
#if defined(FP16_AVAILABLE)
    constexpr int R   = FN_HC_UP_R;
    constexpr int G   = FN_HC_UP_G;
    constexpr int NT  = G*TPR;
    constexpr int NPG = R*T/2;
    __shared__ int   s_part[NPG][NT + 1]; // as in fn_dense_p8
    __shared__ float s_term[G][R*T];
    const int tid = threadIdx.x;
    const int g   = tid/TPR;
    const int k   = tid - g*TPR;
    const int c   = g & 3;
    const int dd  = g >> 2;
    const half2 magic = __float2half2_rn(1152.0f);

    half2 a[T][8];
    fn_load_act<T>(X, TPR*8, k, a);

    // the gathering threads: pair p of row group gg (stream gg % 4 of the column step gg / 4)
    const bool gather = tid < G*NPG;
    const int  gg     = tid/NPG;
    const int  p      = tid - gg*NPG;
    const int  gc     = gg & 3;
    const int  vd0    = 2*((2*p)/T) + (gg >> 2);      // column within the tile, token of the pair's two values
    const int  vd1    = 2*((2*p + 1)/T) + (gg >> 2);
    const int  vt0    = (2*p) % T;
    const int  vt1    = (2*p + 1) % T;
    float xs0 = 0.0f, xs1 = 0.0f;
    if (gather) {
        xs0 = xscale[vt0];
        xs1 = xscale[vt1];
    }
    // the threads that sum a column's four terms: value vi = (column step, token) of column half hi
    const bool sums = tid < 2*R*T;
    const int  hi   = tid/(R*T);
    const int  vi   = tid - hi*(R*T);
    float mx = 0.0f;
    if (sums && Xm != nullptr) {
        const float xm = xs_mixed[vi % T];
        mx = xm > 0.0f ? 1.0f/xm : 0.0f;
    }

    const int ntiles = n_embd/(2*R);
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int     row0 = c*n_embd + tile*(2*R) + dd;
        const uint4 * wr   = W + (size_t) row0*TPR + k;
        const half *  dr   = D + (size_t) row0*(TPR/2) + (k >> 1);
        uint4 v[R];
        half  d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(wr + r*(2*TPR));
            d[r] = dr[r*TPR];
        }
        // what the gathering threads need after the barrier is loaded with the weights
        float rs0 = 0.0f, rs1 = 0.0f, x0 = 0.0f, x1 = 0.0f;
        if (gather) {
            rs0 = rowscale[gc*n_embd + tile*(2*R) + vd0];
            rs1 = rowscale[gc*n_embd + tile*(2*R) + vd1];
            x0  = xn[vt0*sxn_t + gc*sxn_c + tile*(2*R) + vd0];
            x1  = xn[vt1*sxn_t + gc*sxn_c + tile*(2*R) + vd1];
        }
        half s[R*T];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            fn_dot16<T>(v[r], d[r], magic, a, s + r*T);
        }
#pragma unroll
        for (int p = 0; p < NPG; ++p) {
            s_part[p][tid] = fn_i2(__halves2half2(s[2*p], s[2*p + 1]));
        }
        __syncthreads();
        if (gather) {
            const float2 f = fn_gather(&s_part[p][gg*TPR], TPR);
            s_term[gg][2*p]     = x0/(1.0f + expf(-f.x*rs0*xs0));
            s_term[gg][2*p + 1] = x1/(1.0f + expf(-f.y*rs1*xs1));
        }
        __syncthreads();
        if (sums) {
            float m = 0.0f;
#pragma unroll
            for (int cc = 0; cc < FN_HC; ++cc) {
                m += s_term[hi*4 + cc][vi];
            }
            m *= scale;
            const int col = tile*(2*R) + 2*(vi/T) + hi;
            mixed[(vi % T)*smx_t + col] = m;
            if (Xm != nullptr) {
                Xm[(int64_t) (vi % T)*n_embd + col] = __float2half_rn(m*mx);
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(W, D, rowscale, X, xscale, n_embd, scale, xn, sxn_c, sxn_t, mixed, smx_t, Xm, xs_mixed);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// ---------------------------------------------------------------------------------------------------------------
// AllReduce of a projection's partial sums + hyper-connection write + the norm of the next read, one block per token
// (tensor-split windows, allreduce.cuh):
//   out      = y + y_peer [+ z]                (z: a term that every device has, e.g. the shared expert)
//   R'[c][d] = R[c][d] + out[d]*gate[c],   gate[c] = a.z*sigmoid(a.x*(w_inject[c] . xn_prev) + a.y) + a.w
//   xn       = rms_norm(R')*w_norm
// Thread i owns the values [4i, 4i + 4): it publishes its part of y to the peer first, computes its part of the
// inject dot products while the peer catches up, and keeps the 16 values of R' in registers for the norm.
// Every input is read before the first barrier and every output written after it, so the outputs may share memory
// with the inputs; R' and xn have to be distinct.
//
// The exchange: a thread's four values travel as one 16-byte store, 24 bits each plus the token of the reduction,
// and the peer's thread polls that unit until it carries the token. A 16-byte store arrives whole (4.4e9 units
// exchanged without a torn one), so a unit with the token is complete: no token ring and no
// __threadfence_system() between the data and a separate signal (that fence takes microseconds on GP100, three of
// them were most of this kernel). Both devices add the same two rounded values, so their results are identical.

// the helpers of the exchange (allreduce.cuh), which the plain window AllReduce shares
#define fn_f24       ggml_cuda_ar_f24
#define fn_f24_value ggml_cuda_ar_f24_value
#define fn_ar_pack   ggml_cuda_ar_pack
#define fn_ar_unpack ggml_cuda_ar_unpack

// four consecutive weights with one load
static __device__ __forceinline__ float4 fn_load4(const float * p) {
    return *(const float4 *) p;
}

static __device__ __forceinline__ float4 fn_load4(const nv_bfloat16 * p) {
    const uint2 v = *(const uint2 *) p; // a bfloat16 is the upper half of a float
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                       __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}

static __device__ __forceinline__ float4 fn_load4(const half * p) {
    const uint2 v = *(const uint2 *) p;
    const float2 a = __half22float2(fn_h2((int) v.x));
    const float2 b = __half22float2(fn_h2((int) v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

static bool fn_dflash2_enabled() {
    static const bool on = getenv("GGML_CUDA_FN_DFLASH2") == nullptr || atoi(getenv("GGML_CUDA_FN_DFLASH2")) != 0;
    return on;
}

template <typename T_inj, bool PRECOMP = false>
static __global__ void fn_ar_hc(
        const float * y, const int64_t sy_t, const float * z, const int64_t sz_t,
        uint4 * wire_mine, const uint4 * wire_other, const unsigned int * epoch, const int site,
        const float * xn_prev, const int64_t sxp_c, const int64_t sxp_t,
        const T_inj * __restrict__ w_inject, const float * __restrict__ inject_pre, const int64_t sinj_t, const float4 act,
        const float * R, const int64_t sr_c, const int64_t sr_t,
        float * Rn, const int64_t sd_c, const int64_t sd_t,
        const float * __restrict__ wn, const int n_embd, const float eps,
        float * xn, const int64_t sxn_c, const int64_t sxn_t, const fn_hc_norm_out o, unsigned long long * dbg,
        const float * wred_exps, const float * wred_w, const int wred_n_exp,
        const float * wred_other, unsigned long long * ar_bar,
        float * hc_mean_out, const int64_t sm_t, const float hc_mean_scale) {
    __shared__ float s_w[FN_HC][FN_HCN_MAX_NW];
    __shared__ float s_tot[FN_HC];
    const int t  = blockIdx.x;
    const int i  = threadIdx.x;
    const int n4 = n_embd/4;
    const int token = ggml_cuda_ar_window_token(epoch, site);

    float4 y4;
    {
        float4 v;
        if (wred_exps != nullptr) {
            const int64_t se_e  = n_embd;
            const int64_t se_t  = (int64_t) wred_n_exp * n_embd;
            const float * exp_t = wred_exps + (int64_t) t * se_t + 4 * i;
            const float * wt_t  = wred_w    + (int64_t) t * wred_n_exp;
            v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int e = 0; e < wred_n_exp; ++e) {
                const float  we = __ldg(wt_t + e);
                const float4 fe = *(const float4 *) (exp_t + (int64_t) e * se_e);
                v.x = fmaf(we, fe.x, v.x);
                v.y = fmaf(we, fe.y, v.y);
                v.z = fmaf(we, fe.z, v.z);
                v.w = fmaf(we, fe.w, v.w);
            }
            if (wred_other != nullptr) {
                const float4 vo = *(const float4 *) (wred_other + (int64_t) t * sy_t + 4 * i);
                v.x += vo.x;
                v.y += vo.y;
                v.z += vo.z;
                v.w += vo.w;
            }
        } else {
            v = *(const float4 *) (y + t*sy_t + 4*i);
        }
        const unsigned int t0 = fn_f24(v.x), t1 = fn_f24(v.y), t2 = fn_f24(v.z), t3 = fn_f24(v.w);
        wire_mine[t*n4 + i] = fn_ar_pack(t0, t1, t2, t3, token);
        y4 = make_float4(fn_f24_value(t0), fn_f24_value(t1), fn_f24_value(t2), fn_f24_value(t3));
    }
    // every input is loaded here, before the first barrier: one memory latency for the kernel instead of one per
    // phase, and the outputs may then share memory with any of them (see above)
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (z != nullptr) {
        z4 = *(const float4 *) (z + t*sz_t + 4*i);
    }
    float4 r[FN_HC], gn[FN_HC];
#pragma unroll
    for (int c = 0; c < FN_HC; ++c) {
        r[c]  = *(const float4 *) (R + t*sr_t + c*sr_c + 4*i);
        gn[c] = *(const float4 *) (wn + (int64_t) c*n_embd + 4*i);
    }

    // the inject gates of the four streams
    float gate[FN_HC];
    if constexpr (PRECOMP) {
#pragma unroll
        for (int g = 0; g < FN_HC; ++g) {
            const float v = inject_pre[t*sinj_t + g];
            gate[g] = act.z/(1.0f + expf(-(act.x*v + act.y))) + act.w;
        }
    } else {
        float4 xp[FN_HC];
#pragma unroll
        for (int c = 0; c < FN_HC; ++c) {
            xp[c] = *(const float4 *) (xn_prev + t*sxp_t + c*sxp_c + 4*i);
        }
#pragma unroll
        for (int g = 0; g < FN_HC; ++g) {
            gate[g] = 0.0f;
#pragma unroll
            for (int c = 0; c < FN_HC; ++c) {
                const float4 w = fn_load4(w_inject + (int64_t) g*FN_HC*n_embd + (int64_t) c*n_embd + 4*i);
                gate[g] += w.x*xp[c].x + w.y*xp[c].y + w.z*xp[c].z + w.w*xp[c].w;
            }
        }
        fn_block_reduce<FN_HC, false>(gate, s_w, s_tot, [=](float * x) {
#pragma unroll
            for (int g = 0; g < FN_HC; ++g) {
                x[g] = act.z/(1.0f + expf(-(act.x*x[g] + act.y))) + act.w;
            }
        });
    }
    // The peer's unit for the same four values. The accesses are volatile: __ldcv() and inline PTX loads are
    // loop-invariant for the compiler, which then drops the loop.
    const volatile unsigned int * q = (const volatile unsigned int *) (wire_other + t*n4 + i);
    const long long t_poll = dbg != nullptr ? clock64() : 0;
    while ((int) q[3] != token) {
    }
    const uint4 u = make_uint4(q[0], q[1], q[2], 0);
    if (dbg != nullptr && i == 0 && t == 0) {
        const long long now = clock64();
        atomicAdd(dbg + 2, (unsigned long long) (now - t_poll));
        atomicAdd(dbg + 3, 1ull);
        // the time since the site before this one: a segment of the window (temporary)
        const unsigned long long prev = dbg[4];
        dbg[4] = (unsigned long long) now;
        // not the windows that the host paces (first executions, captures): they are ms per segment
        if (site > 0 && site < 126 && prev != 0 && (unsigned long long) now - prev < 4000000ull) {
            dbg[8 + 2*site] += (unsigned long long) now - prev;
            dbg[9 + 2*site] += 1;
        } else if (site == 0 && dbg[5] != 0 && (unsigned long long) now - dbg[5] < 4000000ull) {
            dbg[8] += (unsigned long long) now - dbg[5]; // since the window's first kernel
            dbg[9] += 1;
        }
    }

    const float4 o4  = fn_ar_unpack(u);
    const float4 out = make_float4(y4.x + o4.x + z4.x, y4.y + o4.y + z4.y, y4.z + o4.z + z4.z, y4.w + o4.w + z4.w);
    if (wred_exps != nullptr) {
        __syncthreads();
        if (ar_bar != nullptr) {
            if (i == 0) {
                const unsigned long long nb     = (unsigned long long) gridDim.x;
                const unsigned long long old    = atomicAdd(ar_bar, 1ull);
                const unsigned long long target = ((old / nb) + 1ull) * nb;
                while (*(const volatile unsigned long long *) ar_bar < target) {
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int c = 0; c < FN_HC; ++c) {
        r[c] = make_float4(r[c].x + out.x*gate[c], r[c].y + out.y*gate[c], r[c].z + out.z*gate[c], r[c].w + out.w*gate[c]);
        *(float4 *) (Rn + t*sd_t + c*sd_c + 4*i) = r[c];
    }
    if (hc_mean_out != nullptr) {
        const float4 m4 = make_float4(
            (((r[0].x + r[1].x) + r[2].x) + r[3].x) * hc_mean_scale,
            (((r[0].y + r[1].y) + r[2].y) + r[3].y) * hc_mean_scale,
            (((r[0].z + r[1].z) + r[2].z) + r[3].z) * hc_mean_scale,
            (((r[0].w + r[1].w) + r[2].w) + r[3].w) * hc_mean_scale);
        *(float4 *) (hc_mean_out + (int64_t) t * sm_t + 4 * i) = m4;
    }
    fn_hc_norm_part(r, gn, n_embd, eps, xn + t*sxn_t, sxn_c, o, t, s_w, s_tot);
}

// W4-K3: standalone hc_stream_mean kernel (4-stream mean for single-GPU / non-AR sites, STACK = 0).
static __global__ void __launch_bounds__(256, 4)
fn_hc_stream_mean_kernel(
        const float * __restrict__ x, const int64_t sx_c, const int64_t sx_t,
        float * __restrict__ dst, const int64_t sd_t, const int n_embd4, const float scale) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd4) {
        return;
    }
    const float * xt = x + (int64_t) t * sx_t + 4 * i;
    const float4  r0 = *(const float4 *) (xt + 0 * sx_c);
    const float4  r1 = *(const float4 *) (xt + 1 * sx_c);
    const float4  r2 = *(const float4 *) (xt + 2 * sx_c);
    const float4  r3 = *(const float4 *) (xt + 3 * sx_c);
    *(float4 *) (dst + (int64_t) t * sd_t + 4 * i) = make_float4(
        (((r0.x + r1.x) + r2.x) + r3.x) * scale,
        (((r0.y + r1.y) + r2.y) + r3.y) * scale,
        (((r0.z + r1.z) + r2.z) + r3.z) * scale,
        (((r0.w + r1.w) + r2.w) + r3.w) * scale);
}

// W4-K3: fused DFlash2 dynamic depthwise block convolution (dflash2.cpp:build_dflash2_conv, 9 ops -> 1 kernel, STACK = 0).
static __global__ void __launch_bounds__(256, 4)
fn_dflash2_conv_kernel(
        const float * __restrict__ hidden,
        const float * __restrict__ dyn,
        const float * __restrict__ base,
        float * __restrict__ dst,
        const int hidden_size, const int block_size, const int group_size,
        const int n_taps, const int dyn_sk, const int dyn_st) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= hidden_size) {
        return;
    }
    const int pos = t % block_size;
    const int g   = c / group_size;
    float acc = 0.0f;
    for (int tap = 0; tap < n_taps; ++tap) {
        if (pos >= tap) {
            const float w = __ldg(base   + (size_t) tap * hidden_size + c)
                          + __ldg(dyn    + (size_t) t * dyn_st + (size_t) tap * dyn_sk + g);
            const float x = __ldg(hidden + (size_t) (t - tap) * hidden_size + c);
            acc = (tap == 0) ? (w * x) : (acc + w * x);
        }
    }
    dst[(size_t) t * hidden_size + c] = acc;
}

// W4-K3: fused DFlash2 selector lattice score_run (dflash2.cpp:build_dflash2_selector, 11-16 ops -> 1 kernel, STACK = 0).
// Grid: dim3(n_pos * n_blocks, top_k, 1), Block: dim3(32, 4, 1) = 128 threads.
// Each CTA computes row p = blockIdx.y of the top_k x top_k transition score matrix for one (pos, blk) slice;
// CTA p == 0 also casts cand_run[0..top_k-1] and zero-pads [top_k + top_k*top_k .. n_embd - 1].
static __global__ void __launch_bounds__(128, 4)
fn_dflash2_selector_score_kernel(
        const float *   __restrict__ succ,
        const float *   __restrict__ pred,
        const float *   __restrict__ gate,
        const float *   __restrict__ unary,
        const int64_t                u_s1,
        const int64_t                u_s2,
        const int                    n_pos,
        const float *   __restrict__ cand_f32,
        const int32_t * __restrict__ cand_i32,
        float *         __restrict__ dst,
        const int rank, const int top_k, const int n_pred, const int n_embd,
        const float edge_scale, const float softcap) {
    extern __shared__ float s_cond[];
    const int slice = blockIdx.x;
    const int p     = blockIdx.y;
    const int lane  = threadIdx.x;
    const int wy    = threadIdx.y;
    const int tid   = wy * WARP_SIZE + lane;
    const int nthr  = blockDim.x * blockDim.y;

    const int     p_src = n_pred == 1 ? 0 : p;
    const float * g_ptr = gate + (size_t) slice * rank;
    const float * p_ptr = pred + ((size_t) slice * n_pred + p_src) * rank;
    for (int k = tid; k < rank; k += nthr) {
        s_cond[k] = __ldg(p_ptr + k) * __ldg(g_ptr + k);
    }
    __syncthreads();

    const int     blk    = slice / n_pos;
    const int     pos    = slice - blk * n_pos;
    const float * s_base = succ  + (size_t) slice * top_k * rank;
    const float * u_ptr  = unary + (size_t) blk * u_s2 + (size_t) pos * u_s1;
    float *       d_row  = dst   + (size_t) slice * n_embd;

    const bool vec4 = (rank & 3) == 0 && (((uintptr_t) s_base) & 15) == 0;
    for (int s = wy; s < top_k; s += (int) blockDim.y) {
        const float * sr = s_base + (size_t) s * rank;
        float dot = 0.0f;
        if (vec4) {
            const int      r4  = rank >> 2;
            const float4 * sr4 = (const float4 *) sr;
            const float4 * sc4 = (const float4 *) s_cond;
            for (int k = lane; k < r4; k += WARP_SIZE) {
                const float4 a = __ldg(sr4 + k);
                const float4 b = sc4[k];
                dot = fmaf(a.x, b.x, dot);
                dot = fmaf(a.y, b.y, dot);
                dot = fmaf(a.z, b.z, dot);
                dot = fmaf(a.w, b.w, dot);
            }
        } else {
            for (int k = lane; k < rank; k += WARP_SIZE) {
                dot = fmaf(__ldg(sr + k), s_cond[k], dot);
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) {
            float val = dot * edge_scale + __ldg(u_ptr + s);
            if (softcap > 0.0f) {
                val = tanhf(val * (1.0f / softcap)) * softcap;
            }
            d_row[top_k + p * top_k + s] = val;
        }
    }

    if (p == 0) {
        if (tid < top_k) {
            d_row[tid] = cand_i32 != nullptr
                ? (float) cand_i32[(size_t) slice * top_k + tid]
                : cand_f32[(size_t) slice * top_k + tid];
        }
        const int row_used = top_k + top_k * top_k;
        for (int k = row_used + tid; k < n_embd; k += nthr) {
            d_row[k] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MoE experts with Q2_0 weights: gate, up, SwiGLU and down of the routed (token, expert) pairs of a decode window
//
// A Q2_0 block is { half d; 16 bytes of 2-bit codes }: 64 weights (code - 1)*d, 18 bytes. A thread owns one block
// of every row it reads: 64 columns, whose activations it keeps in registers as 32 half2, in the order that the
// decode produces (pair j of a 16-code word holds its elements j and j + 8).
// The blocks are read where they are, with aligned 4-byte loads: an even block starts on a word, its codes two
// bytes into it; the codes of an odd block are words themselves and its scale ends the word before them. So every
// block is five words from an aligned address, and __byte_perm puts the codes together. A row of an odd number
// of blocks (320 columns: 90 bytes) starts on a word every other row only, so the parity of a block is that of
// its address (fn_q2_par), not of its index.
//   fn_moe_up:   block (row tile, pair): h = silu(w_gate . x)*(w_up . x) for 16 rows of the pair's expert
//   fn_moe_down: block (row tile, token): y = sum over the token's pairs of weight * (w_down . h), in registers
// Pairs whose expert is not in VRAM (position >= n_hot) are left to the host threads (moe-host.cuh).

#define FN_Q2_TPR 40   // threads per row of gate/up: n_embd = 2560

struct fn_q2_raw {
    uint32_t w[5];
};

// the parity of block kb of a row: 1 when its scale ends a word
static __device__ __forceinline__ int fn_q2_par(const char * __restrict__ row, const int kb) {
    return (int) ((((uintptr_t) row) >> 1) ^ (uintptr_t) kb) & 1;
}

static __device__ __forceinline__ void fn_q2_load(const char * __restrict__ row, const int kb, const int par, fn_q2_raw & r) {
    const uint32_t * p = (const uint32_t *) (row + kb*18 - 2*par);
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        r.w[j] = p[j];
    }
}

// 16 codes (one word) -> 8 half2 holding code - 1, pair j = elements (j, j + 8) for j < 4, (j, j + 8) + 4 above
static __device__ __forceinline__ void fn_q2_decode16(const uint32_t q, half2 * h) {
    const uint32_t qs = q >> 8;
    uint32_t t[8];
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[0]) : "r"(q),  "n"(0x00030003), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[1]) : "r"(q),  "n"(0x000c000c), "n"(0x5c005c00));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[2]) : "r"(q),  "n"(0x00300030), "n"(0x54005400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[3]) : "r"(q),  "n"(0x00c000c0), "n"(0x4c004c00));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[4]) : "r"(qs), "n"(0x00030003), "n"(0x64006400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[5]) : "r"(qs), "n"(0x000c000c), "n"(0x5c005c00));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[6]) : "r"(qs), "n"(0x00300030), "n"(0x54005400));
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t[7]) : "r"(qs), "n"(0x00c000c0), "n"(0x4c004c00));
    // a code sits on a base (1024, 256, 64, 16 by its bit position): base + 1 maps it to code - 1
    const half2 m0 = __float2half2_rn(1025.0f);
    const half2 m1 = __float2half2_rn( 257.0f);
    const half2 m2 = __float2half2_rn(  65.0f);
    const half2 m3 = __float2half2_rn(  17.0f);
    h[0] = __hsub2(fn_h2((int) t[0]), m0);
    h[1] = __hsub2(fn_h2((int) t[1]), m1);
    h[2] = __hsub2(fn_h2((int) t[2]), m2);
    h[3] = __hsub2(fn_h2((int) t[3]), m3);
    h[4] = __hsub2(fn_h2((int) t[4]), m0);
    h[5] = __hsub2(fn_h2((int) t[5]), m1);
    h[6] = __hsub2(fn_h2((int) t[6]), m2);
    h[7] = __hsub2(fn_h2((int) t[7]), m3);
}

// the 64 activations of a thread (16 words of natural pairs) in the decode order
static __device__ __forceinline__ void fn_q2_load_act(const half2 * __restrict__ X, half2 a[32]) {
    const int4 * ap = (const int4 *) X;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int4 lo = ap[2*q];      // elements 16q .. 16q + 7
        const int4 hi = ap[2*q + 1];  // elements 16q + 8 .. 16q + 15
        a[8*q + 0] = fn_h2(__byte_perm(lo.x, hi.x, 0x5410));
        a[8*q + 1] = fn_h2(__byte_perm(lo.x, hi.x, 0x7632));
        a[8*q + 2] = fn_h2(__byte_perm(lo.y, hi.y, 0x5410));
        a[8*q + 3] = fn_h2(__byte_perm(lo.y, hi.y, 0x7632));
        a[8*q + 4] = fn_h2(__byte_perm(lo.z, hi.z, 0x5410));
        a[8*q + 5] = fn_h2(__byte_perm(lo.z, hi.z, 0x7632));
        a[8*q + 6] = fn_h2(__byte_perm(lo.w, hi.w, 0x5410));
        a[8*q + 7] = fn_h2(__byte_perm(lo.w, hi.w, 0x7632));
    }
}

// the dot product of one block (of parity par) with the thread's activations, times the block's scale
static __device__ __forceinline__ float fn_q2_dot(const fn_q2_raw & r, const int par, const half2 a[32]) {
    const int sel = par ? 0x7654 : 0x5432;
    half2 acc = make_half2(0.0f, 0.0f);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        half2 h[8];
        fn_q2_decode16((uint32_t) __byte_perm(r.w[q], r.w[q + 1], sel), h);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = __hfma2(h[j], a[8*q + j], acc);
        }
    }
    // the scale and the sum of the two halves of acc, converted as one pair
    const uint32_t db  = (r.w[0] >> (par*16)) & 0xffffu;
    const uint32_t sum = (uint32_t) __half_as_ushort(__hadd(__low2half(acc), __high2half(acc)));
    const float2   f   = __half22float2(fn_h2((int) (db | (sum << 16))));
    return f.x*f.y;
}

// A Q4_0 block is { half d; 16 bytes of 4-bit codes }: 32 weights (code - 8)*d, 18 bytes; byte i holds the codes of
// weights i (low nibble) and i + 16 (high). A thread's 64 columns are two blocks = nine words, read from the row
// where they are (rows of 320 or 2560 columns are a multiple of four bytes, so no parity): the first block's codes
// start two bytes into its first word, the second block's are words of their own. A word decodes to four half2
// pairs: (0, 2), (1, 3) of its low nibbles and (16, 18), (17, 19) of its high ones, elements of the block, and the
// activations are loaded in that order (fn_q4_load_act). The MTP block's experts are Q4_0 (the vendor's draft
// block); the trunk's are Q2_0.
struct fn_q4_raw {
    uint32_t w[9];
};

static __device__ __forceinline__ void fn_q4_load(const char * __restrict__ row, const int kb, fn_q4_raw & r) {
    const uint32_t * p = (const uint32_t *) (row + kb*36);
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        r.w[j] = p[j];
    }
}

// 8 codes (one word) -> 4 half2 holding code - 8
static __device__ __forceinline__ void fn_q4_decode8(const uint32_t q, half2 * h) {
    const uint32_t lo = q & 0x0F0F0F0Fu;
    const uint32_t hi = (q >> 4) & 0x0F0F0F0Fu;
    const half2 m = __float2half2_rn(1032.0f); // 1024 (the exponent) + 8
    h[0] = __hsub2(fn_h2((int) ((lo & 0x00FF00FFu) | 0x64006400u)), m);
    h[1] = __hsub2(fn_h2((int) (((lo >> 8) & 0x00FF00FFu) | 0x64006400u)), m);
    h[2] = __hsub2(fn_h2((int) ((hi & 0x00FF00FFu) | 0x64006400u)), m);
    h[3] = __hsub2(fn_h2((int) (((hi >> 8) & 0x00FF00FFu) | 0x64006400u)), m);
}

// the 64 activations of a thread (16 words of natural pairs) in the decode order of fn_q4_decode8
static __device__ __forceinline__ void fn_q4_load_act(const half2 * __restrict__ X, half2 a[32]) {
    const int2 * ap = (const int2 *) X; // 4 halves
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int2 lo = ap[8*q + w];     // elements 32q + 4w .. + 3
            const int2 hi = ap[8*q + 4 + w]; // elements 32q + 4w + 16 .. + 19
            a[8*q + 4*w + 0] = fn_h2(__byte_perm(lo.x, lo.y, 0x5410));
            a[8*q + 4*w + 1] = fn_h2(__byte_perm(lo.x, lo.y, 0x7632));
            a[8*q + 4*w + 2] = fn_h2(__byte_perm(hi.x, hi.y, 0x5410));
            a[8*q + 4*w + 3] = fn_h2(__byte_perm(hi.x, hi.y, 0x7632));
        }
    }
}

// the dot product of a thread's two blocks with its activations, times the blocks' scales
static __device__ __forceinline__ float fn_q4_dot(const fn_q4_raw & r, const half2 a[32]) {
    float sum = 0.0f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        half2 acc = make_half2(0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t codes = q == 0 ? __byte_perm(r.w[w], r.w[w + 1], 0x5432) : r.w[5 + w];
            half2 h[4];
            fn_q4_decode8(codes, h);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = __hfma2(h[j], a[8*q + 4*w + j], acc);
            }
        }
        const uint32_t db  = q == 0 ? r.w[0] & 0xffffu : r.w[4] >> 16;
        const uint32_t sm  = (uint32_t) __half_as_ushort(__hadd(__low2half(acc), __high2half(acc)));
        const float2   f   = __half22float2(fn_h2((int) (db | (sm << 16))));
        sum += f.x*f.y;
    }
    return sum;
}

// the quantization of the experts' weights, for the kernels below
struct fn_moe_q2 {
    typedef fn_q2_raw raw_t;
    static constexpr int BPS_UP = 5; // blocks per SM of fn_moe_up
    static __device__ __forceinline__ void load_act(const half2 * __restrict__ X, half2 a[32]) { fn_q2_load_act(X, a); }
    static __device__ __forceinline__ int  par(const char * __restrict__ row, const int kb) { return fn_q2_par(row, kb); }
    static __device__ __forceinline__ void load(const char * __restrict__ row, const int kb, const int par, raw_t & r) { fn_q2_load(row, kb, par, r); }
    static __device__ __forceinline__ float dot(const raw_t & r, const int par, const half2 a[32]) { return fn_q2_dot(r, par, a); }
};

struct fn_moe_q4 {
    typedef fn_q4_raw raw_t;
    static constexpr int BPS_UP = 5;
    static __device__ __forceinline__ void load_act(const half2 * __restrict__ X, half2 a[32]) { fn_q4_load_act(X, a); }
    static __device__ __forceinline__ int  par(const char * __restrict__, const int) { return 0; }
    static __device__ __forceinline__ void load(const char * __restrict__ row, const int kb, const int, raw_t & r) { fn_q4_load(row, kb, r); }
    static __device__ __forceinline__ float dot(const raw_t & r, const int, const half2 a[32]) { return fn_q4_dot(r, a); }
};

typedef ggml_cuda_fn_moe_route fn_moe_route;

#define FN_MOE_UP_G 4
#define FN_MOE_UP_R 4   // 16 rows of gate and of up per block, in two passes of 16 blocks

// grid: (n_ff/16, pairs). h: [pairs][n_ff].
// route (may be null): the pairs' positions and weights, copied for fn_moe_down, whose output may share memory with
// the ids and the weights.
template <class Q>
static __global__ void __launch_bounds__(FN_MOE_UP_G*FN_Q2_TPR, Q::BPS_UP)
fn_moe_up(const char * __restrict__ wg, const char * __restrict__ wu, const int64_t nb1, const int64_t nb2,
          const half2 * __restrict__ X, const int xstride, const float * __restrict__ xscale,
          const int32_t * __restrict__ ids, const int si1, const int n_used, const int n_hot,
          const float * __restrict__ weights, const int sw1,
          float * __restrict__ h, const int n_ff, fn_moe_route * __restrict__ route) {
#if defined(FP16_AVAILABLE)
    constexpr int G  = FN_MOE_UP_G;
    constexpr int R  = FN_MOE_UP_R;
    constexpr int NT = G*FN_Q2_TPR;
    __shared__ float s_part[2*R][NT + 1];
    const int tid = threadIdx.x;
    const int g   = tid/FN_Q2_TPR;
    const int k   = tid - g*FN_Q2_TPR;
    const int c   = blockIdx.y;
    const int t   = c/n_used;
    const int e   = ids[t*si1 + c % n_used];
    if (route != nullptr && blockIdx.x == 0 && tid == 0) {
        route[c].e = e;
        route[c].w = weights[t*sw1 + c % n_used];
    }
    if (e >= n_hot) {
        return;
    }
    half2 a[32];
    Q::load_act(X + (int64_t) t*xstride + k*32, a);

    // row (r, g) of the tile is tile*G*R + r*G + g
    const int64_t row0 = (int64_t) blockIdx.x*(G*R) + g;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const char * w = (m == 0 ? wg : wu) + (int64_t) e*nb2 + row0*nb1;
        typename Q::raw_t raw[R];
        int               par[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            par[r] = Q::par(w + (int64_t) r*G*nb1, k);
            Q::load(w + (int64_t) r*G*nb1, k, par[r], raw[r]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s_part[m*R + r][tid] = Q::dot(raw[r], par[r], a);
        }
    }
    __syncthreads();
    // thread (gg, r) of the first G*R: row r of group gg
    if (tid < G*R) {
        const int gg = tid/R;
        const int r  = tid - gg*R;
        float sg = 0.0f, su = 0.0f;
#pragma unroll 4
        for (int j = 0; j < FN_Q2_TPR; ++j) {
            sg += s_part[r][gg*FN_Q2_TPR + j];
            su += s_part[R + r][gg*FN_Q2_TPR + j];
        }
        const float xs = xscale[t];
        sg *= xs;
        su *= xs;
        h[(int64_t) c*n_ff + blockIdx.x*(G*R) + r*G + gg] = sg/(1.0f + expf(-sg))*su;
    }
#else
    GGML_UNUSED_VARS(wg, wu, nb1, nb2, X, xstride, xscale, ids, si1, n_used, n_hot, weights, sw1, h, n_ff, route);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

// The dot products of one Q2_0 block with the activations of two tokens: the codes are decoded once. Each token's sum
// is formed in the order of fn_q2_dot, so the results are those of two fn_q2_dot calls.
static __device__ __forceinline__ void fn_q2_dot2(const fn_q2_raw & r, const int par, const half2 a0[32], const half2 a1[32],
                                                  float & d0, float & d1) {
    const int sel = par ? 0x7654 : 0x5432;
    half2 acc0 = make_half2(0.0f, 0.0f);
    half2 acc1 = make_half2(0.0f, 0.0f);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        half2 h[8];
        fn_q2_decode16((uint32_t) __byte_perm(r.w[q], r.w[q + 1], sel), h);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0 = __hfma2(h[j], a0[8*q + j], acc0);
            acc1 = __hfma2(h[j], a1[8*q + j], acc1);
        }
    }
    const uint32_t db   = (r.w[0] >> (par*16)) & 0xffffu;
    const uint32_t sum0 = (uint32_t) __half_as_ushort(__hadd(__low2half(acc0), __high2half(acc0)));
    const uint32_t sum1 = (uint32_t) __half_as_ushort(__hadd(__low2half(acc1), __high2half(acc1)));
    const float2   f0   = __half22float2(fn_h2((int) (db | (sum0 << 16))));
    const float2   f1   = __half22float2(fn_h2((int) (db | (sum1 << 16))));
    d0 = f0.x*f0.y;
    d1 = f1.x*f1.y;
}

// fn_moe_up over groups of pairs instead of pairs: the routing kernel (mh_route) groups the hot pairs of a window by
// expert, two pairs per group, and a block of a group reads the expert's rows once for the two tokens (a 3-token window
// routes ~30 pairs to ~21 experts). grid: (n_ff/16, pairs); block y < groups[0] computes group y, block (0, y) also
// writes the route of pair y for fn_moe_down. Q2_0 experts only. h and route as in fn_moe_up, bit for bit.
static __global__ void __launch_bounds__(FN_MOE_UP_G*FN_Q2_TPR, 4)
fn_moe_up_g(const char * __restrict__ wg, const char * __restrict__ wu, const int64_t nb1, const int64_t nb2,
            const half2 * __restrict__ X, const int xstride, const float * __restrict__ xscale,
            const int32_t * __restrict__ ids, const int si1, const int n_used,
            const float * __restrict__ weights, const int sw1,
            float * __restrict__ h, const int n_ff, fn_moe_route * __restrict__ route, const uint32_t * __restrict__ groups) {
#if defined(FP16_AVAILABLE)
    constexpr int G  = FN_MOE_UP_G;
    constexpr int R  = FN_MOE_UP_R;
    constexpr int NT = G*FN_Q2_TPR;
    __shared__ float s_part[2][2*R][NT + 1];
    const int tid = threadIdx.x;
    const int g   = tid/FN_Q2_TPR;
    const int k   = tid - g*FN_Q2_TPR;
    const int y   = blockIdx.y;
    if (route != nullptr && blockIdx.x == 0 && tid == 0) {
        const int t = y/n_used;
        route[y].e = ids[t*si1 + y % n_used];
        route[y].w = weights[t*sw1 + y % n_used];
    }
    if (y >= (int) groups[0]) {
        return;
    }
    const uint32_t gr = groups[1 + y];
    const int c0 = (int) (gr & 0xffffu);
    const int c1 = (int) (gr >> 16) - 1;
    const int t0 = c0/n_used;
    const int e  = ids[t0*si1 + c0 % n_used];

    half2 a0[32];
    fn_q2_load_act(X + (int64_t) t0*xstride + k*32, a0);
    const int64_t row0 = (int64_t) blockIdx.x*(G*R) + g;
    if (c1 < 0) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const char * w = (m == 0 ? wg : wu) + (int64_t) e*nb2 + row0*nb1;
            fn_q2_raw raw[R];
            int       par[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                par[r] = fn_q2_par(w + (int64_t) r*G*nb1, k);
                fn_q2_load(w + (int64_t) r*G*nb1, k, par[r], raw[r]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                s_part[0][m*R + r][tid] = fn_q2_dot(raw[r], par[r], a0);
            }
        }
    } else {
        half2 a1[32];
        fn_q2_load_act(X + (int64_t) (c1/n_used)*xstride + k*32, a1);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const char * w = (m == 0 ? wg : wu) + (int64_t) e*nb2 + row0*nb1;
            fn_q2_raw raw[R];
            int       par[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                par[r] = fn_q2_par(w + (int64_t) r*G*nb1, k);
                fn_q2_load(w + (int64_t) r*G*nb1, k, par[r], raw[r]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                fn_q2_dot2(raw[r], par[r], a0, a1, s_part[0][m*R + r][tid], s_part[1][m*R + r][tid]);
            }
        }
    }
    __syncthreads();
    // thread (which, gg, r) of the first 2*G*R: row r of group gg of the group's first or second pair
    if (tid < 2*G*R) {
        const int which = tid/(G*R);
        const int c     = which == 0 ? c0 : c1;
        if (c >= 0) {
            const int tt = tid - which*(G*R);
            const int gg = tt/R;
            const int r  = tt - gg*R;
            float sg = 0.0f, su = 0.0f;
#pragma unroll 4
            for (int j = 0; j < FN_Q2_TPR; ++j) {
                sg += s_part[which][r][gg*FN_Q2_TPR + j];
                su += s_part[which][R + r][gg*FN_Q2_TPR + j];
            }
            const float xs = xscale[c/n_used];
            sg *= xs;
            su *= xs;
            h[(int64_t) c*n_ff + blockIdx.x*(G*R) + r*G + gg] = sg/(1.0f + expf(-sg))*su;
        }
    }
#else
    GGML_UNUSED_VARS(wg, wu, nb1, nb2, X, xstride, xscale, ids, si1, n_used, weights, sw1, h, n_ff, route, groups);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

#define FN_MOE_NU     10  // pairs of a token that a block of fn_moe_down has threads for
#define FN_MOE_DOWN_R 8   // rows per row group of a tile, in two passes

// grid: (n_embd/(G*R), tokens). Block: G row groups x FN_MOE_NU pairs x TPR = n_ff/64 threads (4, 5, 6, 8 or 12): thread (g, s, k) owns
// block k of the rows g, g + G, ... of the tile in the expert of the token's pair s, so the pairs of a token are
// computed side by side (one after the other, a block waits for memory once per pair) and summed like the threads
// of a row. Xh: the activations of h [pairs][n_ff halves] with the scales xsh [pairs]. y: [tokens][sy].
// row groups of a block by TPR: blocks of 100, 120 or 160 threads
static constexpr __host__ __device__ int fn_moe_down_groups(const int tpr) {
    return tpr == 4 ? 4 : tpr <= 8 ? 2 : 1;
}

template <class Q, int TPR>
static __global__ void __launch_bounds__(fn_moe_down_groups(TPR)*FN_MOE_NU*TPR, 5)
fn_moe_down(const char * __restrict__ wd, const int64_t nb1, const int64_t nb2,
            const half2 * __restrict__ Xh, const float * __restrict__ xsh, const fn_moe_route * __restrict__ route,
            const int n_used, const int n_hot, float * __restrict__ y, const int64_t sy) {
#if defined(FP16_AVAILABLE)
    constexpr int R   = FN_MOE_DOWN_R;
    constexpr int TPG = FN_MOE_NU*TPR;  // threads per row
    constexpr int G   = fn_moe_down_groups(TPR);
    constexpr int NT  = G*TPG;
    __shared__ float s_part[R][NT + 1];
    const int tid = threadIdx.x;
    const int g   = tid/TPG;
    const int j   = tid - g*TPG;
    const int s   = j/TPR;
    const int k   = j - s*TPR;
    const int t   = blockIdx.y;
    const int c   = t*n_used + s;

    fn_moe_route rt = { n_hot, 0.0f };
    if (s < n_used) {
        rt = route[c];
    }
    if (rt.e < n_hot) {
        half2 a[32];
        Q::load_act(Xh + (int64_t) c*(TPR*32) + k*32, a);
        const float  ws = rt.w*xsh[c];
        const char * w  = wd + (int64_t) rt.e*nb2 + ((int64_t) blockIdx.x*(G*R) + g)*nb1;
#pragma unroll
        for (int b = 0; b < R; b += 4) {
            typename Q::raw_t raw[4];
            int               par[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                par[r] = Q::par(w + (int64_t) (b + r)*G*nb1, k);
                Q::load(w + (int64_t) (b + r)*G*nb1, k, par[r], raw[r]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_part[b + r][tid] = ws*Q::dot(raw[r], par[r], a);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s_part[r][tid] = 0.0f;
        }
    }
    __syncthreads();
    // thread (gg, r) of the first G*R: row r of group gg
    if (tid < G*R) {
        const int gg = tid/R;
        const int r  = tid - gg*R;
        float v = 0.0f;
#pragma unroll 4
        for (int q = 0; q < TPG; ++q) {
            v += s_part[r][gg*TPG + q];
        }
        y[t*sy + blockIdx.x*(G*R) + r*G + gg] = v;
    }
#else
    GGML_UNUSED_VARS(wd, nb1, nb2, Xh, xsh, route, n_used, n_hot, y, sy);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

#ifndef FN_STANDALONE

// Are the n nodes from node i the ops, computed, and used by nothing but each other, except for the last one?
// ggml_can_fuse_subgraph asks more than these patterns have: it refuses a node that is a view of a tensor outside
// (a RESHAPE of an input, which nothing elides) and a cast (a CPY whose destination is the node itself and counts
// as a use).
// GGML_CUDA_FN_OFF: a bit mask of the fused patterns below that are left to the generic ops
enum fn_pattern_bit { FN_PAT_GDN_OUT, FN_PAT_GATE_OUT, FN_PAT_QSA_SEL, FN_PAT_QSA_POOL, FN_PAT_NORM_ROPE, FN_PAT_GDN_PRE, FN_PAT_QSA_ATTN };

static bool fn_pattern_on(const fn_pattern_bit bit) {
    static const int off = getenv("GGML_CUDA_FN_OFF") != nullptr ? atoi(getenv("GGML_CUDA_FN_OFF")) : 0;
    return ggml_cuda_fn_enabled() && (off & (1 << bit)) == 0;
}

bool ggml_cuda_fn_pattern_closed(const ggml_cgraph * cgraph, const int i, const ggml_op * ops, const int n, const uint64_t open) {
    if (i + n > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * node = cgraph->nodes[i + k];
        if (node->op != ops[k] || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (k == n - 1 || ((open >> k) & 1)) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int j = 0; j < n; ++j) {
            const ggml_tensor * other = cgraph->nodes[i + j];
            for (int q = 0; q < GGML_MAX_SRC; ++q) {
                uses += other->src[q] == node;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, i + k)) {
            return false;
        }
    }
    return true;
}

static bool fn_pattern_closed(const ggml_cgraph * cgraph, const int i, const ggml_op * ops, const int n) {
    return ggml_cuda_fn_pattern_closed(cgraph, i, ops, n, 0);
}


static void fn_pattern_why(const char * name, const ggml_cgraph * cgraph, const int i, const ggml_op * ops, const int n) {
    static std::atomic<int> n_msg { 0 };
    if (!fn_debug() || i + 3 > cgraph->n_nodes || cgraph->nodes[i + 1]->op != ops[1] || cgraph->nodes[i + 2]->op != ops[2] ||
        n_msg.fetch_add(1) >= 60) {
        return;
    }
    for (int k = 0; k < n; ++k) {
        if (i + k >= cgraph->n_nodes) {
            fprintf(stderr, "fn-decline: %s at %d: graph ends at +%d\n", name, i, k);
            return;
        }
        const ggml_tensor * node = cgraph->nodes[i + k];
        if (node->op != ops[k]) {
            fprintf(stderr, "fn-decline: %s at %d: +%d is %s, expected %s\n", name, i, k, ggml_op_name(node->op), ggml_op_name(ops[k]));
            return;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            fprintf(stderr, "fn-decline: %s at %d: +%d (%s) is not computed\n", name, i, k, ggml_op_name(node->op));
            return;
        }
        if (k == n - 1) {
            break;
        }
        int uses = 0;
        for (int j = 0; j < n && i + j < cgraph->n_nodes; ++j) {
            for (int q = 0; q < GGML_MAX_SRC; ++q) {
                uses += cgraph->nodes[i + j]->src[q] == node;
            }
        }
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || uses != ggml_node_get_use_count(cgraph, i + k)) {
            fprintf(stderr, "fn-decline: %s at %d: +%d (%s %s) output %d, uses inside %d of %d\n", name, i, k, ggml_op_name(node->op),
                    node->name, (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0, uses, ggml_node_get_use_count(cgraph, i + k));
            return;
        }
    }
}

static bool fn_decline(const char * what, const int i) {
    static std::atomic<int> n_msg { 0 };
    if (fn_debug() && n_msg.fetch_add(1) < 60) {
        fprintf(stderr, "fn-decline: %s at %d\n", what, i);
    }
    return false;
}

static bool fn_hc_aligned(const ggml_tensor * t) {
    return ((uintptr_t) t->data & 0xF) == 0;
}

static bool fn_overlap(const ggml_tensor * x, const ggml_tensor * y) {
    const char * x0 = (const char *) x->data;
    const char * y0 = (const char *) y->data;
    return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
}

// the norm of a read: R [n_embd, hc, nt], w_norm [n_embd, hc]
static bool fn_hc_norm_supported(const ggml_tensor * rms, const ggml_tensor * mul) {
    const ggml_tensor * R  = rms->src[0];
    const ggml_tensor * wn = mul->src[1];
    const int64_t n_embd = R->ne[0];
    return mul->src[0] == rms && R->type == GGML_TYPE_F32 && wn->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
           R->ne[1] == FN_HC && R->ne[2] <= FN_MAX_T && R->ne[3] == 1 && ggml_is_contiguous(R) && ggml_is_contiguous(mul) &&
           ggml_are_same_shape(R, mul) && ggml_is_contiguous(wn) && wn->ne[0] == n_embd && wn->ne[1] == FN_HC && ggml_nrows(wn) == FN_HC &&
           n_embd % (4*WARP_SIZE) == 0 && n_embd/4 <= 1024 && n_embd/4/WARP_SIZE <= FN_HCN_MAX_NW &&
           fn_hc_aligned(R) && fn_hc_aligned(wn) && fn_hc_aligned(mul);
}

// Tail FN_HC inject rows of a merged hc_down_inject matrix [hd, hc_lr + FN_HC] (one warp per inject row, one block per token).
static __global__ void fn_hc_inject_p8(
        const uint4 * __restrict__ W_inj, const half * __restrict__ D_inj, const float * __restrict__ rs_inj,
        const half2 * __restrict__ X, const float * __restrict__ xs, const int hd,
        const float es, const float eb, float * __restrict__ dst, const int64_t dst_stride,
        float * __restrict__ dst_mirror) {
#if defined(FP16_AVAILABLE)
    const int t    = blockIdx.x;
    const int g    = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const half2 magic = __float2half2_rn(1152.0f);
    const half2 * Xt  = X + (size_t) t*(hd/2);
    const uint4 * Wg  = W_inj + (size_t) g*(hd/16);
    const half *  Dg  = D_inj + (size_t) g*(hd/32);
    float acc = 0.0f;
    for (int k = lane; k < hd/16; k += WARP_SIZE) {
        half2 a[1][8];
        fn_load_act<1>(Xt, hd/2, k, a);
        const uint4 v = __ldg(Wg + k);
        half s;
        fn_dot16<1>(v, Dg[k >> 1], magic, a, &s);
        acc += __half2float(s);
    }
#pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, off);
    }
    if (lane == 0) {
        const float val = es*(acc*rs_inj[g]*xs[t]) + eb;
        dst[(int64_t) t*dst_stride + g] = val;
        if (dst_mirror != nullptr) {
            dst_mirror[t*FN_HC + g] = val;
        }
    }
#else
    GGML_UNUSED_VARS(W_inj, D_inj, rs_inj, X, xs, hd, es, eb, dst, dst_stride, dst_mirror);
    NO_DEVICE_CODE;
#endif
}

// Single-launch fused HC down + SiLU + FP16 activation quantization + optional tail FN_HC inject rows (W3-K1):
//   - blocks 0 .. n_lo_blocks - 1 (4 lo rows/CTA, 64 threads/row across full hd columns) compute SiLU(es*(W*x) + eb),
//     write lo_dst [T][hc_lr], fence to L2, and the last retiring lo CTA quantizes lo_dst -> Xl [T][hc_lr] + xsl [T]
//     (coherent volatile L2 read on sm_60; resets *retire_cnt = 0u for CUDA Graph replay);
//   - optional block n_lo_blocks (launched when merged == true) computes the 4 inject rows for all T tokens into
//     inj_dst + inj_mirror and exits immediately without touching retire_cnt.
template <int T>
static __global__ void __launch_bounds__(256, 2)
fn_hc_down_inj_p8(
        const uint4 * __restrict__ W_all, const half * __restrict__ D_all, const float * __restrict__ rs_all,
        const half2 * __restrict__ X, const float * __restrict__ xs,
        const int hd, const int hc_lr, const int n_lo_blocks,
        const float es, const float eb, const float gain,
        float * lo_dst, half * __restrict__ Xl, float * __restrict__ xsl,
        float * __restrict__ inj_dst, const int64_t inj_stride, float * __restrict__ inj_mirror,
        unsigned int * retire_cnt) {
#if defined(FP16_AVAILABLE)
    __shared__ float s_w1[4][T];
    __shared__ float s_amax[8];
    __shared__ int   s_is_last;

    const int  tid     = threadIdx.x;
    const int  r_local = tid >> 6;         // 0..3 (4 rows per CTA)
    const int  col_tid = tid & 63;         // 0..63 (64 threads per row)
    const int  sub_w   = (tid >> 5) & 1;   // 0..1 (2 warps per row)
    const int  lane    = tid & 31;
    const bool is_inj  = (int) blockIdx.x == n_lo_blocks;
    const int  row     = is_inj ? (hc_lr + r_local) : ((int) blockIdx.x * 4 + r_local);
    const int  hd16    = hd >> 4;
    const int  hd32    = hd >> 5;

    const uint4 * W_row = W_all + (size_t) row * hd16;
    const half *  D_row = D_all + (size_t) row * hd32;
    const half2   magic = __float2half2_rn(1152.0f);

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

    for (int k = col_tid; k < hd16; k += 64) {
        const uint4 v = __ldg(W_row + k);
        const half  d = D_row[k >> 1];
        half2 w[8];
        fn_p8_decode(v, magic, w);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 * ap = (const int4 *) (X + (int64_t) t * (hd >> 1) + k * 8);
            const int4 a0 = __ldg(ap + 0);
            const int4 a1 = __ldg(ap + 1);
            half2 p = __hmul2(w[0], fn_h2(a0.x));
            p = __hfma2(w[1], fn_h2(a0.y), p);
            p = __hfma2(w[2], fn_h2(a0.z), p);
            p = __hfma2(w[3], fn_h2(a0.w), p);
            p = __hfma2(w[4], fn_h2(a1.x), p);
            p = __hfma2(w[5], fn_h2(a1.y), p);
            p = __hfma2(w[6], fn_h2(a1.z), p);
            p = __hfma2(w[7], fn_h2(a1.w), p);
            acc[t] += __half2float(__hmul(__hadd(__low2half(p), __high2half(p)), d));
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            acc[t] += __shfl_xor_sync(0xffffffff, acc[t], off);
        }
    }
    if (sub_w == 1 && lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            s_w1[r_local][t] = acc[t];
        }
    }
    __syncthreads();

    if (sub_w == 0 && lane == 0) {
        const float rs = rs_all[row];
        if (is_inj) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float val = es * ((acc[t] + s_w1[r_local][t]) * rs * xs[t]) + eb;
                inj_dst[(int64_t) t * inj_stride + r_local] = val;
                if (inj_mirror != nullptr) {
                    inj_mirror[t * FN_HC + r_local] = val;
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float z   = es * ((acc[t] + s_w1[r_local][t]) * rs * xs[t]) + eb;
                const float val = z / (1.0f + expf(-z));
                lo_dst[(size_t) t * hc_lr + row] = val;
            }
        }
    }

    if (is_inj) {
        return;
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
        const unsigned int old = atomicAdd(retire_cnt, 1u);
        if (old == (unsigned int) (n_lo_blocks - 1)) {
            *(volatile unsigned int *) retire_cnt = 0u;
            __threadfence();
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    // Winning CTA: coherent L2 read of lo_dst (no stale sm_60 non-coherent L1/tex lines) -> Xl + xsl.
    for (int t = 0; t < T; ++t) {
        const volatile float * lv = (const volatile float *) (lo_dst + (size_t) t * hc_lr);
        const float v0 = tid < hc_lr ? lv[tid] : 0.0f;
        const float v1 = (tid + 256) < hc_lr ? lv[tid + 256] : 0.0f;
        float m = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        }
        if ((tid & (WARP_SIZE - 1)) == 0) {
            s_amax[tid / WARP_SIZE] = m;
        }
        __syncthreads();
        m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, s_amax[w]);
        }
        const float sc = m > 0.0f ? gain / m : 0.0f;
        if (tid < hc_lr) {
            Xl[(size_t) t * hc_lr + tid] = __float2half_rn(v0 * sc);
        }
        if (tid + 256 < hc_lr) {
            Xl[(size_t) t * hc_lr + tid + 256] = __float2half_rn(v1 * sc);
        }
        if (tid == 0) {
            xsl[t] = m > 0.0f ? m / gain : 0.0f;
        }
        if (t + 1 < T) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(W_all, D_all, rs_all, X, xs, hd, hc_lr, n_lo_blocks, es, eb, gain,
                     lo_dst, Xl, xsl, inj_dst, inj_stride, inj_mirror, retire_cnt);
    NO_DEVICE_CODE;
#endif
}

// down, SiLU, up and the gated sum of a read whose xn is in a.mul
static bool fn_hc_tail_supported(const ggml_cuda_hc_mix_args & a) {
    const ggml_tensor * wd = a.mm_down->src[0];
    const ggml_tensor * wu = a.mm_up->src[0];
    const int64_t n_embd = a.mul->ne[0];
    const bool    merged = a.lo_view != nullptr;
    const int64_t hc_lr  = merged ? a.lo_view->ne[0] : wd->ne[1];
    fn_dense_geom gm;
    ggml_cuda_fn_plane pd, pu;
    if (!ggml_cuda_fn_planar(wd, &pd) || !ggml_cuda_fn_planar(wu, &pu) || pd.p6 || pu.p6 || pu.q4) {
        return false;
    }
    if (merged) {
        if (pd.q4 || pd.tail_rows != FN_HC || wd->ne[1] != hc_lr + FN_HC ||
            a.scale->type != GGML_TYPE_F32 || a.scale->nb[0] != sizeof(float) ||
            fn_overlap(a.scale, a.mul) || fn_overlap(a.scale, a.pre)) {
            return false;
        }
    } else if (pd.tail_rows != 0 || wd->ne[1] != hc_lr) {
        return false;
    }
    return a.mul->ne[1] == FN_HC && a.mul->ne[2] <= FN_MAX_T &&
           a.mul->type == GGML_TYPE_F32 && ggml_is_contiguous(a.mul) &&
           wd->ne[0] == FN_HC*n_embd && wu->ne[0] == hc_lr && wu->ne[1] == FN_HC*n_embd &&
           n_embd % (2*FN_HC_UP_R) == 0 && n_embd % 4 == 0 && fn_dense_geometry(FN_HC*n_embd, &gm) && gm.s == FN_HC &&
           (hc_lr == 16*16 || hc_lr == 16*FN_HC_UP_TPR) && hc_lr % fn_dense_tile_rows(FN_HC*n_embd) == 0 && hc_lr <= 2*FN_ACT_TPB &&
           a.pre->type == GGML_TYPE_F32 && ggml_is_contiguous(a.pre) && !fn_overlap(a.mul, a.pre);
}

bool ggml_cuda_fn_hc_mix_supported(const ggml_cuda_hc_mix_args & a) {
    return fn_hc_norm_supported(a.rms, a.mul) && fn_hc_tail_supported(a) &&
           !fn_overlap(a.mul, a.rms->src[0]) && !fn_overlap(a.pre, a.rms->src[0]);
}

// What the norm of a read writes for its down mat-vec (reading xd, the view of xn as [hc*n_embd, nt]) and for the
// consumers of its output pre (either may be null)
static fn_hc_norm_out fn_hc_norm_outputs(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, const ggml_tensor * xd, const ggml_tensor * pre) {
    const int n_embd = (int) mul->ne[0];
    const int nt     = (int) mul->ne[2];
    fn_hc_norm_out o = { nullptr, nullptr, nullptr, 0.0f };
    if (xd == nullptr) {
        return o;
    }
    fn_act_slot & sd = fn_act_put(ctx, xd, FN_HC*n_embd, nt, true);
    o.X  = fn_act_X(sd);
    o.xs = fn_act_xs(sd);
    if (pre != nullptr) {
        fn_act_slot & sp = fn_act_put(ctx, pre, n_embd, nt, false);
        // the put above may not have taken the slot of xd
        GGML_ASSERT(&sp != &sd);
        o.xs_mixed  = fn_act_xs(sp);
        o.mix_scale = fabsf(ggml_get_op_params_f32(pre, 0))/fn_gain(n_embd);
    }
    return o;
}

static void fn_hc_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a) {
    const ggml_tensor * wd = a.mm_down->src[0];
    const ggml_tensor * wu = a.mm_up->src[0];
    const ggml_tensor * xd = a.mm_down->src[1];
    const int     n_embd = (int) a.mul->ne[0];
    const int     nt     = (int) a.mul->ne[2];
    const int     hc_lr  = (int) (a.lo_view != nullptr ? a.lo_view->ne[0] : wd->ne[1]);
    const int     hd     = FN_HC*n_embd;
    const int64_t sxn_c  = a.mul->nb[1]/sizeof(float);
    const int64_t sxn_t  = a.mul->nb[2]/sizeof(float);
    const int64_t smx_t  = a.pre->nb[1]/sizeof(float);
    const int     nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    cudaStream_t  stream = ctx.stream();

    ggml_cuda_fn_plane pd, pu;
    GGML_ASSERT(ggml_cuda_fn_planar(wd, &pd) && ggml_cuda_fn_planar(wu, &pu));
    GGML_ASSERT(sxn_c == n_embd); // the four streams of a token are one vector of hd values

    ggml_cuda_pool_alloc<float> lo (ctx.pool(), (size_t) nt*hc_lr);
    ggml_cuda_pool_alloc<half>  Xl (ctx.pool(), (size_t) nt*hc_lr);
    ggml_cuda_pool_alloc<float> xsl(ctx.pool(), nt);

    // the activations of xn: from the norm, or converted here
    const fn_act_slot & sx = fn_act_get(ctx, xd, (const float *) a.mul->data, sxn_t, hd, nt);
    const float es = ggml_get_op_params_f32(a.scale, 0);
    const float eb = ggml_get_op_params_f32(a.scale, 1);
    static const bool hc_down_inj_fused = getenv("GGML_CUDA_FN_HC_DOWN_INJ") == nullptr ||
                                          atoi(getenv("GGML_CUDA_FN_HC_DOWN_INJ")) != 0;
    if (hc_down_inj_fused && !pd.q4 && !pd.p6 && (hc_lr % 4) == 0 && hc_lr <= 512 && (hd % 16) == 0 &&
            ctx.w3_sync_mem != nullptr) {
        const int     n_lo_blocks = hc_lr / 4;
        const bool    merged      = a.lo_view != nullptr;
        const int     grid_blocks = n_lo_blocks + (merged ? 1 : 0);
        const uint4 * W_all       = (const uint4 *) wd->data;
        const half *  D_all       = (const half *) ((const char *) wd->data + (size_t) wd->ne[1] * hd);
        float *       inj_dst     = merged ? (float *) a.scale->data + hc_lr : nullptr;
        const int64_t inj_stride  = merged ? (int64_t) (a.scale->nb[1] / sizeof(float)) : 0;
        const float   gain        = fn_gain(hc_lr);
#define FN_HC_DOWN_INJ_LAUNCH(NT_VAL)                                                                                \
        fn_hc_down_inj_p8<NT_VAL><<<grid_blocks, 256, 0, stream>>>(                                                  \
            W_all, D_all, pd.rowscale, (const half2 *) fn_act_X(sx), fn_act_xs(sx),                                  \
            hd, hc_lr, n_lo_blocks, es, eb, gain, lo.get(), Xl.get(), xsl.get(),                                     \
            inj_dst, inj_stride, merged ? ctx.fn_hc_inj_buf : nullptr, ctx.w3_hc_retire());                          \
        break;
        switch (nt) {
            case 1: FN_HC_DOWN_INJ_LAUNCH(1)
            case 2: FN_HC_DOWN_INJ_LAUNCH(2)
            case 3: FN_HC_DOWN_INJ_LAUNCH(3)
            case 4: FN_HC_DOWN_INJ_LAUNCH(4)
            case 5: FN_HC_DOWN_INJ_LAUNCH(5)
            case 6: FN_HC_DOWN_INJ_LAUNCH(6)
            case 7: FN_HC_DOWN_INJ_LAUNCH(7)
            case 8: FN_HC_DOWN_INJ_LAUNCH(8)
            default: GGML_ABORT("fatal error");
        }
#undef FN_HC_DOWN_INJ_LAUNCH
        if (merged) {
            ctx.fn_hc_inj_src = a.scale->data;
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        fn_dense_wide(ctx, wd, sx, nt, FN_EPI_SILU, es, eb, lo.get(), hc_lr, Xl.get(), xsl.get());
        if (a.lo_view != nullptr) {
            const uint4 * W_inj = (const uint4 *) ((const char *) wd->data + (size_t) hc_lr*hd);
            const half *  D_inj = (const half *)  ((const char *) wd->data + (size_t) wd->ne[1]*hd) + (size_t) hc_lr*(hd/32);
            fn_hc_inject_p8<<<nt, FN_HC*WARP_SIZE, 0, stream>>>(
                W_inj, D_inj, pd.rowscale + hc_lr, (const half2 *) fn_act_X(sx), fn_act_xs(sx), hd,
                es, eb, (float *) a.scale->data + hc_lr, a.scale->nb[1]/sizeof(float), ctx.fn_hc_inj_buf);
            ctx.fn_hc_inj_src = a.scale->data;
            CUDA_CHECK(cudaGetLastError());
        }
    }

    // the output as activations, if the norm left its scales
    fn_act_slot * sp = fn_act_find(ctx, a.pre, n_embd, nt);
    half *        Xm = nullptr;
    const float * xm = nullptr;
    if (sp != nullptr && !sp->full) {
        Xm = fn_act_X(*sp);
        xm = fn_act_xs(*sp);
        sp->full = true;
    }

    const uint4 * Wu    = (const uint4 *) wu->data;
    const half *  Du    = (const half *) ((const char *) wu->data + (int64_t) hd*hc_lr);
    const float   scale = ggml_get_op_params_f32(a.pre, 0);
    const int     ntiles = n_embd/(2*FN_HC_UP_R);
#define FN_HC_UP_LAUNCH(N, TPR, BPS)                                                                                  \
            fn_hc_up<N, TPR, BPS><<<std::min(ntiles, nsm*BPS), FN_HC_UP_G*TPR, 0, stream>>>(                          \
                Wu, Du, pu.rowscale, (const half2 *) Xl.get(), xsl.get(), n_embd, scale,                              \
                (const float *) a.mul->data, (int) sxn_c, (int) sxn_t, (float *) a.pre->data, (int) smx_t, Xm, xm);   \
            break;
    if (hc_lr == 256) {
        switch (nt) {
            case 1: FN_HC_UP_LAUNCH(1, 16, 10)
            case 2: FN_HC_UP_LAUNCH(2, 16,  8)
            case 3: FN_HC_UP_LAUNCH(3, 16,  6)
            case 4: FN_HC_UP_LAUNCH(4, 16,  5)
            case 5: FN_HC_UP_LAUNCH(5, 16,  5)
            case 6: FN_HC_UP_LAUNCH(6, 16,  4)
            case 7: FN_HC_UP_LAUNCH(7, 16,  4)
            case 8: FN_HC_UP_LAUNCH(8, 16,  4)
            default: GGML_ABORT("fatal error");
        }
    } else {
        switch (nt) {
            case 1: FN_HC_UP_LAUNCH(1, FN_HC_UP_TPR, 8)
            case 2: FN_HC_UP_LAUNCH(2, FN_HC_UP_TPR, 6)
            case 3: FN_HC_UP_LAUNCH(3, FN_HC_UP_TPR, 5)
            case 4: FN_HC_UP_LAUNCH(4, FN_HC_UP_TPR, 4)
            case 5: FN_HC_UP_LAUNCH(5, FN_HC_UP_TPR, 4)
            case 6: FN_HC_UP_LAUNCH(6, FN_HC_UP_TPR, 3)
            case 7: FN_HC_UP_LAUNCH(7, FN_HC_UP_TPR, 3)
            case 8: FN_HC_UP_LAUNCH(8, FN_HC_UP_TPR, 3)
            default: GGML_ABORT("fatal error");
        }
    }
#undef FN_HC_UP_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_fn_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a) {
    const ggml_tensor * R  = a.rms->src[0];
    const ggml_tensor * wn = a.mul->src[1];
    const int n_embd = (int) R->ne[0];
    const int nt     = (int) R->ne[2];

    const fn_hc_norm_out o = fn_hc_norm_outputs(ctx, a.mul, a.mm_down->src[1], a.pre);
    fn_hc_norm<<<nt, n_embd/4, 0, ctx.stream()>>>(
        (const float *) R->data, R->nb[1]/sizeof(float), R->nb[2]/sizeof(float), (const float *) wn->data, n_embd,
        ggml_get_op_params_f32(a.rms, 0), (float *) a.mul->data, a.mul->nb[1]/sizeof(float), a.mul->nb[2]/sizeof(float), o);
    CUDA_CHECK(cudaGetLastError());

    fn_hc_tail(ctx, a);
}

// The six (or seven when down+inject is merged with a VIEW) nodes of a read after its norm.
static bool fn_hc_tail_nodes(ggml_tensor * const * n, const int n_avail, ggml_cuda_hc_mix_args & a) {
    if (n_avail < 6) {
        return false;
    }
    const bool merged = n_avail >= 7 && n[2]->op == GGML_OP_VIEW;
    a.mm_down = n[0];
    a.scale   = n[1];
    const ggml_tensor * rs_up = nullptr;
    if (merged) {
        a.lo_view = n[2];
        a.silu    = n[3];
        a.mm_up   = n[4];
        rs_up     = n[5];
        a.pre     = n[6];
        a.n_nodes = 7;
    } else {
        a.lo_view = nullptr;
        a.silu    = n[2];
        a.mm_up   = n[3];
        rs_up     = n[4];
        a.pre     = n[5];
        a.n_nodes = 6;
    }
    if (a.mm_down->op != GGML_OP_MUL_MAT || a.scale->op != GGML_OP_SCALE || a.silu->op != GGML_OP_UNARY ||
        a.mm_up->op != GGML_OP_MUL_MAT || rs_up->op != GGML_OP_RESHAPE || a.pre->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    const ggml_tensor * xd = a.mm_down->src[1]; // view of xn as [hc*n_embd, nt]
    const ggml_tensor * xp = a.pre->src[0];     // view of xn as [n_embd, hc, nt]
    if (xd->view_src == nullptr || xd->view_src->op != GGML_OP_MUL || xp->view_src != xd->view_src ||
        xd->data != xd->view_src->data || xp->data != xd->view_src->data) {
        return false;
    }
    a.mul = xd->view_src;
    a.rms = nullptr;
    const ggml_tensor * lo_in = merged ? a.lo_view : a.scale;
    if (ggml_get_unary_op(a.silu) != GGML_UNARY_OP_SILU || ggml_get_op_params_i32(a.pre, 1) == 0 ||
        a.scale->src[0] != a.mm_down || a.silu->src[0] != lo_in || a.mm_up->src[1] != a.silu ||
        a.pre->src[1] != rs_up || rs_up->view_src != a.mm_up || a.mul->ne[3] != 1) {
        return false;
    }
    if (merged && (a.lo_view->view_src != a.scale || a.lo_view->data != a.scale->data ||
                   a.lo_view->ne[0] + FN_HC != a.scale->ne[0] || a.lo_view->ne[1] != a.mul->ne[2] ||
                   a.lo_view->ne[2] != 1 || a.lo_view->ne[3] != 1 ||
                   a.lo_view->nb[0] != sizeof(float) || a.lo_view->nb[1] != a.scale->nb[1])) {
        return false;
    }
    return fn_hc_tail_supported(a);
}

// the read without its norm (the xn of a.mul was computed with an AllReduce, ggml_cuda_fn_ar_epilogue)
bool ggml_cuda_fn_hc_tail_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_hc_mix_args & a) {
    if (!ggml_cuda_fn_enabled() || i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (i + 6 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_VIEW) {
        static const ggml_op ops_m[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
        const int outputs_m[] = { i + 1, i + 6 };
        return ggml_can_fuse_subgraph(cgraph, i, 7, ops_m, outputs_m, 2) &&
               fn_hc_tail_nodes(cgraph->nodes + i, cgraph->n_nodes - i, a) && a.n_nodes == 7;
    }
    static const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    const int outputs[] = { i + 5 };
    return ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 1) &&
           fn_hc_tail_nodes(cgraph->nodes + i, cgraph->n_nodes - i, a) && a.n_nodes == 6;
}

void ggml_cuda_fn_hc_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a) {
    fn_hc_tail(ctx, a);
}

// ---------------------------------------------------------------------------------------------------------------
// the shared expert (shexp-fuse.cuh) on planar weights:
//   gate and up as two segments of one launch, the SwiGLU of their outputs as activations, down.
// The gate of the expert's output, sigmoid(w_gate_inp . x), is one value per token: it goes into the scale of the
// activations that down reads.

bool ggml_cuda_fn_shexp_supported(const ggml_cuda_shexp_args & a) {
    const ggml_tensor * x   = a.gate->src[1];
    const ggml_tensor * wg  = a.gate->src[0];
    const ggml_tensor * wu  = a.up->src[0];
    const ggml_tensor * wd  = a.down->src[0];
    const ggml_tensor * wgi = a.ginp->src[0];
    const int64_t n_ff = wg->ne[1];
    fn_dense_geom gu, gd;
    ggml_cuda_fn_plane pg, pu, pd;
    return ggml_cuda_fn_enabled() &&
           ggml_cuda_fn_planar(wg, &pg) && ggml_cuda_fn_planar(wu, &pu) && ggml_cuda_fn_planar(wd, &pd) &&
           !pg.p6 && !pu.p6 && !pd.p6 &&
           x->ne[1] <= FN_MAX_T && fn_dense_geometry(wg->ne[0], &gu) && gu.s == 1 && fn_dense_geometry(wd->ne[0], &gd) && gd.s == 1 &&
           n_ff <= 4*FN_ACT_TPB && (wgi->type == GGML_TYPE_F32 || wgi->type == GGML_TYPE_BF16) && ggml_is_contiguous(x);
}

// h = silu(g)*u of a token as activations; their scale times sigmoid(w_gi . x). One block per token; n <= 4*FN_ACT_TPB.
template <typename T_gi>
static __global__ void fn_swiglu_h16(const float * __restrict__ g, const float * __restrict__ u, const int n,
                                     const float * __restrict__ x, const int64_t sx, const int n_embd,
                                     const T_gi * __restrict__ w_gi, const float gain,
                                     half * __restrict__ X, float * __restrict__ xscale) {
    __shared__ float s_red[2][FN_ACT_TPB/WARP_SIZE];
    const int t = blockIdx.x;
    float h[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float m    = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j*FN_ACT_TPB;
        if (i < n) {
            const float gv = g[(int64_t) t*n + i];
            h[j] = gv/(1.0f + expf(-gv))*u[(int64_t) t*n + i];
            m    = fmaxf(m, fabsf(h[j]));
        }
    }
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += FN_ACT_TPB) {
        dot += ggml_cuda_cast<float>(w_gi[i])*x[t*sx + i];
    }
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        m    = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        dot += __shfl_xor_sync(0xffffffff, dot, o);
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        s_red[0][threadIdx.x / WARP_SIZE] = m;
        s_red[1][threadIdx.x / WARP_SIZE] = dot;
    }
    __syncthreads();
    m   = 0.0f;
    dot = 0.0f;
#pragma unroll
    for (int w = 0; w < FN_ACT_TPB/WARP_SIZE; ++w) {
        m    = fmaxf(m, s_red[0][w]);
        dot += s_red[1][w];
    }
    const float sc = m > 0.0f ? gain/m : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j*FN_ACT_TPB;
        if (i < n) {
            X[(int64_t) t*n + i] = __float2half_rn(h[j]*sc);
        }
    }
    if (threadIdx.x == 0) {
        xscale[t] = (m > 0.0f ? m/gain : 0.0f)/(1.0f + expf(-dot));
    }
}

// g, u: gate and up of the nt tokens, n_ff apart
static void fn_shexp_down(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_args & a, const float * g, const float * u) {
    const ggml_tensor * x   = a.gate->src[1];
    const ggml_tensor * wd  = a.down->src[0];
    const ggml_tensor * wgi = a.ginp->src[0];
    const int     n_embd = (int) wd->ne[1];
    const int     n_ff   = (int) wd->ne[0];
    const int     nt     = (int) x->ne[1];
    const int64_t sx     = x->nb[1]/sizeof(float);
    cudaStream_t  stream = ctx.stream();

    ggml_cuda_fn_plane pd;
    GGML_ASSERT(ggml_cuda_fn_planar(wd, &pd));

    ggml_cuda_pool_alloc<char> hm(ctx.pool(), (size_t) FN_MAX_T*n_ff*sizeof(half) + FN_MAX_T*sizeof(float));
    fn_act_slot h;
    h.mem = hm.get();
    h.n   = n_ff;

    if (wgi->type == GGML_TYPE_F32) {
        fn_swiglu_h16<float><<<nt, FN_ACT_TPB, 0, stream>>>(g, u, n_ff, (const float *) x->data, sx,
            n_embd, (const float *) wgi->data, fn_gain(n_ff), fn_act_X(h), fn_act_xs(h));
    } else {
        fn_swiglu_h16<nv_bfloat16><<<nt, FN_ACT_TPB, 0, stream>>>(g, u, n_ff, (const float *) x->data, sx,
            n_embd, (const nv_bfloat16 *) wgi->data, fn_gain(n_ff), fn_act_X(h), fn_act_xs(h));
    }
    CUDA_CHECK(cudaGetLastError());

    const fn_dense_part pdn = fn_dense_part_of(wd, pd, 0, h, (float *) a.mul->data, a.mul->nb[1]/sizeof(float));
    fn_dense(nt, &pdn, 1, ggml_cuda_info().devices[ctx.device].nsm, stream);
}

void ggml_cuda_fn_shexp(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_args & a) {
    const ggml_tensor * x   = a.gate->src[1];
    const ggml_tensor * wg  = a.gate->src[0];
    const ggml_tensor * wu  = a.up->src[0];
    const int     n_embd = (int) wg->ne[0];
    const int     n_ff   = (int) wg->ne[1];
    const int     nt     = (int) x->ne[1];
    const int64_t sx     = x->nb[1]/sizeof(float);

    ggml_cuda_fn_plane pg, pu;
    GGML_ASSERT(ggml_cuda_fn_planar(wg, &pg) && ggml_cuda_fn_planar(wu, &pu));

    ggml_cuda_pool_alloc<float> gu(ctx.pool(), (size_t) 2*nt*n_ff);
    const fn_act_slot & sxa = fn_act_get(ctx, x, (const float *) x->data, sx, n_embd, nt);
    const fn_dense_part pt[2] = {
        fn_dense_part_of(wg, pg, 0, sxa, gu.get(), n_ff),
        fn_dense_part_of(wu, pu, 0, sxa, gu.get() + (size_t) nt*n_ff, n_ff),
    };
    fn_dense(nt, pt, 2, ggml_cuda_info().devices[ctx.device].nsm, ctx.stream());
    fn_shexp_down(ctx, a, gu.get(), gu.get() + (size_t) nt*n_ff);
}

bool ggml_cuda_fn_shexp_tail_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_shexp_args & a) {
    static const ggml_op ops[] = { GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
    if (!ggml_cuda_fn_enabled() || i + 4 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_GLU) {
        return false;
    }
    const int outputs[] = { i + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops, outputs, 1)) {
        return false;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    a.glu  = n[0];
    a.gate = a.glu->src[0];
    a.up   = a.glu->src[1];
    a.down = n[1];
    a.ginp = n[2];
    a.sig  = n[3];
    a.mul  = n[4];
    if (a.gate->op != GGML_OP_MUL_MAT || a.up->op != GGML_OP_MUL_MAT ||
        ggml_get_glu_op(a.glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(a.glu, 1) != 0 ||
        ggml_get_unary_op(a.sig) != GGML_UNARY_OP_SIGMOID || a.sig->src[0] != a.ginp ||
        a.down->src[1] != a.glu || a.mul->src[0] != a.down || a.mul->src[1] != a.sig) {
        return false;
    }
    const ggml_tensor * x   = a.gate->src[1];
    const ggml_tensor * wg  = a.gate->src[0];
    const ggml_tensor * wu  = a.up->src[0];
    const ggml_tensor * wd  = a.down->src[0];
    const ggml_tensor * wgi = a.ginp->src[0];
    const int64_t n_embd = wg->ne[0];
    const int64_t n_ff   = wg->ne[1];
    const int64_t nt     = x->ne[1];
    // gate and up as the launch of their MUL_MATs left them
    for (const ggml_tensor * t : { a.gate, a.up }) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != n_ff || t->ne[1] != nt || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (a.up->src[1] != x || a.ginp->src[1] != x || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || !ggml_are_same_shape(wg, wu) || wd->ne[0] != n_ff || wd->ne[1] != n_embd ||
        wd->ne[2] != 1 || wgi->ne[0] != n_embd || ggml_nrows(wgi) != 1 || !ggml_is_contiguous(wgi) ||
        a.mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(a.mul) || a.mul->ne[0] != n_embd || a.mul->ne[1] != nt) {
        return false;
    }
    return ggml_cuda_fn_shexp_supported(a);
}

void ggml_cuda_fn_shexp_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_args & a) {
    fn_shexp_down(ctx, a, (const float *) a.gate->data, (const float *) a.up->data);
}

// ---------------------------------------------------------------------------------------------------------------
// RMS_NORM, MUL (by the norm weights), 1..3 VIEW/RESHAPE (of z), UNARY (SiLU/sigmoid), MUL, RESHAPE from node i: fn_gdn_out
// W4-K1 (GGML_CUDA_FN_GDN_OUT=1): accepts 1..3 chained VIEW/RESHAPE nodes between MUL(w) and UNARY so merged wqkv_z
// (VIEW(z) -> RESHAPE|VIEW(z_2d)) matches on all 30 Qwen4 GDN layers across T = 1..8.

int ggml_cuda_fn_gdn_out(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool gdn_out_on = getenv("GGML_CUDA_FN_GDN_OUT") == nullptr || atoi(getenv("GGML_CUDA_FN_GDN_OUT")) != 0;
    if (!gdn_out_on || !fn_pattern_on(FN_PAT_GDN_OUT) || i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    int nv = 0;
    while (nv < 3 && i + 2 + nv < cgraph->n_nodes &&
           (cgraph->nodes[i + 2 + nv]->op == GGML_OP_VIEW || cgraph->nodes[i + 2 + nv]->op == GGML_OP_RESHAPE)) {
        ++nv;
    }
    if (nv < 1 || i + 4 + nv >= cgraph->n_nodes) {
        return 0;
    }
    ggml_op ops[8];
    ops[0] = GGML_OP_RMS_NORM;
    ops[1] = GGML_OP_MUL;
    uint64_t open = 0;
    for (int v = 0; v < nv; ++v) {
        ops[2 + v] = cgraph->nodes[i + 2 + v]->op;
        if (v + 1 < nv) {
            // intermediate views of z have no kernel; allow external read if any (unlikely)
            open |= (1ull << (2 + v));
        }
    }
    ops[2 + nv] = GGML_OP_UNARY;
    ops[3 + nv] = GGML_OP_MUL;
    ops[4 + nv] = GGML_OP_RESHAPE;
    const int n_ops = 5 + nv;
    if (!ggml_cuda_fn_pattern_closed(cgraph, i, ops, n_ops, open)) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * rms  = n[0];
    const ggml_tensor * mulw = n[1];
    const ggml_tensor * zr   = n[1 + nv];
    const ggml_tensor * silu = n[2 + nv];
    ggml_tensor *       out  = n[3 + nv];
    const ggml_tensor * key  = n[4 + nv];
    const ggml_tensor * x    = rms->src[0];
    const ggml_tensor * w    = mulw->src[0] == rms ? mulw->src[1] : mulw->src[0];
    const int64_t heads = x->ne[1];
    const int64_t nt    = x->ne[2];
    const bool is_silu = ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU;
    const ggml_tensor * zr_root = zr;
    while (zr_root->view_src != nullptr) {
        zr_root = zr_root->view_src;
    }
    if ((mulw->src[0] != rms && mulw->src[1] != rms) || (!is_silu && ggml_get_unary_op(silu) != GGML_UNARY_OP_SIGMOID) || silu->src[0] != zr ||
        !((out->src[0] == mulw && out->src[1] == silu) || (out->src[1] == mulw && out->src[0] == silu)) || key->src[0] != out ||
        x->type != GGML_TYPE_F32 || x->ne[0] != FN_GDN_HEAD || heads < 1 || heads > FN_HCN_MAX_NW || nt < 1 || nt > FN_MAX_T ||
        x->ne[3] != 1 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, zr) || zr->type != GGML_TYPE_F32 ||
        zr->nb[0] != sizeof(float) || zr->nb[1] != zr->ne[0]*sizeof(float) || zr->nb[2] % 16 != 0 ||
        !ggml_are_same_shape(x, out) || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
        w->type != GGML_TYPE_F32 || ggml_nelements(w) != FN_GDN_HEAD || !ggml_is_contiguous(w) ||
        !fn_hc_aligned(x) || !fn_hc_aligned(zr) || !fn_hc_aligned(out) || !fn_hc_aligned(w) ||
        (out->data != x->data && fn_overlap(out, x)) || (out->data != zr->data && fn_overlap(out, zr_root)) ||
        key->ne[0] != heads*FN_GDN_HEAD || key->ne[1] != nt || key->data != out->data) {
        return 0;
    }
    const int nvals = (int) (heads*FN_GDN_HEAD);
    fn_act_slot & slot = fn_act_put(ctx, key, nvals, (int) nt, true);
    fn_gdn_out<<<(unsigned) nt, (unsigned) (heads*WARP_SIZE), 0, ctx.stream()>>>(
        (const float *) x->data, x->nb[2]/sizeof(float), (const float *) zr->data, zr->nb[2]/sizeof(float),
        (const float *) w->data, ggml_get_op_params_f32(rms, 0), is_silu, fn_gain(nvals),
        (float *) out->data, out->nb[2]/sizeof(float), fn_act_X(slot), fn_act_xs(slot));
    CUDA_CHECK(cudaGetLastError());
    return n_ops - 1;
}

// CONT (of the gate, a view of the q projection's output), UNARY (sigmoid), MUL from node i: fn_gate_out
int ggml_cuda_fn_gate_out(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!fn_pattern_on(FN_PAT_GATE_OUT) || i + 2 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONT) {
        return 0;
    }
    static const ggml_op ops[] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    if (!fn_pattern_closed(cgraph, i, ops, 3)) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * cont = n[0];
    const ggml_tensor * sig  = n[1];
    ggml_tensor *       out  = n[2];
    const ggml_tensor * g    = cont->src[0];
    const ggml_tensor * x    = out->src[0] == sig ? out->src[1] : out->src[0];
    const int64_t d  = g->ne[0];
    const int64_t nv = cont->ne[0];
    const int64_t nt = cont->ne[1];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != cont || (out->src[0] != sig && out->src[1] != sig) ||
        x == sig || g->type != GGML_TYPE_F32 || g->nb[0] != sizeof(float) || d % 4 != 0 || g->ne[0]*g->ne[1] != nv || g->ne[2] != nt ||
        g->ne[3] != 1 || cont->ne[2] != 1 || nv % (4*WARP_SIZE) != 0 || nv/4 > 1024 || nt < 1 || nt > FN_MAX_T ||
        x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != nv || x->ne[1] != nt || !ggml_are_same_shape(x, out) ||
        out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
        !fn_hc_aligned(g) || !fn_hc_aligned(x) || !fn_hc_aligned(out) || g->nb[1] % 16 != 0 || g->nb[2] % 16 != 0 ||
        (out->data != x->data && fn_overlap(out, x)) || fn_overlap(out, g->view_src != nullptr ? g->view_src : g)) {
        return 0;
    }
    fn_act_slot & slot = fn_act_put(ctx, out, (int) nv, (int) nt, true);
    fn_gate_out<<<(unsigned) nt, (unsigned) (nv/4), 0, ctx.stream()>>>(
        (const float *) x->data, x->nb[1]/sizeof(float), (const float *) g->data, g->nb[1]/sizeof(float), g->nb[2]/sizeof(float),
        (int) (d/4), fn_gain((int) nv), (float *) out->data, out->nb[1]/sizeof(float), fn_act_X(slot), fn_act_xs(slot));
    CUDA_CHECK(cudaGetLastError());
    return 2;
}

// The input side of a recurrent layer (fn_gdn_pre). Its nodes are in two runs:
//   at the CONCAT of the conv input: CONCAT (state, x transposed), then per rollback slot VIEW, CONT, VIEW, CPY
//   at the SSM_CONV: SSM_CONV, UNARY (SiLU), VIEW, RMS_NORM, SCALE (q), VIEW, RMS_NORM, SCALE (k), VIEW (v),
//                    RESHAPE, ADD, UNARY (softplus), MUL, RESHAPE (the gate)
// The first run is matched with the second and skipped; the kernel is launched at the SSM_CONV, when the other
// projection that it reads (alpha) is computed as well.
static bool fn_gdn_pre_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int ic, fn_gdn_pre_args & a, int & i_conv,
                             int & n_slots) {
    ggml_tensor * const * n = cgraph->nodes + ic;
    const ggml_tensor * concat = n[0];
    if (concat->op != GGML_OP_CONCAT || ((const int32_t *) concat->op_params)[0] != 0 || concat->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * st = concat->src[0];
    const ggml_tensor * tr = concat->src[1];
    if (tr->op != GGML_OP_TRANSPOSE || st->type != GGML_TYPE_F32 || !ggml_is_contiguous(st)) {
        return false;
    }
    const ggml_tensor * x = tr->src[0];
    const int64_t C  = x->ne[0];
    const int64_t nt = x->ne[1];
    const int64_t K1 = st->ne[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 ||
        x->ne[2] != 1 || x->ne[3] != 1 || nt < 1 || nt > FN_MAX_T ||
        K1 != 3 || st->ne[1] != C || st->ne[2] != 1 || concat->ne[0] != K1 + nt || concat->ne[1] != C || concat->ne[2] != 1 ||
        C % FN_GDN_HEAD != 0 || tr->data != x->data || !fn_hc_aligned(x)) {
        if (fn_debug()) {
            fprintf(stderr, "fn-decline: gdn_pre at %d: shapes: x %s [%lld,%lld,%lld,%lld] cont %d st [%lld,%lld,%lld] concat [%lld,%lld,%lld] C %% head %lld tr %d aligned %d\n",
                    ic, ggml_type_name(x->type), (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) x->ne[3], ggml_is_contiguous(x),
                    (long long) st->ne[0], (long long) st->ne[1], (long long) st->ne[2], (long long) concat->ne[0], (long long) concat->ne[1], (long long) concat->ne[2],
                    (long long) (C % FN_GDN_HEAD), tr->data == x->data, fn_hc_aligned(x));
        }
        return false;
    }
    // the rollback slots
    n_slots = 0;
    while (n_slots < FN_GDN_PRE_SLOTS && ic + 4*n_slots + 4 < cgraph->n_nodes) {
        const ggml_tensor * tail = n[1 + 4*n_slots];
        const ggml_tensor * cont = n[2 + 4*n_slots];
        const ggml_tensor * dst  = n[3 + 4*n_slots];
        const ggml_tensor * cpy  = n[4 + 4*n_slots];
        if (tail->op != GGML_OP_VIEW || cont->op != GGML_OP_CONT || dst->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY) {
            break;
        }
        const int64_t s_idx = std::max<int64_t>(0, nt - n_slots);
        if (tail->view_src != concat || tail->data != (const char *) concat->data + s_idx*sizeof(float) || tail->ne[0] != K1 ||
            tail->ne[1] != C || tail->nb[1] != concat->nb[1] || cont->src[0] != tail || cpy->src[0] != cont || cpy->src[1] != dst ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || ggml_nelements(dst) != K1*C || !fn_hc_aligned(dst) ||
            ggml_node_get_use_count(cgraph, ic + 1 + 4*n_slots) != 1 || ggml_node_get_use_count(cgraph, ic + 2 + 4*n_slots) != 1) {
            return fn_decline("gdn_pre: slot", ic);
        }
        a.slot[n_slots] = (float *) dst->data;
        n_slots++;
    }
    if (n_slots < 1 || ggml_node_get_use_count(cgraph, ic) != n_slots + 1) {
        if (fn_debug()) {
            fprintf(stderr, "fn-decline: gdn_pre at %d: slots %d, uses %d:", ic, n_slots, ggml_node_get_use_count(cgraph, ic));
            for (int k = 0; k < 12 && ic + k < cgraph->n_nodes; ++k) {
                fprintf(stderr, " %s", ggml_op_name(cgraph->nodes[ic + k]->op));
            }
            fprintf(stderr, "\n");
        }
        return false;
    }
    for (int sl = n_slots; sl < FN_GDN_PRE_SLOTS; ++sl) {
        a.slot[sl] = nullptr;
    }
    // the convolution of this input
    i_conv = -1;
    for (int j = ic + 4*n_slots + 1; j < std::min(cgraph->n_nodes, ic + 4*n_slots + 48); ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SSM_CONV && cgraph->nodes[j]->src[0] == concat) {
            i_conv = j;
            break;
        }
    }
    static const ggml_op ops_rs[] = { GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW,
                                      GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY,
                                      GGML_OP_MUL, GGML_OP_RESHAPE };
    static const ggml_op ops_vw[] = { GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW,
                                      GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY,
                                      GGML_OP_MUL, GGML_OP_RESHAPE };
    // the views of y, the scaled norms and the gate are read by the delta rule
    if (i_conv < 0) {
        return fn_decline("gdn_pre: no conv", ic);
    }
    const bool alpha_view = i_conv + 9 < cgraph->n_nodes && cgraph->nodes[i_conv + 9]->op == GGML_OP_VIEW;
    if (!ggml_cuda_fn_pattern_closed(cgraph, i_conv, alpha_view ? ops_vw : ops_rs, 14, (1u << 4) | (1u << 7) | (1u << 8) | (1u << 12))) {
        if (fn_debug()) {
            fprintf(stderr, "fn-decline: gdn_pre at %d: conv at %d:", ic, i_conv);
            for (int k = 0; k < 16 && i_conv + k < cgraph->n_nodes; ++k) {
                fprintf(stderr, " %s", ggml_op_name(cgraph->nodes[i_conv + k]->op));
            }
            fprintf(stderr, "\n");
        }
        return false;
    }
    ggml_tensor * const * m = cgraph->nodes + i_conv;
    const ggml_tensor * w     = m[0]->src[1];
    const ggml_tensor * y     = m[1];
    const ggml_tensor * qv    = m[2];
    const ggml_tensor * q     = m[4];
    const ggml_tensor * kv    = m[5];
    const ggml_tensor * k     = m[7];
    const ggml_tensor * vv    = m[8];
    const ggml_tensor * alpha = m[9];
    const ggml_tensor * add   = m[10];
    const ggml_tensor * gate  = m[12];
    const ggml_tensor * dt    = add->src[0] == alpha ? add->src[1] : add->src[0];
    const ggml_tensor * ga    = gate->src[0] == m[11] ? gate->src[1] : gate->src[0];
    const int64_t n_head_k = qv->ne[1];
    const int64_t n_gate   = alpha->ne[0];
    if (ggml_get_unary_op(m[1]) != GGML_UNARY_OP_SILU || m[1]->src[0] != m[0] || ggml_get_unary_op(m[11]) != GGML_UNARY_OP_SOFTPLUS ||
        w->type != GGML_TYPE_F32 || w->ne[0] != K1 + 1 || w->ne[1] != C || !ggml_is_contiguous(w) || !fn_hc_aligned(w) ||
        y->type != GGML_TYPE_F32 || y->ne[0] != C || y->ne[1] != nt || y->ne[2] != 1 || !ggml_is_contiguous(y) || !fn_hc_aligned(y) ||
        qv->view_src != y || qv->data != y->data || qv->ne[0] != FN_GDN_HEAD || qv->ne[2] != nt || qv->nb[2] != y->nb[1] ||
        kv->view_src != y || kv->data != (const char *) y->data + n_head_k*FN_GDN_HEAD*sizeof(float) || kv->ne[0] != FN_GDN_HEAD ||
        kv->ne[1] != n_head_k || kv->nb[2] != y->nb[1] ||
        vv->view_src != y || vv->data != (const char *) y->data + 2*n_head_k*FN_GDN_HEAD*sizeof(float) || 2*n_head_k*FN_GDN_HEAD > C ||
        m[3]->src[0] != qv || q->src[0] != m[3] || m[6]->src[0] != kv || k->src[0] != m[6] ||
        ggml_get_op_params_f32(m[3], 0) != ggml_get_op_params_f32(m[6], 0) ||
        ggml_get_op_params_f32(q, 0) != ggml_get_op_params_f32(k, 0) || ggml_get_op_params_f32(q, 1) != 0.0f ||
        ggml_get_op_params_f32(k, 1) != 0.0f ||
        q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || !fn_hc_aligned(q) || !ggml_are_same_shape(q, qv) ||
        k->type != GGML_TYPE_F32 || !ggml_is_contiguous(k) || !fn_hc_aligned(k) || !ggml_are_same_shape(k, kv) ||
        (add->src[0] != alpha && add->src[1] != alpha) || m[11]->src[0] != add || (gate->src[0] != m[11] && gate->src[1] != m[11]) ||
        alpha->type != GGML_TYPE_F32 || alpha->ne[1] != nt || alpha->ne[2] != 1 || alpha->ne[3] != 1 ||
        alpha->nb[0] != sizeof(float) || alpha->nb[1] % sizeof(float) != 0 ||
        dt->type != GGML_TYPE_F32 || ggml_nelements(dt) != n_gate || !ggml_is_contiguous(dt) ||
        ga->type != GGML_TYPE_F32 || ggml_nelements(ga) != n_gate || !ggml_is_contiguous(ga) ||
        gate->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, alpha) || !ggml_is_contiguous(gate) ||
        fn_overlap(q, y) || fn_overlap(k, y) || fn_overlap(q, k) || fn_overlap(gate, y) || fn_overlap(gate, q) || fn_overlap(gate, k)) {
        return fn_decline("gdn_pre: conv shapes", ic);
    }
    // x, the state and alpha are read at the CONCAT, where the graph reads them, into a scratch (fn_gdn_pre_stage):
    // the nodes between the CONCAT and the convolution and the outputs of the kernel may reuse their memory
    auto is_view = [](const ggml_tensor * t) {
        return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
               t->op == GGML_OP_TRANSPOSE || ggml_is_empty(t);
    };
    // the state: the row of the cache that a deferred gather names, or the gathered copy
    if (ctx.gdn_gather_owner == concat && ctx.gdn_gather_node != nullptr) {
        const ggml_tensor * gr = ctx.gdn_gather_node;
        if (gr->src[0]->type != GGML_TYPE_F32 || gr->src[0]->nb[1] % (4*sizeof(float)) != 0 || !fn_hc_aligned(gr->src[0]) ||
            ggml_nelements(gr->src[1]) != 1 || gr->ne[0] != K1*C) {
            return false;
        }
        // the gathered copy is not written: only this CONCAT may read it
        auto root = [](const ggml_tensor * t) {
            while (t->view_src != nullptr) {
                t = t->view_src;
            }
            return t;
        };
        for (int j = ic + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (is_view(t)) {
                continue;
            }
            for (int q0 = 0; q0 < GGML_MAX_SRC && t->src[q0] != nullptr; ++q0) {
                if (root(t->src[q0]) == gr) {
                    return false;
                }
            }
        }
        a.cache = (const float *) gr->src[0]->data;
        a.rows  = ctx.gdn_rows_scratch;
        a.crow  = gr->src[0]->nb[1]/sizeof(float);
    } else {
        if (!fn_hc_aligned(st)) {
            return fn_decline("gdn_pre: state alignment", ic);
        }
        a.cache = (const float *) st->data;
        a.rows  = nullptr;
        a.crow  = 0;
    }
    a.x          = (const float *) x->data;
    a.w          = (const float *) w->data;
    a.y          = (float *) y->data;
    a.q          = (float *) q->data;
    a.k          = (float *) k->data;
    a.alpha      = (const float *) alpha->data;
    a.dt         = (const float *) dt->data;
    a.a          = (const float *) ga->data;
    a.gate       = (float *) gate->data;
    a.sx_t       = (int) (x->nb[1]/sizeof(float));
    a.sy_t       = (int) (y->nb[1]/sizeof(float));
    a.sq_t       = (int) (q->nb[2]/sizeof(float));
    a.sa_t       = (int) (alpha->nb[1]/sizeof(float));
    a.sg_t       = (int) (gate->nb[1]/sizeof(float));
    a.nt         = (int) nt;
    a.n_slots    = n_slots;
    a.n_head_k   = (int) n_head_k;
    a.n_heads    = (int) (C/FN_GDN_HEAD);
    a.n_gate     = (int) n_gate;
    a.eps        = ggml_get_op_params_f32(m[3], 0);
    a.norm_scale = ggml_get_op_params_f32(q, 0);
    return true;
}

int ggml_cuda_fn_gdn_pre_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!fn_pattern_on(FN_PAT_GDN_PRE) || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return 0;
    }
    fn_gdn_pre_args a;
    int i_conv  = -1;
    int n_slots = 0;
    if (!fn_gdn_pre_match(ctx, cgraph, i, a, i_conv, n_slots)) {
        return 0;
    }
    static_assert(sizeof(a) <= sizeof(ctx.fn_gdn_pre_args), "fn_gdn_pre_args");
    // the inputs to the scratch, at the first use sized for FN_MAX_T tokens of this layer width (no capture is open then)
    const int    C    = (int) cgraph->nodes[i]->ne[1];
    const size_t need = (size_t) FN_MAX_T*C + 3*(size_t) C + (size_t) FN_MAX_T*a.n_gate;
    if (ctx.fn_gdn_pre_mem == nullptr || ctx.fn_gdn_pre_cap < need) {
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
        if (status != cudaStreamCaptureStatusNone) {
            return fn_decline("gdn_pre: no scratch", i);
        }
        ggml_cuda_set_device(ctx.device);
        if (ctx.fn_gdn_pre_mem != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(ctx.fn_gdn_pre_mem));
        }
        CUDA_CHECK(cudaMalloc((void **) &ctx.fn_gdn_pre_mem, need*sizeof(float)));
        ctx.fn_gdn_pre_cap = need;
    }
    float * x_out  = ctx.fn_gdn_pre_mem;
    float * st_out = x_out + (size_t) FN_MAX_T*C;
    float * al_out = st_out + 3*(size_t) C;
    const int n_stage = a.nt*C + 3*C + a.nt*a.n_gate;
    fn_gdn_pre_stage<<<(unsigned) ((n_stage + 255)/256), 256, 0, ctx.stream()>>>(a, C, x_out, st_out, al_out);
    CUDA_CHECK(cudaGetLastError());
    a.x     = x_out;
    a.sx_t  = C;
    a.cache = st_out;
    a.rows  = nullptr;
    a.crow  = 0;
    a.alpha = al_out;
    a.sa_t  = a.n_gate;
    memcpy(ctx.fn_gdn_pre_args, &a, sizeof(a));
    ctx.fn_gdn_pre_conv = cgraph->nodes[i_conv];
    if (ctx.gdn_gather_owner == cgraph->nodes[i]) {
        ctx.gdn_gather_clear();
    }
    return 4*n_slots;
}

int ggml_cuda_fn_gdn_pre(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (ctx.fn_gdn_pre_conv == nullptr || ctx.fn_gdn_pre_conv != cgraph->nodes[i]) {
        return 0;
    }
    fn_gdn_pre_args a;
    memcpy(&a, ctx.fn_gdn_pre_args, sizeof(a));
    ctx.fn_gdn_pre_conv = nullptr;
    fn_gdn_pre<<<a.n_heads + 1, WARP_SIZE, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return 13;
}

// The pooled keys of a QSA layer, from the SET_ROWS that writes the raw keys of the new tokens into the cache:
// SET_ROWS, the VIEWs of the cache, GET_ROWS, RESHAPE (the members of the blocks to re-pool), VIEW, CONT, kpool - 1
// times VIEW, ADD and the SCALE of their mean -> fn_qsa_pool
int ggml_cuda_fn_qsa_pool(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!fn_pattern_on(FN_PAT_QSA_POOL) || i + 12 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_SET_ROWS) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    // the views between the cache write and the gather: the key rows, and the pooled table of the scatter
    int n_view = 0;
    while (n_view < 3 && i + 1 + n_view < cgraph->n_nodes && n[1 + n_view]->op == GGML_OP_VIEW) {
        ++n_view;
    }
    const int i_gr = 1 + n_view;
    if (n_view < 1 || n[i_gr]->op != GGML_OP_GET_ROWS || n[i_gr + 1]->op != GGML_OP_RESHAPE || n[i_gr + 1]->ne[1] < 2 || n[i_gr + 1]->ne[1] > 8) {
        return 0;
    }
    const int64_t kpool = n[i_gr + 1]->ne[1];
    ggml_op ops[32] = { GGML_OP_SET_ROWS };
    int n_ops = 1;
    for (int v = 0; v < n_view; ++v) {
        ops[n_ops++] = GGML_OP_VIEW;
    }
    ops[n_ops++] = GGML_OP_GET_ROWS;
    ops[n_ops++] = GGML_OP_RESHAPE;
    ops[n_ops++] = GGML_OP_VIEW;
    ops[n_ops++] = GGML_OP_CONT;
    for (int m = 1; m < kpool; ++m) {
        ops[n_ops++] = GGML_OP_VIEW;
        ops[n_ops++] = GGML_OP_ADD;
    }
    ops[n_ops++] = GGML_OP_SCALE;
    // the set_rows is read by nothing (a cache write) and the views of the cache may be read later: open
    uint64_t open = 1;
    for (int v = 0; v < n_view; ++v) {
        open |= 1ull << (1 + v);
    }
    if (!ggml_cuda_fn_pattern_closed(cgraph, i, ops, n_ops, open)) {
        fn_pattern_why("qsa_pool", cgraph, i, ops, n_ops);
        return 0;
    }
    const ggml_tensor * set_rows = n[0];
    const ggml_tensor * k_cur    = set_rows->src[0];      // the raw keys of the new tokens, a view
    const ggml_tensor * k_idxs   = set_rows->src[1];
    const ggml_tensor * cache    = set_rows->src[2];
    const ggml_tensor * get_rows = n[i_gr];
    const ggml_tensor * keys     = get_rows->src[0];      // the cells' raw keys: the rows of the cache
    const ggml_tensor * pool_idx = get_rows->src[1];
    const ggml_tensor * rows     = n[i_gr + 1];
    const int           i_cont   = i_gr + 3;
    ggml_tensor *       out      = n[n_ops - 1];
    const ggml_tensor * k_raw    = k_cur->view_src != nullptr ? k_cur->view_src : k_cur;
    const int64_t d     = cache->ne[0];
    const int64_t nt    = k_cur->ne[1];
    const int64_t n_new = rows->ne[2];
    // the wiring: the raw keys scattered at k_idxs, the member rows gathered from the same cache, summed in order
    bool ok = k_cur->data == k_raw->data && k_cur->ne[0] == d && keys->view_src == cache && keys->data == cache->data &&
              rows->src[0] == get_rows && n[i_cont]->src[0] == n[i_cont - 1] && n[i_cont - 1]->data == get_rows->data &&
              out->src[0] == n[n_ops - 2] && ggml_get_op_params_f32(out, 1) == 0.0f;
    for (int m = 1; m < kpool && ok; ++m) {
        const ggml_tensor * view = n[i_cont + 2*m - 1];
        const ggml_tensor * add  = n[i_cont + 2*m];
        ok = view->data == (const char *) get_rows->data + m*get_rows->nb[1] && add->src[0] == n[i_cont + 2*m - 2] && add->src[1] == view;
    }
    if (!ok) {
        fn_decline("qsa_pool: wiring", i);
    }
    const bool q8 = cache->type == GGML_TYPE_Q8_0;
    ok = ok && k_raw->type == GGML_TYPE_F32 && k_cur->nb[0] == sizeof(float) && d <= 256 && nt >= 1 && nt <= FN_MAX_T &&
         k_idxs->type == GGML_TYPE_I64 && ggml_nelements(k_idxs) == nt &&
         ((cache->type == GGML_TYPE_F16 && cache->nb[0] == sizeof(half)) || (q8 && d % QK8_0 == 0 && cache->nb[1] == (size_t) d/QK8_0*sizeof(block_q8_0))) &&
         keys->ne[0] == d && keys->nb[1] == cache->nb[1] &&
         pool_idx->type == GGML_TYPE_I32 && ggml_nelements(pool_idx) == kpool*n_new && ggml_is_contiguous(pool_idx) &&
         get_rows->type == GGML_TYPE_F32 && get_rows->ne[0] == d && get_rows->ne[1] == kpool*n_new &&
         out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && out->ne[0] == d && out->ne[1] == n_new && n_new <= 64;
    if (!ok) {
        if (fn_debug()) {
            fprintf(stderr, "fn-decline: qsa_pool at %d: k_cur %s [%lld,%lld] nb1 %zu, idxs %s n %lld, cache %s [%lld,%lld] nb0 %zu, keys [%lld] nb1 %zu/%zu, "
                    "pool_idx %s n %lld, rows %s [%lld,%lld], out %s [%lld,%lld], kpool %lld n_new %lld\n", i,
                    ggml_type_name(k_cur->type), (long long) k_cur->ne[0], (long long) k_cur->ne[1], k_cur->nb[1],
                    ggml_type_name(k_idxs->type), (long long) ggml_nelements(k_idxs),
                    ggml_type_name(cache->type), (long long) cache->ne[0], (long long) cache->ne[1], cache->nb[0],
                    (long long) keys->ne[0], keys->nb[1], cache->nb[1],
                    ggml_type_name(pool_idx->type), (long long) ggml_nelements(pool_idx),
                    ggml_type_name(get_rows->type), (long long) get_rows->ne[0], (long long) get_rows->ne[1],
                    ggml_type_name(out->type), (long long) out->ne[0], (long long) out->ne[1], (long long) kpool, (long long) n_new);
        }
        return 0;
    }
    if (q8) {
        fn_qsa_pool<true><<<1, 256, 0, ctx.stream()>>>(
            (const float *) k_cur->data, k_cur->nb[1]/sizeof(float), (int) d, (int) nt, (const int64_t *) k_idxs->data,
            (char *) cache->data, cache->nb[1], (const int32_t *) pool_idx->data, (int) kpool, (int) n_new,
            ggml_get_op_params_f32(out, 0), (float *) out->data, out->nb[1]/sizeof(float));
    } else {
        fn_qsa_pool<false><<<1, 256, 0, ctx.stream()>>>(
            (const float *) k_cur->data, k_cur->nb[1]/sizeof(float), (int) d, (int) nt, (const int64_t *) k_idxs->data,
            (char *) cache->data, cache->nb[1], (const int32_t *) pool_idx->data, (int) kpool, (int) n_new,
            ggml_get_op_params_f32(out, 0), (float *) out->data, out->nb[1]/sizeof(float));
    }
    CUDA_CHECK(cudaGetLastError());
    return n_ops - 1;
}

// The 14 nodes of the selection of a QSA layer (qwen4exp build_qsa_sel), from the shift of its cells (floats, from
// the member table and the cast tail) to the attention over them: the cells of the top blocks and the tail with
// every dead slot sent to n_kv, FLASH_ATTN_SEL
#define FN_QSA_ATTN_MAX_HEAD 32 // heads per device of the partial state buffer

static const ggml_op fn_qsa_attn_ops[] = {
    GGML_OP_SCALE,                                                                     // the cells - n_kv
    GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_REPEAT, GGML_OP_RESHAPE, // live blocks per slot
    GGML_OP_SCALE, GGML_OP_CLAMP,                                                      // live tail
    GGML_OP_CONCAT, GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_CPY,                           // live; n_kv + live*(cell - n_kv)
    GGML_OP_FLASH_ATTN_SEL,
};
#define FN_QSA_ATTN_N_OPS ((int) (sizeof(fn_qsa_attn_ops)/sizeof(fn_qsa_attn_ops[0])))

// The selection and the attention over it, for a window of up to FN_MAX_T tokens -> fn_qsa_cells, fattn_sel
int ggml_cuda_fn_qsa_attn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    constexpr int n_ops = FN_QSA_ATTN_N_OPS;
    if (!fn_pattern_on(FN_PAT_QSA_ATTN) || cgraph->nodes[i]->op != GGML_OP_SCALE || i + n_ops > cgraph->n_nodes ||
        cgraph->nodes[i + n_ops - 1]->op != GGML_OP_FLASH_ATTN_SEL) {
        return 0;
    }
    if (!fn_pattern_closed(cgraph, i, fn_qsa_attn_ops, n_ops)) {
        fn_pattern_why("qsa_attn", cgraph, i, fn_qsa_attn_ops, n_ops);
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * sel_idx = n[0]->src[0];
    const ggml_tensor * score   = n[1]->src[0];
    const ggml_tensor * top_k   = n[2]->src[1];
    const ggml_tensor * tail_f  = n[7]->src[0];
    ggml_tensor *       out     = n[13];
    const ggml_tensor * q       = out->src[0];
    const ggml_tensor * k       = out->src[1];
    const ggml_tensor * v       = out->src[2];
    const int64_t n_sel = sel_idx->ne[0];
    const int64_t nt    = sel_idx->ne[1];
    const int64_t kpool = n[5]->ne[0];
    const int64_t n_kv  = k->ne[1];
    auto params = [](const ggml_tensor * t, const float a, const float b) {
        return ggml_get_op_params_f32(t, 0) == a && ggml_get_op_params_f32(t, 1) == b;
    };
    // the wiring that the values depend on; the rest follows from the op sequence
    if (n[2]->src[0] != n[1] || n[3]->src[0] != n[2] || n[4]->src[0] != n[3] || n[5]->src[0] != n[4] || n[6]->src[0] != n[5] ||
        n[8]->src[0] != n[7] || n[9]->src[0] != n[6] || n[9]->src[1] != n[8] || n[10]->src[0] != n[0] || n[10]->src[1] != n[9] ||
        n[11]->src[0] != n[10] || n[12]->src[0] != n[11] || out->src[3] != n[12] ||
        !params(n[0], 1.0f, (float) -n_kv) || !params(n[3], 1.0f, 1.0f) || !params(n[4], 0.0f, 1.0f) ||
        !params(n[7], -1.0f, (float) n_kv) || !params(n[8], 0.0f, 1.0f) || !params(n[11], 1.0f, (float) n_kv) ||
        sel_idx->type != GGML_TYPE_F32 || tail_f->type != GGML_TYPE_F32 || n[12]->type != GGML_TYPE_I32) {
        return fn_decline("qsa_attn: wiring", i);
    }
    if (!ggml_is_contiguous(sel_idx) || score->type != GGML_TYPE_F32 || !ggml_is_contiguous(score) ||
        score->ne[1] != nt || top_k->type != GGML_TYPE_I32 || top_k->nb[0] != sizeof(int32_t) || top_k->ne[1] != nt ||
        n_sel != kpool*top_k->ne[0] + kpool - 1 || tail_f->ne[0] != kpool - 1 || n[12]->ne[0] != n_sel || n[12]->ne[1] != nt ||
        q->ne[2] != nt || nt > FN_MAX_T || n_sel > FATTN_SEL_MAX_SEL || q->ne[1] > FN_QSA_ATTN_MAX_HEAD ||
        !ggml_cuda_flash_attn_sel_supported(out) || !fn_hc_aligned(q) || !fn_hc_aligned(out) ||
        (k->type == GGML_TYPE_F16 && (!fn_hc_aligned(k) || !fn_hc_aligned(v)))) {
        return fn_decline("qsa_attn: shapes", i);
    }
    // a block writes its output while other blocks still read: the output may share memory with the selection
    // only (its buffers are free by then), which is staged first
    if (fn_overlap(out, q->view_src != nullptr ? q->view_src : q)) {
        return fn_decline("qsa_attn: overlap", i);
    }
    fn_qsa_cells_args c;
    c.sel_idx = (const float *) sel_idx->data;
    c.score   = (const float *) score->data;
    c.top_k   = (const int32_t *) top_k->data;
    c.s_sel   = (int) (sel_idx->nb[1]/sizeof(float));
    c.s_score = (int) (score->nb[1]/sizeof(float));
    c.s_topk  = (int) (top_k->nb[1]/sizeof(int32_t));
    c.n_sel   = (int) n_sel;
    c.n_top   = (int) (kpool*top_k->ne[0]);
    c.kpool   = (int) kpool;
    c.n_kv    = (int) n_kv;
    if (ctx.fn_qsa_cells == nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc((void **) &ctx.fn_qsa_cells, (size_t) FN_MAX_T*FATTN_SEL_MAX_SEL*sizeof(int32_t)));
    }
    fn_qsa_cells<<<(unsigned) ((nt*n_sel + 255)/256), 256, 0, ctx.stream()>>>(c, (int) nt, ctx.fn_qsa_cells);

    ggml_cuda_fattn_sel_args a;
    a.sel    = ctx.fn_qsa_cells;
    a.q      = (const float *) q->data;
    a.K      = (const char *) k->data;
    a.V      = (const char *) v->data;
    a.out    = (float *) out->data;
    a.part   = nullptr;
    a.kt     = fattn_sel_type_code(k->type);
    a.vt     = fattn_sel_type_code(v->type);
    a.s_sel  = (int) n_sel;
    a.sq_t   = (int) (q->nb[2]/sizeof(float));
    a.sq_h   = (int) (q->nb[1]/sizeof(float));
    a.sk     = (int64_t) k->nb[1];
    a.skh    = (int64_t) k->nb[2];
    a.sv     = (int64_t) v->nb[1];
    a.svh    = (int64_t) v->nb[2];
    a.so_t   = (int) (out->nb[2]/sizeof(float));
    a.so_h   = (int) (out->nb[1]/sizeof(float));
    a.n_sel  = (int) n_sel;
    a.n_kv   = (int) n_kv;
    a.n_head = (int) q->ne[1];
    a.gqa    = (int) (q->ne[1]/k->ne[2]);
    a.scale  = ggml_get_op_params_f32(out, 0);
    ggml_cuda_fattn_sel_plan(a, (int) nt);
    if (a.n_cb > 1) {
        if (ctx.fn_qsa_part == nullptr) {
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaMalloc((void **) &ctx.fn_qsa_part, (size_t) FN_MAX_T*FN_QSA_ATTN_MAX_HEAD*FATTN_SEL_MAX_CHUNK*(FATTN_SEL_D + 4)*sizeof(float)));
        }
        GGML_ASSERT((size_t) nt*a.n_head*a.n_cb <= (size_t) FN_MAX_T*FN_QSA_ATTN_MAX_HEAD*FATTN_SEL_MAX_CHUNK);
        a.part = ctx.fn_qsa_part;
    }
    ggml_cuda_fattn_sel_launch(a, (int) nt, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    return n_ops - 1;
}


// ---------------------------------------------------------------------------------------------------------------
// MoE experts: the nodes

// an expert tensor in a layout the kernels read: Q2_0 rows of 64-blocks, or Q4_0 rows of 32-blocks that start on words
static bool fn_moe_quant(const ggml_tensor * w, const int64_t cols, const int64_t rows, const ggml_type type) {
    if (w->type != type || w->ne[0] != cols || w->ne[1] != rows || w->ne[3] != 1 || ((uintptr_t) w->data & 0x3) != 0 ||
        w->nb[2] != w->nb[1]*rows || w->nb[2] % 4 != 0) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q2_0: return w->nb[1] == (size_t) cols/64*18;
        case GGML_TYPE_Q4_0: return cols % 64 == 0 && w->nb[1] == (size_t) cols/32*18 && w->nb[1] % 4 == 0;
        default:             return false;
    }
}

bool ggml_cuda_fn_moe_supported(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
                                const ggml_tensor * weights, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_FN_MOE") == nullptr || atoi(getenv("GGML_CUDA_FN_MOE")) != 0;
    if (!enabled || !ggml_cuda_fn_enabled()) {
        return false;
    }
    const ggml_tensor * x   = gate->src[1];
    const ggml_tensor * ids = gate->src[2];
    const int64_t n_embd = gate->src[0]->ne[0];
    const int64_t n_ff   = gate->src[0]->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t nt     = ids->ne[1];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
           n_embd == 64*FN_Q2_TPR && (n_ff == 256 || n_ff == 320 || n_ff == 384 || n_ff == 512 || n_ff == 768) &&
           n_embd % (4*FN_MOE_DOWN_R) == 0 && n_used <= FN_MOE_NU &&
           nt >= 1 && nt <= FN_MAX_T &&
           (gate->src[0]->type == GGML_TYPE_Q2_0 || gate->src[0]->type == GGML_TYPE_Q4_0) &&
           fn_moe_quant(gate->src[0], n_embd, n_ff, gate->src[0]->type) && fn_moe_quant(up->src[0], n_embd, n_ff, gate->src[0]->type) &&
           fn_moe_quant(down->src[0], n_ff, n_embd, gate->src[0]->type) &&
           gate->src[0]->ne[2] == up->src[0]->ne[2] && gate->src[0]->ne[2] == down->src[0]->ne[2] &&
           up->src[1] == x && up->src[2] == ids && down->src[2] == ids &&
           x->type == GGML_TYPE_F32 && x->ne[0] == n_embd && x->ne[1] == 1 && x->ne[2] == nt && x->nb[0] == sizeof(float) &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           weights->type == GGML_TYPE_F32 && weights->ne[0] == 1 && weights->ne[1] == n_used && weights->ne[2] == nt &&
           weights->nb[1] == sizeof(float) &&
           dst->type == GGML_TYPE_F32 && dst->ne[0] == n_embd && dst->ne[1] == nt && ggml_is_contiguous(dst);
}

// the layout of the context's memory for a layer: [pairs*n_ff halves: the activations of h][pairs*n_ff: h]
// [pairs: scales of h][pairs: routes]; the activations are read as 16-byte words
static half * fn_moe_Xh(const ggml_backend_cuda_context & ctx) {
    return (half *) ctx.fn_moe_mem;
}

static float * fn_moe_h(const ggml_backend_cuda_context & ctx) {
    return (float *) (ctx.fn_moe_mem + (size_t) ctx.fn_moe_n_pairs*ctx.fn_moe_n_ff*sizeof(half));
}

static float * fn_moe_xsh(const ggml_backend_cuda_context & ctx) {
    return fn_moe_h(ctx) + (size_t) ctx.fn_moe_n_pairs*ctx.fn_moe_n_ff;
}

static fn_moe_route * fn_moe_route_ptr(const ggml_backend_cuda_context & ctx) {
    return (fn_moe_route *) (fn_moe_xsh(ctx) + ctx.fn_moe_n_pairs);
}

const ggml_cuda_fn_moe_route * ggml_cuda_fn_moe_routes(const ggml_backend_cuda_context & ctx) {
    return fn_moe_route_ptr(ctx);
}

void ggml_cuda_fn_moe_up(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * weights) {
    const ggml_tensor * x   = gate->src[1];
    const ggml_tensor * ids = gate->src[2];
    const int n_embd = (int) gate->src[0]->ne[0];
    const int n_ff   = (int) gate->src[0]->ne[1];
    const int n_used = (int) ids->ne[0];
    const int nt     = (int) ids->ne[1];
    const int np     = n_used*nt;

    const size_t need = (size_t) np*(sizeof(fn_moe_route) + sizeof(float)) + (size_t) np*n_ff*(sizeof(float) + sizeof(half));
    if (need > ctx.fn_moe_cap) {
        ctx.retire_mem(ctx.fn_moe_mem, ctx.fn_moe_cap);
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc((void **) &ctx.fn_moe_mem, need));
        ctx.fn_moe_cap = need;
    }
    ctx.fn_moe_n_ff    = n_ff;
    ctx.fn_moe_n_pairs = np;

    // the activations of the layer's input: the read that produced it left them under its own tensor
    const ggml_tensor * key = x->view_src != nullptr && x->view_offs == 0 ? x->view_src : x;
    const fn_act_slot & sx  = fn_act_get(ctx, key, (const float *) x->data, x->nb[2]/sizeof(float), n_embd, nt);

#define FN_UP(Q)                                                                                                      \
    fn_moe_up<Q><<<dim3(n_ff/(FN_MOE_UP_G*FN_MOE_UP_R), np, 1), FN_MOE_UP_G*FN_Q2_TPR, 0, ctx.stream()>>>(            \
        (const char *) gate->src[0]->data, (const char *) up->src[0]->data, gate->src[0]->nb[1], gate->src[0]->nb[2], \
        (const half2 *) fn_act_X(sx), n_embd/2, fn_act_xs(sx),                                                        \
        (const int32_t *) ids->data, (int) (ids->nb[1]/sizeof(int32_t)), n_used, (int) gate->src[0]->ne[2],           \
        (const float *) weights->data, (int) (weights->nb[2]/sizeof(float)),                                          \
        fn_moe_h(ctx), n_ff, fn_moe_route_ptr(ctx))
    if (gate->src[0]->type == GGML_TYPE_Q4_0) {
        FN_UP(fn_moe_q4);
    } else if (ctx.fn_moe_groups != nullptr && ids == ctx.moe_host.ids) {
        // the routing kernel grouped the pairs by expert
        fn_moe_up_g<<<dim3(n_ff/(FN_MOE_UP_G*FN_MOE_UP_R), np, 1), FN_MOE_UP_G*FN_Q2_TPR, 0, ctx.stream()>>>(
            (const char *) gate->src[0]->data, (const char *) up->src[0]->data, gate->src[0]->nb[1], gate->src[0]->nb[2],
            (const half2 *) fn_act_X(sx), n_embd/2, fn_act_xs(sx),
            (const int32_t *) ids->data, (int) (ids->nb[1]/sizeof(int32_t)), n_used,
            (const float *) weights->data, (int) (weights->nb[2]/sizeof(float)),
            fn_moe_h(ctx), n_ff, fn_moe_route_ptr(ctx), ctx.fn_moe_groups);
    } else {
        FN_UP(fn_moe_q2);
    }
    ctx.fn_moe_groups = nullptr;
#undef FN_UP
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_fn_moe_down(ggml_backend_cuda_context & ctx, const ggml_tensor * down, ggml_tensor * dst) {
    const ggml_tensor * ids = down->src[2];
    const int n_ff   = (int) down->src[0]->ne[0];
    const int n_embd = (int) down->src[0]->ne[1];
    const int n_used = (int) ids->ne[0];
    const int nt     = (int) ids->ne[1];
    const int np     = n_used*nt;
    GGML_ASSERT(ctx.fn_moe_n_ff == n_ff && ctx.fn_moe_n_pairs == np);
    cudaStream_t stream = ctx.stream();

    // |sum of n_ff products of weights up to 2| stays far inside fp16 with activations up to 16
    fn_act_h16<<<np, FN_ACT_TPB, 0, stream>>>(fn_moe_h(ctx), n_ff, n_ff, 16.0f, fn_moe_Xh(ctx), fn_moe_xsh(ctx));
    const bool q4 = down->src[0]->type == GGML_TYPE_Q4_0;
    switch (n_ff/64) {
#define FN_LAUNCH(Q, TPR)                                                                                             \
            fn_moe_down<Q, TPR><<<dim3(n_embd/(fn_moe_down_groups(TPR)*FN_MOE_DOWN_R), nt, 1),                        \
                               fn_moe_down_groups(TPR)*FN_MOE_NU*TPR, 0, stream>>>(                                   \
                (const char *) down->src[0]->data, down->src[0]->nb[1], down->src[0]->nb[2],                          \
                (const half2 *) fn_moe_Xh(ctx), fn_moe_xsh(ctx), fn_moe_route_ptr(ctx), n_used, (int) down->src[0]->ne[2], \
                (float *) dst->data, dst->nb[1]/sizeof(float))
#define FN_CASE(TPR)                                                                                                  \
        case TPR:                                                                                                     \
            if (q4) { FN_LAUNCH(fn_moe_q4, TPR); } else { FN_LAUNCH(fn_moe_q2, TPR); }                                \
            break;
        FN_CASE(4)
        FN_CASE(5)
        FN_CASE(6)
        FN_CASE(8)
        FN_CASE(12)
#undef FN_CASE
#undef FN_LAUNCH
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------
// AllReduce epilogue: the nodes after a reduced projection output y,
//   [RESHAPE] MUL_MAT (inject) SCALE SIGMOID SCALE DSV4_HC_POST RMS_NORM MUL
// computed with the reduction by fn_ar_hc.

struct fn_ar_hc_args {
    const ggml_tensor * y;       // the reduced tensor [n_embd, nt]
    const ggml_tensor * z;       // what an ADD adds to it before the write, or null
    const ggml_tensor * inject;  // MUL_MAT(w_inject) or precomputed [hc, nt] view
    const ggml_tensor * scale0;  // SCALE before the sigmoid (null when precomp_inject)
    const ggml_tensor * scale1;  // SCALE after it
    const ggml_tensor * post;    // DSV4_HC_POST(y, R, gates): dst = R'
    const ggml_tensor * rms;     // RMS_NORM(R')
    const ggml_tensor * mul;     // MUL by w_norm: dst = xn
    ggml_tensor *       hc_mean       = nullptr; // optional DFlash2 hc_stream_mean output (W4-K3)
    float               hc_mean_scale = 0.0f;
    int                 n_nodes;
    bool                precomp_inject = false;
    // the read that follows, if it is one the engine computes: its activations are written with the norm
    const ggml_tensor * xd;      // src[1] of the down MUL_MAT
    const ggml_tensor * pre;     // DSV4_HC_PRE
};

// Match the 8-node hc_stream_mean(ctx, x) subgraph ({VIEW, VIEW, ADD, VIEW, ADD, VIEW, ADD, SCALE}) on a 4-stream tensor x.
static bool fn_match_hc_stream_mean_nodes(
        const ggml_tensor * x, ggml_tensor * const * nodes, const int n_avail,
        ggml_tensor *& out_scale, float & out_scale_val) {
    if (!fn_dflash2_enabled() || n_avail < 8 || x == nullptr || x->type != GGML_TYPE_F32 ||
            x->ne[1] != FN_HC || x->ne[3] != 1 || !ggml_is_contiguous(x)) {
        return false;
    }
    static constexpr ggml_op ops[8] = {
        GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_SCALE
    };
    for (int k = 0; k < 8; ++k) {
        if (nodes[k]->op != ops[k] || (nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (k < 7 && (nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
    }
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[2];
    const ggml_tensor * v[4] = { nodes[0], nodes[1], nodes[3], nodes[5] };
    for (int s = 0; s < FN_HC; ++s) {
        if (v[s]->view_src != x || v[s]->view_offs != (size_t) s * x->nb[1] ||
                v[s]->type != GGML_TYPE_F32 || v[s]->ne[0] != n_embd || v[s]->ne[1] != nt ||
                v[s]->ne[2] != 1 || v[s]->ne[3] != 1 || v[s]->nb[0] != sizeof(float) || v[s]->nb[1] != x->nb[2]) {
            return false;
        }
    }
    auto is_add_of = [](const ggml_tensor * a, const ggml_tensor * s0, const ggml_tensor * s1) {
        return (a->src[0] == s0 && a->src[1] == s1) || (a->src[0] == s1 && a->src[1] == s0);
    };
    if (!is_add_of(nodes[2], v[0], v[1]) || !is_add_of(nodes[4], nodes[2], v[2]) || !is_add_of(nodes[6], nodes[4], v[3])) {
        return false;
    }
    ggml_tensor * sc = nodes[7];
    if (sc->src[0] != nodes[6] || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) ||
            sc->ne[0] != n_embd || sc->ne[1] != nt || sc->ne[2] != 1 || sc->ne[3] != 1 ||
            !fn_hc_aligned(sc) || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }
    out_scale     = sc;
    out_scale_val = ggml_get_op_params_f32(sc, 0);
    return true;
}

static bool fn_ar_hc_match(const ggml_tensor * y, ggml_tensor ** next, const int n_next, fn_ar_hc_args & a) {
    int i = 0;
    const ggml_tensor * yv = y; // what the write reads
    a.z = nullptr;
    if (n_next > 0 && next[0]->op == GGML_OP_RESHAPE && next[0]->src[0] == y) {
        yv = next[0];
        i  = 1;
    } else if (n_next > 0 && next[0]->op == GGML_OP_ADD && (next[0]->src[0] == y || next[0]->src[1] == y)) {
        yv  = next[0];
        a.z = next[0]->src[0] == y ? next[0]->src[1] : next[0]->src[0];
        i   = 1;
        if (a.z == y || !ggml_are_same_shape(a.z, y) || a.z->type != GGML_TYPE_F32 || !ggml_is_contiguous(a.z) ||
            ((uintptr_t) a.z->data & 0xF) != 0) {
            return false;
        }
    }
    if (i + 5 > n_next) {
        return false;
    }
    a.y              = y;
    a.xd             = nullptr;
    a.pre            = nullptr;
    a.hc_mean        = nullptr;
    a.hc_mean_scale  = 0.0f;
    a.precomp_inject = false;

    const ggml_tensor * sig = nullptr;
    const ggml_tensor * inj_view_node = nullptr;
    int post_idx = -1;
    if (next[i]->op == GGML_OP_MUL_MAT) {
        if (i + 7 > n_next) {
            return false;
        }
        a.inject  = next[i];
        a.scale0  = next[i + 1];
        sig       = next[i + 2];
        a.scale1  = next[i + 3];
        post_idx  = i + 4;
        if (a.scale0->op != GGML_OP_SCALE || sig->op != GGML_OP_UNARY ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || a.scale1->op != GGML_OP_SCALE) {
            return false;
        }
        if (a.scale0->src[0] != a.inject || sig->src[0] != a.scale0 || a.scale1->src[0] != sig) {
            return false;
        }
    } else if (next[i]->op == GGML_OP_VIEW) {
        if (i + 6 > n_next) {
            return false;
        }
        a.precomp_inject = true;
        a.inject         = next[i];
        inj_view_node    = next[i];
        a.scale0         = nullptr;
        sig              = next[i + 1];
        a.scale1         = next[i + 2];
        post_idx         = i + 3;
        if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            a.scale1->op != GGML_OP_SCALE) {
            return false;
        }
        if (sig->src[0] != a.inject || a.scale1->src[0] != sig) {
            return false;
        }
    } else if (next[i]->op == GGML_OP_UNARY) {
        a.precomp_inject = true;
        sig              = next[i];
        a.inject         = sig->src[0];
        a.scale0         = nullptr;
        a.scale1         = next[i + 1];
        post_idx         = i + 2;
        if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || a.scale1->op != GGML_OP_SCALE) {
            return false;
        }
        if (a.inject == nullptr || a.scale1->src[0] != sig) {
            return false;
        }
    } else {
        return false;
    }

    a.post = next[post_idx];
    if (a.post->op != GGML_OP_DSV4_HC_POST) {
        return false;
    }
    int rms_idx = post_idx + 1;
    ggml_tensor * hc_mean_sc = nullptr;
    float         hc_mean_sv = 0.0f;
    if (post_idx + 11 <= n_next &&
            fn_match_hc_stream_mean_nodes(a.post, next + post_idx + 1, n_next - (post_idx + 1), hc_mean_sc, hc_mean_sv)) {
        a.hc_mean       = hc_mean_sc;
        a.hc_mean_scale = hc_mean_sv;
        rms_idx         = post_idx + 9;
    }
    if (rms_idx + 2 > n_next) {
        return false;
    }
    a.rms     = next[rms_idx];
    a.mul     = next[rms_idx + 1];
    a.n_nodes = rms_idx + 2;
    if (a.rms->op != GGML_OP_RMS_NORM || a.mul->op != GGML_OP_MUL) {
        return false;
    }

    if (a.post->src[0] != yv || a.post->src[2] != a.scale1 || a.post->src[3] != nullptr || a.rms->src[0] != a.post) {
        return false;
    }
    // nothing but the write reads the reduced values, the gates or the norm
    for (const ggml_tensor * t : { y, yv, inj_view_node, a.scale0, sig, a.scale1, a.rms }) {
        if (t != nullptr && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    if (!a.precomp_inject && (a.inject->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * R = a.post->src[1];
    const int64_t n_embd  = y->ne[0];
    const int64_t nt      = y->ne[1];
    if (!fn_hc_norm_supported(a.rms, a.mul) || a.post->type != GGML_TYPE_F32 || !ggml_is_contiguous(a.post) ||
        !ggml_are_same_shape(a.post, R) || R->type != GGML_TYPE_F32 || !ggml_is_contiguous(R) || R->ne[0] != n_embd ||
        R->ne[2] != nt || y->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) || y->ne[2] != 1 || y->ne[3] != 1 ||
        nt > GGML_CUDA_AR_WINDOW_BLOCKS || y->nb[1] % 16 != 0 ||
        !fn_hc_aligned(y) || !fn_hc_aligned(R) || !fn_hc_aligned(a.post)) {
        return false;
    }
    if (a.precomp_inject) {
        if (a.inject->type != GGML_TYPE_F32 || a.inject->ne[0] != FN_HC || a.inject->ne[1] != nt ||
            a.inject->ne[2] != 1 || a.inject->ne[3] != 1 || a.inject->nb[0] != sizeof(float) ||
            a.inject->nb[1] % sizeof(float) != 0) {
            return false;
        }
    } else {
        const ggml_tensor * wi  = a.inject->src[0];
        const ggml_tensor * xpv = a.inject->src[1];                               // [hc*n_embd, nt]
        const ggml_tensor * xp  = xpv->view_src != nullptr ? xpv->view_src : xpv; // [n_embd, hc, nt]
        if ((wi->type != GGML_TYPE_F32 && wi->type != GGML_TYPE_F16 && wi->type != GGML_TYPE_BF16) || !ggml_is_contiguous(wi) ||
            wi->ne[0] != FN_HC*n_embd || wi->ne[1] != FN_HC || ggml_nrows(wi) != FN_HC ||
            xpv->type != GGML_TYPE_F32 || xpv->data != xp->data || xp->ne[0] != n_embd || xp->ne[1] != FN_HC || xp->ne[2] != nt ||
            !ggml_is_contiguous(xp) || xpv->ne[0] != FN_HC*n_embd || xpv->ne[1] != nt || !fn_hc_aligned(xp)) {
            return false;
        }
    }
    // see fn_ar_hc for what may share memory
    if (fn_overlap(a.post, a.mul)) {
        return false;
    }
    if (a.hc_mean != nullptr && (fn_overlap(a.hc_mean, a.post) || fn_overlap(a.hc_mean, a.mul) ||
            fn_overlap(a.hc_mean, R) || fn_overlap(a.hc_mean, y) || (a.z != nullptr && fn_overlap(a.hc_mean, a.z)))) {
        return false;
    }
    if (a.z != nullptr && (fn_overlap(a.z, a.post) || fn_overlap(a.z, a.mul))) {
        return fn_decline("ar_hc: z overlap", 0);
    }
    // RESHAPE, RESHAPE and the six (or seven) nodes of the read
    ggml_cuda_hc_mix_args h;
    if (a.n_nodes + 8 <= n_next && next[a.n_nodes]->op == GGML_OP_RESHAPE && next[a.n_nodes + 1]->op == GGML_OP_RESHAPE &&
        fn_hc_tail_nodes(next + a.n_nodes + 2, n_next - (a.n_nodes + 2), h) && h.mul == a.mul) {
        a.xd  = h.mm_down->src[1];
        a.pre = h.pre;
    }
    return true;
}

int ggml_cuda_fn_ar_epilogue_match(const ggml_tensor * reduced, ggml_tensor ** next, const int n_next) {
    if (!ggml_cuda_fn_enabled()) {
        return 0;
    }
    static const bool enabled = getenv("GGML_CUDA_FN_AR") == nullptr || atoi(getenv("GGML_CUDA_FN_AR")) != 0;
    fn_ar_hc_args a;
    return enabled && fn_ar_hc_match(reduced, next, n_next, a) ? a.n_nodes : 0;
}

void ggml_cuda_flush_ar_wred(ggml_backend_cuda_context & ctx) {
    if (ctx.fn_ar_wred_dst == nullptr) {
        return;
    }
    ggml_tensor *       moe_dst  = ctx.fn_ar_wred_moe_dst;
    const ggml_tensor * experts  = ctx.fn_ar_wred_experts;
    const ggml_tensor * weights  = ctx.fn_ar_wred_weights;
    ggml_tensor *       add_node = ctx.fn_ar_wred_add_node;
    ctx.fn_ar_wred_clear();

    ggml_cuda_op_moe_weighted_reduction(ctx, experts, nullptr, weights, moe_dst);
    if (add_node != nullptr) {
        ggml_cuda_op_add(ctx, add_node);
    }
}

void ggml_cuda_fn_ar_epilogue(ggml_backend_cuda_context & ctx, const ggml_tensor * reduced, ggml_tensor ** next, const int n_next,
                              const int n_fused, const ggml_cuda_ar_window_io & io) {
    fn_ar_hc_args a;
    GGML_ASSERT(fn_ar_hc_match(reduced, next, n_next, a) && a.n_nodes == n_fused);
    GGML_ASSERT((reduced->flags & GGML_TENSOR_FLAG_COMPUTE) != 0);
    const ggml_tensor * y   = a.y;
    const ggml_tensor * R   = a.post->src[1];
    const ggml_tensor * wn  = a.mul->src[1];
    const int n_embd = (int) y->ne[0];
    const int nt     = (int) y->ne[1];
    // the units go to the upper half of the slot: the lower half may hold the data of a plain reduction
    GGML_ASSERT((size_t) nt*n_embd*sizeof(float) <= io.wire_bytes/2);

    const float *        wred_exps  = nullptr;
    const float *        wred_w     = nullptr;
    int                  wred_n_exp = 0;
    const float *        wred_other = nullptr;
    unsigned long long * ar_bar     = nullptr;
    if (ctx.fn_ar_wred_dst != nullptr) {
        if (ctx.fn_ar_wred_dst->data == y->data &&
                ctx.fn_ar_wred_experts->ne[0] == n_embd &&
                ctx.fn_ar_wred_experts->ne[2] == nt &&
                y->nb[1] == (size_t) n_embd * sizeof(float)) {
            wred_exps  = (const float *) ctx.fn_ar_wred_experts->data;
            wred_w     = (const float *) ctx.fn_ar_wred_weights->data;
            wred_n_exp = (int) ctx.fn_ar_wred_experts->ne[1];
            wred_other = ctx.fn_ar_wred_add_other != nullptr ? (const float *) ctx.fn_ar_wred_add_other->data : nullptr;
            const bool wred_alias = nt > 1 && ctx.w3_sync_mem != nullptr && (
                fn_overlap(ctx.fn_ar_wred_experts, a.post) || fn_overlap(ctx.fn_ar_wred_experts, a.mul) ||
                fn_overlap(ctx.fn_ar_wred_weights, a.post) || fn_overlap(ctx.fn_ar_wred_weights, a.mul) ||
                (a.hc_mean != nullptr &&
                 (fn_overlap(ctx.fn_ar_wred_experts, a.hc_mean) || fn_overlap(ctx.fn_ar_wred_weights, a.hc_mean))) ||
                (ctx.fn_ar_wred_add_other != nullptr &&
                 (fn_overlap(ctx.fn_ar_wred_add_other, a.post) || fn_overlap(ctx.fn_ar_wred_add_other, a.mul) ||
                  (a.hc_mean != nullptr && fn_overlap(ctx.fn_ar_wred_add_other, a.hc_mean)))));
            ar_bar = wred_alias ? ctx.w3_ar_bar(nt) : nullptr;
            ctx.fn_ar_wred_clear();
        } else {
            ggml_cuda_flush_ar_wred(ctx);
        }
    }

    const fn_hc_norm_out o = fn_hc_norm_outputs(ctx, a.mul, a.xd, a.pre);
    {
        static int n_dbg = 0;
        if (getenv("GGML_CUDA_FN_DEBUG") != nullptr && n_dbg++ < 400 && (n_dbg % 97) == 0) {
            fprintf(stderr, "fn-debug: ar_hc n_next %d precomp %d xd %d pre %d wred %d\n",
                    n_next, a.precomp_inject, a.xd != nullptr, a.pre != nullptr, wred_exps != nullptr);
        }
    }

    if (a.precomp_inject) {
        const ggml_tensor * inj_root = a.inject;
        while (inj_root->view_src != nullptr) {
            inj_root = inj_root->view_src;
        }
        const float * inj_ptr    = (const float *) a.inject->data;
        int64_t       inj_stride = a.inject->nb[1]/sizeof(float);
        if (ctx.fn_hc_inj_buf != nullptr && ctx.fn_hc_inj_src == inj_root->data) {
            inj_ptr           = ctx.fn_hc_inj_buf;
            inj_stride        = FN_HC;
            ctx.fn_hc_inj_src = nullptr;
        } else if (fn_overlap(inj_root, a.post) || fn_overlap(inj_root, a.mul) ||
                   (a.hc_mean != nullptr && fn_overlap(inj_root, a.hc_mean))) {
            GGML_ASSERT(ctx.fn_hc_inj_buf != nullptr);
            CUDA_CHECK(cudaMemcpy2DAsync(ctx.fn_hc_inj_buf, FN_HC*sizeof(float),
                a.inject->data, a.inject->nb[1], FN_HC*sizeof(float), nt, cudaMemcpyDeviceToDevice, ctx.stream()));
            inj_ptr    = ctx.fn_hc_inj_buf;
            inj_stride = FN_HC;
        }
        const float * p1 = (const float *) a.scale1->op_params;
        const float4 act = make_float4(1.0f, 0.0f, p1[0], p1[1]);
        float *       hm_ptr = a.hc_mean != nullptr ? (float *) a.hc_mean->data : nullptr;
        const int64_t hm_st  = a.hc_mean != nullptr ? (int64_t) (a.hc_mean->nb[1] / sizeof(float)) : 0;
        fn_ar_hc<float, true><<<nt, n_embd/4, 0, ctx.stream()>>>(
            (const float *) y->data, y->nb[1]/sizeof(float),
            a.z != nullptr ? (const float *) a.z->data : nullptr, a.z != nullptr ? a.z->nb[1]/sizeof(float) : 0,
            (uint4 *) (io.wire_mine + io.wire_bytes/2), (const uint4 *) (io.wire_other + io.wire_bytes/2), io.epoch, io.site,
            nullptr, 0, 0, nullptr, inj_ptr, inj_stride, act,
            (const float *) R->data, R->nb[1]/sizeof(float), R->nb[2]/sizeof(float),
            (float *) a.post->data, a.post->nb[1]/sizeof(float), a.post->nb[2]/sizeof(float),
            (const float *) wn->data, n_embd, ggml_get_op_params_f32(a.rms, 0),
            (float *) a.mul->data, a.mul->nb[1]/sizeof(float), a.mul->nb[2]/sizeof(float), o, ctx.fn_dbg_get(),
            wred_exps, wred_w, wred_n_exp, wred_other, ar_bar,
            hm_ptr, hm_st, a.hc_mean_scale);
    } else {
        const ggml_tensor * wi  = a.inject->src[0];
        const ggml_tensor * xpv = a.inject->src[1];
        const ggml_tensor * xp  = xpv->view_src != nullptr ? xpv->view_src : xpv;
        const float * p0 = (const float *) a.scale0->op_params;
        const float * p1 = (const float *) a.scale1->op_params;
        const float4 act = make_float4(p0[0], p0[1], p1[0], p1[1]);
        float *       hm_ptr = a.hc_mean != nullptr ? (float *) a.hc_mean->data : nullptr;
        const int64_t hm_st  = a.hc_mean != nullptr ? (int64_t) (a.hc_mean->nb[1] / sizeof(float)) : 0;
#define FN_AR_HC(T_inj)                                                                                               \
        fn_ar_hc<T_inj, false><<<nt, n_embd/4, 0, ctx.stream()>>>(                                                    \
            (const float *) y->data, y->nb[1]/sizeof(float),                                                          \
            a.z != nullptr ? (const float *) a.z->data : nullptr, a.z != nullptr ? a.z->nb[1]/sizeof(float) : 0,      \
            (uint4 *) (io.wire_mine + io.wire_bytes/2), (const uint4 *) (io.wire_other + io.wire_bytes/2), io.epoch, io.site, \
            (const float *) xp->data, xp->nb[1]/sizeof(float), xp->nb[2]/sizeof(float),                               \
            (const T_inj *) wi->data, nullptr, 0, act,                                                                \
            (const float *) R->data, R->nb[1]/sizeof(float), R->nb[2]/sizeof(float),                                  \
            (float *) a.post->data, a.post->nb[1]/sizeof(float), a.post->nb[2]/sizeof(float),                         \
            (const float *) wn->data, n_embd, ggml_get_op_params_f32(a.rms, 0),                                       \
            (float *) a.mul->data, a.mul->nb[1]/sizeof(float), a.mul->nb[2]/sizeof(float), o, ctx.fn_dbg_get(),       \
            wred_exps, wred_w, wred_n_exp, wred_other, ar_bar,                                                        \
            hm_ptr, hm_st, a.hc_mean_scale)
        switch (wi->type) {
            case GGML_TYPE_F32:  FN_AR_HC(float);       break;
            case GGML_TYPE_F16:  FN_AR_HC(half);        break;
            case GGML_TYPE_BF16: FN_AR_HC(nv_bfloat16); break;
            default: GGML_ABORT("fatal error");
        }
#undef FN_AR_HC
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------
// W4-K3: Standalone hc_stream_mean, DFlash2 dynamic block conv, and DFlash2 selector lattice matchers & launchers

int ggml_cuda_fn_hc_stream_mean(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!fn_dflash2_enabled() || i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_ADD) {
        return 0;
    }
    // Starting at the first compute node (ADD(v0, v1)) after the two VIEWs (v0, v1 were skipped as noops):
    // i+0: ADD(v0, v1), i+1: VIEW(v2), i+2: ADD(a1, v2), i+3: VIEW(v3), i+4: ADD(a2, v3), i+5: SCALE(a3, 1/4)
    static constexpr ggml_op ops[6] = {
        GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_SCALE
    };
    if (!fn_pattern_closed(cgraph, i, ops, 6)) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * v0 = n[0]->src[0];
    const ggml_tensor * v1 = n[0]->src[1];
    const ggml_tensor * v2 = n[1];
    const ggml_tensor * v3 = n[3];
    if (!v0 || !v1 || v0->op != GGML_OP_VIEW || v1->op != GGML_OP_VIEW || v0->view_src == nullptr) {
        return 0;
    }
    const ggml_tensor * x = v0->view_src;
    if (v1->view_src != x || v2->view_src != x || v3->view_src != x ||
            x->type != GGML_TYPE_F32 || x->ne[1] != FN_HC || x->ne[3] != 1 || !ggml_is_contiguous(x) ||
            (x->ne[0] % 4) != 0 || !fn_hc_aligned(x)) {
        return 0;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[2];
    const ggml_tensor * vs[4] = { v0, v1, v2, v3 };
    for (int s = 0; s < FN_HC; ++s) {
        if (vs[s]->view_offs != (size_t) s * x->nb[1] || vs[s]->type != GGML_TYPE_F32 ||
                vs[s]->ne[0] != n_embd || vs[s]->ne[1] != nt || vs[s]->ne[2] != 1 || vs[s]->ne[3] != 1 ||
                vs[s]->nb[0] != sizeof(float) || vs[s]->nb[1] != x->nb[2]) {
            return 0;
        }
    }
    auto is_add_of = [](const ggml_tensor * a, const ggml_tensor * s0, const ggml_tensor * s1) {
        return (a->src[0] == s0 && a->src[1] == s1) || (a->src[0] == s1 && a->src[1] == s0);
    };
    ggml_tensor * sc = n[5];
    if (!is_add_of(n[2], n[0], v2) || !is_add_of(n[4], n[2], v3) || sc->src[0] != n[4] ||
            sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || sc->ne[0] != n_embd || sc->ne[1] != nt ||
            sc->ne[2] != 1 || sc->ne[3] != 1 || !fn_hc_aligned(sc) || ggml_get_op_params_f32(sc, 1) != 0.0f ||
            fn_overlap(sc, x)) {
        return 0;
    }
    const int n_embd4 = (int) (n_embd / 4);
    const dim3 grid((unsigned int) ((n_embd4 + 255) / 256), (unsigned int) nt, 1);
    fn_hc_stream_mean_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (x->nb[2] / sizeof(float)),
        (float *) sc->data, (int64_t) (sc->nb[1] / sizeof(float)), n_embd4, ggml_get_op_params_f32(sc, 0));
    CUDA_CHECK(cudaGetLastError());
    return 5;
}

static int fn_dflash2_conv_try_split(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

int ggml_cuda_fn_dflash2_conv(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!fn_dflash2_enabled() || i + 11 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONT) {
        return 0;
    }
    // Prefix emitted by dflash2.cpp:build_dflash2_conv starting at coeff_all = ggml_cont(ctx0, coeffs_side):
    //   0: CONT(coeffs_side)
    //   1: RESHAPE([1, n_groups, kernel_size, n_tokens])
    //   2: REPEAT([group_size, n_groups, kernel_size, n_tokens])
    //   3: VIEW(base_side_1d)
    //   4: RESHAPE([group_size, n_groups, kernel_size, 1])
    //   5: ADD(coeff_all, base_side) -> weight_all
    ggml_tensor * const * n = cgraph->nodes + i;
    if (n[0]->op != GGML_OP_CONT || n[1]->op != GGML_OP_RESHAPE || n[2]->op != GGML_OP_REPEAT ||
            n[3]->op != GGML_OP_VIEW || n[4]->op != GGML_OP_RESHAPE || n[5]->op != GGML_OP_ADD) {
        return 0;
    }
    const ggml_tensor * coeffs_side = n[0]->src[0];
    const ggml_tensor * coeff_rsh   = n[1];
    const ggml_tensor * coeff_rep   = n[2];
    const ggml_tensor * base_view   = n[3];
    const ggml_tensor * base_rsh    = n[4];
    const ggml_tensor * weight_all  = n[5];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW || coeffs_side->type != GGML_TYPE_F32 ||
            coeffs_side->nb[0] != sizeof(float) || coeffs_side->ne[3] != 1) {
        return 0;
    }
    if (coeff_rsh->src[0] != n[0] || coeff_rep->src[0] != coeff_rsh || base_rsh->src[0] != base_view) {
        return 0;
    }
    if (!((weight_all->src[0] == coeff_rep && weight_all->src[1] == base_rsh) ||
          (weight_all->src[1] == coeff_rep && weight_all->src[0] == base_rsh))) {
        return 0;
    }
    const int64_t group_size  = weight_all->ne[0];
    const int64_t n_groups    = weight_all->ne[1];
    const int64_t kernel_size = weight_all->ne[2];
    const int64_t n_tokens    = weight_all->ne[3];
    const int64_t hidden_size = group_size * n_groups;
    if (group_size < 1 || n_groups < 1 || kernel_size < 1 || kernel_size > 4 || n_tokens < 1 ||
            coeffs_side->ne[0] != n_groups || coeffs_side->ne[1] != kernel_size || coeffs_side->ne[2] != n_tokens ||
            coeff_rsh->ne[0] != 1 || coeff_rsh->ne[1] != n_groups || coeff_rsh->ne[2] != kernel_size || coeff_rsh->ne[3] != n_tokens ||
            base_rsh->ne[0] != group_size || base_rsh->ne[1] != n_groups || base_rsh->ne[2] != kernel_size || base_rsh->ne[3] != 1 ||
            base_view->type != GGML_TYPE_F32 || !ggml_is_contiguous(base_view) ||
            base_view->ne[0] != hidden_size * kernel_size || weight_all->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight_all)) {
        return 0;
    }

    // Walk taps 0..n_taps-1. Track all node ops for fn_pattern_closed.
    ggml_op ops[48];
    int     n_ops = 6;
    for (int k = 0; k < 6; ++k) {
        ops[k] = n[k]->op;
    }
    uint64_t open = 0;

    // tap = 0: VIEW(weight_all[0]), CONT, RESHAPE(weight_0), [optional RESHAPE(blocks)], RESHAPE(values_0), MUL(w0, v0)
    if (i + n_ops + 5 > cgraph->n_nodes) {
        return 0;
    }
    if (n[n_ops]->op != GGML_OP_VIEW || n[n_ops + 1]->op != GGML_OP_CONT || n[n_ops + 2]->op != GGML_OP_RESHAPE) {
        return 0;
    }
    const ggml_tensor * w0_v = n[n_ops];
    const ggml_tensor * w0_c = n[n_ops + 1];
    const ggml_tensor * w0_r = n[n_ops + 2];
    if (w0_v->view_src != weight_all || w0_v->view_offs != 0 || w0_v->ne[2] != 1 ||
            w0_c->src[0] != w0_v || w0_r->src[0] != w0_c || w0_r->ne[0] != hidden_size || w0_r->ne[1] != n_tokens) {
        return 0;
    }
    ops[n_ops] = GGML_OP_VIEW; ops[n_ops + 1] = GGML_OP_CONT; ops[n_ops + 2] = GGML_OP_RESHAPE;
    n_ops += 3;

    const ggml_tensor * blocks = nullptr;
    const ggml_tensor * v0_r   = nullptr;
    if (i + n_ops + 3 <= cgraph->n_nodes && n[n_ops]->op == GGML_OP_RESHAPE && n[n_ops + 1]->op == GGML_OP_RESHAPE && n[n_ops + 2]->op == GGML_OP_MUL) {
        blocks = n[n_ops];
        v0_r   = n[n_ops + 1];
        if (v0_r->src[0] != blocks) {
            return 0;
        }
        ops[n_ops] = GGML_OP_RESHAPE; ops[n_ops + 1] = GGML_OP_RESHAPE;
        n_ops += 2;
    } else if (i + n_ops + 2 <= cgraph->n_nodes && n[n_ops]->op == GGML_OP_RESHAPE && n[n_ops + 1]->op == GGML_OP_MUL) {
        v0_r   = n[n_ops];
        blocks = v0_r->src[0];
        if (!blocks || blocks->op != GGML_OP_RESHAPE) {
            return 0;
        }
        ops[n_ops] = GGML_OP_RESHAPE;
        n_ops += 1;
    } else {
        return fn_dflash2_conv_try_split(ctx, cgraph, i);
    }
    if (!blocks || blocks->type != GGML_TYPE_F32 || !ggml_is_contiguous(blocks) ||
            blocks->ne[0] != hidden_size || blocks->ne[3] != 1 ||
            blocks->ne[1] < 1 || blocks->ne[2] < 1 || blocks->ne[1] * blocks->ne[2] != n_tokens ||
            v0_r->ne[0] != hidden_size || v0_r->ne[1] != n_tokens) {
        return 0;
    }
    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks   = blocks->ne[2];
    const int64_t n_taps     = std::min(kernel_size, block_size);

    ggml_tensor * result = n[n_ops];
    if (result->op != GGML_OP_MUL ||
            !((result->src[0] == w0_r && result->src[1] == v0_r) || (result->src[1] == w0_r && result->src[0] == v0_r))) {
        return 0;
    }
    ops[n_ops++] = GGML_OP_MUL;

    for (int64_t tap = 1; tap < n_taps; ++tap) {
        if (i + n_ops + 8 > cgraph->n_nodes || n_ops + 8 > 48) {
            return 0;
        }
        // VIEW(weight_all[tap]), CONT, RESHAPE, VIEW(previous), PAD(tap), RESHAPE, MUL, ADD
        const ggml_tensor * wt_v = n[n_ops + 0];
        const ggml_tensor * wt_c = n[n_ops + 1];
        const ggml_tensor * wt_r = n[n_ops + 2];
        const ggml_tensor * pv_v = n[n_ops + 3];
        const ggml_tensor * pv_p = n[n_ops + 4];
        const ggml_tensor * pv_r = n[n_ops + 5];
        const ggml_tensor * term = n[n_ops + 6];
        ggml_tensor *       add  = n[n_ops + 7];
        if (wt_v->op != GGML_OP_VIEW || wt_c->op != GGML_OP_CONT || wt_r->op != GGML_OP_RESHAPE ||
                pv_v->op != GGML_OP_VIEW || pv_p->op != GGML_OP_PAD || pv_r->op != GGML_OP_RESHAPE ||
                term->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
            return 0;
        }
        if (wt_v->view_src != weight_all || wt_v->view_offs != (size_t) tap * weight_all->nb[2] || wt_v->ne[2] != 1 ||
                wt_c->src[0] != wt_v || wt_r->src[0] != wt_c ||
                pv_v->view_src != blocks || pv_v->view_offs != 0 ||
                pv_v->ne[0] != hidden_size || pv_v->ne[1] != block_size - tap || pv_v->ne[2] != n_blocks ||
                pv_p->src[0] != pv_v || pv_r->src[0] != pv_p ||
                ggml_get_op_params_i32(pv_p, 0) != 0 || ggml_get_op_params_i32(pv_p, 1) != 0 ||
                ggml_get_op_params_i32(pv_p, 2) != (int32_t) tap || ggml_get_op_params_i32(pv_p, 3) != 0 ||
                ggml_get_op_params_i32(pv_p, 4) != 0 || ggml_get_op_params_i32(pv_p, 5) != 0 ||
                ggml_get_op_params_i32(pv_p, 6) != 0 || ggml_get_op_params_i32(pv_p, 7) != 0 ||
                ggml_get_op_params_i32(pv_p, 8) != 0) {
            return 0;
        }
        if (!((term->src[0] == wt_r && term->src[1] == pv_r) || (term->src[1] == wt_r && term->src[0] == pv_r))) {
            return 0;
        }
        if (!((add->src[0] == result && add->src[1] == term) || (add->src[1] == result && add->src[0] == term))) {
            return 0;
        }
        ops[n_ops + 0] = GGML_OP_VIEW;
        ops[n_ops + 1] = GGML_OP_CONT;
        ops[n_ops + 2] = GGML_OP_RESHAPE;
        ops[n_ops + 3] = GGML_OP_VIEW;
        ops[n_ops + 4] = GGML_OP_PAD;
        ops[n_ops + 5] = GGML_OP_RESHAPE;
        ops[n_ops + 6] = GGML_OP_MUL;
        ops[n_ops + 7] = GGML_OP_ADD;
        n_ops += 8;
        result = add;
    }

    if (!ggml_cuda_fn_pattern_closed(cgraph, i, ops, n_ops, open)) {
        return 0;
    }
    if (result->type != GGML_TYPE_F32 || !ggml_is_contiguous(result) ||
            result->ne[0] != hidden_size || result->ne[1] != n_tokens || result->ne[2] != 1 || result->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * dyn_root = coeffs_side;
    while (dyn_root->view_src != nullptr) {
        dyn_root = dyn_root->view_src;
    }
    const ggml_tensor * hid_root = blocks;
    while (hid_root->view_src != nullptr) {
        hid_root = hid_root->view_src;
    }
    const ggml_tensor * base_root = base_view;
    while (base_root->view_src != nullptr) {
        base_root = base_root->view_src;
    }
    if (fn_overlap(result, dyn_root) || fn_overlap(result, hid_root) || fn_overlap(result, base_root)) {
        return 0;
    }

    const dim3 grid((unsigned int) ((hidden_size + 255) / 256), (unsigned int) n_tokens, 1);
    fn_dflash2_conv_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) blocks->data,
        (const float *) coeffs_side->data,
        (const float *) base_view->data,
        (float *) result->data,
        (int) hidden_size, (int) block_size, (int) group_size, (int) n_taps,
        (int) (coeffs_side->nb[1] / sizeof(float)), (int) (coeffs_side->nb[2] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
    return n_ops - 1;
}

// W5-K2: 2-part split matcher for build_dflash2_conv side=1 (attn_conv_out / ffn_conv_out), where DFS visits
// Part A (CONT..RESHAPE(w0_r), 9 nodes) before Attention/FFN and Part B (MUL(w0_r, v0_r)..ADD(result)) after.
struct fn_dflash2_conv_split_info {
    ggml_tensor * dyn_root    = nullptr;
    ggml_tensor * base_root   = nullptr;
    ggml_tensor * hid_root    = nullptr;
    ggml_tensor * result      = nullptr;
    const ggml_tensor * coeffs_side = nullptr;
    const ggml_tensor * base_view   = nullptr;
    const ggml_tensor * weight_all  = nullptr;
    const ggml_tensor * w0_r        = nullptr;
    const ggml_tensor * blocks      = nullptr;
    int64_t hidden_size = 0;
    int64_t group_size  = 0;
    int64_t block_size  = 0;
    int64_t n_tokens    = 0;
    int64_t n_taps      = 0;
    int     j_mul       = -1;
    int     n_b         = 0;
};

static bool fn_dflash2_conv_match_split(const ggml_cgraph * cgraph, const int i, fn_dflash2_conv_split_info & info) {
    if (!fn_dflash2_enabled() || i + 10 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONT) {
        return false;
    }
    static constexpr ggml_op ops_a[9] = {
        GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_REPEAT,
        GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_ADD,
        GGML_OP_VIEW, GGML_OP_CONT,    GGML_OP_RESHAPE
    };
    if (!ggml_cuda_fn_pattern_closed(cgraph, i, ops_a, 9, (1ull << 5) | (1ull << 8))) {
        return false;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * coeffs_side = n[0]->src[0];
    const ggml_tensor * coeff_rsh   = n[1];
    const ggml_tensor * coeff_rep   = n[2];
    const ggml_tensor * base_view   = n[3];
    const ggml_tensor * base_rsh    = n[4];
    const ggml_tensor * weight_all  = n[5];
    const ggml_tensor * w0_v        = n[6];
    const ggml_tensor * w0_c        = n[7];
    const ggml_tensor * w0_r        = n[8];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW || coeffs_side->type != GGML_TYPE_F32 ||
            coeffs_side->nb[0] != sizeof(float) || coeffs_side->ne[3] != 1) {
        return false;
    }
    if (coeff_rsh->src[0] != n[0] || coeff_rep->src[0] != coeff_rsh || base_rsh->src[0] != base_view) {
        return false;
    }
    if (!((weight_all->src[0] == coeff_rep && weight_all->src[1] == base_rsh) ||
          (weight_all->src[1] == coeff_rep && weight_all->src[0] == base_rsh))) {
        return false;
    }
    const int64_t group_size  = weight_all->ne[0];
    const int64_t n_groups    = weight_all->ne[1];
    const int64_t kernel_size = weight_all->ne[2];
    const int64_t n_tokens    = weight_all->ne[3];
    const int64_t hidden_size = group_size * n_groups;
    if (group_size < 1 || n_groups < 1 || kernel_size < 1 || kernel_size > 4 || n_tokens < 1 ||
            coeffs_side->ne[0] != n_groups || coeffs_side->ne[1] != kernel_size || coeffs_side->ne[2] != n_tokens ||
            coeff_rsh->ne[0] != 1 || coeff_rsh->ne[1] != n_groups || coeff_rsh->ne[2] != kernel_size || coeff_rsh->ne[3] != n_tokens ||
            base_rsh->ne[0] != group_size || base_rsh->ne[1] != n_groups || base_rsh->ne[2] != kernel_size || base_rsh->ne[3] != 1 ||
            base_view->type != GGML_TYPE_F32 || !ggml_is_contiguous(base_view) ||
            base_view->ne[0] != hidden_size * kernel_size || weight_all->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight_all) ||
            w0_v->view_src != weight_all || w0_v->view_offs != 0 || w0_v->ne[2] != 1 ||
            w0_c->src[0] != w0_v || w0_r->src[0] != w0_c || w0_r->ne[0] != hidden_size || w0_r->ne[1] != n_tokens) {
        return false;
    }
    if ((weight_all->flags & GGML_TENSOR_FLAG_OUTPUT) || (w0_r->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i + 8) != 1) {
        return false;
    }

    // Scan forward for Part B starting at MUL(w0_r, v0_r).
    const int j_max = std::min(cgraph->n_nodes, i + 160);
    int j_mul = -1;
    for (int j = i + 9; j < j_max; ++j) {
        const ggml_tensor * cand = cgraph->nodes[j];
        if (cand->op == GGML_OP_MUL && (cand->src[0] == w0_r || cand->src[1] == w0_r)) {
            j_mul = j;
            break;
        }
    }
    if (j_mul < 0) {
        return false;
    }

    ggml_tensor * const * m = cgraph->nodes + j_mul;
    const ggml_tensor * v0_r = m[0]->src[0] == w0_r ? m[0]->src[1] : m[0]->src[0];
    if (!v0_r || v0_r->op != GGML_OP_RESHAPE || !v0_r->src[0] || v0_r->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }
    const ggml_tensor * blocks = v0_r->src[0];
    if (blocks->type != GGML_TYPE_F32 || !ggml_is_contiguous(blocks) ||
            blocks->ne[0] != hidden_size || blocks->ne[3] != 1 ||
            blocks->ne[1] < 1 || blocks->ne[2] < 1 || blocks->ne[1] * blocks->ne[2] != n_tokens ||
            v0_r->ne[0] != hidden_size || v0_r->ne[1] != n_tokens) {
        return false;
    }
    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks   = blocks->ne[2];
    const int64_t n_taps     = std::min(kernel_size, block_size);
    if (n_taps < 2 || ggml_node_get_use_count(cgraph, i + 5) != (int) n_taps) {
        return false;
    }

    ggml_op ops_b[32];
    int     n_b = 1;
    ops_b[0] = GGML_OP_MUL;
    ggml_tensor * result = m[0];
    for (int64_t tap = 1; tap < n_taps; ++tap) {
        if (j_mul + n_b + 8 > cgraph->n_nodes || n_b + 8 > 32) {
            return false;
        }
        const ggml_tensor * wt_v = m[n_b + 0];
        const ggml_tensor * wt_c = m[n_b + 1];
        const ggml_tensor * wt_r = m[n_b + 2];
        const ggml_tensor * pv_v = m[n_b + 3];
        const ggml_tensor * pv_p = m[n_b + 4];
        const ggml_tensor * pv_r = m[n_b + 5];
        const ggml_tensor * term = m[n_b + 6];
        ggml_tensor *       add  = m[n_b + 7];
        if (wt_v->op != GGML_OP_VIEW || wt_c->op != GGML_OP_CONT || wt_r->op != GGML_OP_RESHAPE ||
                pv_v->op != GGML_OP_VIEW || pv_p->op != GGML_OP_PAD || pv_r->op != GGML_OP_RESHAPE ||
                term->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
            return false;
        }
        if (wt_v->view_src != weight_all || wt_v->view_offs != (size_t) tap * weight_all->nb[2] || wt_v->ne[2] != 1 ||
                wt_c->src[0] != wt_v || wt_r->src[0] != wt_c ||
                pv_v->view_src != blocks || pv_v->view_offs != 0 ||
                pv_v->ne[0] != hidden_size || pv_v->ne[1] != block_size - tap || pv_v->ne[2] != n_blocks ||
                pv_p->src[0] != pv_v || pv_r->src[0] != pv_p ||
                ggml_get_op_params_i32(pv_p, 0) != 0 || ggml_get_op_params_i32(pv_p, 1) != 0 ||
                ggml_get_op_params_i32(pv_p, 2) != (int32_t) tap || ggml_get_op_params_i32(pv_p, 3) != 0 ||
                ggml_get_op_params_i32(pv_p, 4) != 0 || ggml_get_op_params_i32(pv_p, 5) != 0 ||
                ggml_get_op_params_i32(pv_p, 6) != 0 || ggml_get_op_params_i32(pv_p, 7) != 0 ||
                ggml_get_op_params_i32(pv_p, 8) != 0) {
            return false;
        }
        if (!((term->src[0] == wt_r && term->src[1] == pv_r) || (term->src[1] == wt_r && term->src[0] == pv_r))) {
            return false;
        }
        if (!((add->src[0] == result && add->src[1] == term) || (add->src[1] == result && add->src[0] == term))) {
            return false;
        }
        ops_b[n_b + 0] = GGML_OP_VIEW;
        ops_b[n_b + 1] = GGML_OP_CONT;
        ops_b[n_b + 2] = GGML_OP_RESHAPE;
        ops_b[n_b + 3] = GGML_OP_VIEW;
        ops_b[n_b + 4] = GGML_OP_PAD;
        ops_b[n_b + 5] = GGML_OP_RESHAPE;
        ops_b[n_b + 6] = GGML_OP_MUL;
        ops_b[n_b + 7] = GGML_OP_ADD;
        n_b += 8;
        result = add;
    }
    if (!ggml_cuda_fn_pattern_closed(cgraph, j_mul, ops_b, n_b, 0)) {
        return false;
    }
    if (result->type != GGML_TYPE_F32 || !ggml_is_contiguous(result) ||
            result->ne[0] != hidden_size || result->ne[1] != n_tokens || result->ne[2] != 1 || result->ne[3] != 1) {
        return false;
    }

    auto root_of = [](const ggml_tensor * t) {
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        return const_cast<ggml_tensor *>(t);
    };
    info.dyn_root    = root_of(coeffs_side);
    info.base_root   = root_of(base_view);
    info.hid_root    = root_of(blocks);
    info.result      = result;
    info.coeffs_side = coeffs_side;
    info.base_view   = base_view;
    info.weight_all  = weight_all;
    info.w0_r        = w0_r;
    info.blocks      = blocks;
    info.hidden_size = hidden_size;
    info.group_size  = group_size;
    info.block_size  = block_size;
    info.n_tokens    = n_tokens;
    info.n_taps      = n_taps;
    info.j_mul       = j_mul;
    info.n_b         = n_b;
    return true;
}

static int fn_dflash2_conv_try_split(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (ctx.fn_dflash2_conv_w0 != nullptr) {
        return 0;
    }
    fn_dflash2_conv_split_info info;
    if (!fn_dflash2_conv_match_split(cgraph, i, info)) {
        return 0;
    }
    if (fn_overlap(info.result, info.dyn_root) || fn_overlap(info.result, info.hid_root) ||
            fn_overlap(info.result, info.base_root)) {
        return 0;
    }
    // Verify no intervening compute node between Part A and Part B overwrites dyn_root or base_root.
    for (int k = i + 9; k < info.j_mul + info.n_b; ++k) {
        const ggml_tensor * mid = cgraph->nodes[k];
        if ((mid->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                mid->op == GGML_OP_NONE || mid->op == GGML_OP_RESHAPE || mid->op == GGML_OP_VIEW ||
                mid->op == GGML_OP_PERMUTE || mid->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (fn_overlap(mid, info.dyn_root) || fn_overlap(mid, info.base_root)) {
            return 0;
        }
    }
    ctx.fn_dflash2_conv_w0          = info.w0_r;
    ctx.fn_dflash2_conv_weight_all  = info.weight_all;
    ctx.fn_dflash2_conv_coeffs_side = info.coeffs_side;
    ctx.fn_dflash2_conv_base_view   = info.base_view;
    ctx.fn_dflash2_conv_j_mul       = info.j_mul;
    ctx.fn_dflash2_conv_n_b         = info.n_b;
    return 8; // skip Part A (i..i+8)
}

bool ggml_cuda_fn_dflash2_conv_split_deps(
        const ggml_cgraph * cgraph, const int i,
        ggml_tensor ** dyn_root, ggml_tensor ** base_root, ggml_tensor ** result) {
    fn_dflash2_conv_split_info info;
    if (!fn_dflash2_conv_match_split(cgraph, i, info)) {
        return false;
    }
    *dyn_root  = info.dyn_root;
    *base_root = info.base_root;
    *result    = info.result;
    return true;
}

int ggml_cuda_fn_dflash2_conv_finish(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (ctx.fn_dflash2_conv_w0 == nullptr || i != ctx.fn_dflash2_conv_j_mul) {
        return 0;
    }
    const ggml_tensor * w0_r        = ctx.fn_dflash2_conv_w0;
    const ggml_tensor * weight_all  = ctx.fn_dflash2_conv_weight_all;
    const ggml_tensor * coeffs_side = ctx.fn_dflash2_conv_coeffs_side;
    const ggml_tensor * base_view   = ctx.fn_dflash2_conv_base_view;
    const int           n_b         = ctx.fn_dflash2_conv_n_b;
    ctx.fn_dflash2_conv_clear();

    GGML_ASSERT(i + n_b <= cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_MUL);
    const ggml_tensor * mul    = cgraph->nodes[i];
    const ggml_tensor * v0_r   = mul->src[0] == w0_r ? mul->src[1] : mul->src[0];
    const ggml_tensor * blocks = v0_r->src[0];
    ggml_tensor *       result = cgraph->nodes[i + n_b - 1];

    const int64_t group_size  = weight_all->ne[0];
    const int64_t hidden_size = group_size * weight_all->ne[1];
    const int64_t kernel_size = weight_all->ne[2];
    const int64_t n_tokens    = weight_all->ne[3];
    const int64_t block_size  = blocks->ne[1];
    const int64_t n_taps      = std::min(kernel_size, block_size);

    const dim3 grid((unsigned int) ((hidden_size + 255) / 256), (unsigned int) n_tokens, 1);
    fn_dflash2_conv_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) blocks->data,
        (const float *) coeffs_side->data,
        (const float *) base_view->data,
        (float *) result->data,
        (int) hidden_size, (int) block_size, (int) group_size, (int) n_taps,
        (int) (coeffs_side->nb[1] / sizeof(float)), (int) (coeffs_side->nb[2] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
    return n_b - 1;
}

int ggml_cuda_fn_dflash2_selector_score(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!fn_dflash2_enabled() || i + 9 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_REPEAT) {
        return 0;
    }
    // Inner tail of dflash2.cpp:build_dflash2_selector::score_run starting at REPEAT(gate_bcast):
    //   REPEAT(gate_bcast) -> MUL(pred, rep) -> MUL_MAT(succ, cond)
    //   -> [optional SCALE(edge_scale)] -> [optional REPEAT (n_pred==1)]
    //   -> RESHAPE(unary_bcast) -> REPEAT(unary_bcast) -> ADD(score, unary_rep)
    //   -> [optional SCALE(1/cap) -> UNARY(tanh) -> SCALE(cap)]
    //   -> CAST(cand_run, F32) -> RESHAPE(score) -> CONCAT(dim 0) -> PAD(dim 0)
    ggml_tensor * const * n = cgraph->nodes + i;
    ggml_op ops[24];
    int     k = 0;

    const ggml_tensor * rep_g = n[0];
    const ggml_tensor * mul_c = n[1];
    const ggml_tensor * mm_s  = n[2];
    if (rep_g->op != GGML_OP_REPEAT || mul_c->op != GGML_OP_MUL || mm_s->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * gate_bcast = rep_g->src[0];
    if (!gate_bcast || gate_bcast->op != GGML_OP_RESHAPE || gate_bcast->ne[1] != 1) {
        return 0;
    }
    const ggml_tensor * pred = mul_c->src[0] == rep_g ? mul_c->src[1] : (mul_c->src[1] == rep_g ? mul_c->src[0] : nullptr);
    if (!pred || pred->type != GGML_TYPE_F32 || !ggml_is_contiguous(pred) ||
            mm_s->src[1] != mul_c || !mm_s->src[0] || mm_s->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm_s->src[0])) {
        return 0;
    }
    const ggml_tensor * succ = mm_s->src[0];
    const int64_t rank     = succ->ne[0];
    const int64_t top_k    = succ->ne[1];
    const int64_t n_pos    = succ->ne[2];
    const int64_t n_blocks = succ->ne[3];
    const int64_t n_pred   = pred->ne[1];
    if (rank < 16 || rank > 1024 || top_k < 1 || top_k > 32 || n_pos < 1 || n_blocks < 1 ||
            (n_pred != 1 && n_pred != top_k) ||
            pred->ne[0] != rank || pred->ne[2] != n_pos || pred->ne[3] != n_blocks ||
            gate_bcast->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_bcast) ||
            gate_bcast->ne[0] != rank || gate_bcast->ne[2] != n_pos || gate_bcast->ne[3] != n_blocks) {
        return 0;
    }
    ops[k++] = GGML_OP_REPEAT;
    ops[k++] = GGML_OP_MUL;
    ops[k++] = GGML_OP_MUL_MAT;

    const ggml_tensor * score = mm_s;
    float edge_scale = 1.0f;
    if (i + k < cgraph->n_nodes && n[k]->op == GGML_OP_SCALE && n[k]->src[0] == score &&
            ggml_get_op_params_f32(n[k], 1) == 0.0f) {
        edge_scale = ggml_get_op_params_f32(n[k], 0);
        score      = n[k];
        ops[k++]   = GGML_OP_SCALE;
    }
    if (n_pred == 1) {
        if (i + k >= cgraph->n_nodes || n[k]->op != GGML_OP_REPEAT || n[k]->src[0] != score ||
                n[k]->ne[0] != top_k || n[k]->ne[1] != top_k || n[k]->ne[2] != n_pos || n[k]->ne[3] != n_blocks) {
            return 0;
        }
        score    = n[k];
        ops[k++] = GGML_OP_REPEAT;
    }
    if (i + k + 6 > cgraph->n_nodes) {
        return 0;
    }
    // [optional VIEW(unary_blk) -> CONT(unary_run)] -> RESHAPE(unary_bcast) -> REPEAT(unary_bcast) -> ADD
    const ggml_tensor * u_src = nullptr;
    if (i + k + 8 <= cgraph->n_nodes && n[k]->op == GGML_OP_VIEW && n[k + 1]->op == GGML_OP_CONT &&
            n[k + 1]->src[0] == n[k] && n[k + 2]->op == GGML_OP_RESHAPE && n[k + 2]->src[0] == n[k + 1]) {
        u_src    = n[k];
        ops[k++] = GGML_OP_VIEW;
        ops[k++] = GGML_OP_CONT;
    }
    const ggml_tensor * u_rsh = n[k + 0];
    const ggml_tensor * u_rep = n[k + 1];
    const ggml_tensor * s_add = n[k + 2];
    if (u_rsh->op != GGML_OP_RESHAPE || u_rep->op != GGML_OP_REPEAT || s_add->op != GGML_OP_ADD ||
            u_rep->src[0] != u_rsh ||
            !((s_add->src[0] == score && s_add->src[1] == u_rep) || (s_add->src[1] == score && s_add->src[0] == u_rep)) ||
            u_rsh->type != GGML_TYPE_F32 || !ggml_is_contiguous(u_rsh) ||
            u_rsh->ne[0] != top_k || u_rsh->ne[1] != 1 || u_rsh->ne[2] != n_pos || u_rsh->ne[3] != n_blocks) {
        return 0;
    }
    if (u_src == nullptr) {
        u_src = u_rsh;
    } else if (u_src->type != GGML_TYPE_F32 || u_src->nb[0] != sizeof(float) ||
            u_src->ne[0] != top_k || u_src->ne[1] != n_pos || u_src->ne[2] != n_blocks || u_src->ne[3] != 1) {
        return 0;
    }
    ops[k++] = GGML_OP_RESHAPE;
    ops[k++] = GGML_OP_REPEAT;
    ops[k++] = GGML_OP_ADD;
    score    = s_add;

    float softcap = 0.0f;
    if (i + k + 3 < cgraph->n_nodes &&
            n[k]->op == GGML_OP_SCALE && n[k + 1]->op == GGML_OP_UNARY && n[k + 2]->op == GGML_OP_SCALE &&
            ggml_get_unary_op(n[k + 1]) == GGML_UNARY_OP_TANH &&
            n[k]->src[0] == score && n[k + 1]->src[0] == n[k] && n[k + 2]->src[0] == n[k + 1] &&
            ggml_get_op_params_f32(n[k], 1) == 0.0f && ggml_get_op_params_f32(n[k + 2], 1) == 0.0f) {
        const float inv_cap = ggml_get_op_params_f32(n[k], 0);
        const float cap     = ggml_get_op_params_f32(n[k + 2], 0);
        if (cap > 0.0f && fabsf(inv_cap * cap - 1.0f) < 1e-5f) {
            softcap  = cap;
            score    = n[k + 2];
            ops[k++] = GGML_OP_SCALE;
            ops[k++] = GGML_OP_UNARY;
            ops[k++] = GGML_OP_SCALE;
        }
    }

    // [optional inline CAST(cand_run, F32)] -> RESHAPE(score) -> CONCAT(cand_f32, reshape, dim=0) -> PAD(dim=0)
    const ggml_tensor * c_inline = nullptr;
    if (i + k + 4 <= cgraph->n_nodes && k + 4 <= 24 && n[k]->op == GGML_OP_CPY) {
        c_inline = n[k];
        ops[k++] = GGML_OP_CPY;
    }
    if (i + k + 3 > cgraph->n_nodes || k + 3 > 24) {
        return 0;
    }
    const ggml_tensor * s_rsh = n[k + 0];
    const ggml_tensor * r_cat = n[k + 1];
    ggml_tensor *       r_pad = n[k + 2];
    if (s_rsh->op != GGML_OP_RESHAPE || s_rsh->src[0] != score || s_rsh->ne[0] != top_k * top_k ||
            r_cat->op != GGML_OP_CONCAT || r_cat->src[1] != s_rsh || ggml_get_op_params_i32(r_cat, 0) != 0 ||
            r_pad->op != GGML_OP_PAD || r_pad->src[0] != r_cat || r_pad->type != GGML_TYPE_F32 || !ggml_is_contiguous(r_pad) ||
            ggml_get_op_params_i32(r_pad, 0) != 0 || ggml_get_op_params_i32(r_pad, 2) != 0 ||
            ggml_get_op_params_i32(r_pad, 3) != 0 || ggml_get_op_params_i32(r_pad, 4) != 0 ||
            ggml_get_op_params_i32(r_pad, 5) != 0 || ggml_get_op_params_i32(r_pad, 6) != 0 ||
            ggml_get_op_params_i32(r_pad, 7) != 0 || ggml_get_op_params_i32(r_pad, 8) != 0) {
        return 0;
    }
    const ggml_tensor * c_cast = r_cat->src[0];
    if (c_inline != nullptr && c_cast != c_inline) {
        return 0;
    }
    const float *   cand_f32_ptr = nullptr;
    const int32_t * cand_i32_ptr = nullptr;
    const ggml_tensor * cand_chk = nullptr;
    if (c_inline != nullptr) {
        if (c_cast->type != GGML_TYPE_F32 || !c_cast->src[0] || c_cast->src[0]->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(c_cast->src[0]) || c_cast->src[0]->ne[0] != top_k ||
                c_cast->src[0]->ne[1] != n_pos || c_cast->src[0]->ne[2] != n_blocks || c_cast->src[0]->ne[3] != 1) {
            return 0;
        }
        cand_i32_ptr = (const int32_t *) c_cast->src[0]->data;
        cand_chk     = c_cast->src[0];
    } else {
        if (!c_cast || c_cast->type != GGML_TYPE_F32 || !ggml_is_contiguous(c_cast) ||
                c_cast->ne[0] != top_k || c_cast->ne[1] != n_pos || c_cast->ne[2] != n_blocks || c_cast->ne[3] != 1) {
            return 0;
        }
        cand_f32_ptr = (const float *) c_cast->data;
        cand_chk     = c_cast;
    }
    const int64_t row_used = top_k + top_k * top_k;
    const int64_t n_embd   = r_pad->ne[0];
    if (n_embd < row_used || r_pad->ne[1] != n_pos || r_pad->ne[2] != n_blocks || r_pad->ne[3] != 1) {
        return 0;
    }
    ops[k++] = GGML_OP_RESHAPE;
    ops[k++] = GGML_OP_CONCAT;
    ops[k++] = GGML_OP_PAD;

    if (!fn_pattern_closed(cgraph, i, ops, k)) {
        return 0;
    }
    for (const ggml_tensor * src : { succ, pred, gate_bcast, u_src, cand_chk }) {
        const ggml_tensor * sr = src;
        while (sr->view_src != nullptr) {
            sr = sr->view_src;
        }
        if (fn_overlap(r_pad, sr)) {
            return 0;
        }
    }

    const int64_t u_s1 = (u_src == u_rsh) ? top_k : (int64_t) (u_src->nb[1] / sizeof(float));
    const int64_t u_s2 = (u_src == u_rsh) ? (top_k * n_pos) : (int64_t) (u_src->nb[2] / sizeof(float));
    const int     n_slices = (int) (n_pos * n_blocks);
    const dim3    grid((unsigned int) n_slices, (unsigned int) top_k, 1);
    const dim3    block(WARP_SIZE, 4, 1);
    const size_t  smem = (size_t) rank * sizeof(float);
    fn_dflash2_selector_score_kernel<<<grid, block, smem, ctx.stream()>>>(
        (const float *) succ->data,
        (const float *) pred->data,
        (const float *) gate_bcast->data,
        (const float *) u_src->data,
        u_s1, u_s2, (int) n_pos,
        cand_f32_ptr, cand_i32_ptr,
        (float *) r_pad->data,
        (int) rank, (int) top_k, (int) n_pred, (int) n_embd,
        edge_scale, softcap);
    CUDA_CHECK(cudaGetLastError());
    return k - 1;
}

#endif // FN_STANDALONE
