#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "pad.cuh"

#include <cstdlib>
#include <mutex>
#include <stdint.h>
#include <type_traits>

static bool ggml_cuda_pad_vec4_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_PAD_VEC4");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

template <typename T>
static __device__ __forceinline__ T pad_zero();

template <>
__device__ __forceinline__ float pad_zero<float>() {
    return 0.0f;
}

template <>
__device__ __forceinline__ uint4 pad_zero<uint4>() {
    return make_uint4(0u, 0u, 0u, 0u);
}

// Fast flat coalesced uint4 kernel for contiguous non-circular pad on dim 2 and/or dim 3
// (e.g. NemoChonk q: [128, h, 1, T] -> [128, h, 3, T]).
static __global__ void __launch_bounds__(CUDA_PAD_BLOCK_SIZE)
pad_f32_plane_u4(const uint4 * __restrict__ src,
                 uint4 * __restrict__       dst,
                 uint32_t                   total_u4,
                 uint3                      plane_u4_fd,
                 uint3                      ne2_fd,
                 int64_t                    plane_u4,
                 int64_t                    ne02,
                 int                        lp2,
                 int                        i2_hi,
                 int                        lp3,
                 int                        i3_hi) {
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_u4;
         idx += blockDim.x * gridDim.x) {
        const uint2 dm_p = fast_div_modulo(idx, plane_u4_fd);
        const uint2 dm_2 = fast_div_modulo(dm_p.x, ne2_fd);
        const int   i3   = (int) dm_2.x;
        const int   i2   = (int) dm_2.y;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (i2 >= lp2 && i2 < i2_hi && i3 >= lp3 && i3 < i3_hi) {
            const int64_t src_idx = ((int64_t) (i3 - lp3) * ne02 + (int64_t) (i2 - lp2)) * plane_u4 + (int64_t) dm_p.y;
            v = src[src_idx];
        }
        dst[idx] = v;
    }
}

// General flat coalesced kernel for contiguous non-circular pad (uint4 when aligned, float otherwise,
// covering NemoChonk g: [h, 1, T, 1] -> [h, 3, T, 1] for both even and odd h/4).
template <typename T>
static __global__ void __launch_bounds__(CUDA_PAD_BLOCK_SIZE)
pad_f32_cont_flat(const T * __restrict__ src,
                  T * __restrict__       dst,
                  uint32_t               total,
                  uint3                  ne0_fd,
                  uint3                  ne1_fd,
                  uint3                  ne2_fd,
                  int64_t                ne00,
                  int64_t                ne01,
                  int64_t                ne02,
                  int                    lp0,
                  int                    i0_hi,
                  int                    lp1,
                  int                    i1_hi,
                  int                    lp2,
                  int                    i2_hi,
                  int                    lp3,
                  int                    i3_hi) {
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += blockDim.x * gridDim.x) {
        const uint2 dm0 = fast_div_modulo(idx,   ne0_fd);
        const uint2 dm1 = fast_div_modulo(dm0.x, ne1_fd);
        const uint2 dm2 = fast_div_modulo(dm1.x, ne2_fd);
        const int   i0  = (int) dm0.y;
        const int   i1  = (int) dm1.y;
        const int   i2  = (int) dm2.y;
        const int   i3  = (int) dm2.x;
        T v = pad_zero<T>();
        if (i0 >= lp0 && i0 < i0_hi && i1 >= lp1 && i1 < i1_hi &&
            i2 >= lp2 && i2 < i2_hi && i3 >= lp3 && i3 < i3_hi) {
            const int64_t src_idx =
                (((int64_t) (i3 - lp3) * ne02 + (int64_t) (i2 - lp2)) * ne01 + (int64_t) (i1 - lp1)) * ne00 +
                (int64_t) (i0 - lp0);
            v = src[src_idx];
        }
        dst[idx] = v;
    }
}

__device__ __forceinline__ int64_t wrap_around(int64_t coord, int64_t size) {
    return ((coord % size) + size) % size;
}

static __global__ void pad_f32(const float * src, size_t s00, size_t s01, size_t s02, size_t s03, float * dst,
                               const int lp0, const int rp0, const int lp1, const int rp1,
                               const int lp2, const int rp2, const int lp3, const int rp3,
                               const int ne0, const int ne1, const int ne2, const int ne3,
                               const bool circular) {
    // blockIdx.z: i3*ne2+i2
    // blockIdx.y: i1
    // blockIDx.x: i0 / CUDA_PAD_BLOCK_SIZE
    // gridDim.y and gridDim.z are capped at 65535, blocks stride over larger ne1 and ne2*ne3
    int i0 = threadIdx.x + blockIdx.x * blockDim.x;
    if (i0 >= ne0) {
        return;
    }

    const int64_t ne23 = (int64_t) ne2 * ne3;
    for (int i1 = blockIdx.y; i1 < ne1; i1 += gridDim.y) {
        for (int64_t i23 = blockIdx.z; i23 < ne23; i23 += gridDim.z) {
            const int64_t i2 = i23 % ne2;
            const int64_t i3 = i23 / ne2;

            const int64_t dst_idx = ((i3 * ne2 + i2) * ne1 + i1) * ne0 + i0;

            if (!circular) {
                if ((i0 >= lp0 && i0 < ne0 - rp0) && (i1 >= lp1 && i1 < ne1 - rp1) && (i2 >= lp2 && i2 < ne2 - rp2) &&
                    (i3 >= lp3 && i3 < ne3 - rp3)) {
                    const int64_t i00  = i0 - lp0;
                    const int64_t i01  = i1 - lp1;
                    const int64_t i02  = i2 - lp2;
                    const int64_t i03  = i3 - lp3;

                    const int64_t src_idx = i03 * s03 + i02 * s02 + i01 * s01 + i00 * s00;

                    dst[dst_idx] = src[src_idx];
                } else {
                    dst[dst_idx] = 0.0f;
                }
            }
            // circular means on a torus, so x and y wrap around
            else {
                const int64_t ne00 = ne0 - lp0 - rp0;
                const int64_t ne01 = ne1 - lp1 - rp1;
                const int64_t ne02 = ne2 - lp2 - rp2;
                const int64_t ne03 = ne3 - lp3 - rp3;

                const int64_t i00 = wrap_around(i0 - lp0, ne00);
                const int64_t i01 = wrap_around(i1 - lp1, ne01);
                const int64_t i02 = wrap_around(i2 - lp2, ne02);
                const int64_t i03 = wrap_around(i3 - lp3, ne03);

                const int64_t src_idx = i03 * s03 + i02 * s02 + i01 * s01 + i00 * s00;

                dst[dst_idx] = src[src_idx];
            }
        }
    }
}


static void pad_f32_cuda(const float * src, size_t s00, size_t s01, size_t s02, size_t s03, float * dst,
    const int lp0, const int rp0, const int lp1, const int rp1,
    const int lp2, const int rp2, const int lp3, const int rp3,
    const int ne0, const int ne1, const int ne2, const int ne3,
    const bool circular, const bool dst_contig, cudaStream_t stream) {
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
        return;
    }

    if (ggml_cuda_pad_vec4_enabled() && !circular && dst_contig &&
        lp0 >= 0 && rp0 >= 0 && lp1 >= 0 && rp1 >= 0 &&
        lp2 >= 0 && rp2 >= 0 && lp3 >= 0 && rp3 >= 0) {
        const int64_t ne00 = (int64_t) ne0 - lp0 - rp0;
        const int64_t ne01 = (int64_t) ne1 - lp1 - rp1;
        const int64_t ne02 = (int64_t) ne2 - lp2 - rp2;
        const int64_t ne03 = (int64_t) ne3 - lp3 - rp3;
        const bool src_contig = ne00 > 0 && ne01 > 0 && ne02 > 0 && ne03 > 0 &&
            s00 == 1 &&
            (ne01 == 1 || s01 == (size_t) ne00) &&
            (ne02 == 1 || s02 == (size_t) ne00 * ne01) &&
            (ne03 == 1 || s03 == (size_t) ne00 * ne01 * ne02);

        if (src_contig) {
            const bool ptr_aligned =
                ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & static_cast<uintptr_t>(15)) == 0;
            const int64_t total_f32 = (int64_t) ne0 * ne1 * ne2 * ne3;

            if (ptr_aligned && lp0 == 0 && rp0 == 0 && lp1 == 0 && rp1 == 0 &&
                (((int64_t) ne0 * ne1) % 4 == 0) && (total_f32 / 4 <= INT32_MAX)) {
                const int64_t  plane_u4 = ((int64_t) ne0 * ne1) / 4;
                const uint32_t total_u4 = (uint32_t) (total_f32 / 4);
                const uint3    plane_fd = init_fastdiv_values((uint64_t) plane_u4);
                const uint3    ne2_fd   = init_fastdiv_values((uint64_t) ne2);
                const uint32_t blocks   = (uint32_t) std::min<int64_t>(
                    ((int64_t) total_u4 + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE, 65535);
                pad_f32_plane_u4<<<blocks, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst),
                    total_u4, plane_fd, ne2_fd, plane_u4, ne02,
                    lp2, ne2 - rp2, lp3, ne3 - rp3);
                return;
            }

            if (ptr_aligned && ne0 % 4 == 0 && lp0 % 4 == 0 && rp0 % 4 == 0 && (total_f32 / 4 <= INT32_MAX)) {
                const int      ne0_u4   = ne0 / 4;
                const int      lp0_u4   = lp0 / 4;
                const int      rp0_u4   = rp0 / 4;
                const uint32_t total_u4 = (uint32_t) (total_f32 / 4);
                const uint3    ne0_fd   = init_fastdiv_values((uint64_t) ne0_u4);
                const uint3    ne1_fd   = init_fastdiv_values((uint64_t) ne1);
                const uint3    ne2_fd   = init_fastdiv_values((uint64_t) ne2);
                const uint32_t blocks   = (uint32_t) std::min<int64_t>(
                    ((int64_t) total_u4 + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE, 65535);
                pad_f32_cont_flat<uint4><<<blocks, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst),
                    total_u4, ne0_fd, ne1_fd, ne2_fd, ne00 / 4, ne01, ne02,
                    lp0_u4, ne0_u4 - rp0_u4, lp1, ne1 - rp1, lp2, ne2 - rp2, lp3, ne3 - rp3);
                return;
            }

            if (total_f32 <= INT32_MAX) {
                const uint32_t total  = (uint32_t) total_f32;
                const uint3    ne0_fd = init_fastdiv_values((uint64_t) ne0);
                const uint3    ne1_fd = init_fastdiv_values((uint64_t) ne1);
                const uint3    ne2_fd = init_fastdiv_values((uint64_t) ne2);
                const uint32_t blocks = (uint32_t) std::min<int64_t>(
                    ((int64_t) total + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE, 65535);
                pad_f32_cont_flat<float><<<blocks, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(
                    src, dst, total, ne0_fd, ne1_fd, ne2_fd, ne00, ne01, ne02,
                    lp0, ne0 - rp0, lp1, ne1 - rp1, lp2, ne2 - rp2, lp3, ne3 - rp3);
                return;
            }
        }
    }

    int  num_blocks = (ne0 + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE;
    dim3 gridDim(num_blocks, std::min(ne1, 65535), (unsigned int) std::min<int64_t>((int64_t) ne2 * ne3, 65535));
    pad_f32<<<gridDim, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(src, s00, s01, s02, s03, dst,
                                                         lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3,
                                                         ne0, ne1, ne2, ne3, circular);
}

void ggml_cuda_op_pad(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) dst->data;
    cudaStream_t        stream = ctx.stream();

    GGML_TENSOR_UNARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int32_t lp0      = ((const int32_t *) (dst->op_params))[0];
    const int32_t rp0      = ((const int32_t *) (dst->op_params))[1];
    const int32_t lp1      = ((const int32_t *) (dst->op_params))[2];
    const int32_t rp1      = ((const int32_t *) (dst->op_params))[3];
    const int32_t lp2      = ((const int32_t *) (dst->op_params))[4];
    const int32_t rp2      = ((const int32_t *) (dst->op_params))[5];
    const int32_t lp3      = ((const int32_t *) (dst->op_params))[6];
    const int32_t rp3      = ((const int32_t *) (dst->op_params))[7];
    const int32_t circular = ((const int32_t *) (dst->op_params))[8];

    const size_t s00 = nb00 / ggml_type_size(src0->type);
    const size_t s01 = nb01 / ggml_type_size(src0->type);
    const size_t s02 = nb02 / ggml_type_size(src0->type);
    const size_t s03 = nb03 / ggml_type_size(src0->type);

    pad_f32_cuda(src0_d, s00, s01, s02, s03, dst_d,
                 lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3,
                 dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                 (bool) circular, ggml_is_contiguous(dst), stream);
}

struct causal_mask_hint_state {
    const void * host_ptr  = nullptr;
    size_t       nbytes    = 0;
    int64_t      n_kv      = 0;
    int64_t      n_tps     = 0;
    int32_t      pos0      = 0;
    int32_t      n_kv_used = 0;
    bool         valid     = false;
};

static std::mutex             g_causal_mask_hint_mutex;
static causal_mask_hint_state g_causal_mask_hint;

void ggml_cuda_set_causal_mask_hint(
        const void * host_ptr,
        size_t       nbytes,
        int64_t      n_kv,
        int64_t      n_tps,
        int32_t      pos0,
        int32_t      n_kv_used) {
    std::lock_guard<std::mutex> lock(g_causal_mask_hint_mutex);
    if (host_ptr == nullptr || nbytes == 0 || n_kv <= 0 || n_tps <= 0 || pos0 < 0 || n_kv_used < 0 ||
            n_kv_used > n_kv ||
            (size_t) n_kv > SIZE_MAX / sizeof(uint16_t) ||
            (size_t) n_tps > (SIZE_MAX / sizeof(uint16_t)) / (size_t) n_kv ||
            nbytes != (size_t) n_kv * (size_t) n_tps * sizeof(uint16_t)) {
        g_causal_mask_hint = {};
        return;
    }
    g_causal_mask_hint.host_ptr  = host_ptr;
    g_causal_mask_hint.nbytes    = nbytes;
    g_causal_mask_hint.n_kv      = n_kv;
    g_causal_mask_hint.n_tps     = n_tps;
    g_causal_mask_hint.pos0      = pos0;
    g_causal_mask_hint.n_kv_used = n_kv_used;
    g_causal_mask_hint.valid     = true;
}

void ggml_cuda_clear_causal_mask_hint() {
    std::lock_guard<std::mutex> lock(g_causal_mask_hint_mutex);
    g_causal_mask_hint = {};
}

// Writes FP16 causal mask: 0x0000 (+0.0f) for col < min(n_kv_used, pos0 + row + 1),
// 0xFC00 (-INFINITY) otherwise. Exact bit match with CPU llama_cast<ggml_fp16_t>.
static __global__ void __launch_bounds__(CUDA_PAD_BLOCK_SIZE)
fill_causal_mask_f16_u4(
        uint4 * __restrict__ dst,
        uint32_t             u4_offset,
        uint32_t             n_u4,
        uint3                n_kv_u4_fd,
        int32_t              pos0,
        int32_t              n_kv_used) {
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4 ninf_u4 = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
    const int64_t kv_lim = (int64_t) n_kv_used;
    const int64_t p0     = (int64_t) pos0;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_u4;
         idx += blockDim.x * gridDim.x) {
        const uint2   dm     = fast_div_modulo(u4_offset + idx, n_kv_u4_fd);
        const int64_t row    = (int64_t) dm.x;
        const int64_t col0   = (int64_t) dm.y * 8;
        const int64_t n_keep = kv_lim < (p0 + row + 1) ? kv_lim : (p0 + row + 1);
        uint4 v;
        if (col0 + 8 <= n_keep) {
            v = zero_u4;
        } else if (col0 >= n_keep) {
            v = ninf_u4;
        } else {
            const int64_t  keep_in = n_keep - col0;
            const uint32_t w0 = ((0 < keep_in) ? 0x0000u : 0xFC00u) | (((1 < keep_in) ? 0x0000u : 0xFC00u) << 16);
            const uint32_t w1 = ((2 < keep_in) ? 0x0000u : 0xFC00u) | (((3 < keep_in) ? 0x0000u : 0xFC00u) << 16);
            const uint32_t w2 = ((4 < keep_in) ? 0x0000u : 0xFC00u) | (((5 < keep_in) ? 0x0000u : 0xFC00u) << 16);
            const uint32_t w3 = ((6 < keep_in) ? 0x0000u : 0xFC00u) | (((7 < keep_in) ? 0x0000u : 0xFC00u) << 16);
            v = make_uint4(w0, w1, w2, w3);
        }
        dst[idx] = v;
    }
}

static __global__ void __launch_bounds__(CUDA_PAD_BLOCK_SIZE)
fill_causal_mask_f16_scalar(
        uint16_t * __restrict__ dst,
        int64_t                 elem_offset,
        int64_t                 n_elem,
        int64_t                 n_kv,
        int32_t                 pos0,
        int32_t                 n_kv_used) {
    const int64_t kv_lim = (int64_t) n_kv_used;
    const int64_t p0     = (int64_t) pos0;
    const int64_t stride = (int64_t) blockDim.x * (int64_t) gridDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
         idx < n_elem;
         idx += stride) {
        const int64_t gidx   = elem_offset + idx;
        const int64_t row    = gidx / n_kv;
        const int64_t col    = gidx - row * n_kv;
        const int64_t n_keep = kv_lim < (p0 + row + 1) ? kv_lim : (p0 + row + 1);
        dst[idx] = (col < n_keep) ? (uint16_t) 0x0000u : (uint16_t) 0xFC00u;
    }
}

bool ggml_cuda_try_fill_causal_mask_f16(
        int          device,
        void *       dst_dev,
        const void * host_ptr,
        size_t       offset,
        size_t       size,
        cudaStream_t stream) {
    if (host_ptr == nullptr || dst_dev == nullptr) {
        return false;
    }
    causal_mask_hint_state h;
    {
        std::lock_guard<std::mutex> lock(g_causal_mask_hint_mutex);
        h = g_causal_mask_hint;
    }
    if (!h.valid || h.host_ptr == nullptr) {
        return false;
    }
    const uintptr_t h_base = reinterpret_cast<uintptr_t>(h.host_ptr);
    const uintptr_t p_addr = reinterpret_cast<uintptr_t>(host_ptr);
    if (p_addr < h_base || p_addr - h_base > h.nbytes) {
        return false;
    }
    const size_t src_off = (size_t) (p_addr - h_base);
    if (offset > h.nbytes - src_off || size > h.nbytes - src_off - offset) {
        return false;
    }
    const size_t mask_off = src_off + offset;
    if ((mask_off & 1u) != 0 || (size & 1u) != 0) {
        return false;
    }
    // Do NOT clear g_causal_mask_hint here: meta backends invoke this for each
    // sub-device (e.g. dev0 and dev1) with the same host_ptr, and views pass sub-ranges.
    if (size == 0) {
        return true;
    }

    ggml_cuda_set_device(device);
    char * dst_bytes = (char *) dst_dev + offset;
    if (((reinterpret_cast<uintptr_t>(dst_bytes) & 15u) == 0) &&
            (mask_off & 15u) == 0 && (size & 15u) == 0 &&
            (h.n_kv & 7) == 0 && h.n_kv > 0 &&
            ((mask_off + size) / 16u) <= (size_t) INT32_MAX) {
        const uint32_t u4_offset  = (uint32_t) (mask_off / 16u);
        const uint32_t n_u4       = (uint32_t) (size / 16u);
        const uint32_t blocks     = (uint32_t) std::min<uint64_t>(
            ((uint64_t) n_u4 + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE, 65535u);
        const uint3    n_kv_u4_fd = init_fastdiv_values((uint64_t) (h.n_kv / 8));
        fill_causal_mask_f16_u4<<<blocks, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<uint4 *>(dst_bytes), u4_offset, n_u4, n_kv_u4_fd, h.pos0, h.n_kv_used);
        return true;
    }

    const int64_t  elem_offset = (int64_t) (mask_off / sizeof(uint16_t));
    const int64_t  n_elem      = (int64_t) (size / sizeof(uint16_t));
    const uint32_t blocks      = (uint32_t) std::min<int64_t>(
        (n_elem + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE, 65535);
    fill_causal_mask_f16_scalar<<<blocks, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<uint16_t *>(dst_bytes), elem_offset, n_elem, h.n_kv, h.pos0, h.n_kv_used);
    return true;
}
