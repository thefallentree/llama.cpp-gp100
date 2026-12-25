#include "k3-ibverbs.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef GGML_CUDA_USE_K3_IBVERBS

namespace {

static constexpr size_t K3_SMALL_SLOTS          = 8;
static constexpr size_t K3_SMALL_SLOT_MAX_BYTES = 524288;
static constexpr size_t K3_SMALL_GF_OFF         = 0;
static constexpr size_t K3_SMALL_WB_OFF         = 4;
static constexpr size_t K3_SMALL_F16_OFF        = 8;
static constexpr size_t K3_SMALL_NE_OFF         = 12;
static constexpr size_t K3_SMALL_GF1_OFF        = 64;
static constexpr size_t K3_SMALL_CF_OFF         = 128;
static constexpr size_t K3_SMALL_TX_OFF         = 192;
static constexpr size_t K3_SMALL_TX1_OFF        = 192 + K3_SMALL_SLOT_MAX_BYTES;
static constexpr size_t K3_SMALL_SUM_OFF        = 192 + 2 * K3_SMALL_SLOT_MAX_BYTES;
static constexpr size_t K3_SMALL_SLOT_STRIDE    = 192 + 3 * K3_SMALL_SLOT_MAX_BYTES;
static constexpr uint32_t K3_SLOT_FLAG_DIRECT2  = 2u;

static constexpr long long K3_SPIN_TIMEOUT_CYCLES = 13000000000LL; // ~10s at 1.328 GHz

enum k3_wire_mode : int {
    K3_MODE_F16        = 0, // tensor F16, wire F16
    K3_MODE_F32_TO_F16 = 1, // tensor F32, wire F16
    K3_MODE_F32        = 2, // tensor F32, wire F32
};

__device__ __forceinline__ uint32_t ld_cv_u32(volatile const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t * p) {
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float ld_cv_f32(const float * p) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ld_cv_f4(const float4 * p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static uint32_t k3_spin_cycles() {
    static const uint32_t val = []() -> uint32_t {
        const char * s = getenv("GGML_CUDA_K3_SPIN_CYCLES");
        if (!s || s[0] == '\0') {
            return 16u;
        }
        const int v = atoi(s);
        return v > 0 ? (uint32_t)v : 0u;
    }();
    return val;
}

__device__ __forceinline__ void k3_spin_pause(uint32_t spin_cycles) {
    const long long p0 = clock64();
    while (clock64() - p0 < (long long)spin_cycles) {}
}

__device__ __forceinline__ uint32_t add_h2_bits(uint32_t ua, uint32_t ub) {
    half2 ha, hb;
    memcpy(&ha, &ua, sizeof(ha));
    memcpy(&hb, &ub, sizeof(hb));
    const float2 fa = __half22float2(ha);
    const float2 fb = __half22float2(hb);
    const half2  s  = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
    uint32_t out;
    memcpy(&out, &s, sizeof(out));
    return out;
}

__device__ __forceinline__ uint4 add_u4_fp16(uint4 a, uint4 b) {
    return make_uint4(
        add_h2_bits(a.x, b.x),
        add_h2_bits(a.y, b.y),
        add_h2_bits(a.z, b.z),
        add_h2_bits(a.w, b.w));
}

__device__ __forceinline__ uint16_t add_h1_bits(uint16_t ua, uint16_t ub) {
    half ha, hb;
    memcpy(&ha, &ua, sizeof(ha));
    memcpy(&hb, &ub, sizeof(hb));
    const half s = __float2half_rn(__half2float(ha) + __half2float(hb));
    uint16_t out;
    memcpy(&out, &s, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t pack_f32_pair_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

__device__ __forceinline__ float4 unpack_h4_f4(uint32_t lo, uint32_t hi) {
    half2 h0, h1;
    memcpy(&h0, &lo, sizeof(h0));
    memcpy(&h1, &hi, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void k3_wait_peer_ready(volatile const uint32_t * d0_peer_ready_dev, uint32_t seq, uint32_t spin_cycles) {
    const long long t0 = clock64();
    if (spin_cycles == 0u) {
        while ((int32_t)(ld_cv_u32(d0_peer_ready_dev) - seq) < 0) {
            if (clock64() - t0 > K3_SPIN_TIMEOUT_CYCLES) {
                break;
            }
        }
    } else {
        while ((int32_t)(ld_cv_u32(d0_peer_ready_dev) - seq) < 0) {
            if (clock64() - t0 > K3_SPIN_TIMEOUT_CYCLES) {
                break;
            }
            k3_spin_pause(spin_cycles);
        }
    }
}

__device__ __forceinline__ void k3_wait_cpu_done(volatile const uint32_t * cf, uint32_t seq, uint32_t spin_cycles) {
    const long long t0 = clock64();
    if (spin_cycles == 0u) {
        while (ld_cv_u32(cf) != seq) {
            if (clock64() - t0 > K3_SPIN_TIMEOUT_CYCLES) {
                break;
            }
        }
    } else {
        while (ld_cv_u32(cf) != seq) {
            if (clock64() - t0 > K3_SPIN_TIMEOUT_CYCLES) {
                break;
            }
            k3_spin_pause(spin_cycles);
        }
    }
}

__device__ __forceinline__ bool k3_wait_u32_eq(volatile const uint32_t * p, uint32_t seq, uint32_t spin_cycles) {
    const long long t0 = clock64();
    if (spin_cycles == 0u) {
        while (ld_cv_u32(p) != seq) {
            if (clock64() - t0 > K3_SPIN_TIMEOUT_CYCLES) {
                return false;
            }
        }
    } else {
        while (ld_cv_u32(p) != seq) {
            if (clock64() - t0 > K3_SPIN_TIMEOUT_CYCLES) {
                return false;
            }
            k3_spin_pause(spin_cycles);
        }
    }
    return true;
}

__device__ __forceinline__ uint32_t add_f32_pair_to_h2_bits(float a0, float a1, uint32_t hb_bits) {
    // Match direct2 rounding bit-identically: round local f32->f16, widen both to f32, sum, round to f16.
    return add_h2_bits(pack_f32_pair_h2(a0, a1), hb_bits);
}

template <int MODE>
__device__ __forceinline__ void k3_tx_copy(
        const void * d0_in,
        const void * d1_in,
        uint8_t * tx,
        uint32_t n_elem,
        bool aligned16,
        int idx,
        int stride) {
    if constexpr (MODE == K3_MODE_F16) {
        if (aligned16) {
            const uint4 * a0 = (const uint4 *)d0_in;
            const uint4 * a1 = (const uint4 *)d1_in;
            uint4 * dst      = (uint4 *)tx;
            const int n_vec  = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                dst[i] = add_u4_fp16(a0[i], ld_cv_u4(a1 + i));
            }
            const int tail0 = n_vec << 3;
            const uint16_t * s0 = (const uint16_t *)d0_in;
            const uint16_t * s1 = (const uint16_t *)d1_in;
            uint16_t * sd       = (uint16_t *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                sd[i] = add_h1_bits(s0[i], ld_cv_u16(s1 + i));
            }
        } else {
            const uint16_t * s0 = (const uint16_t *)d0_in;
            const uint16_t * s1 = (const uint16_t *)d1_in;
            uint16_t * sd       = (uint16_t *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                sd[i] = add_h1_bits(s0[i], ld_cv_u16(s1 + i));
            }
        }
    } else if constexpr (MODE == K3_MODE_F32_TO_F16) {
        if (aligned16) {
            const float4 * a0 = (const float4 *)d0_in;
            const float4 * a1 = (const float4 *)d1_in;
            uint4 * dst       = (uint4 *)tx;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                const float4 x0 = a0[2 * i + 0];
                const float4 x1 = a0[2 * i + 1];
                const uint4  r0 = ld_cv_u4((const uint4 *)(a1 + 2 * i + 0));
                const uint4  r1 = ld_cv_u4((const uint4 *)(a1 + 2 * i + 1));
                float4 y0, y1;
                memcpy(&y0, &r0, sizeof(y0));
                memcpy(&y1, &r1, sizeof(y1));
                dst[i] = make_uint4(
                    pack_f32_pair_h2(x0.x + y0.x, x0.y + y0.y),
                    pack_f32_pair_h2(x0.z + y0.z, x0.w + y0.w),
                    pack_f32_pair_h2(x1.x + y1.x, x1.y + y1.y),
                    pack_f32_pair_h2(x1.z + y1.z, x1.w + y1.w));
            }
            const int tail0 = n_vec << 3;
            const float * s0 = (const float *)d0_in;
            const float * s1 = (const float *)d1_in;
            uint16_t * sd    = (uint16_t *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const half h = __float2half_rn(s0[i] + ld_cv_f32(s1 + i));
                uint16_t u;
                memcpy(&u, &h, sizeof(u));
                sd[i] = u;
            }
        } else {
            const float * s0 = (const float *)d0_in;
            const float * s1 = (const float *)d1_in;
            uint16_t * sd    = (uint16_t *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const half h = __float2half_rn(s0[i] + ld_cv_f32(s1 + i));
                uint16_t u;
                memcpy(&u, &h, sizeof(u));
                sd[i] = u;
            }
        }
    } else { // K3_MODE_F32
        if (aligned16) {
            const float4 * a0 = (const float4 *)d0_in;
            const float4 * a1 = (const float4 *)d1_in;
            float4 * dst      = (float4 *)tx;
            const int n_vec   = (int)(n_elem >> 2);
            for (int i = idx; i < n_vec; i += stride) {
                const float4 x = a0[i];
                const uint4  r = ld_cv_u4((const uint4 *)(a1 + i));
                float4 y;
                memcpy(&y, &r, sizeof(y));
                dst[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
            }
            const int tail0 = n_vec << 2;
            const float * s0 = (const float *)d0_in;
            const float * s1 = (const float *)d1_in;
            float * sd       = (float *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                sd[i] = s0[i] + ld_cv_f32(s1 + i);
            }
        } else {
            const float * s0 = (const float *)d0_in;
            const float * s1 = (const float *)d1_in;
            float * sd       = (float *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                sd[i] = s0[i] + ld_cv_f32(s1 + i);
            }
        }
    }
}

template <int MODE>
__device__ __forceinline__ void k3_rx_copy(
        const uint8_t * sum,
        void * d0_out,
        void * d1_out,
        uint32_t n_elem,
        bool aligned16,
        int idx,
        int stride) {
    if constexpr (MODE == K3_MODE_F16) {
        if (aligned16) {
            const uint4 * src = (const uint4 *)sum;
            uint4 * o0        = (uint4 *)d0_out;
            uint4 * o1        = (uint4 *)d1_out;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                const uint4 v = ld_cv_u4(src + i);
                o0[i] = v;
                o1[i] = v;
            }
            const int tail0 = n_vec << 3;
            const uint16_t * ss = (const uint16_t *)sum;
            uint16_t * s0       = (uint16_t *)d0_out;
            uint16_t * s1       = (uint16_t *)d1_out;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const uint16_t v = ld_cv_u16(ss + i);
                s0[i] = v;
                s1[i] = v;
            }
        } else {
            const uint16_t * ss = (const uint16_t *)sum;
            uint16_t * s0       = (uint16_t *)d0_out;
            uint16_t * s1       = (uint16_t *)d1_out;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const uint16_t v = ld_cv_u16(ss + i);
                s0[i] = v;
                s1[i] = v;
            }
        }
    } else if constexpr (MODE == K3_MODE_F32_TO_F16) {
        if (aligned16) {
            const uint4 * src = (const uint4 *)sum;
            float4 * o0       = (float4 *)d0_out;
            float4 * o1       = (float4 *)d1_out;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                const uint4 v   = ld_cv_u4(src + i);
                const float4 f0 = unpack_h4_f4(v.x, v.y);
                const float4 f1 = unpack_h4_f4(v.z, v.w);
                o0[2 * i + 0] = f0;
                o0[2 * i + 1] = f1;
                o1[2 * i + 0] = f0;
                o1[2 * i + 1] = f1;
            }
            const int tail0 = n_vec << 3;
            const uint16_t * ss = (const uint16_t *)sum;
            float * s0          = (float *)d0_out;
            float * s1          = (float *)d1_out;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const uint16_t u = ld_cv_u16(ss + i);
                half h;
                memcpy(&h, &u, sizeof(h));
                const float fv = __half2float(h);
                s0[i] = fv;
                s1[i] = fv;
            }
        } else {
            const uint16_t * ss = (const uint16_t *)sum;
            float * s0          = (float *)d0_out;
            float * s1          = (float *)d1_out;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const uint16_t u = ld_cv_u16(ss + i);
                half h;
                memcpy(&h, &u, sizeof(h));
                const float fv = __half2float(h);
                s0[i] = fv;
                s1[i] = fv;
            }
        }
    } else { // K3_MODE_F32
        if (aligned16) {
            const uint4 * src = (const uint4 *)sum;
            uint4 * o0        = (uint4 *)d0_out;
            uint4 * o1        = (uint4 *)d1_out;
            const int n_vec   = (int)(n_elem >> 2);
            for (int i = idx; i < n_vec; i += stride) {
                const uint4 v = ld_cv_u4(src + i);
                o0[i] = v;
                o1[i] = v;
            }
            const int tail0 = n_vec << 2;
            const float * ss = (const float *)sum;
            float * s0       = (float *)d0_out;
            float * s1       = (float *)d1_out;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const float v = ld_cv_f32(ss + i);
                s0[i] = v;
                s1[i] = v;
            }
        } else {
            const float * ss = (const float *)sum;
            float * s0       = (float *)d0_out;
            float * s1       = (float *)d1_out;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const float v = ld_cv_f32(ss + i);
                s0[i] = v;
                s1[i] = v;
            }
        }
    }
}

template <int MODE>
__device__ __forceinline__ void k3_tx_copy_single(
        const void * in,
        uint8_t * tx,
        uint32_t n_elem,
        bool aligned16,
        int idx,
        int stride) {
    if constexpr (MODE == K3_MODE_F16) {
        if (aligned16) {
            const uint4 * a0 = (const uint4 *)in;
            uint4 * dst      = (uint4 *)tx;
            const int n_vec  = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                dst[i] = a0[i];
            }
            const int tail0 = n_vec << 3;
            const uint16_t * s0 = (const uint16_t *)in;
            uint16_t * sd       = (uint16_t *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                sd[i] = s0[i];
            }
        } else {
            const uint16_t * s0 = (const uint16_t *)in;
            uint16_t * sd       = (uint16_t *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                sd[i] = s0[i];
            }
        }
    } else if constexpr (MODE == K3_MODE_F32_TO_F16) {
        if (aligned16) {
            const float4 * a0 = (const float4 *)in;
            uint4 * dst       = (uint4 *)tx;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                const float4 x0 = a0[2 * i + 0];
                const float4 x1 = a0[2 * i + 1];
                dst[i] = make_uint4(
                    pack_f32_pair_h2(x0.x, x0.y),
                    pack_f32_pair_h2(x0.z, x0.w),
                    pack_f32_pair_h2(x1.x, x1.y),
                    pack_f32_pair_h2(x1.z, x1.w));
            }
            const int tail0 = n_vec << 3;
            const float * s0 = (const float *)in;
            uint16_t * sd    = (uint16_t *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const half h = __float2half_rn(s0[i]);
                uint16_t u;
                memcpy(&u, &h, sizeof(u));
                sd[i] = u;
            }
        } else {
            const float * s0 = (const float *)in;
            uint16_t * sd    = (uint16_t *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const half h = __float2half_rn(s0[i]);
                uint16_t u;
                memcpy(&u, &h, sizeof(u));
                sd[i] = u;
            }
        }
    } else { // K3_MODE_F32
        if (aligned16) {
            const float4 * a0 = (const float4 *)in;
            float4 * dst      = (float4 *)tx;
            const int n_vec   = (int)(n_elem >> 2);
            for (int i = idx; i < n_vec; i += stride) {
                dst[i] = a0[i];
            }
            const int tail0 = n_vec << 2;
            const float * s0 = (const float *)in;
            float * sd       = (float *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                sd[i] = s0[i];
            }
        } else {
            const float * s0 = (const float *)in;
            float * sd       = (float *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                sd[i] = s0[i];
            }
        }
    }
}

template <int MODE>
__device__ __forceinline__ void k3_rx_copy_single(
        const uint8_t * sum,
        void * out,
        uint32_t n_elem,
        bool aligned16,
        int idx,
        int stride) {
    if constexpr (MODE == K3_MODE_F16) {
        if (aligned16) {
            const uint4 * src = (const uint4 *)sum;
            uint4 * o0        = (uint4 *)out;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                o0[i] = ld_cv_u4(src + i);
            }
            const int tail0 = n_vec << 3;
            const uint16_t * ss = (const uint16_t *)sum;
            uint16_t * s0       = (uint16_t *)out;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                s0[i] = ld_cv_u16(ss + i);
            }
        } else {
            const uint16_t * ss = (const uint16_t *)sum;
            uint16_t * s0       = (uint16_t *)out;
            for (int i = idx; i < (int)n_elem; i += stride) {
                s0[i] = ld_cv_u16(ss + i);
            }
        }
    } else if constexpr (MODE == K3_MODE_F32_TO_F16) {
        if (aligned16) {
            const uint4 * src = (const uint4 *)sum;
            float4 * o0       = (float4 *)out;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                const uint4 v = ld_cv_u4(src + i);
                o0[2 * i + 0] = unpack_h4_f4(v.x, v.y);
                o0[2 * i + 1] = unpack_h4_f4(v.z, v.w);
            }
            const int tail0 = n_vec << 3;
            const uint16_t * ss = (const uint16_t *)sum;
            float * s0          = (float *)out;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const uint16_t u = ld_cv_u16(ss + i);
                half h;
                memcpy(&h, &u, sizeof(h));
                s0[i] = __half2float(h);
            }
        } else {
            const uint16_t * ss = (const uint16_t *)sum;
            float * s0          = (float *)out;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const uint16_t u = ld_cv_u16(ss + i);
                half h;
                memcpy(&h, &u, sizeof(h));
                s0[i] = __half2float(h);
            }
        }
    } else { // K3_MODE_F32
        if (aligned16) {
            const uint4 * src = (const uint4 *)sum;
            uint4 * o0        = (uint4 *)out;
            const int n_vec   = (int)(n_elem >> 2);
            for (int i = idx; i < n_vec; i += stride) {
                o0[i] = ld_cv_u4(src + i);
            }
            const int tail0 = n_vec << 2;
            const float * ss = (const float *)sum;
            float * s0       = (float *)out;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                s0[i] = ld_cv_f32(ss + i);
            }
        } else {
            const float * ss = (const float *)sum;
            float * s0       = (float *)out;
            for (int i = idx; i < (int)n_elem; i += stride) {
                s0[i] = ld_cv_f32(ss + i);
            }
        }
    }
}

// GPU0 local sum for p2p_push: p2p_src is ALWAYS in wire format (FP16 for F16/F32_TO_F16, FP32 for F32).
template <int MODE>
__device__ __forceinline__ void k3_p2p_tx_sum(
        const void * d0_in,
        const uint8_t * p2p_src,
        uint8_t * tx,
        uint32_t n_elem,
        bool aligned16_in,
        int idx,
        int stride) {
    if constexpr (MODE == K3_MODE_F16) {
        k3_tx_copy<K3_MODE_F16>(d0_in, p2p_src, tx, n_elem, aligned16_in, idx, stride);
    } else if constexpr (MODE == K3_MODE_F32_TO_F16) {
        if (aligned16_in) {
            const float4 * a0 = (const float4 *)d0_in;
            const uint4 *  a1 = (const uint4 *)p2p_src;
            uint4 * dst       = (uint4 *)tx;
            const int n_vec   = (int)(n_elem >> 3);
            for (int i = idx; i < n_vec; i += stride) {
                const float4 x0 = a0[2 * i + 0];
                const float4 x1 = a0[2 * i + 1];
                const uint4  b  = ld_cv_u4(a1 + i);
                dst[i] = make_uint4(
                    add_f32_pair_to_h2_bits(x0.x, x0.y, b.x),
                    add_f32_pair_to_h2_bits(x0.z, x0.w, b.y),
                    add_f32_pair_to_h2_bits(x1.x, x1.y, b.z),
                    add_f32_pair_to_h2_bits(x1.z, x1.w, b.w));
            }
            const int tail0 = n_vec << 3;
            const float * s0    = (const float *)d0_in;
            const uint16_t * s1 = (const uint16_t *)p2p_src;
            uint16_t * sd       = (uint16_t *)tx;
            for (int i = tail0 + idx; i < (int)n_elem; i += stride) {
                const half ha = __float2half_rn(s0[i]);
                uint16_t ua;
                memcpy(&ua, &ha, sizeof(ua));
                sd[i] = add_h1_bits(ua, ld_cv_u16(s1 + i));
            }
        } else {
            const float * s0    = (const float *)d0_in;
            const uint16_t * s1 = (const uint16_t *)p2p_src;
            uint16_t * sd       = (uint16_t *)tx;
            for (int i = idx; i < (int)n_elem; i += stride) {
                const half ha = __float2half_rn(s0[i]);
                uint16_t ua;
                memcpy(&ua, &ha, sizeof(ua));
                sd[i] = add_h1_bits(ua, ld_cv_u16(s1 + i));
            }
        }
    } else { // K3_MODE_F32
        k3_tx_copy<K3_MODE_F32>(d0_in, p2p_src, tx, n_elem, aligned16_in, idx, stride);
    }
}

// P2P_PUSH (CUDA-Graph capture safe):
// GPU1 performs posted PCIe P2P writes (in wire format) to GPU0 VRAM d0_p2p_buf[slot_idx],
// issues __threadfence_system() across all threads before __syncthreads(), then publishes
// d0_p2p_ready[slot_idx] = seq. GPU0 polls local VRAM d0_p2p_ready[slot_idx], sums local src
// with local d0_p2p_buf[slot_idx], writes a single slot.tx with is_d2=0 (CPU skips gf1 and r2),
// and both GPUs wait on slot.cf == seq before reading slot.sum to local dst.
template <int MODE, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) k3_p2p_push_gpu1(
        const void * in,
        void * out,
        uint8_t * __restrict__ d_slots,
        uint8_t * __restrict__ d0_p2p_buf,
        volatile uint32_t * d0_p2p_ready,
        uint32_t * d_seq,
        uint32_t n_elem,
        uint32_t spin_cycles) {
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t seq = (*d_seq) + 1u;
        *d_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const size_t slot_idx = (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u));
    uint8_t * slot    = d_slots    + slot_idx * K3_SMALL_SLOT_STRIDE;
    uint8_t * p2p_dst = d0_p2p_buf + slot_idx * K3_SMALL_SLOT_MAX_BYTES;
    const bool aligned16_in  = ((uintptr_t)in  & 15u) == 0u;
    const bool aligned16_out = ((uintptr_t)out & 15u) == 0u;

    k3_tx_copy_single<MODE>(in, p2p_dst, n_elem, aligned16_in, tid, BLOCK_THREADS);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        d0_p2p_ready[slot_idx] = seq;
        k3_wait_cpu_done((volatile const uint32_t *)(slot + K3_SMALL_CF_OFF), seq, spin_cycles);
    }
    __syncthreads();

    k3_rx_copy_single<MODE>(slot + K3_SMALL_SUM_OFF, out, n_elem, aligned16_out, tid, BLOCK_THREADS);
}

template <int MODE, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) k3_p2p_push_gpu0(
        const void * in,
        void * out,
        uint8_t * __restrict__ d_slots,
        const uint8_t * __restrict__ d0_p2p_buf,
        volatile const uint32_t * d0_p2p_ready,
        uint32_t * d_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        uint32_t flags,
        uint32_t spin_cycles) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_p2p_ok;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t seq = (*d_seq) + 1u;
        *d_seq = seq;
        s_seq = seq;
        const size_t slot_idx = (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u));
        s_p2p_ok = k3_wait_u32_eq(d0_p2p_ready + slot_idx, seq, spin_cycles) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const size_t slot_idx = (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u));
    uint8_t * slot          = d_slots    + slot_idx * K3_SMALL_SLOT_STRIDE;
    const uint8_t * p2p_src = d0_p2p_buf + slot_idx * K3_SMALL_SLOT_MAX_BYTES;
    const bool aligned16_in  = ((uintptr_t)in  & 15u) == 0u;
    const bool aligned16_out = ((uintptr_t)out & 15u) == 0u;

    if (s_p2p_ok) {
        k3_p2p_tx_sum<MODE>(in, p2p_src, slot + K3_SMALL_TX_OFF, n_elem, aligned16_in, tid, BLOCK_THREADS);
        __threadfence_system();
    }
    __syncthreads();

    if (tid == 0) {
        *(uint32_t *)(slot + K3_SMALL_WB_OFF)  = wire_bytes;
        *(uint32_t *)(slot + K3_SMALL_F16_OFF) = flags;
        *(uint32_t *)(slot + K3_SMALL_NE_OFF)  = n_elem;
        __threadfence_system();
        *(volatile uint32_t *)(slot + K3_SMALL_GF_OFF) = seq;
        k3_wait_cpu_done((volatile const uint32_t *)(slot + K3_SMALL_CF_OFF), seq, spin_cycles);
    }
    __syncthreads();

    k3_rx_copy_single<MODE>(slot + K3_SMALL_SUM_OFF, out, n_elem, aligned16_out, tid, BLOCK_THREADS);
}

// DIRECT2: both GPUs write their own local slice to host-mapped tx/tx1 in parallel (zero BAR1 P2P reads/writes),
// wait on CPU-written cf, and read host-mapped sum back to local VRAM in parallel.
template <int MODE, int BLOCK_THREADS, bool IS_GPU0>
__global__ void __launch_bounds__(BLOCK_THREADS) k3_direct2_1blk(
        const void * __restrict__ in,
        void * __restrict__ out,
        uint8_t * d_slots,
        uint8_t * d_tx_slots,
        uint32_t * d_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        uint32_t flags,
        uint32_t spin_cycles) {
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t seq = (*d_seq) + 1u;
        *d_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    uint8_t * tx_slot = d_tx_slots + slot_off;
    const bool aligned16 = (((uintptr_t)in | (uintptr_t)out) & 15u) == 0u;

    k3_tx_copy_single<MODE>(in, tx_slot + (IS_GPU0 ? K3_SMALL_TX_OFF : K3_SMALL_TX1_OFF), n_elem, aligned16, tid, BLOCK_THREADS);
    __syncthreads();

    uint8_t * rx_slot = d_slots + slot_off;
    if (tid == 0) {
        if constexpr (IS_GPU0) {
            *(uint32_t *)(tx_slot + K3_SMALL_WB_OFF)  = wire_bytes;
            *(uint32_t *)(tx_slot + K3_SMALL_F16_OFF) = flags;
            *(uint32_t *)(tx_slot + K3_SMALL_NE_OFF)  = n_elem;
            __threadfence_system();
            *(volatile uint32_t *)(tx_slot + K3_SMALL_GF_OFF) = seq;
        } else {
            __threadfence_system();
            *(volatile uint32_t *)(tx_slot + K3_SMALL_GF1_OFF) = seq;
        }
        k3_wait_cpu_done((volatile const uint32_t *)(rx_slot + K3_SMALL_CF_OFF), seq, spin_cycles);
    }
    __syncthreads();

    k3_rx_copy_single<MODE>(rx_slot + K3_SMALL_SUM_OFF, out, n_elem, aligned16, tid, BLOCK_THREADS);
}

// Multi-CTA DIRECT2 (2 CUDA-Graph-safe kernels: tx Bx256 -> rx Bx256).
// Stripes local VRAM <-> host-mapped PCIe copies across gridDim.x SMs while keeping only 1 thread
// (last arriving CTA of tx) polling slot.cf over PCIe.
// Ordering: every thread executes __threadfence_system() before __syncthreads() so all CTA writes
// to host-mapped tx/tx1 reach the host coherency domain before thread 0 executes atomicAdd(d_arr_cnt, 1u).
// Only the last arriving CTA resets d_arr_cnt[0]=0, updates *d_seq=seq, writes metadata (GPU0), issues
// __threadfence_system(), publishes gf0/gf1=seq, and waits on cf==seq.
template <int MODE, bool IS_GPU0>
__global__ void __launch_bounds__(256) k3_direct2_mblk_tx(
        const void * __restrict__ in,
        uint8_t * __restrict__ d_slots,
        uint32_t * d_seq,
        uint32_t * d_arr_cnt,
        uint32_t n_elem,
        uint32_t wire_bytes,
        uint32_t flags,
        uint32_t spin_cycles) {
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_seq = ld_cv_u32(d_seq) + 1u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    uint8_t * slot = d_slots + (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    const bool aligned16 = ((uintptr_t)in & 15u) == 0u;
    const int idx    = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int)(gridDim.x * blockDim.x);

    k3_tx_copy_single<MODE>(in, slot + (IS_GPU0 ? K3_SMALL_TX_OFF : K3_SMALL_TX1_OFF), n_elem, aligned16, idx, stride);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        if (atomicAdd(d_arr_cnt, 1u) == (uint32_t)(gridDim.x - 1u)) {
            *(volatile uint32_t *)d_arr_cnt = 0u;
            *(volatile uint32_t *)d_seq     = seq;
            if constexpr (IS_GPU0) {
                *(uint32_t *)(slot + K3_SMALL_WB_OFF)  = wire_bytes;
                *(uint32_t *)(slot + K3_SMALL_F16_OFF) = flags;
                *(uint32_t *)(slot + K3_SMALL_NE_OFF)  = n_elem;
                __threadfence_system();
                *(volatile uint32_t *)(slot + K3_SMALL_GF_OFF) = seq;
            } else {
                __threadfence_system();
                *(volatile uint32_t *)(slot + K3_SMALL_GF1_OFF) = seq;
            }
            k3_wait_cpu_done((volatile const uint32_t *)(slot + K3_SMALL_CF_OFF), seq, spin_cycles);
        }
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) k3_direct2_mblk_rx(
        const uint8_t * __restrict__ d_slots,
        void * __restrict__ out,
        const uint32_t * d_seq,
        uint32_t n_elem) {
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_seq = ld_cv_u32(d_seq);
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint8_t * slot = d_slots + (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    const bool aligned16 = ((uintptr_t)out & 15u) == 0u;
    const int idx    = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int)(gridDim.x * blockDim.x);

    k3_rx_copy_single<MODE>(slot + K3_SMALL_SUM_OFF, out, n_elem, aligned16, idx, stride);
}

// GPU1 waits for its own local VRAM flag after signaling GPU0 local VRAM that d1_in is ready.
// Zero PCIe polling from GPU1; zero PCIe polling from GPU0 waiting on GPU1.
__global__ void k3_gpu1_wait_local(
        volatile uint32_t * d0_peer_ready_dev,
        volatile const uint32_t * d1_done_dev,
        uint32_t * d1_seq,
        uint32_t spin_cycles) {
    const uint32_t seq = (*d1_seq) + 1u;
    *d1_seq = seq;
    __threadfence_system();
    *d0_peer_ready_dev = seq;
    k3_wait_peer_ready(d1_done_dev, seq, spin_cycles);
}

// Fused 1-block GPU0 kernel (512 threads for <=8 KiB, 1024 optional for >8 KiB).
// CUDA-Graph capture safe via device-side *d0_seq and 8-slot host-mapped descriptor ring.
template <int MODE, int BLOCK_THREADS>
__global__ void k3_p2p_ar_fused_1blk(
        const void * __restrict__ d0_in,
        const void * __restrict__ d1_in,
        void * __restrict__ d0_out,
        void * __restrict__ d1_out,
        uint8_t * __restrict__ d_slots,
        volatile const uint32_t * d0_peer_ready_dev,
        volatile uint32_t * d1_done_dev,
        uint32_t * d0_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        uint32_t is_f16,
        uint32_t spin_cycles) {
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t seq = (*d0_seq) + 1u;
        *d0_seq = seq;
        s_seq = seq;
        k3_wait_peer_ready(d0_peer_ready_dev, seq, spin_cycles);
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    uint8_t * slot = d_slots + (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    const bool aligned16 = (((uintptr_t)d0_in | (uintptr_t)d1_in | (uintptr_t)d0_out | (uintptr_t)d1_out) & 15u) == 0u;

    k3_tx_copy<MODE>(d0_in, d1_in, slot + K3_SMALL_TX_OFF, n_elem, aligned16, tid, BLOCK_THREADS);
    __syncthreads();

    if (tid == 0) {
        *(uint32_t *)(slot + K3_SMALL_WB_OFF)  = wire_bytes;
        *(uint32_t *)(slot + K3_SMALL_F16_OFF) = is_f16;
        *(uint32_t *)(slot + K3_SMALL_NE_OFF)  = n_elem;
        __threadfence_system();
        *(volatile uint32_t *)(slot + K3_SMALL_GF_OFF) = seq;
        k3_wait_cpu_done((volatile const uint32_t *)(slot + K3_SMALL_CF_OFF), seq, spin_cycles);
    }
    __syncthreads();

    k3_rx_copy<MODE>(slot + K3_SMALL_SUM_OFF, d0_out, d1_out, n_elem, aligned16, tid, BLOCK_THREADS);
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *d1_done_dev = seq;
    }
}

// Multi-block small path (4 CUDA-graph-safe kernels: begin 1x1 -> tx Bx256 -> wait 1x1 -> rx Bx256).
// Keeps only 1 thread polling *cf over PCIe (zero polling storm) while striping PCIe writes/reads.
__global__ void k3_mblk_begin(
        volatile const uint32_t * d0_peer_ready_dev,
        uint32_t * d0_seq,
        uint32_t spin_cycles) {
    const uint32_t seq = (*d0_seq) + 1u;
    k3_wait_peer_ready(d0_peer_ready_dev, seq, spin_cycles);
    *d0_seq = seq;
}

template <int MODE>
__global__ void k3_mblk_tx(
        const void * __restrict__ d0_in,
        const void * __restrict__ d1_in,
        uint8_t * __restrict__ d_slots,
        uint32_t * d0_bd,
        const uint32_t * d0_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        uint32_t is_f16) {
    const uint32_t seq = *d0_seq;
    uint8_t * slot = d_slots + (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    const bool aligned16 = (((uintptr_t)d0_in | (uintptr_t)d1_in) & 15u) == 0u;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    k3_tx_copy<MODE>(d0_in, d1_in, slot + K3_SMALL_TX_OFF, n_elem, aligned16, idx, stride);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(d0_bd, 1u) + 1u == (unsigned)gridDim.x) {
            *d0_bd = 0u;
            *(uint32_t *)(slot + K3_SMALL_WB_OFF)  = wire_bytes;
            *(uint32_t *)(slot + K3_SMALL_F16_OFF) = is_f16;
            *(uint32_t *)(slot + K3_SMALL_NE_OFF)  = n_elem;
            __threadfence_system();
            *(volatile uint32_t *)(slot + K3_SMALL_GF_OFF) = seq;
        }
    }
}

__global__ void k3_mblk_wait(
        const uint8_t * __restrict__ d_slots,
        const uint32_t * d0_seq,
        uint32_t spin_cycles) {
    const uint32_t seq = *d0_seq;
    const uint8_t * slot = d_slots + (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    k3_wait_cpu_done((volatile const uint32_t *)(slot + K3_SMALL_CF_OFF), seq, spin_cycles);
}

template <int MODE>
__global__ void k3_mblk_rx(
        const uint8_t * __restrict__ d_slots,
        void * __restrict__ d0_out,
        void * __restrict__ d1_out,
        uint32_t * d0_bd,
        volatile uint32_t * d1_done_dev,
        const uint32_t * d0_seq,
        uint32_t n_elem) {
    const uint32_t seq = *d0_seq;
    const uint8_t * slot = d_slots + (size_t)((seq - 1u) & (K3_SMALL_SLOTS - 1u)) * K3_SMALL_SLOT_STRIDE;
    const bool aligned16 = (((uintptr_t)d0_out | (uintptr_t)d1_out) & 15u) == 0u;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    k3_rx_copy<MODE>(slot + K3_SMALL_SUM_OFF, d0_out, d1_out, n_elem, aligned16, idx, stride);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(d0_bd + 1, 1u) + 1u == (unsigned)gridDim.x) {
            d0_bd[1] = 0u;
            __threadfence_system();
            *d1_done_dev = seq;
        }
    }
}

__global__ void k3_f32_to_f16(const float * __restrict__ src, uint16_t * __restrict__ dst, size_t n_elem) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t v = i << 2;
    if (v + 3 < n_elem && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u) && (((uintptr_t)src & 15u) == 0u)) {
        const float4 f = ((const float4 *)src)[i];
        const uint2 p = make_uint2(
            pack_f32_pair_h2(f.x, f.y),
            pack_f32_pair_h2(f.z, f.w));
        ((uint2 *)dst)[i] = p;
    } else if (v < n_elem) {
        for (size_t j = v; j < v + 4 && j < n_elem; ++j) {
            const half h = __float2half_rn(src[j]);
            uint16_t u;
            memcpy(&u, &h, sizeof(u));
            dst[j] = u;
        }
    }
}

__global__ void k3_f16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, size_t n_elem) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t v = i << 2;
    if (v + 3 < n_elem && (((uintptr_t)src & 7u) == 0u) && (((uintptr_t)dst & 15u) == 0u)) {
        const uint2 p = ((const uint2 *)src)[i];
        ((float4 *)dst)[i] = unpack_h4_f4(p.x, p.y);
    } else if (v < n_elem) {
        for (size_t j = v; j < v + 4 && j < n_elem; ++j) {
            half h;
            memcpy(&h, &src[j], sizeof(h));
            dst[j] = __half2float(h);
        }
    }
}

// Block-32 Q8_0 wire quantize/dequantize (34 B/block: 2 B fp16 scale + 32 int8 quants).
// 1 warp per 32-element block, 256 threads (8 warps) per CTA, zero stack.
__global__ void k3_f32_to_q8_0(const float * __restrict__ src, uint8_t * __restrict__ dst, size_t n_blocks) {
    const size_t blk  = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int    lane = threadIdx.x & 31;
    if (blk >= n_blocks) {
        return;
    }
    const float v = __ldg(src + blk * 32u + (size_t)lane);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d     = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv_d);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);

    uint8_t * blk_dst = dst + blk * 34u;
    if (lane == 0) {
        const half hd = __float2half_rn(d);
        uint16_t u;
        memcpy(&u, &hd, sizeof(u));
        memcpy(blk_dst, &u, sizeof(u));
    }
    blk_dst[2 + lane] = (uint8_t)(int8_t)qi;
}

__global__ void k3_q8_0_to_f32(const uint8_t * __restrict__ src, float * __restrict__ dst, size_t n_blocks) {
    const size_t blk  = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int    lane = threadIdx.x & 31;
    if (blk >= n_blocks) {
        return;
    }
    const uint8_t * blk_src = src + blk * 34u;
    float d = 0.0f;
    if (lane == 0) {
        uint16_t u;
        memcpy(&u, blk_src, sizeof(u));
        half hd;
        memcpy(&hd, &u, sizeof(hd));
        d = __half2float(hd);
    }
    d = __shfl_sync(0xffffffffu, d, 0);
    const int8_t q = (int8_t)blk_src[2 + lane];
    dst[blk * 32u + (size_t)lane] = d * (float)q;
}

__global__ void k3_p2p_sum_to_f16(
        const void * __restrict__ d0_in,
        const void * __restrict__ d1_in,
        uint16_t * __restrict__ dst_f16,
        size_t n_elem,
        int is_f32) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (is_f32) {
        const size_t v = i << 2;
        const float * a0 = (const float *)d0_in;
        const float * a1 = (const float *)d1_in;
        if (v + 3 < n_elem && (((uintptr_t)dst_f16 & 7u) == 0u) && ((((uintptr_t)a0 | (uintptr_t)a1) & 15u) == 0u)) {
            const float4 f0 = ((const float4 *)a0)[i];
            const float4 f1 = ld_cv_f4(((const float4 *)a1) + i);
            const uint2 p = make_uint2(
                pack_f32_pair_h2(f0.x + f1.x, f0.y + f1.y),
                pack_f32_pair_h2(f0.z + f1.z, f0.w + f1.w));
            ((uint2 *)dst_f16)[i] = p;
        } else if (v < n_elem) {
            for (size_t j = v; j < v + 4 && j < n_elem; ++j) {
                const half h = __float2half_rn(a0[j] + ld_cv_f32(a1 + j));
                uint16_t u;
                memcpy(&u, &h, sizeof(u));
                dst_f16[j] = u;
            }
        }
    } else {
        const size_t v = i << 3;
        const uint16_t * s0 = (const uint16_t *)d0_in;
        const uint16_t * s1 = (const uint16_t *)d1_in;
        if (v + 7 < n_elem && ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)dst_f16) & 15u) == 0u)) {
            ((uint4 *)dst_f16)[i] = add_u4_fp16(((const uint4 *)s0)[i], ld_cv_u4(((const uint4 *)s1) + i));
        } else if (v < n_elem) {
            for (size_t j = v; j < v + 8 && j < n_elem; ++j) {
                dst_f16[j] = add_h1_bits(s0[j], ld_cv_u16(s1 + j));
            }
        }
    }
}

__global__ void k3_i32_to_u16(const int32_t * __restrict__ src, uint16_t * __restrict__ dst, size_t n_elem) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t v = i << 2;
    if (v + 3 < n_elem && (((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 7u) == 0u)) {
        const int4 a = ((const int4 *)src)[i];
        const uint32_t c0 = (uint32_t)(a.x < 0 ? 0 : (a.x > 65535 ? 65535 : a.x));
        const uint32_t c1 = (uint32_t)(a.y < 0 ? 0 : (a.y > 65535 ? 65535 : a.y));
        const uint32_t c2 = (uint32_t)(a.z < 0 ? 0 : (a.z > 65535 ? 65535 : a.z));
        const uint32_t c3 = (uint32_t)(a.w < 0 ? 0 : (a.w > 65535 ? 65535 : a.w));
        ((uint2 *)dst)[i] = make_uint2(c0 | (c1 << 16), c2 | (c3 << 16));
    } else if (v < n_elem) {
        for (size_t j = v; j < v + 4 && j < n_elem; ++j) {
            const int32_t val = src[j];
            dst[j] = (uint16_t)(val < 0 ? 0 : (val > 65535 ? 65535 : val));
        }
    }
}

__global__ void k3_u16_to_i32(const uint16_t * __restrict__ src, int32_t * __restrict__ dst, size_t n_elem) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t v = i << 2;
    if (v + 3 < n_elem && (((uintptr_t)src & 7u) == 0u) && (((uintptr_t)dst & 15u) == 0u)) {
        const uint2 p = ((const uint2 *)src)[i];
        ((int4 *)dst)[i] = make_int4(
            (int32_t)(p.x & 0xFFFFu),
            (int32_t)(p.x >> 16),
            (int32_t)(p.y & 0xFFFFu),
            (int32_t)(p.y >> 16));
    } else if (v < n_elem) {
        for (size_t j = v; j < v + 4 && j < n_elem; ++j) {
            dst[j] = (int32_t)src[j];
        }
    }
}

} // namespace

extern "C" {

void ggml_cuda_k3_gpu_launch_gpu1_wait(
        void * d0_peer_ready_dev,
        const void * d1_done_dev,
        void * d1_seq,
        cudaStream_t cs1) {
    k3_gpu1_wait_local<<<1, 1, 0, cs1>>>(
        (volatile uint32_t *)d0_peer_ready_dev,
        (volatile const uint32_t *)d1_done_dev,
        (uint32_t *)d1_seq,
        k3_spin_cycles());
}

void ggml_cuda_k3_gpu_launch_small_p2p_push_gpu1(
        const void * in,
        void * out,
        void * d_slots,
        void * d0_p2p_buf,
        void * d0_p2p_ready,
        void * d_seq,
        uint32_t n_elem,
        int mode,
        int threads,
        cudaStream_t stream) {
    const uint32_t spin_cycles = k3_spin_cycles();
    if (threads >= 1024) {
        if (mode == K3_MODE_F16) {
            k3_p2p_push_gpu1<K3_MODE_F16, 1024><<<1, 1024, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (uint8_t *)d0_p2p_buf, (volatile uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, spin_cycles);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_p2p_push_gpu1<K3_MODE_F32_TO_F16, 1024><<<1, 1024, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (uint8_t *)d0_p2p_buf, (volatile uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, spin_cycles);
        } else {
            k3_p2p_push_gpu1<K3_MODE_F32, 1024><<<1, 1024, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (uint8_t *)d0_p2p_buf, (volatile uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, spin_cycles);
        }
    } else {
        if (mode == K3_MODE_F16) {
            k3_p2p_push_gpu1<K3_MODE_F16, 512><<<1, 512, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (uint8_t *)d0_p2p_buf, (volatile uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, spin_cycles);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_p2p_push_gpu1<K3_MODE_F32_TO_F16, 512><<<1, 512, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (uint8_t *)d0_p2p_buf, (volatile uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, spin_cycles);
        } else {
            k3_p2p_push_gpu1<K3_MODE_F32, 512><<<1, 512, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (uint8_t *)d0_p2p_buf, (volatile uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, spin_cycles);
        }
    }
}

void ggml_cuda_k3_gpu_launch_small_p2p_push_gpu0(
        const void * in,
        void * out,
        void * d_slots,
        const void * d0_p2p_buf,
        const void * d0_p2p_ready,
        void * d_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        int mode,
        int threads,
        cudaStream_t stream) {
    // is_d2 bit (2u) MUST remain 0 so CPU skips gf1 and r2.
    const uint32_t flags = (mode == K3_MODE_F32) ? 0u : 1u;
    const uint32_t spin_cycles = k3_spin_cycles();
    if (threads >= 1024) {
        if (mode == K3_MODE_F16) {
            k3_p2p_push_gpu0<K3_MODE_F16, 1024><<<1, 1024, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (const uint8_t *)d0_p2p_buf, (volatile const uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_p2p_push_gpu0<K3_MODE_F32_TO_F16, 1024><<<1, 1024, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (const uint8_t *)d0_p2p_buf, (volatile const uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
        } else {
            k3_p2p_push_gpu0<K3_MODE_F32, 1024><<<1, 1024, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (const uint8_t *)d0_p2p_buf, (volatile const uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
        }
    } else {
        if (mode == K3_MODE_F16) {
            k3_p2p_push_gpu0<K3_MODE_F16, 512><<<1, 512, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (const uint8_t *)d0_p2p_buf, (volatile const uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_p2p_push_gpu0<K3_MODE_F32_TO_F16, 512><<<1, 512, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (const uint8_t *)d0_p2p_buf, (volatile const uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
        } else {
            k3_p2p_push_gpu0<K3_MODE_F32, 512><<<1, 512, 0, stream>>>(
                in, out, (uint8_t *)d_slots, (const uint8_t *)d0_p2p_buf, (volatile const uint32_t *)d0_p2p_ready,
                (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
        }
    }
}

void ggml_cuda_k3_gpu_launch_small_direct2(
        const void * in,
        void * out,
        void * d_slots,
        void * d_tx_slots,
        void * d_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        int mode,
        int threads,
        int is_gpu0,
        cudaStream_t stream) {
    const uint32_t flags = ((mode == K3_MODE_F32) ? 0u : 1u) | K3_SLOT_FLAG_DIRECT2;
    const uint32_t spin_cycles = k3_spin_cycles();
    if (is_gpu0) {
        if (threads >= 1024) {
            if (mode == K3_MODE_F16) {
                k3_direct2_1blk<K3_MODE_F16, 1024, true><<<1, 1024, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else if (mode == K3_MODE_F32_TO_F16) {
                k3_direct2_1blk<K3_MODE_F32_TO_F16, 1024, true><<<1, 1024, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else {
                k3_direct2_1blk<K3_MODE_F32, 1024, true><<<1, 1024, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            }
        } else {
            if (mode == K3_MODE_F16) {
                k3_direct2_1blk<K3_MODE_F16, 512, true><<<1, 512, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else if (mode == K3_MODE_F32_TO_F16) {
                k3_direct2_1blk<K3_MODE_F32_TO_F16, 512, true><<<1, 512, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else {
                k3_direct2_1blk<K3_MODE_F32, 512, true><<<1, 512, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            }
        }
    } else {
        if (threads >= 1024) {
            if (mode == K3_MODE_F16) {
                k3_direct2_1blk<K3_MODE_F16, 1024, false><<<1, 1024, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else if (mode == K3_MODE_F32_TO_F16) {
                k3_direct2_1blk<K3_MODE_F32_TO_F16, 1024, false><<<1, 1024, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else {
                k3_direct2_1blk<K3_MODE_F32, 1024, false><<<1, 1024, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            }
        } else {
            if (mode == K3_MODE_F16) {
                k3_direct2_1blk<K3_MODE_F16, 512, false><<<1, 512, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else if (mode == K3_MODE_F32_TO_F16) {
                k3_direct2_1blk<K3_MODE_F32_TO_F16, 512, false><<<1, 512, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            } else {
                k3_direct2_1blk<K3_MODE_F32, 512, false><<<1, 512, 0, stream>>>(in, out, (uint8_t *)d_slots, (uint8_t *)d_tx_slots, (uint32_t *)d_seq, n_elem, wire_bytes, flags, spin_cycles);
            }
        }
    }
}

void ggml_cuda_k3_gpu_launch_small_direct2_mblk(
        const void * in,
        void * out,
        void * d_slots,
        void * d_seq,
        void * d_arr_cnt,
        uint32_t n_elem,
        uint32_t wire_bytes,
        int mode,
        int nblk,
        int is_gpu0,
        cudaStream_t stream) {
    if (!d_arr_cnt) {
        const int threads = (wire_bytes <= 8192u) ? 512 : 1024;
        ggml_cuda_k3_gpu_launch_small_direct2(
            in, out, d_slots, d_slots, d_seq, n_elem, wire_bytes, mode, threads, is_gpu0, stream);
        return;
    }
    if (nblk < 2) {
        nblk = 2;
    } else if (nblk > 8) {
        nblk = 8;
    }
    const uint32_t flags = ((mode == K3_MODE_F32) ? 0u : 1u) | K3_SLOT_FLAG_DIRECT2;
    const uint32_t spin_cycles = k3_spin_cycles();
    if (is_gpu0) {
        if (mode == K3_MODE_F16) {
            k3_direct2_mblk_tx<K3_MODE_F16, true><<<nblk, 256, 0, stream>>>(
                in, (uint8_t *)d_slots, (uint32_t *)d_seq, (uint32_t *)d_arr_cnt,
                n_elem, wire_bytes, flags, spin_cycles);
            k3_direct2_mblk_rx<K3_MODE_F16><<<nblk, 256, 0, stream>>>(
                (const uint8_t *)d_slots, out, (const uint32_t *)d_seq, n_elem);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_direct2_mblk_tx<K3_MODE_F32_TO_F16, true><<<nblk, 256, 0, stream>>>(
                in, (uint8_t *)d_slots, (uint32_t *)d_seq, (uint32_t *)d_arr_cnt,
                n_elem, wire_bytes, flags, spin_cycles);
            k3_direct2_mblk_rx<K3_MODE_F32_TO_F16><<<nblk, 256, 0, stream>>>(
                (const uint8_t *)d_slots, out, (const uint32_t *)d_seq, n_elem);
        } else {
            k3_direct2_mblk_tx<K3_MODE_F32, true><<<nblk, 256, 0, stream>>>(
                in, (uint8_t *)d_slots, (uint32_t *)d_seq, (uint32_t *)d_arr_cnt,
                n_elem, wire_bytes, flags, spin_cycles);
            k3_direct2_mblk_rx<K3_MODE_F32><<<nblk, 256, 0, stream>>>(
                (const uint8_t *)d_slots, out, (const uint32_t *)d_seq, n_elem);
        }
    } else {
        if (mode == K3_MODE_F16) {
            k3_direct2_mblk_tx<K3_MODE_F16, false><<<nblk, 256, 0, stream>>>(
                in, (uint8_t *)d_slots, (uint32_t *)d_seq, (uint32_t *)d_arr_cnt,
                n_elem, wire_bytes, flags, spin_cycles);
            k3_direct2_mblk_rx<K3_MODE_F16><<<nblk, 256, 0, stream>>>(
                (const uint8_t *)d_slots, out, (const uint32_t *)d_seq, n_elem);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_direct2_mblk_tx<K3_MODE_F32_TO_F16, false><<<nblk, 256, 0, stream>>>(
                in, (uint8_t *)d_slots, (uint32_t *)d_seq, (uint32_t *)d_arr_cnt,
                n_elem, wire_bytes, flags, spin_cycles);
            k3_direct2_mblk_rx<K3_MODE_F32_TO_F16><<<nblk, 256, 0, stream>>>(
                (const uint8_t *)d_slots, out, (const uint32_t *)d_seq, n_elem);
        } else {
            k3_direct2_mblk_tx<K3_MODE_F32, false><<<nblk, 256, 0, stream>>>(
                in, (uint8_t *)d_slots, (uint32_t *)d_seq, (uint32_t *)d_arr_cnt,
                n_elem, wire_bytes, flags, spin_cycles);
            k3_direct2_mblk_rx<K3_MODE_F32><<<nblk, 256, 0, stream>>>(
                (const uint8_t *)d_slots, out, (const uint32_t *)d_seq, n_elem);
        }
    }
}

void ggml_cuda_k3_gpu_launch_small_1blk(
        const void * d0_in,
        const void * d1_in,
        void * d0_out,
        void * d1_out,
        void * d_slots,
        const void * d0_peer_ready_dev,
        void * d1_done_dev,
        void * d0_seq,
        uint32_t n_elem,
        uint32_t wire_bytes,
        int mode,
        int threads,
        cudaStream_t cs0) {
    const uint32_t is_f16 = (mode == K3_MODE_F32) ? 0u : 1u;
    const uint32_t spin_cycles = k3_spin_cycles();
    if (threads >= 1024) {
        if (mode == K3_MODE_F16) {
            k3_p2p_ar_fused_1blk<K3_MODE_F16, 1024><<<1, 1024, 0, cs0>>>(
                d0_in, d1_in, d0_out, d1_out, (uint8_t *)d_slots,
                (volatile const uint32_t *)d0_peer_ready_dev, (volatile uint32_t *)d1_done_dev,
                (uint32_t *)d0_seq, n_elem, wire_bytes, is_f16, spin_cycles);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_p2p_ar_fused_1blk<K3_MODE_F32_TO_F16, 1024><<<1, 1024, 0, cs0>>>(
                d0_in, d1_in, d0_out, d1_out, (uint8_t *)d_slots,
                (volatile const uint32_t *)d0_peer_ready_dev, (volatile uint32_t *)d1_done_dev,
                (uint32_t *)d0_seq, n_elem, wire_bytes, is_f16, spin_cycles);
        } else {
            k3_p2p_ar_fused_1blk<K3_MODE_F32, 1024><<<1, 1024, 0, cs0>>>(
                d0_in, d1_in, d0_out, d1_out, (uint8_t *)d_slots,
                (volatile const uint32_t *)d0_peer_ready_dev, (volatile uint32_t *)d1_done_dev,
                (uint32_t *)d0_seq, n_elem, wire_bytes, is_f16, spin_cycles);
        }
    } else {
        if (mode == K3_MODE_F16) {
            k3_p2p_ar_fused_1blk<K3_MODE_F16, 512><<<1, 512, 0, cs0>>>(
                d0_in, d1_in, d0_out, d1_out, (uint8_t *)d_slots,
                (volatile const uint32_t *)d0_peer_ready_dev, (volatile uint32_t *)d1_done_dev,
                (uint32_t *)d0_seq, n_elem, wire_bytes, is_f16, spin_cycles);
        } else if (mode == K3_MODE_F32_TO_F16) {
            k3_p2p_ar_fused_1blk<K3_MODE_F32_TO_F16, 512><<<1, 512, 0, cs0>>>(
                d0_in, d1_in, d0_out, d1_out, (uint8_t *)d_slots,
                (volatile const uint32_t *)d0_peer_ready_dev, (volatile uint32_t *)d1_done_dev,
                (uint32_t *)d0_seq, n_elem, wire_bytes, is_f16, spin_cycles);
        } else {
            k3_p2p_ar_fused_1blk<K3_MODE_F32, 512><<<1, 512, 0, cs0>>>(
                d0_in, d1_in, d0_out, d1_out, (uint8_t *)d_slots,
                (volatile const uint32_t *)d0_peer_ready_dev, (volatile uint32_t *)d1_done_dev,
                (uint32_t *)d0_seq, n_elem, wire_bytes, is_f16, spin_cycles);
        }
    }
}

void ggml_cuda_k3_gpu_launch_small_mblk(
        const void * d0_in,
        const void * d1_in,
        void * d0_out,
        void * d1_out,
        void * d_slots,
        const void * d0_peer_ready_dev,
        void * d1_done_dev,
        void * d0_seq,
        void * d0_bd,
        uint32_t n_elem,
        uint32_t wire_bytes,
        int mode,
        int nblk,
        cudaStream_t cs0) {
    const uint32_t is_f16 = (mode == K3_MODE_F32) ? 0u : 1u;
    const uint32_t spin_cycles = k3_spin_cycles();
    k3_mblk_begin<<<1, 1, 0, cs0>>>(
        (volatile const uint32_t *)d0_peer_ready_dev,
        (uint32_t *)d0_seq,
        spin_cycles);
    if (mode == K3_MODE_F16) {
        k3_mblk_tx<K3_MODE_F16><<<nblk, 256, 0, cs0>>>(
            d0_in, d1_in, (uint8_t *)d_slots, (uint32_t *)d0_bd, (const uint32_t *)d0_seq,
            n_elem, wire_bytes, is_f16);
        k3_mblk_wait<<<1, 1, 0, cs0>>>((const uint8_t *)d_slots, (const uint32_t *)d0_seq, spin_cycles);
        k3_mblk_rx<K3_MODE_F16><<<nblk, 256, 0, cs0>>>(
            (const uint8_t *)d_slots, d0_out, d1_out, (uint32_t *)d0_bd,
            (volatile uint32_t *)d1_done_dev, (const uint32_t *)d0_seq, n_elem);
    } else if (mode == K3_MODE_F32_TO_F16) {
        k3_mblk_tx<K3_MODE_F32_TO_F16><<<nblk, 256, 0, cs0>>>(
            d0_in, d1_in, (uint8_t *)d_slots, (uint32_t *)d0_bd, (const uint32_t *)d0_seq,
            n_elem, wire_bytes, is_f16);
        k3_mblk_wait<<<1, 1, 0, cs0>>>((const uint8_t *)d_slots, (const uint32_t *)d0_seq, spin_cycles);
        k3_mblk_rx<K3_MODE_F32_TO_F16><<<nblk, 256, 0, cs0>>>(
            (const uint8_t *)d_slots, d0_out, d1_out, (uint32_t *)d0_bd,
            (volatile uint32_t *)d1_done_dev, (const uint32_t *)d0_seq, n_elem);
    } else {
        k3_mblk_tx<K3_MODE_F32><<<nblk, 256, 0, cs0>>>(
            d0_in, d1_in, (uint8_t *)d_slots, (uint32_t *)d0_bd, (const uint32_t *)d0_seq,
            n_elem, wire_bytes, is_f16);
        k3_mblk_wait<<<1, 1, 0, cs0>>>((const uint8_t *)d_slots, (const uint32_t *)d0_seq, spin_cycles);
        k3_mblk_rx<K3_MODE_F32><<<nblk, 256, 0, cs0>>>(
            (const uint8_t *)d_slots, d0_out, d1_out, (uint32_t *)d0_bd,
            (volatile uint32_t *)d1_done_dev, (const uint32_t *)d0_seq, n_elem);
    }
}

void ggml_cuda_k3_gpu_f32_to_f16(const void * src, void * dst, size_t n_elem, cudaStream_t stream) {
    if (n_elem == 0) {
        return;
    }
    const size_t n_vec = (n_elem + 3) >> 2;
    const unsigned blocks = (unsigned)((n_vec + 255) >> 8);
    k3_f32_to_f16<<<blocks, 256, 0, stream>>>((const float *)src, (uint16_t *)dst, n_elem);
}

void ggml_cuda_k3_gpu_f16_to_f32(const void * src, void * dst, size_t n_elem, cudaStream_t stream) {
    if (n_elem == 0) {
        return;
    }
    const size_t n_vec = (n_elem + 3) >> 2;
    const unsigned blocks = (unsigned)((n_vec + 255) >> 8);
    k3_f16_to_f32<<<blocks, 256, 0, stream>>>((const uint16_t *)src, (float *)dst, n_elem);
}

void ggml_cuda_k3_gpu_f32_to_q8_0(const void * src, void * dst, size_t n_blocks, cudaStream_t stream) {
    if (n_blocks == 0) {
        return;
    }
    const unsigned blocks = (unsigned)((n_blocks + 7u) >> 3);
    k3_f32_to_q8_0<<<blocks, 256, 0, stream>>>((const float *)src, (uint8_t *)dst, n_blocks);
}

void ggml_cuda_k3_gpu_q8_0_to_f32(const void * src, void * dst, size_t n_blocks, cudaStream_t stream) {
    if (n_blocks == 0) {
        return;
    }
    const unsigned blocks = (unsigned)((n_blocks + 7u) >> 3);
    k3_q8_0_to_f32<<<blocks, 256, 0, stream>>>((const uint8_t *)src, (float *)dst, n_blocks);
}

void ggml_cuda_k3_gpu_p2p_sum_to_f16(
        const void * d0_in, const void * d1_in, void * dst_f16, size_t n_elem, bool is_f32, cudaStream_t stream) {
    if (n_elem == 0) {
        return;
    }
    const size_t n_vec = is_f32 ? ((n_elem + 3) >> 2) : ((n_elem + 7) >> 3);
    const unsigned blocks = (unsigned)((n_vec + 255) >> 8);
    k3_p2p_sum_to_f16<<<blocks, 256, 0, stream>>>(d0_in, d1_in, (uint16_t *)dst_f16, n_elem, is_f32 ? 1 : 0);
}

void ggml_cuda_k3_gpu_i32_to_u16(const void * src, void * dst, size_t n_elem, cudaStream_t stream) {
    if (n_elem == 0) {
        return;
    }
    const size_t n_vec = (n_elem + 3u) >> 2;
    const unsigned blocks = (unsigned)((n_vec + 255u) >> 8);
    k3_i32_to_u16<<<blocks, 256, 0, stream>>>((const int32_t *)src, (uint16_t *)dst, n_elem);
}

void ggml_cuda_k3_gpu_u16_to_i32(const void * src, void * dst, size_t n_elem, cudaStream_t stream) {
    if (n_elem == 0) {
        return;
    }
    const size_t n_vec = (n_elem + 3u) >> 2;
    const unsigned blocks = (unsigned)((n_vec + 255u) >> 8);
    k3_u16_to_i32<<<blocks, 256, 0, stream>>>((const uint16_t *)src, (int32_t *)dst, n_elem);
}

} // extern "C"

#else // !GGML_CUDA_USE_K3_IBVERBS

extern "C" {

bool ggml_cuda_k3_enabled(void) { return false; }
int  ggml_cuda_k3_rank(void) { return -1; }

struct ggml_cuda_k3_ctx * ggml_cuda_k3_init(int, int) { return nullptr; }
struct ggml_cuda_k3_ctx * ggml_cuda_k3_get_or_init(int, int) { return nullptr; }
void ggml_cuda_k3_free(struct ggml_cuda_k3_ctx *) {}

size_t ggml_cuda_k3_small_max_bytes(const struct ggml_cuda_k3_ctx *) { return 0; }
size_t ggml_cuda_k3_large_max_bytes(const struct ggml_cuda_k3_ctx *) { return 0; }
bool   ggml_cuda_k3_fp16_wire(const struct ggml_cuda_k3_ctx *) { return false; }

bool ggml_cuda_k3_allreduce_launch(
        struct ggml_cuda_k3_ctx *, const void *, const void *, void *, void *,
        size_t, bool, cudaStream_t, cudaStream_t) {
    return false;
}

void ggml_cuda_k3_advance_small_seq(struct ggml_cuda_k3_ctx *, uint32_t) {}

bool ggml_cuda_k3_allreduce_large_submit(
        struct ggml_cuda_k3_ctx *, const void *, const void *, void *, void *,
        size_t, bool, cudaStream_t, cudaStream_t, struct ggml_cuda_k3_large_req *) {
    return false;
}

bool ggml_cuda_k3_allreduce_large_wait(
        struct ggml_cuda_k3_ctx *, struct ggml_cuda_k3_large_req *, cudaStream_t, cudaStream_t) {
    return false;
}

bool ggml_cuda_k3_allgather_rows_i32(
        struct ggml_cuda_k3_ctx *, int32_t *, int32_t *, int64_t, int64_t,
        const int64_t[3], const int64_t[3], const int64_t[3], const int64_t[3],
        bool, cudaStream_t, cudaStream_t) {
    return false;
}

bool ggml_cuda_k3_broadcast_bytes(struct ggml_cuda_k3_ctx *, void *, size_t, int) { return false; }
bool ggml_cuda_k3_allgather_bytes(struct ggml_cuda_k3_ctx *, const void *, size_t, void *, int) { return false; }
bool ggml_cuda_k3_barrier(struct ggml_cuda_k3_ctx *) { return false; }
void ggml_cuda_k3_set_spin_active(struct ggml_cuda_k3_ctx *, bool) {}
void ggml_cuda_k3_set_spin_active_global(bool) {}
bool ggml_cuda_k3_gather_topk(
        struct ggml_cuda_k3_ctx *, int, int,
        const int32_t *, const float *, const int32_t *,
        int32_t *, float *, int32_t *) {
    return false;
}

} // extern "C"

#endif // GGML_CUDA_USE_K3_IBVERBS

namespace {

static __global__ void __launch_bounds__(256)
k3_p2p_swap_rows_i32_graph_kernel(
        int32_t * __restrict__ dst_peer_rows,
        const int32_t * __restrict__ src_my_rows,
        int64_t n_elems,
        uint32_t * __restrict__ d_my_gen,
        volatile uint32_t * __restrict__ d_peer_flag,
        volatile uint32_t * __restrict__ d_my_flag) {
    const int tid = (int) threadIdx.x;
    __shared__ uint32_t s_g;
    if (tid == 0) {
        const uint32_t g = *d_my_gen + 1u;
        *d_my_gen = g;
        s_g = g;
    }
    __syncthreads();
    const uint32_t g = s_g;

    const bool aligned16 = (((reinterpret_cast<uintptr_t>(dst_peer_rows) |
                              reinterpret_cast<uintptr_t>(src_my_rows)) & 15u) == 0) &&
                           ((n_elems & 3) == 0);
    if (aligned16) {
        const int64_t n_vec = n_elems >> 2;
        int4 * __restrict__ d4       = reinterpret_cast<int4 *>(dst_peer_rows);
        const int4 * __restrict__ s4 = reinterpret_cast<const int4 *>(src_my_rows);
        for (int64_t i = tid; i < n_vec; i += 256) {
            d4[i] = s4[i];
        }
    } else {
        for (int64_t i = tid; i < n_elems; i += 256) {
            dst_peer_rows[i] = src_my_rows[i];
        }
    }

    __syncthreads();
    __threadfence_system();

    if (tid == 0) {
        *d_peer_flag = g;
        __threadfence_system();
        uint32_t seen;
        while (true) {
            asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(seen) : "l"(d_my_flag));
            if ((int32_t) (seen - g) >= 0) {
                break;
            }
            const long long t0 = clock64();
            while (clock64() - t0 < 16) {}
        }
    }
    __syncthreads();
}

} // namespace

extern "C" void ggml_cuda_k3_launch_p2p_swap_rows_i32(
        int32_t * dst_peer_rows,
        const int32_t * src_my_rows,
        int64_t n_elems,
        uint32_t * d_my_gen,
        volatile uint32_t * d_peer_flag,
        volatile uint32_t * d_my_flag,
        cudaStream_t stream) {
    if (n_elems <= 0) {
        return;
    }
    k3_p2p_swap_rows_i32_graph_kernel<<<1, 256, 0, stream>>>(
        dst_peer_rows, src_my_rows, n_elems, d_my_gen, d_peer_flag, d_my_flag);
}
