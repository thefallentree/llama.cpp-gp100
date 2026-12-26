#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "mm.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "mmid-f16-sm60.cuh"
#include "mmid-iq-sm60.cuh"
#include "mmid-mxfp4-sm60.cuh"
#include "moe-host.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "mmvq-kquant-sm60.cuh"
#include "mmid-f16-sm60.cuh"
#include "mmid-kq-sm60.cuh"
#include "mmid-iq-sm60.cuh"
#include "cold-kq.cuh"
#include "moe-host.cuh"
#include "fn-engine.cuh"
#include "fn-moe-kq.cuh"
#include "mm-small-k.cuh"
#include "mm-small-m.cuh"
#include "mmvq-f16-sm60.cuh"
#include "fn-nemochonk.cuh"

static inline bool ggml_cuda_any_fn_planar(const ggml_tensor * t) {
    return ggml_cuda_fn_planar(t) || ggml_cuda_fn_nm_planar(t);
}

static inline void ggml_cuda_any_fn_dequantize(const ggml_tensor * src0, void * dst, ggml_type dst_type, cudaStream_t stream) {
    if (ggml_cuda_fn_nm_planar(src0)) {
        ggml_cuda_fn_nm_dequantize(src0, dst, dst_type, stream);
    } else {
        ggml_cuda_fn_dequantize(src0, dst, dst_type, stream);
    }
}

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <tuple>

#include <functional>
#include <mutex>
#include <unordered_map>

static std::mutex & ggml_cuda_multi_mm_key_mutex() {
    static std::mutex * mtx = new std::mutex();
    return *mtx;
}

static constexpr int GGML_CUDA_MAX_MULTI_MM = 6;

struct ggml_cuda_multi_mm_cache_key {
    int                   k                            = 0;
    int64_t               K                            = 0;
    ggml_backend_buffer_t buffer[GGML_CUDA_MAX_MULTI_MM] = {};
    const void *          data[GGML_CUDA_MAX_MULTI_MM]   = {};
    int64_t               ne01[GGML_CUDA_MAX_MULTI_MM]   = {};
    ggml_type             type[GGML_CUDA_MAX_MULTI_MM]   = {};

    bool operator==(const ggml_cuda_multi_mm_cache_key & o) const {
        if (k != o.k || K != o.K) {
            return false;
        }
        for (int i = 0; i < k; ++i) {
            if (buffer[i] != o.buffer[i] || data[i] != o.data[i] ||
                    ne01[i] != o.ne01[i] || type[i] != o.type[i]) {
                return false;
            }
        }
        return true;
    }
};

struct ggml_cuda_multi_mm_key_record {
    const ggml_cuda_q5_0_f16_cache_state * state;
    ggml_cuda_multi_mm_cache_key           key;
};

static std::unordered_map<uintptr_t, ggml_cuda_multi_mm_key_record> & ggml_cuda_multi_mm_key_map() {
    static auto * map = new std::unordered_map<uintptr_t, ggml_cuda_multi_mm_key_record>();
    return *map;
}

static uintptr_t ggml_cuda_multi_mm_next_id() {
    static uintptr_t next_id = 1;
    return next_id++;
}

static const void * ggml_cuda_multi_mm_key_insert(
        const ggml_cuda_q5_0_f16_cache_state * state,
        const ggml_cuda_multi_mm_cache_key & key) {
    std::lock_guard<std::mutex> lock(ggml_cuda_multi_mm_key_mutex());
    const uintptr_t id = ggml_cuda_multi_mm_next_id();
    ggml_cuda_multi_mm_key_map()[id] = { state, key };
    return reinterpret_cast<const void *>(id);
}

static bool ggml_cuda_multi_mm_key_lookup_unlocked(
        const ggml_cuda_q5_0_f16_cache_state * state,
        const void * tag,
        ggml_cuda_multi_mm_cache_key & out_key) {
    const auto & map = ggml_cuda_multi_mm_key_map();
    const auto it = map.find(reinterpret_cast<uintptr_t>(tag));
    if (it != map.end() && it->second.state == state) {
        out_key = it->second.key;
        return true;
    }
    return false;
}

static void ggml_cuda_multi_mm_key_erase(const void * tag) {
    std::lock_guard<std::mutex> lock(ggml_cuda_multi_mm_key_mutex());
    ggml_cuda_multi_mm_key_map().erase(reinterpret_cast<uintptr_t>(tag));
}

static void ggml_cuda_multi_mm_keys_clear_state(const ggml_cuda_q5_0_f16_cache_state * state) {
    std::lock_guard<std::mutex> lock(ggml_cuda_multi_mm_key_mutex());
    auto & map = ggml_cuda_multi_mm_key_map();
    for (auto it = map.begin(); it != map.end(); ) {
        if (it->second.state == state) {
            it = map.erase(it);
        } else {
            ++it;
        }
    }
}

static inline size_t ggml_cuda_hash_combine(size_t h, size_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

struct ggml_cuda_q5_0_single_lookup_key {
    ggml_backend_buffer_t buffer = nullptr;
    const void *          data   = nullptr;
    int64_t               ne[4]  = { 0, 0, 0, 0 };
    cudaStream_t          stream = nullptr;

    bool operator==(const ggml_cuda_q5_0_single_lookup_key & o) const {
        return buffer == o.buffer &&
               data   == o.data   &&
               ne[0]  == o.ne[0]  &&
               ne[1]  == o.ne[1]  &&
               ne[2]  == o.ne[2]  &&
               ne[3]  == o.ne[3]  &&
               stream == o.stream;
    }
};

struct ggml_cuda_q5_0_single_lookup_key_hash {
    size_t operator()(const ggml_cuda_q5_0_single_lookup_key & k) const {
        size_t h = 0;
        h = ggml_cuda_hash_combine(h, std::hash<const void *>{}(k.buffer));
        h = ggml_cuda_hash_combine(h, std::hash<const void *>{}(k.data));
        for (int i = 0; i < 4; ++i) {
            h = ggml_cuda_hash_combine(h, std::hash<int64_t>{}(k.ne[i]));
        }
        h = ggml_cuda_hash_combine(h, std::hash<const void *>{}(k.stream));
        return h;
    }
};

struct ggml_cuda_multi_mm_lookup_key {
    ggml_cuda_multi_mm_cache_key key;
    cudaStream_t                 stream = nullptr;

    bool operator==(const ggml_cuda_multi_mm_lookup_key & o) const {
        return stream == o.stream && key == o.key;
    }
};

struct ggml_cuda_multi_mm_lookup_key_hash {
    size_t operator()(const ggml_cuda_multi_mm_lookup_key & lk) const {
        size_t h = 0;
        h = ggml_cuda_hash_combine(h, std::hash<int>{}(lk.key.k));
        h = ggml_cuda_hash_combine(h, std::hash<int64_t>{}(lk.key.K));
        for (int i = 0; i < lk.key.k; ++i) {
            h = ggml_cuda_hash_combine(h, std::hash<const void *>{}(lk.key.buffer[i]));
            h = ggml_cuda_hash_combine(h, std::hash<const void *>{}(lk.key.data[i]));
            h = ggml_cuda_hash_combine(h, std::hash<int64_t>{}(lk.key.ne01[i]));
            h = ggml_cuda_hash_combine(h, std::hash<int>{}((int) lk.key.type[i]));
        }
        h = ggml_cuda_hash_combine(h, std::hash<const void *>{}(lk.stream));
        return h;
    }
};

struct ggml_cuda_q5_0_f16_cache_index {
    std::unordered_map<ggml_cuda_q5_0_single_lookup_key, size_t, ggml_cuda_q5_0_single_lookup_key_hash> single_map;
    std::unordered_map<ggml_cuda_multi_mm_lookup_key,    size_t, ggml_cuda_multi_mm_lookup_key_hash>    multi_map;
};

static std::mutex & ggml_cuda_q5_0_cache_mutex() {
    static std::mutex * mtx = new std::mutex();
    return *mtx;
}

static std::unordered_map<const ggml_cuda_q5_0_f16_cache_state *, ggml_cuda_q5_0_f16_cache_index> & ggml_cuda_q5_0_index_map() {
    static auto * map = new std::unordered_map<const ggml_cuda_q5_0_f16_cache_state *, ggml_cuda_q5_0_f16_cache_index>();
    return *map;
}

static std::vector<ggml_cuda_q5_0_f16_cache_state *> & ggml_cuda_q5_0_cache_registry() {
    static std::vector<ggml_cuda_q5_0_f16_cache_state *> * reg = new std::vector<ggml_cuda_q5_0_f16_cache_state *>();
    return *reg;
}

static void ggml_cuda_q5_0_index_rebuild_unlocked(const ggml_cuda_q5_0_f16_cache_state * state) {
    auto & idx = ggml_cuda_q5_0_index_map()[state];
    idx.single_map.clear();
    idx.multi_map.clear();
    std::lock_guard<std::mutex> key_lock(ggml_cuda_multi_mm_key_mutex());
    for (size_t i = 0; i < state->entries.size(); ++i) {
        const auto & e = state->entries[i];
        if (e.ptr == nullptr) {
            continue;
        }
        if (e.buffer != nullptr) {
            ggml_cuda_q5_0_single_lookup_key sk;
            sk.buffer = e.buffer;
            sk.data   = e.data;
            sk.ne[0]  = e.ne[0];
            sk.ne[1]  = e.ne[1];
            sk.ne[2]  = e.ne[2];
            sk.ne[3]  = e.ne[3];
            sk.stream = e.stream;
            idx.single_map[sk] = i;
        } else {
            ggml_cuda_multi_mm_lookup_key mk;
            if (ggml_cuda_multi_mm_key_lookup_unlocked(state, e.data, mk.key)) {
                mk.stream = e.stream;
                idx.multi_map[mk] = i;
            }
        }
    }
}

static void ggml_cuda_q5_0_index_rebuild(const ggml_cuda_q5_0_f16_cache_state * state) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    ggml_cuda_q5_0_index_rebuild_unlocked(state);
}

static int ggml_cuda_q5_0_index_find_single(
        const ggml_cuda_q5_0_f16_cache_state * state,
        const ggml_cuda_q5_0_single_lookup_key & key) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    auto & imap = ggml_cuda_q5_0_index_map();
    const auto sit = imap.find(state);
    if (sit == imap.end()) {
        return -1;
    }
    const auto it = sit->second.single_map.find(key);
    if (it != sit->second.single_map.end() && it->second < state->entries.size()) {
        const auto & e = state->entries[it->second];
        if (e.ptr != nullptr && e.buffer == key.buffer && e.data == key.data &&
                e.ne[0] == key.ne[0] && e.ne[1] == key.ne[1] &&
                e.ne[2] == key.ne[2] && e.ne[3] == key.ne[3] &&
                e.stream == key.stream) {
            return (int) it->second;
        }
    }
    return -1;
}

static void ggml_cuda_q5_0_index_insert_single(
        const ggml_cuda_q5_0_f16_cache_state * state,
        const ggml_cuda_q5_0_single_lookup_key & key,
        const size_t entry_idx) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    ggml_cuda_q5_0_index_map()[state].single_map[key] = entry_idx;
}

static int ggml_cuda_q5_0_index_find_multi(
        const ggml_cuda_q5_0_f16_cache_state * state,
        const ggml_cuda_multi_mm_lookup_key & key) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    auto & imap = ggml_cuda_q5_0_index_map();
    const auto sit = imap.find(state);
    if (sit == imap.end()) {
        return -1;
    }
    const auto it = sit->second.multi_map.find(key);
    if (it != sit->second.multi_map.end() && it->second < state->entries.size()) {
        const auto & e = state->entries[it->second];
        if (e.ptr != nullptr && e.buffer == nullptr && e.stream == key.stream) {
            return (int) it->second;
        }
    }
    return -1;
}

static void ggml_cuda_q5_0_index_insert_multi(
        const ggml_cuda_q5_0_f16_cache_state * state,
        const ggml_cuda_multi_mm_lookup_key & key,
        const size_t entry_idx) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    ggml_cuda_q5_0_index_map()[state].multi_map[key] = entry_idx;
}

void ggml_cuda_q5_0_cache_register(ggml_cuda_q5_0_f16_cache_state * state) {
    if (state == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    auto & reg = ggml_cuda_q5_0_cache_registry();
    if (std::find(reg.begin(), reg.end(), state) == reg.end()) {
        reg.push_back(state);
    }
}

void ggml_cuda_q5_0_cache_unregister(ggml_cuda_q5_0_f16_cache_state * state) {
    if (state == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    ggml_cuda_q5_0_index_map().erase(state);
    ggml_cuda_multi_mm_keys_clear_state(state);
    auto & reg = ggml_cuda_q5_0_cache_registry();
    reg.erase(std::remove(reg.begin(), reg.end(), state), reg.end());
}

extern "C" void ggml_cuda_release_q5_0_f16_cache_device(int device) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!have_prev) {
        (void) cudaGetLastError();
    }
    for (ggml_cuda_q5_0_f16_cache_state * state : ggml_cuda_q5_0_cache_registry()) {
        if (state == nullptr) {
            continue;
        }
        if (device >= 0 && state->device != device) {
            continue;
        }
        bool has_releasable = (state->slab_ptr != nullptr);
        if (!has_releasable) {
            for (const auto & e : state->entries) {
                if (e.ptr != nullptr && !e.pinned) {
                    has_releasable = true;
                    break;
                }
            }
        }
        if (!has_releasable) {
            continue;
        }
        if (state->device >= 0) {
            ggml_cuda_set_device(state->device);
        }
        // Drain any in-flight cuBLAS HGEMM reading the slab before freeing.
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
        }
        std::vector<ggml_cuda_q5_0_f16_cache_entry> kept;
        kept.reserve(state->entries.size());
        size_t kept_bytes = 0;
        for (auto & e : state->entries) {
            if (e.pinned && e.ptr != nullptr && !e.from_slab) {
                kept.push_back(e);
                kept_bytes += e.cap;
            } else {
                if (e.buffer == nullptr && e.data != nullptr) {
                    ggml_cuda_multi_mm_key_erase(e.data);
                }
                if (e.ptr != nullptr && !e.from_slab) {
                    cudaFree(e.ptr);
                }
                e.ptr = nullptr;
            }
        }
        state->entries.swap(kept);
        state->used_bytes = kept_bytes;
        if (state->slab_ptr != nullptr) {
            cudaFree(state->slab_ptr);
            state->slab_ptr = nullptr;
        }
        state->slab_cap   = 0;
        state->slab_off   = 0;
        state->slab_tried = false;
        if (state->entries.empty()) {
            ggml_cuda_q5_0_index_map().erase(state);
            ggml_cuda_multi_mm_keys_clear_state(state);
            state->clock = 0;
        } else {
            ggml_cuda_q5_0_index_rebuild_unlocked(state);
        }
    }
    if (have_prev && prev_dev >= 0) {
        cudaSetDevice(prev_dev);
    }
}

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cublasLt.h>
#include <dlfcn.h>

// GGML_CUDA_CUBLASLT=1: single (non-batched) cuBLAS GEMMs run through cublasLt with in-place split-K reduction masked out.
struct ggml_cuda_lt_fns {
    bool ok = false;
    decltype(&cublasLtMatmulDescCreate)            desc_create;
    decltype(&cublasLtMatmulDescSetAttribute)      desc_set;
    decltype(&cublasLtMatrixLayoutCreate)          layout_create;
    decltype(&cublasLtMatmulPreferenceCreate)      pref_create;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set;
    decltype(&cublasLtMatmulPreferenceDestroy)     pref_destroy;
    decltype(&cublasLtMatmulAlgoGetHeuristic)      heuristic;
    decltype(&cublasLtMatmul)                      matmul;
    ggml_cuda_lt_fns() {
        void * h = dlopen("libcublasLt.so.12", RTLD_NOW | RTLD_GLOBAL);
        if (h == nullptr) {
            h = dlopen("libcublasLt.so", RTLD_NOW | RTLD_GLOBAL);
        }
        if (h == nullptr) {
            GGML_LOG_WARN("%s: libcublasLt not found: %s\n", __func__, dlerror());
            return;
        }
#define GGML_CUDA_LT_SYM(f, n) f = (decltype(f)) dlsym(h, n); if (f == nullptr) { GGML_LOG_WARN("%s: no %s\n", __func__, n); return; }
        GGML_CUDA_LT_SYM(desc_create,   "cublasLtMatmulDescCreate");
        GGML_CUDA_LT_SYM(desc_set,      "cublasLtMatmulDescSetAttribute");
        GGML_CUDA_LT_SYM(layout_create, "cublasLtMatrixLayoutCreate");
        GGML_CUDA_LT_SYM(pref_create,   "cublasLtMatmulPreferenceCreate");
        GGML_CUDA_LT_SYM(pref_set,      "cublasLtMatmulPreferenceSetAttribute");
        GGML_CUDA_LT_SYM(pref_destroy,  "cublasLtMatmulPreferenceDestroy");
        GGML_CUDA_LT_SYM(heuristic,     "cublasLtMatmulAlgoGetHeuristic");
        GGML_CUDA_LT_SYM(matmul,        "cublasLtMatmul");
#undef GGML_CUDA_LT_SYM
        ok = true;
    }
};

struct ggml_cuda_lt_plan {
    cublasLtMatmulDesc_t   desc  = nullptr;
    cublasLtMatrixLayout_t adesc = nullptr, bdesc = nullptr, cdesc = nullptr;
    cublasLtMatmulAlgo_t   algo;
    size_t                 ws    = 0;
    bool                   ok    = false;
};

static bool ggml_cuda_lt_enabled() {
    static const bool enabled = getenv("GGML_CUDA_CUBLASLT") != nullptr && atoi(getenv("GGML_CUDA_CUBLASLT")) != 0;
    return enabled;
}

static bool ggml_cuda_lt_gemm(ggml_backend_cuda_context & ctx, int m, int n, int k, const void * alpha,
        const void * a, cudaDataType_t ta, int64_t lda, const void * b, cudaDataType_t tb, int64_t ldb,
        const void * beta, void * c, cudaDataType_t tc, int64_t ldc, cublasComputeType_t comp) {
    static ggml_cuda_lt_fns lt;
    if (!lt.ok) {
        return false;
    }
    static const uint32_t mask = getenv("GGML_CUDA_CUBLASLT_MASK") != nullptr ? (uint32_t) atoi(getenv("GGML_CUDA_CUBLASLT_MASK")) :
            (uint32_t) (CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE);
    cublasHandle_t handle = ctx.cublas_handle();
    void * ws = ctx.cublas_workspaces[ctx.device][ctx.curr_stream_no];
    const size_t ws_size = ctx.cublas_workspace_sizes[ctx.device];
    using key_t = std::tuple<int, int, int, int, int64_t, int64_t, int64_t, int, int, int, int>;
    static std::map<key_t, ggml_cuda_lt_plan> plans[GGML_CUDA_MAX_DEVICES];
    const key_t key(m, n, k, ctx.curr_stream_no, lda, ldb, ldc, (int) ta, (int) tb, (int) tc, (int) comp);
    auto it = plans[ctx.device].find(key);
    if (it == plans[ctx.device].end()) {
        ggml_cuda_lt_plan p;
        const cudaDataType_t scale = comp == CUBLAS_COMPUTE_16F ? CUDA_R_16F : CUDA_R_32F;
        const cublasOperation_t opt = CUBLAS_OP_T, opn = CUBLAS_OP_N;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res = {};
        int n_res = 0;
        bool ok = lt.desc_create(&p.desc, comp, scale) == CUBLAS_STATUS_SUCCESS &&
                  lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opt, sizeof(opt)) == CUBLAS_STATUS_SUCCESS &&
                  lt.desc_set(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opn, sizeof(opn)) == CUBLAS_STATUS_SUCCESS &&
                  lt.layout_create(&p.adesc, ta, k, m, lda) == CUBLAS_STATUS_SUCCESS &&
                  lt.layout_create(&p.bdesc, tb, k, n, ldb) == CUBLAS_STATUS_SUCCESS &&
                  lt.layout_create(&p.cdesc, tc, m, n, ldc) == CUBLAS_STATUS_SUCCESS &&
                  lt.pref_create(&pref) == CUBLAS_STATUS_SUCCESS &&
                  lt.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)) == CUBLAS_STATUS_SUCCESS &&
                  lt.pref_set(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS &&
                  lt.heuristic((cublasLtHandle_t) handle, p.desc, p.adesc, p.bdesc, p.cdesc, p.cdesc, pref, 1, &res, &n_res) == CUBLAS_STATUS_SUCCESS &&
                  n_res > 0 && res.state == CUBLAS_STATUS_SUCCESS;
        if (pref != nullptr) {
            lt.pref_destroy(pref);
        }
        if (ok) {
            p.algo = res.algo;
            p.ws   = res.workspaceSize;
            p.ok   = true;
        } else {
            static int n_warn = 0;
            if (n_warn++ < 4) {
                GGML_LOG_WARN("%s: dev%d no cublasLt algo for m %d n %d k %d types %d/%d/%d comp %d (mask %u): legacy call\n",
                              __func__, ctx.device, m, n, k, (int) ta, (int) tb, (int) tc, (int) comp, mask);
            }
        }
        it = plans[ctx.device].emplace(key, p).first;
    }
    const ggml_cuda_lt_plan & p = it->second;
    if (!p.ok) {
        return false;
    }
    CUBLAS_CHECK(lt.matmul((cublasLtHandle_t) handle, p.desc, alpha, a, p.adesc, b, p.bdesc, beta, c, p.cdesc, c, p.cdesc,
                           &p.algo, ws, ws_size, ctx.stream()));
    return true;
}
#else
static bool ggml_cuda_lt_enabled() { return false; }
static bool ggml_cuda_lt_gemm(ggml_backend_cuda_context &, int, int, int, const void *, const void *, cudaDataType_t, int64_t,
        const void *, cudaDataType_t, int64_t, const void *, void *, cudaDataType_t, int64_t, cublasComputeType_t) { return false; }
#endif


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Phase-1 verified cuBLAS FP16 GEMM algorithm table for Pascal GP100 (sm_60).
// Env kill-switch: GGML_CUDA_SM60_HGEMM (default 1, 0 disables).
static cublasGemmAlgo_t ggml_cuda_sm60_hgemm_algo(const int64_t M, const int64_t N, const int64_t K) {
    if (N <= 512) {
        if (M >= 6144 && K == 3072) {
            return CUBLAS_GEMM_ALGO3;
        }
        if (M == 4608 || K == 6144) {
            return CUBLAS_GEMM_ALGO6;
        }
        if (M == 3072 && K <= 2048) {
            return CUBLAS_GEMM_ALGO2;
        }
        return CUBLAS_GEMM_ALGO5;
    }
    if (N <= 1024) {
        if (M == 4608 || M == 2304 || M == 1536 || (M == 1024 && K == 3072) || M == 768 || M == 704 || M == 640 || M == 512 || M == 256 || K == 6144) {
            return CUBLAS_GEMM_ALGO5;
        }
        if (M == 2048 || M == 6144) {
            return CUBLAS_GEMM_ALGO6;
        }
        if ((M == 1280 || M == 3072) && K == 3072) {
            return CUBLAS_GEMM_ALGO1;
        }
        if (M == 3072 && K == 256) {
            return CUBLAS_GEMM_ALGO3;
        }
        if (M == 3072 && (K == 640 || K == 768 || K == 2048)) {
            return CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        }
        return CUBLAS_GEMM_DEFAULT;
    }
    if (M == 2304 || M == 1536 || M == 768 || M == 704 || M == 640 || M == 512 || K == 6144) {
        return CUBLAS_GEMM_ALGO5;
    }
    if (M == 2048 || (M == 3072 && K == 2048)) {
        return CUBLAS_GEMM_ALGO6;
    }
    if (M == 3072 && K == 768) {
        return CUBLAS_GEMM_ALGO3;
    }
    return CUBLAS_GEMM_DEFAULT_TENSOR_OP;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static size_t ggml_cuda_q5_0_cache_secondary_budget_bytes() {
    static const size_t budget = []() -> size_t {
        const char * v = getenv("GGML_CUDA_Q5_0_F16_CACHE_SECONDARY_MB");
        const long long mb = v != nullptr ? atoll(v) : 32;
        return mb > 0 ? (size_t) mb * (1024ull * 1024ull) : 0;
    }();
    return budget;
}

static bool ggml_cuda_q5_0_cache_has_other_slab_on_device(const ggml_cuda_q5_0_f16_cache_state * self) {
    std::lock_guard<std::mutex> lock(ggml_cuda_q5_0_cache_mutex());
    for (const ggml_cuda_q5_0_f16_cache_state * s : ggml_cuda_q5_0_cache_registry()) {
        if (s != nullptr && s != self && s->device == self->device && s->slab_ptr != nullptr) {
            return true;
        }
    }
    return false;
}

static size_t ggml_cuda_q5_0_cache_budget_bytes() {
    static const size_t budget = []() -> size_t {
        const char * v = getenv("GGML_CUDA_Q5_0_F16_CACHE_MB");
        const long long mb = v != nullptr ? atoll(v) : 1536;
        return mb > 0 ? (size_t) mb * (1024ull * 1024ull) : 0;
    }();
    return budget;
}

static size_t ggml_cuda_q5_0_cache_min_free_bytes() {
    static const size_t min_free = []() -> size_t {
        const char * v = getenv("GGML_CUDA_Q5_0_F16_CACHE_MIN_FREE_MB");
        const long long mb = v != nullptr ? atoll(v) : 1024;
        return mb > 0 ? (size_t) mb * (1024ull * 1024ull) : 0;
    }();
    return min_free;
}

static bool ggml_cuda_q5_0_cache_slab_enabled() {
    static const bool enabled = []() -> bool {
        const char * v = getenv("GGML_CUDA_Q5_0_F16_SLAB");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

bool ggml_cuda_q8_0_small_f16_cache_enabled() {
    static const bool enabled = []() -> bool {
        const char * v = getenv("GGML_CUDA_Q8_0_SMALL_F16_CACHE");
        return v == nullptr || atoi(v) != 0;
    }();
    return enabled;
}

static void ggml_cuda_q5_0_cache_alloc_slot(
        ggml_backend_cuda_context & ctx,
        const size_t aligned_nbytes,
        const size_t nbytes_f16,
        cudaStream_t main_stream,
        char * & reuse_ptr,
        size_t & reuse_cap,
        bool   & reuse_from_slab) {
    const size_t q5_0_cache_budget_bytes   = ggml_cuda_q5_0_cache_has_other_slab_on_device(&ctx.q5_0_f16_cache)
        ? std::min(ggml_cuda_q5_0_cache_budget_bytes(), ggml_cuda_q5_0_cache_secondary_budget_bytes())
        : ggml_cuda_q5_0_cache_budget_bytes();
    const size_t q5_0_cache_min_free_bytes = ggml_cuda_q5_0_cache_min_free_bytes();
    const bool   q5_0_cache_slab_enabled   = ggml_cuda_q5_0_cache_slab_enabled();
    auto & cache = ctx.q5_0_f16_cache;
    reuse_ptr       = nullptr;
    reuse_cap       = 0;
    reuse_from_slab = false;

    if (q5_0_cache_slab_enabled) {
        // Single bump-allocated slab avoids per-tensor cudaMemGetInfo/cudaMalloc storms.
        if (!cache.slab_tried) {
            cache.slab_tried = true;
            ggml_cuda_set_device(ctx.device);
            size_t free_b = 0;
            size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                size_t want = (free_b > q5_0_cache_min_free_bytes)
                    ? std::min(q5_0_cache_budget_bytes, free_b - q5_0_cache_min_free_bytes)
                    : 0;
                want &= ~(size_t) 255;
                if (want >= aligned_nbytes) {
                    void * p = nullptr;
                    if (cudaMalloc(&p, want) == cudaSuccess) {
                        cache.slab_ptr = reinterpret_cast<char *>(p);
                        cache.slab_cap = want;
                        cache.slab_off = 0;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }

        if (cache.slab_ptr != nullptr) {
            if (aligned_nbytes <= cache.slab_cap - cache.slab_off) {
                reuse_ptr       = cache.slab_ptr + cache.slab_off;
                reuse_cap       = aligned_nbytes;
                reuse_from_slab = true;
                cache.slab_off += aligned_nbytes;
            } else {
                // Slab full: reuse the smallest/oldest fitting slab entry (never cudaFree).
                int best_idx = -1;
                for (size_t i = 0; i < cache.entries.size(); ++i) {
                    const auto & e = cache.entries[i];
                    if (e.ptr != nullptr && !e.pinned && e.from_slab && e.cap >= aligned_nbytes && e.stream == main_stream) {
                        if (best_idx < 0 ||
                                e.cap < cache.entries[best_idx].cap ||
                                (e.cap == cache.entries[best_idx].cap &&
                                 e.last_use < cache.entries[best_idx].last_use)) {
                            best_idx = (int) i;
                        }
                    }
                }
                if (best_idx >= 0) {
                    if (cache.entries[best_idx].buffer == nullptr) {
                        ggml_cuda_multi_mm_key_erase(cache.entries[best_idx].data);
                    }
                    reuse_ptr       = cache.entries[best_idx].ptr;
                    reuse_cap       = cache.entries[best_idx].cap;
                    reuse_from_slab = true;
                    cache.used_bytes -= reuse_cap;
                    cache.entries.erase(cache.entries.begin() + best_idx);
                    ggml_cuda_q5_0_index_rebuild(&cache);
                }
            }
        }
    } else {
        ggml_cuda_set_device(ctx.device);
        size_t free_b = 0;
        size_t total_b = 0;
        const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        if (!mem_ok) {
            (void) cudaGetLastError();
        }
        const bool graphs_exist =
#ifdef USE_CUDA_GRAPH
            ctx.any_cuda_graph_has_instance();
#else
            false;
#endif
        if (mem_ok) {
            if (graphs_exist) {
                // Never cudaFree while CUDA graphs exist (and retiring does not reclaim VRAM):
                // reuse the oldest fitting slot if we cannot allocate fresh within budget/headroom.
                const bool can_alloc_fresh =
                    (cache.used_bytes + nbytes_f16 <= q5_0_cache_budget_bytes) &&
                    (free_b >= q5_0_cache_min_free_bytes) &&
                    (free_b - q5_0_cache_min_free_bytes >= nbytes_f16);
                if (!can_alloc_fresh) {
                    int best_idx = -1;
                    for (size_t i = 0; i < cache.entries.size(); ++i) {
                        const auto & e = cache.entries[i];
                        if (e.ptr != nullptr && !e.pinned && !e.from_slab && e.cap >= nbytes_f16 && e.stream == main_stream) {
                            if (best_idx < 0 ||
                                    e.cap < cache.entries[best_idx].cap ||
                                    (e.cap == cache.entries[best_idx].cap &&
                                     e.last_use < cache.entries[best_idx].last_use)) {
                                best_idx = (int) i;
                            }
                        }
                    }
                    if (best_idx >= 0) {
                        if (cache.entries[best_idx].buffer == nullptr) {
                            ggml_cuda_multi_mm_key_erase(cache.entries[best_idx].data);
                        }
                        reuse_ptr = cache.entries[best_idx].ptr;
                        reuse_cap = cache.entries[best_idx].cap;
                        cache.used_bytes -= reuse_cap;
                        cache.entries.erase(cache.entries.begin() + best_idx);
                        ggml_cuda_q5_0_index_rebuild(&cache);
                    }
                }
            } else {
                while (!cache.entries.empty() &&
                        ((cache.used_bytes + nbytes_f16 > q5_0_cache_budget_bytes) ||
                         (free_b < q5_0_cache_min_free_bytes) ||
                         (free_b - q5_0_cache_min_free_bytes < nbytes_f16))) {
                    int lru_idx = -1;
                    for (size_t i = 0; i < cache.entries.size(); ++i) {
                        if (!cache.entries[i].pinned && !cache.entries[i].from_slab &&
                                (lru_idx < 0 || cache.entries[i].last_use < cache.entries[lru_idx].last_use)) {
                            lru_idx = (int) i;
                        }
                    }
                    if (lru_idx < 0) {
                        break;
                    }
                    auto e = cache.entries[lru_idx];
                    if (e.buffer == nullptr) {
                        ggml_cuda_multi_mm_key_erase(e.data);
                    }
                    cache.entries.erase(cache.entries.begin() + lru_idx);
                    ggml_cuda_q5_0_index_rebuild(&cache);
                    cache.used_bytes -= e.cap;
                    if (reuse_ptr == nullptr &&
                            e.cap >= nbytes_f16 &&
                            e.cap <= nbytes_f16 * 2 &&
                            e.stream == main_stream) {
                        reuse_ptr = e.ptr;
                        reuse_cap = e.cap;
                        break;
                    }
                    CUDA_CHECK(cudaFree(e.ptr));
                    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                        (void) cudaGetLastError();
                        free_b = 0;
                        break;
                    }
                }
            }

            if (reuse_ptr == nullptr &&
                    cache.used_bytes + nbytes_f16 <= q5_0_cache_budget_bytes &&
                    free_b >= q5_0_cache_min_free_bytes &&
                    free_b - q5_0_cache_min_free_bytes >= nbytes_f16) {
                void * new_ptr = nullptr;
                if (cudaMalloc(&new_ptr, nbytes_f16) == cudaSuccess) {
                    reuse_ptr = reinterpret_cast<char *>(new_ptr);
                    reuse_cap = nbytes_f16;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    }
}

static constexpr int64_t GGML_CUDA_Q8_0_SMALL_F16_MAX_ROWS = 128;

static bool ggml_cuda_q8_0_small_f16_weight_ok(const ggml_tensor * w) {
    return w != nullptr &&
           w->type == GGML_TYPE_Q8_0 &&
           w->data != nullptr &&
           w->buffer != nullptr &&
           ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           w->ne[0] >= 64 && (w->ne[0] % 64) == 0 &&
           w->ne[1] >= 1 && w->ne[1] <= GGML_CUDA_Q8_0_SMALL_F16_MAX_ROWS &&
           w->ne[2] == 1 && w->ne[3] == 1 &&
           ggml_is_contiguously_allocated(w) &&
           ggml_is_contiguous(w) &&
           w->nb[0] == sizeof(block_q8_0) &&
           w->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, w->ne[0]) &&
           (((uintptr_t) w->data) % 4) == 0;
}

// Look up or populate a pinned FP16 copy of a small Q8_0 model weight (ne[1] <= 128, e.g. GDN beta/alpha [3072,4],
// MQA indexer_attn_k [3072,128], indexer_proj [3072,4]). Uses exact Q8_0 -> F16 dequant (d * qs[i] via convert.cu),
// shares q5_0_f16_cache budget & headroom, and pins entries outside the releasable prefill slab so captured decode
// CUDA graphs never dangle if ggml_cuda_release_q5_0_f16_cache_device() reclaims prefill VRAM for vision/OOM.
static const half * ggml_cuda_q8_0_small_f16_cache_get(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        cudaStream_t stream,
        const bool allow_populate) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_q8_0_small_f16_cache_enabled() ||
            ctx.curr_stream_no != 0 ||
            !ggml_cuda_q8_0_small_f16_weight_ok(w) ||
            ggml_cuda_any_fn_planar(w)) {
        return nullptr;
    }
    const size_t budget        = ggml_cuda_q5_0_cache_budget_bytes();
    const size_t min_free      = ggml_cuda_q5_0_cache_min_free_bytes();
    const size_t pinned_budget = (size_t) 16 << 20;
    const size_t pinned_min_free = std::min<size_t>(min_free, (size_t) 256 << 20);
    const int64_t nelem        = ggml_nelements(w);
    if (budget == 0 || nelem <= 0 || (size_t) nelem > (SIZE_MAX - 255) / sizeof(half)) {
        return nullptr;
    }
    const size_t nbytes_f16     = (size_t) nelem * sizeof(half);
    const size_t aligned_nbytes = (nbytes_f16 + 255) & ~(size_t) 255;
    if (aligned_nbytes > pinned_budget) {
        return nullptr;
    }
    auto & cache = ctx.q5_0_f16_cache;
    if (cache.device != -1 && cache.device != ctx.device) {
        return nullptr;
    }
    if (cache.device == -1) {
        cache.device = ctx.device;
    }

    ggml_cuda_q5_0_single_lookup_key skey;
    skey.buffer = w->buffer;
    skey.data   = w->data;
    skey.ne[0]  = w->ne[0];
    skey.ne[1]  = w->ne[1];
    skey.ne[2]  = w->ne[2];
    skey.ne[3]  = w->ne[3];
    skey.stream = stream;
    const int hit_idx = ggml_cuda_q5_0_index_find_single(&cache, skey);
    if (hit_idx >= 0) {
        auto & e = cache.entries[hit_idx];
        if (!e.pinned || e.ptr == nullptr) {
            return nullptr;
        }
        e.last_use = ++cache.clock;
        return reinterpret_cast<const half *>(e.ptr);
    }
    if (!allow_populate) {
        return nullptr;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return nullptr;
    }

    ggml_cuda_set_device(ctx.device);
    size_t free_b  = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    size_t pinned_used = 0;
    for (size_t i = 0; i < cache.entries.size(); ++i) {
        if (cache.entries[i].pinned) {
            pinned_used += cache.entries[i].cap;
        }
    }
    if (pinned_used + aligned_nbytes > pinned_budget) {
        return nullptr;
    }
    const bool graphs_exist =
#ifdef USE_CUDA_GRAPH
        ctx.any_cuda_graph_has_instance();
#else
        false;
#endif
    if (!graphs_exist) {
        while ((free_b < pinned_min_free) ||
               (free_b - pinned_min_free < aligned_nbytes)) {
            int lru_idx = -1;
            for (size_t i = 0; i < cache.entries.size(); ++i) {
                if (!cache.entries[i].pinned && !cache.entries[i].from_slab &&
                        (lru_idx < 0 || cache.entries[i].last_use < cache.entries[lru_idx].last_use)) {
                    lru_idx = (int) i;
                }
            }
            if (lru_idx < 0) {
                break;
            }
            auto e = cache.entries[lru_idx];
            if (e.buffer == nullptr) {
                ggml_cuda_multi_mm_key_erase(e.data);
            }
            cache.entries.erase(cache.entries.begin() + lru_idx);
            ggml_cuda_q5_0_index_rebuild(&cache);
            cache.used_bytes -= e.cap;
            CUDA_CHECK(cudaFree(e.ptr));
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                free_b = 0;
                break;
            }
        }
    }
    if (free_b < pinned_min_free || free_b - pinned_min_free < aligned_nbytes) {
        return nullptr;
    }

    void * new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, aligned_nbytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }

    const auto convert_func = ggml_get_to_fp16_cuda(GGML_TYPE_Q8_0);
    GGML_ASSERT(convert_func != nullptr);
    convert_func(w->data, reinterpret_cast<half *>(new_ptr), nelem, stream);

    ggml_backend_cuda_context::q5_0_f16_cache_entry entry;
    entry.ptr       = reinterpret_cast<char *>(new_ptr);
    entry.cap       = aligned_nbytes;
    entry.buffer    = w->buffer;
    entry.data      = w->data;
    entry.ne[0]     = w->ne[0];
    entry.ne[1]     = w->ne[1];
    entry.ne[2]     = w->ne[2];
    entry.ne[3]     = w->ne[3];
    entry.stream    = stream;
    entry.last_use  = ++cache.clock;
    entry.from_slab = false;
    entry.pinned    = true;
    cache.entries.push_back(entry);
    ggml_cuda_q5_0_index_insert_single(&cache, skey, cache.entries.size() - 1);
    cache.used_bytes += aligned_nbytes;
    return reinterpret_cast<const half *>(new_ptr);
#else
    GGML_UNUSED_VARS(ctx, w, stream, allow_populate);
    return nullptr;
#endif
}

bool ggml_cuda_q8_0_small_f16_weight_ok_ext(const ggml_tensor * src0);
bool ggml_cuda_q8_0_small_f16_weight_ok_ext(const ggml_tensor * src0) {
    return ggml_cuda_q5_0_cache_budget_bytes() > 0 && ggml_cuda_q8_0_small_f16_weight_ok(src0);
}

const half * ggml_cuda_q8_0_small_f16_cache_get_ext(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        bool allow_populate);
const half * ggml_cuda_q8_0_small_f16_cache_get_ext(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const bool allow_populate) {
    return ggml_cuda_q8_0_small_f16_cache_get(ctx, src0, ctx.stream(), allow_populate);
}

void ggml_cuda_q8_0_small_f16_cache_prewarm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_q8_0_small_f16_cache_enabled() || cgraph == nullptr || ctx.curr_stream_no != 0) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A ||
            !fast_fp16_hardware_available(cc)) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        if (w->type == GGML_TYPE_Q8_0 && w->ne[1] <= GGML_CUDA_Q8_0_SMALL_F16_MAX_ROWS) {
            (void) ggml_cuda_q8_0_small_f16_cache_get(ctx, w, stream, /*allow_populate=*/ true);
        }
    }
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif
}

// returns true if the GEMM applied the weight scale of dst
template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const typename batched_mul_mat_traits<compute_type>::cuda_type * preconverted_src1 = nullptr) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);

    if (getenv("GGML_CUDA_MEM_TRACE") != nullptr) {
        GGML_LOG_WARN("cublas dev%d: %s = %s (%s [%lld %lld %lld %lld]) x %s [%lld %lld %lld %lld]\n", ctx.device, dst->name, src0->name, ggml_type_name(src0->type),
                (long long) ne00, (long long) ne01, (long long) ne02, (long long) ne03, ggml_type_name(src1->type), (long long) ne10, (long long) ne11, (long long) ne12, (long long) ne13);
    }

    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        const bool src0_planar = ggml_cuda_any_fn_planar(src0);
        bool used_q5_0_cache = false;
        if constexpr (compute_type == GGML_TYPE_F16) {
            const size_t q5_0_cache_budget_bytes = ggml_cuda_q5_0_cache_budget_bytes();
            const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst->data);
            const uintptr_t d1 = d0 + ggml_nbytes(dst);
            const uintptr_t s0 = reinterpret_cast<uintptr_t>(src0->data);
            const uintptr_t s1 = s0 + ggml_nbytes(src0);
            const bool dst_overlaps_src0 = (d0 < s1 && s0 < d1);
            const bool src0_is_weight = src0->buffer != nullptr &&
                ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            auto & cache = ctx.q5_0_f16_cache;
            if (!src0_planar &&
                    src0->type == GGML_TYPE_Q8_0 &&
                    ne01 <= GGML_CUDA_Q8_0_SMALL_F16_MAX_ROWS &&
                    !dst_overlaps_src0 &&
                    ggml_cuda_q8_0_small_f16_cache_enabled()) {
                const half * pinned_ptr = ggml_cuda_q8_0_small_f16_cache_get(
                        ctx, src0, main_stream, /*allow_populate=*/ true);
                if (pinned_ptr != nullptr) {
                    src0_ptr = reinterpret_cast<const cuda_t *>(pinned_ptr);
                    const size_t src0_bs = ggml_blck_size(src0->type);
                    s01 *= src0_bs;
                    s02 *= src0_bs;
                    s03 *= src0_bs;
                    used_q5_0_cache = true;
                }
            }
            if (!used_q5_0_cache &&
                    !src0_planar &&
                    q5_0_cache_budget_bytes > 0 &&
                    (src0->type == GGML_TYPE_Q5_0 || (src0->type == GGML_TYPE_Q8_0 && (ne01 >= 64 || ne11 >= 64))) &&
                    ne11 > 32 &&
                    ggml_is_contiguously_allocated(src0) &&
                    src0_is_weight &&
                    src0->data != nullptr &&
                    !dst_overlaps_src0 &&
                    ctx.curr_stream_no == 0 &&
                    (cache.device == -1 || cache.device == ctx.device)) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(main_stream, &cap_status));
                const int64_t nelem0 = ggml_nelements(src0);
                if (cap_status == cudaStreamCaptureStatusNone &&
                        nelem0 > 0 &&
                        (size_t) nelem0 <= (SIZE_MAX - 255) / sizeof(half)) {
                    const size_t nbytes_f16 = (size_t) nelem0 * sizeof(half);
                    const size_t aligned_nbytes = (nbytes_f16 + 255) & ~(size_t) 255;
                    if (nbytes_f16 <= q5_0_cache_budget_bytes) {
                        if (cache.device == -1) {
                            cache.device = ctx.device;
                        }
                        ggml_cuda_q5_0_single_lookup_key skey;
                        skey.buffer = src0->buffer;
                        skey.data   = src0->data;
                        skey.ne[0]  = ne00;
                        skey.ne[1]  = ne01;
                        skey.ne[2]  = ne02;
                        skey.ne[3]  = ne03;
                        skey.stream = main_stream;
                        const int hit_idx = ggml_cuda_q5_0_index_find_single(&cache, skey);
                        if (hit_idx >= 0) {
                            auto & e = cache.entries[hit_idx];
                            e.last_use = ++cache.clock;
                            src0_ptr = reinterpret_cast<const cuda_t *>(e.ptr);
                            const size_t src0_bs = ggml_blck_size(src0->type);
                            s01 *= src0_bs;
                            s02 *= src0_bs;
                            s03 *= src0_bs;
                            used_q5_0_cache = true;
                        } else {
                            char * reuse_ptr       = nullptr;
                            size_t reuse_cap       = 0;
                            bool   reuse_from_slab = false;
                            ggml_cuda_q5_0_cache_alloc_slot(
                                    ctx, aligned_nbytes, nbytes_f16, main_stream,
                                    reuse_ptr, reuse_cap, reuse_from_slab);

                            if (reuse_ptr != nullptr) {
                                const auto convert_func = traits::convert(src0->type);
                                GGML_ASSERT(convert_func != nullptr);
                                convert_func(src0->data, reinterpret_cast<cuda_t *>(reuse_ptr), nelem0, main_stream);
                                const size_t src0_bs = ggml_blck_size(src0->type);
                                s01 *= src0_bs;
                                s02 *= src0_bs;
                                s03 *= src0_bs;
                                ggml_backend_cuda_context::q5_0_f16_cache_entry entry;
                                entry.ptr       = reuse_ptr;
                                entry.cap       = reuse_cap;
                                entry.buffer    = src0->buffer;
                                entry.data      = src0->data;
                                entry.ne[0]     = ne00;
                                entry.ne[1]     = ne01;
                                entry.ne[2]     = ne02;
                                entry.ne[3]     = ne03;
                                entry.stream    = main_stream;
                                entry.last_use  = ++cache.clock;
                                entry.from_slab = reuse_from_slab;
                                cache.entries.push_back(entry);
                                ggml_cuda_q5_0_index_insert_single(&cache, skey, cache.entries.size() - 1);
                                cache.used_bytes += reuse_cap;
                                src0_ptr = reinterpret_cast<const cuda_t *>(reuse_ptr);
                                used_q5_0_cache = true;
                            }
                        }
                    }
                }
            }
        }
        if (!used_q5_0_cache) {
            src0_alloc.alloc(ggml_nelements(src0));

            if (src0_planar) {
                ggml_cuda_any_fn_dequantize(src0, src0_alloc.get(), compute_type, main_stream);
                const size_t src0_bs = ggml_blck_size(src0->type);
                s01 *= src0_bs;
                s02 *= src0_bs;
                s03 *= src0_bs;
            } else if (ggml_is_contiguously_allocated(src0)) {
                const auto convert_func = traits::convert(src0->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
                const size_t src0_bs = ggml_blck_size(src0->type);
                s01 *= src0_bs;
                s02 *= src0_bs;
                s03 *= src0_bs;
            } else {
                const auto convert_func = traits::convert_nc(src0->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
                s01 = ne00;
                s02 = ne01*s01;
                s03 = ne02*s02;
                is_src0_cont_2 = true;
            }
            src0_ptr = src0_alloc.get();
        }
    }

    bool clear_f16_cache_after = false;
    if (preconverted_src1 != nullptr) {
        src1_ptr = preconverted_src1;
        const size_t src1_bs = ggml_blck_size(src1->type);
        s11 *= src1_bs;
        s12 *= src1_bs;
        s13 *= src1_bs;
    } else if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        bool used_f16_cache = false;
        if constexpr (compute_type == GGML_TYPE_F16) {
            static const bool f16_reuse_enabled =
                getenv("GGML_CUDA_CUBLAS_F16_REUSE") == nullptr ||
                atoi(getenv("GGML_CUDA_CUBLAS_F16_REUSE")) != 0;
            const bool cache_stream_ok = ctx.curr_stream_no == 0 &&
                (ctx.f16_src1_cache_stream == nullptr || ctx.f16_src1_cache_stream == main_stream);
            if (f16_reuse_enabled &&
                    src1->type == GGML_TYPE_F32 &&
                    ne11 > 32 &&
                    ggml_is_contiguously_allocated(src1) &&
                    cache_stream_ok) {
                const int64_t nelem      = ggml_nelements(src1);
                const size_t  nbytes_f16 = (size_t) nelem * sizeof(half);
                const size_t  src1_bytes = ggml_nbytes(src1);
                const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst->data);
                const uintptr_t d1 = d0 + ggml_nbytes(dst);
                const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
                const uintptr_t s1 = s0 + src1_bytes;
                const bool dst_overlaps_src1 = (d0 < s1 && s0 < d1);

                const bool hit = ctx.f16_src1_cache_mem    != nullptr &&
                                 ctx.f16_src1_cache_src1   == src1 &&
                                 ctx.f16_src1_cache_data   == src1->data &&
                                 ctx.f16_src1_cache_nelem  == nelem &&
                                 ctx.f16_src1_cache_stream == main_stream;

                if (hit) {
                    src1_ptr = reinterpret_cast<const cuda_t *>(ctx.f16_src1_cache_mem);
                    const size_t src1_bs = ggml_blck_size(src1->type);
                    s11 *= src1_bs;
                    s12 *= src1_bs;
                    s13 *= src1_bs;
                    used_f16_cache = true;
                    clear_f16_cache_after = dst_overlaps_src1;
                } else {
                    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                    CUDA_CHECK(cudaStreamIsCapturing(main_stream, &cap_status));
                    if (cap_status == cudaStreamCaptureStatusNone) {
                        if (nbytes_f16 > ctx.f16_src1_cache_cap) {
                            ctx.f16_src1_cache_clear();
                            if (ctx.f16_src1_cache_mem != nullptr) {
#ifdef USE_CUDA_GRAPH
                                if (ctx.any_cuda_graph_has_instance()) {
                                    ctx.retire_cache_mem(ctx.f16_src1_cache_mem, ctx.f16_src1_cache_cap);
                                } else
#endif
                                {
                                    ctx.f16_src1_cache_free();
                                }
                            }
                            ggml_cuda_set_device(ctx.device);
                            CUDA_CHECK(cudaMalloc((void **) &ctx.f16_src1_cache_mem, nbytes_f16));
                            ctx.f16_src1_cache_cap = nbytes_f16;
                        }
                        const auto convert_func = traits::convert(src1->type);
                        GGML_ASSERT(convert_func != nullptr);
                        convert_func(src1->data, reinterpret_cast<cuda_t *>(ctx.f16_src1_cache_mem), nelem, main_stream);
                        const size_t src1_bs = ggml_blck_size(src1->type);
                        s11 *= src1_bs;
                        s12 *= src1_bs;
                        s13 *= src1_bs;
                        src1_ptr = reinterpret_cast<const cuda_t *>(ctx.f16_src1_cache_mem);
                        used_f16_cache = true;
                        if (!dst_overlaps_src1) {
                            ctx.f16_src1_cache_src1       = src1;
                            ctx.f16_src1_cache_data       = src1->data;
                            ctx.f16_src1_cache_src1_bytes = src1_bytes;
                            ctx.f16_src1_cache_nelem      = nelem;
                            ctx.f16_src1_cache_stream     = main_stream;
                        } else {
                            ctx.f16_src1_cache_clear();
                        }
                    }
                }
            }
        }
        if (!used_f16_cache) {
            src1_alloc.alloc(ggml_nelements(src1));

            if (ggml_is_contiguously_allocated(src1)) {
                const auto convert_func = traits::convert(src1->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
                const size_t src1_bs = ggml_blck_size(src1->type);
                s11 *= src1_bs;
                s12 *= src1_bs;
                s13 *= src1_bs;
            } else {
                const auto convert_func = traits::convert_nc(src1->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
                s11 = ne10;
                s12 = ne11*s11;
                s13 = ne12*s12;
                is_src1_cont_2 = true;
            }
            src1_ptr = src1_alloc.get();
        }
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    // HGGC does not support device scalars
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Flatten broadcast 2D src0 x contiguous 3D/4D src1 into a single 2D GEMM.
    static const bool flatten_bcast_env = getenv("GGML_CUDA_CUBLAS_FLATTEN_BCAST") == nullptr ||
                                          atoi(getenv("GGML_CUDA_CUBLAS_FLATTEN_BCAST")) != 0;
    const size_t dst_elem_bytes = ggml_type_size(dst->type);
    const int64_t n_flat = ne11 * ne12 * ne13;
    const bool flatten_bcast = flatten_bcast_env && ne02 == 1 && ne03 == 1 && (ne12 > 1 || ne13 > 1) &&
                               n_flat <= INT32_MAX &&
                               is_src1_cont_2 && s12 == ne11 * s11 && (ne13 == 1 || s13 == ne12 * s12) &&
                               nbd2 == (size_t) ne1 * ldc * dst_elem_bytes &&
                               (ne3 == 1 || nbd3 == (size_t) ne2 * nbd2);
    const bool use_2d = (ne12 == 1 && ne13 == 1) || flatten_bcast;
    const int64_t n_2d = flatten_bcast ? n_flat : ne11;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (use_2d && ggml_cuda_lt_enabled() &&
        ggml_cuda_lt_gemm(ctx, ne01, n_2d, ne10, alpha, src0_ptr, cu_data_type_a, s01, src1_ptr, cu_data_type_b, s11,
                          beta, dst_ptr, cu_data_type, ldc, cu_compute_type)) {
        // cublasLt without the in-place split-K reduction
    } else if (compute_type == GGML_TYPE_F32 && use_2d) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, n_2d, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (use_2d) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        bool allow_algo_fallback = false;
        if constexpr (compute_type == GGML_TYPE_F16) {
            static const bool sm60_hgemm_enabled =
                getenv("GGML_CUDA_SM60_HGEMM") == nullptr ||
                atoi(getenv("GGML_CUDA_SM60_HGEMM")) != 0;
            const int cc = ggml_cuda_info().devices[ctx.device].cc;
            if (sm60_hgemm_enabled &&
                    dst->type == GGML_TYPE_F16 &&
                    GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
                    ne11 >= 256 && ne01 >= 256 && ne10 >= 256) {
                algo = ggml_cuda_sm60_hgemm_algo(ne01, ne11, ne10);
                allow_algo_fallback = (algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP && algo != CUBLAS_GEMM_DEFAULT);
            }
        }
        cublasStatus_t st = cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, n_2d, ne10,
                alpha, src0_ptr, cu_data_type_a, s01,
                       src1_ptr, cu_data_type_b, s11,
                beta,   dst_ptr, cu_data_type,   ldc,
                cu_compute_type, algo);
        if (allow_algo_fallback && (st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_ARCH_MISMATCH)) {
            st = cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, n_2d, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type, CUBLAS_GEMM_DEFAULT);
        }
        CUBLAS_CHECK(st);
#else
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, n_2d, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && ne03 == 1 && ne02 > 1 && is_src0_cont_2 && is_src1_cont_2) {
        // src0 is broadcast across dim 3 only and src0, src1 are contiguous across dim 2
        // use one cublasGemmStridedBatchedEx per dim 3 index
        const int64_t stride_c = nbd2 / ggml_type_size(dst->type);
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            CUBLAS_CHECK(
            cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr,           cu_data_type_a, s01, s02,       // strideA
                           src1_ptr + i13*s13, cu_data_type_b, s11, s12,       // strideB
                    beta,   dst_ptr + i13*nbd3, cu_data_type,   ldc, stride_c, // strideC
                    ne12,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (clear_f16_cache_after) {
        ctx.f16_src1_cache_clear();
    }
    return scale_alpha;
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_type ggml_cuda_cublas_compute_type(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        // Ampere+ has BF16 tensor cores. Pre-Ampere NVIDIA (P100/V100) does not.
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }
    return compute_type;
}

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_type compute_type = ggml_cuda_cublas_compute_type(ctx, src0, src1, dst);

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    const ggml_type type_cublas = ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_single_mm_q8_0_f16_prefill_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
static void ggml_cuda_op_single_mm_q8_0_f16_prefill_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // planar Q8_0 weights (fn-engine.cuh): fused mat-vec for decode windows, cuBLAS on dequantized planes for prompt batches
    if (ggml_cuda_fn_planar(src0)) {
        if (ggml_cuda_fn_mul_mat_supported(src0, src1, dst)) {
            ggml_cuda_fn_mul_mat(ctx, src0, src1, dst);
        } else {
            static const bool dbg = getenv("GGML_CUDA_FN_DEBUG") != nullptr;
            if (dbg && src1->ne[1] <= 64) {
                fprintf(stderr, "fn-decline: planar %s [%lld x %lld] x %s [%lld, %lld, %lld] nb0 %zu cont %d -> cuBLAS\n", src0->name,
                    (long long) src0->ne[0], (long long) src0->ne[1], src1->name, (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                    src1->nb[0], (int) ggml_is_contiguous(dst));
            }
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        }
        return false;
    }

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    // tiny inner dimension (e.g. NemoChonk's 3-stream hyper-connection mixing): BLAS GEMV/GEMM handle K <= 8 badly
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // few src1 columns and skinny weights: the kernels assume 32-lane warps
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (ggml_cuda_should_use_gemv16(src0, src1, dst)) {
            ggml_cuda_mul_mat_gemv16(ctx, src0, src1, dst);
            return false;
        }
        if (ggml_cuda_should_use_mm_small_m(src0, src1, dst, ggml_cuda_info().devices[ctx.device].nsm)) {
            ggml_cuda_mul_mat_small_m(ctx, src0, src1, dst);
            return false;
        }
    }

    if (ggml_cuda_mul_mat_vec_f_skinny_supported(src0, src1, dst)) {
        ggml_cuda_mul_mat_vec_f_skinny(ctx, src0, src1, dst);
        return false;
    }
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (ggml_cuda_tiny_hc_mm_supported(src0, src1, dst)) {
        ggml_cuda_tiny_hc_mm(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_fn_nm_mul_mat_supported(src0, src1, dst)) {
        ggml_cuda_fn_nm_mul_mat(ctx, src0, src1, dst);
        return false;
    }

    const bool src0_planar = ggml_cuda_any_fn_planar(src0);

    if (!src0_planar && !use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (!src0_planar && ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (!src0_planar && src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // Q2_K / Q3_K on sm_60: the HFMA2 mat-vec of the MUL_MAT_ID kernels
    if (ggml_cuda_mm_vec_kq_sm60_supported(src0, src1, dst)) {
        ggml_cuda_mm_vec_kq_sm60(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_single_mm_q8_0_f16_prefill_sm60_supported(src0, src1, dst, cc)) {
        ggml_cuda_op_single_mm_q8_0_f16_prefill_sm60(ctx, src0, src1, dst);
        return false;
    }
    if (!src0_planar && ggml_cuda_mul_mat_q8_small_m_sm60_supported(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_q8_small_m_sm60(ctx, src0, src1, dst);
        return false;
    }
    if (!src0_planar && ggml_cuda_mul_mat_vec_q8_0_a16_supported(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_vec_q8_0_a16(ctx, src0, src1, dst);
        return false;
    }
    if (!src0_planar && ggml_cuda_mul_mat_vec_q4_0_a16_supported(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_vec_q4_0_a16(ctx, src0, src1, dst);
        return false;
    }
    if (!src0_planar && ggml_cuda_mul_mat_vec_q5_0_a16_supported(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_vec_q5_0_a16(ctx, src0, src1, dst);
        return false;
    }
    if (!src0_planar && ggml_cuda_mul_mat_vec_q5_K_a16_supported(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_vec_q5_K_a16(ctx, src0, src1, dst);
        return false;
    }
    if (!src0_planar && !use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    // sm_60 has no DP4A, so MMQ is ~6x slower per decode than the mat-vec kernels; keep batches of up to
    // 4*MMVQ_MAX_BATCH_SIZE columns on the mat-vec paths as passes of MMVQ_MAX_BATCH_SIZE columns
    if (!src0_planar && ne11 > MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmvq_f16_sm60_supported(src0, src1, nullptr, dst)) {
        ggml_cuda_mmvq_f16_sm60(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!src0_planar && ne11 > MMVQ_MAX_BATCH_SIZE && ne11 <= 4*MMVQ_MAX_BATCH_SIZE &&
        GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_DP4A &&
        ggml_cuda_should_use_mmvq(src0->type, cc, MMVQ_MAX_BATCH_SIZE) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1) {
        for (int64_t c0 = 0; c0 < ne11; c0 += MMVQ_MAX_BATCH_SIZE) {
            const int64_t n = std::min<int64_t>(MMVQ_MAX_BATCH_SIZE, ne11 - c0);
            ggml_tensor src1_c = *src1;
            src1_c.ne[1] = n;
            src1_c.data  = (char *) src1->data + c0*src1->nb[1];
            ggml_tensor dst_c = *dst;
            dst_c.ne[1] = n;
            dst_c.data  = (char *) dst->data + c0*dst->nb[1];
            dst_c.src[1] = &src1_c;
            ggml_cuda_mul_mat_vec_q(ctx, src0, &src1_c, nullptr, &dst_c);
        }
        return false;
    }
    if (!src0_planar && use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (!src0_planar && ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    // GGML_CUDA_SM60_DENSE_MMQ=<rows>: optional A/B switch for sm_60 dense Q8_0/Q4_0 MMQ
    {
        static const int64_t mmq_rows = getenv("GGML_CUDA_SM60_DENSE_MMQ") != nullptr ? atoll(getenv("GGML_CUDA_SM60_DENSE_MMQ")) : 0;
        if (!src0_planar && mmq_rows > 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_DP4A && ne11 > 4*MMVQ_MAX_BATCH_SIZE &&
                ne01 <= mmq_rows && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0) && ggml_is_contiguous(src0) &&
                ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 1)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
            return false;
        }
    }
    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (ggml_cuda_mmid_cold(dst)) {
        return ggml_cuda_cold_kq_node(dst) || ggml_cuda_moe_host_partitions((int) dst->ne[2]);
    }

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    if (ggml_cuda_mmid_cold(dst)) {
        // Prompt batches on IQ experts that the host tier does not take go through the sm_60 HFMA2 GEMM (no host sync);
        // shared prompt batches open the host triple at run time and stay out of CUDA graph capture.
        return ggml_cuda_moe_host_partitions((int) dst->ne[2]);
    }

    if (ggml_cuda_mmid_mxfp4_sm60_supported(src0, src1, dst->src[2], dst)) {
        return false;
    }

    if (ggml_cuda_mmid_f16_sm60_supported(src0, src1, dst->src[2], dst)) {
        return false;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_cuda_fn_moe_kq_mmid_supported(src0, src1, dst->src[2], dst)) {
            return false;
        }
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_mmid_f16_sm60_supported(src0, src1, dst->src[2], dst)) {
        return false;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static bool ggml_cuda_mul_mat_id_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Q2_K hot/cold layers (glm5-next): the sm_60 Q2_0 kernels do not read Q2_K, so the hot pairs go through the generic
// kernels on the hot tensor with the cold ids pointed at expert 0, and the cold pairs' rows are zeroed afterwards
// (the host tier computes them and mh_collect_weighted adds them).
static __global__ void k_mmid_mask_cold_ids(const int32_t * __restrict__ ids, int32_t * __restrict__ out,
        const int n_used, const int n_tokens, const int64_t si1, const int n_hot) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_used*n_tokens) {
        return;
    }
    const int t = i/n_used, s = i % n_used;
    const int e = ids[t*si1 + s];
    out[i] = e >= n_hot ? 0 : e;
}

static __global__ void k_mmid_copy_hot_rows(const int32_t * __restrict__ ids, const float * __restrict__ src, float * __restrict__ dst,
        const int n_used, const int64_t si1, const int n_hot, const int ne0, const int64_t s1, const int64_t s2) {
    const int t = blockIdx.y, s = blockIdx.x;
    if (ids[t*si1 + s] >= n_hot) {
        return;   // a cold pair: its row is the host tier's (mh_collect), left as it is
    }
    const float * r = src + t*s2 + s*s1;
    float *       w = dst + t*s2 + s*s1;
    for (int i = threadIdx.x; i < ne0; i += blockDim.x) {
        w[i] = r[i];
    }
}

static bool ggml_cuda_mmid_allgpu() {
    // GGML_CUDA_MMID_ALLGPU=1: a Q2_K hot/cold layer entirely on the GPU through the dequant fallback, the cold
    // experts read from the pinned cold tensor over UVA; slow, a correctness bisect against the host tier
    static const bool on = getenv("GGML_CUDA_MMID_ALLGPU") != nullptr && atoi(getenv("GGML_CUDA_MMID_ALLGPU")) != 0;
    return on;
}

// GGML_CUDA_MMID_CHECK=N: for the first N hot/cold MUL_MAT_ID calls, every (token, expert) pair's output row is
// compared against a double-precision dot product over the expert's rows dequantized on the host by ggml's own
// to_float (hot slices copied from the device, cold ones read in place) and the token's input row
static void ggml_cuda_mmid_check_pairs(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const char * cold, const int n_cold, const bool hot_only = false,
                                       const char * path = "") {
    static int left = getenv("GGML_CUDA_MMID_CHECK") != nullptr ? atoi(getenv("GGML_CUDA_MMID_CHECK")) : 0;
    if (left <= 0) {
        return;
    }
    // GGML_CUDA_MMID_CHECK_MIN_TOKENS=n: only batches of at least n tokens, so that the warmup's and the decode steps' calls do not use up N
    static const int min_tokens = getenv("GGML_CUDA_MMID_CHECK_MIN_TOKENS") != nullptr ? atoi(getenv("GGML_CUDA_MMID_CHECK_MIN_TOKENS")) : 0;
    if (dst->ne[2] < min_tokens) {
        return;
    }
    {
        // the check synchronizes the stream: not while a CUDA graph is being captured (the call does not use up N then)
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
        if (cap != cudaStreamCaptureStatusNone) {
            return;
        }
    }
    // GGML_CUDA_MMID_CHECK_NAME=a,b,...: only the nodes whose name contains one of the substrings
    static const std::string names = getenv("GGML_CUDA_MMID_CHECK_NAME") != nullptr ? getenv("GGML_CUDA_MMID_CHECK_NAME") : "";
    if (!names.empty()) {
        bool hit = false;
        for (size_t pos = 0; pos < names.size();) {
            size_t end = names.find(',', pos);
            if (end == std::string::npos) { end = names.size(); }
            hit = hit || strstr(dst->name, names.substr(pos, end - pos).c_str()) != nullptr;
            pos = end + 1;
        }
        if (!hit) {
            return;
        }
    }
    left--;
    path = path[0] != '\0' ? path : "-";
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int64_t n_hot = src0->ne[2], ne00 = src0->ne[0], ne01 = src0->ne[1];
    const int n_used = (int) ids->ne[0], n_tokens = (int) ids->ne[1];
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    std::vector<int32_t> ids_h((size_t) n_used*n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        CUDA_CHECK(cudaMemcpy(ids_h.data() + (size_t) t*n_used, (const char *) ids->data + t*ids->nb[1], n_used*sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    const auto * tt = ggml_get_type_traits(src0->type);
    std::vector<char>  wq(src0->nb[2]);
    std::vector<float> w((size_t) ne00*ne01), x(ne00), y(ne01);
    int n_bad = 0, n_pairs = 0;
    double max_rel = 0.0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < n_used; ++s) {
            const int e = ids_h[(size_t) t*n_used + s];
            if (e < 0) {
                GGML_LOG_WARN("mmid-check: %s t%d s%d expert %d: a negative id, skipped (the kernels leave its row alone)\n", dst->name, t, s, e);
                continue;
            }
            const bool hot = e < n_hot;
            if (!hot && hot_only) {
                continue;   // a cold pair: the host tier computes it later
            }
            if (!hot && (cold == nullptr || e - n_hot >= n_cold)) {
                GGML_LOG_WARN("mmid-check: %s t%d s%d expert %d out of range\n", dst->name, t, s, e);
                continue;
            }
            const char * src = hot ? nullptr : cold + (size_t) (e - n_hot)*src0->nb[2];
            if (hot) {
                CUDA_CHECK(cudaMemcpy(wq.data(), (const char *) src0->data + (size_t) e*src0->nb[2], src0->nb[2], cudaMemcpyDeviceToHost));
                src = wq.data();
            }
            {
                // the slice's fingerprint at compute time, in the split-check format (vs fn_glm_split_check.py --all)
                uint64_t head = 14695981039346656037ULL, tail = 14695981039346656037ULL, sum = 0;
                const size_t nb2 = src0->nb[2];
                const uint8_t * b8 = (const uint8_t *) src;
                for (size_t i = 0; i < 4096 && i < nb2; ++i) { head = (head ^ b8[i])*1099511628211ULL; }
                for (size_t i = nb2 >= 4096 ? nb2 - 4096 : 0; i < nb2; ++i) { tail = (tail ^ b8[i])*1099511628211ULL; }
                for (size_t i = 0; i < nb2; ++i) { sum += b8[i]; }
                GGML_LOG_WARN("slice-fp: %s expert %d (%s) head %016" PRIx64 " tail %016" PRIx64 " sum %" PRIu64 "\n", dst->name, e, hot ? "hot" : "cold", head, tail, sum);
            }
            for (int64_t r = 0; r < ne01; ++r) {
                tt->to_float(src + r*src0->nb[1], w.data() + r*ne00, ne00);
            }
            // the token's input row (src1 is [ne00, 1 or n_used, n_tokens])
            const int64_t i11 = src1->ne[1] == 1 ? 0 : s;
            CUDA_CHECK(cudaMemcpy(x.data(), (const char *) src1->data + t*src1->nb[2] + i11*src1->nb[1], ne00*sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y.data(), (const char *) dst->data + t*dst->nb[2] + s*dst->nb[1], ne01*sizeof(float), cudaMemcpyDeviceToHost));
            double max_err = 0.0, max_ref = 0.0, ss_err = 0.0, ss_ref = 0.0;
            float ref0 = 0.0f;
            int64_t n_nonfinite = 0;   // std::max would drop a NaN row from the error
            for (int64_t r = 0; r < ne01; ++r) {
                double acc = 0.0;
                for (int64_t k = 0; k < ne00; ++k) {
                    acc += (double) w[r*ne00 + k]*x[k];
                }
                if (r == 0) { ref0 = (float) acc; }
                if (!std::isfinite(y[r])) {
                    n_nonfinite++;
                    continue;
                }
                max_err = std::max(max_err, std::fabs(acc - y[r]));
                max_ref = std::max(max_ref, std::fabs(acc));
                ss_err += (acc - y[r])*(acc - y[r]);
                ss_ref += acc*acc;
            }
            // the activation row: its largest value and rms, and the largest ratio of a 256-block's max to its rms (outliers)
            double x_amax = 0.0, x_ss = 0.0, blk_ratio = 0.0;
            for (int64_t b0 = 0; b0 < ne00; b0 += 256) {
                const int64_t b1 = std::min<int64_t>(b0 + 256, ne00);
                double a = 0.0, ss = 0.0;
                for (int64_t k = b0; k < b1; ++k) {
                    a   = std::max(a, (double) std::fabs(x[k]));
                    ss += (double) x[k]*x[k];
                }
                x_amax    = std::max(x_amax, a);
                x_ss     += ss;
                blk_ratio = std::max(blk_ratio, a/std::max(std::sqrt(ss/(double) (b1 - b0)), 1e-30));
            }
            const double rel = n_nonfinite > 0 ? INFINITY : max_err/std::max(max_ref, 1e-6);
            n_pairs++;
            n_bad += rel > 0.05 ? 1 : 0;
            max_rel = std::max(max_rel, rel);
            GGML_LOG_WARN("mmid-check: %s t%d s%d expert %3d (%s) rel err %.3g  gpu[0] %.4f ref[0] %.4f  | rms err %.3g, non-finite rows %lld | x amax %.3g rms %.3g blk max/rms %.1f | %s\n",
                          dst->name, t, s, e, hot ? "hot " : "cold", rel, y[0], ref0, std::sqrt(ss_err/std::max(ss_ref, 1e-30)), (long long) n_nonfinite,
                          x_amax, std::sqrt(x_ss/(double) ne00), blk_ratio, path);
        }
    }
    GGML_LOG_WARN("mmid-check: %s: %d of %d pairs beyond 5%% (max rel err %.3g; n_hot %d, n_used %d, n_tokens %d, %s)\n", dst->name, n_bad, n_pairs, max_rel,
                  (int) n_hot, n_used, n_tokens, path);
}

// gpu_cold: a prompt batch that the host tier does not take, all its pairs go through the dequant fallback and the cold
// experts it touches are copied to VRAM first (cold-kq.cuh)
static void ggml_cuda_mmid_hot_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool gpu_cold = false) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * ids  = dst->src[2];
    const int     n_hot    = (int) src0->ne[2];
    const int     n_used   = (int) ids->ne[0];
    const int     n_tokens = (int) ids->ne[1];
    const int64_t si1      = ids->nb[1]/sizeof(int32_t);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && dst->type == GGML_TYPE_F32);
    cudaStream_t stream = ctx.stream();
    if (ggml_cuda_mmid_allgpu() || gpu_cold) {
        const char * cold = nullptr;
        int n_cold = 0;
        ggml_cuda_mmid_cold(dst, &cold, &n_cold);
        ggml_tensor dst2 = *dst;
        dst2.op_params[GGML_CUDA_EXPS_COLD_PARAM] = 0;
        ctx.mmid_no_mmq = true;
        ctx.mmid_force_fallback = true;
        ctx.mmid_cold_data = cold;
        ctx.mmid_n_cold = n_cold;
        ctx.mmid_cold_stage = gpu_cold;
        ggml_cuda_mul_mat_id_generic(ctx, &dst2);
        ctx.mmid_cold_stage = false;
        ctx.mmid_cold_data = nullptr;
        ctx.mmid_n_cold = 0;
        ctx.mmid_force_fallback = false;
        ctx.mmid_no_mmq = false;
        ggml_cuda_mmid_check_pairs(ctx, dst, cold, n_cold);
        return;
    }
    ggml_cuda_pool_alloc<int32_t> ids_tmp(ctx.pool(), (size_t) n_used*n_tokens);
    k_mmid_mask_cold_ids<<<(n_used*n_tokens + 255)/256, 256, 0, stream>>>(
            (const int32_t *) ids->data, ids_tmp.get(), n_used, n_tokens, si1, n_hot);
    CUDA_CHECK(cudaGetLastError());
    ggml_tensor ids2 = *ids;
    ids2.data  = ids_tmp.get();
    ids2.nb[1] = (size_t) n_used*sizeof(int32_t);
    ids2.nb[2] = ids2.nb[1]*n_tokens;
    ids2.nb[3] = ids2.nb[2];
    ids2.view_src = nullptr;
    static const bool dbg_sync_env = getenv("GGML_CUDA_MMID_SYNC") != nullptr && atoi(getenv("GGML_CUDA_MMID_SYNC")) != 0;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (dbg_sync_env) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    }
    const bool dbg_sync = dbg_sync_env && cap == cudaStreamCaptureStatusNone;   // no syncs inside a graph capture
    if (dbg_sync) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_LOG_INFO("%s: mask ok (%s: %d x %d, n_hot %d)\n", __func__, dst->name, n_used, n_tokens, n_hot);
    }
    // the generic kernels write a scratch copy of dst (contiguous, the same shape); only the hot pairs' rows go
    // back, the cold pairs' rows in dst are the host tier's
    GGML_ASSERT(dst->nb[1] == (size_t) dst->ne[0]*sizeof(float) && dst->nb[2] == dst->nb[1]*dst->ne[1]);
    ggml_cuda_pool_alloc<float> dst_tmp(ctx.pool(), (size_t) dst->ne[0]*n_used*n_tokens);
    ggml_tensor dst2 = *dst;
    dst2.data = dst_tmp.get();
    dst2.src[2] = &ids2;
    dst2.op_params[GGML_CUDA_EXPS_COLD_PARAM] = 0;   // a plain MUL_MAT_ID for the generic kernels
    ctx.mmid_no_mmq = true;                          // the generic path's MMQ Q2_K kernel is not used on sm_60 here
    if (n_tokens > MMVQ_MAX_BATCH_SIZE) {
        // prompt batches: the dequant + cuBLAS fallback on the original ids, skipping the cold pairs
        dst2.src[2] = dst->src[2];
        ctx.mmid_skip_from = n_hot;
        ggml_cuda_mul_mat_id_generic(ctx, &dst2);
        ctx.mmid_skip_from = -1;
    } else {
        ggml_cuda_mul_mat_id_generic(ctx, &dst2);
    }
    ctx.mmid_no_mmq = false;
    if (dbg_sync) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_LOG_INFO("%s: generic ok (%s)\n", __func__, dst->name);
    }
    k_mmid_copy_hot_rows<<<dim3(n_used, n_tokens), 256, 0, stream>>>(
            (const int32_t *) ids->data, dst_tmp.get(), (float *) dst->data, n_used, si1, n_hot, (int) dst->ne[0],
            (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
    if (dbg_sync) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_LOG_INFO("%s: copy ok (%s)\n", __func__, dst->name);
    }
    // the same oracle on the generic path (hot pairs), to compare the two numerics (GGML_CUDA_MMID_KQ_SM60=0)
    ggml_cuda_mmid_check_pairs(ctx, dst, nullptr, 0, /*hot_only =*/ true, "generic");
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    if (ggml_cuda_mmid_cold(dst)) {
        if (ggml_cuda_moe_host_ktype(src0->type)) {
            // i-quant experts in a prompt batch that the host tier does not take: the sm_60 HFMA2 GEMM with the cold experts
            // from the prefetch ring (or staged per op), no host sync (GGML_CUDA_SM60_MMID_IQ=0: the generic path below)
            if (!ggml_cuda_moe_host_active(ctx, dst) && !ggml_cuda_mmid_allgpu() && ggml_cuda_mmid_iq_prompt(dst)) {
                if (ggml_cuda_cold_prefetch_run(ctx, dst)) {
                    return false;
                }
                ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
                return false;
            }
            // a shared prompt batch: the host tier has its share of the cold experts (the triple is open), the GEMM
            // uses the prefetched GPU stripes from the ring (or stages the routed others per op) and skips the host's tiles;
            // the collect writes the host's rows
            if (ggml_cuda_moe_host_active(ctx, dst) && !ggml_cuda_mmid_allgpu() && ggml_cuda_mmid_iq_prompt(dst) &&
                ggml_cuda_moe_host_partitions((int) dst->ne[2])) {
                ggml_cuda_moe_host_part((int) dst->ne[2], &ctx.mmid_part_h, &ctx.mmid_part_k);
                if (!ggml_cuda_cold_prefetch_run(ctx, dst)) {
                    ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
                }
                ctx.mmid_part_h = ctx.mmid_part_k = 0;
                return false;
            }
            // a prompt batch that the host tier does not take: the cold experts it touches are staged in VRAM and the
            // dequant fallback computes every pair (GGML_CUDA_COLD_PREFETCH_KQ=0: not allowed)
            const bool gpu_cold = !ggml_cuda_moe_host_active(ctx, dst) && !ggml_cuda_mmid_allgpu() && ggml_cuda_cold_kq_node(dst) && ggml_cuda_cold_kq_enabled();
            GGML_ASSERT((ggml_cuda_moe_host_active(ctx, dst) || gpu_cold || ggml_cuda_mmid_allgpu()) &&
                        "Q2_K cold experts need the host tier, or the cold-expert staging for prompt batches (GGML_CUDA_COLD_PREFETCH_KQ=1, GGML_CUDA_MOE_HOST_PROMPT=0)");
            // decode batches on sm_60: the mat-vec skips the cold pairs itself (their rows are the host tier's)
            if (!ggml_cuda_mmid_allgpu() && ggml_cuda_mmid_vec_kq_sm60_supported(src0, src1, ids, dst)) {
                ggml_cuda_mmid_vec_kq_sm60(ctx, src0, src1, ids, dst);
                ggml_cuda_mmid_check_pairs(ctx, dst, nullptr, 0, /*hot_only =*/ true,
                                           ggml_cuda_mmid_vec_kq_sm60_last_hit() ? "sm60 kernel, cache hit" : "sm60 kernel, converted");
                return false;
            }
            if (!ggml_cuda_mmid_allgpu() && ggml_cuda_mmid_vec_iq_sm60_supported(src0, src1, ids, dst)) {
                ggml_cuda_mmid_vec_iq_sm60(ctx, src0, src1, ids, dst);
                ggml_cuda_mmid_check_pairs(ctx, dst, nullptr, 0, /*hot_only =*/ true,
                                           ggml_cuda_mmid_vec_iq_sm60_last_hit() ? "sm60 iq kernel, cache hit" : "sm60 iq kernel, converted");
                return false;
            }
            ggml_cuda_mmid_hot_generic(ctx, dst, gpu_cold);
            return false;
        }
        // experts beyond src0->ne[2] are only known to the sm_60 Q2_0 kernels
        if (ggml_cuda_moe_host_active(ctx, dst)) {
            if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
                ggml_cuda_mmid_vec_f16_sm60(ctx, src0, src1, ids, dst, /*skip_cold =*/ true);
            } else if (ggml_cuda_moe_host_partitions((int) dst->ne[2])) {
                ggml_cuda_moe_host_part((int) dst->ne[2], &ctx.mmid_part_h, &ctx.mmid_part_k);
                if (!ggml_cuda_cold_prefetch_run(ctx, dst)) {
                    ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
                }
                ctx.mmid_part_h = ctx.mmid_part_k = 0;
            } else {
                ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst, /*skip_cold =*/ true);
            }
            return false;
        }
        if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmid_vec_f16_sm60_supported(src0, src1, ids, dst)) {
            ggml_cuda_mmid_vec_f16_sm60(ctx, src0, src1, ids, dst);
            return false;
        }
        GGML_ASSERT(ggml_cuda_mmid_f16_sm60_supported(src0, src1, ids, dst) && "cold experts need the sm_60 Q2_0 MUL_MAT_ID kernels");
        if (ggml_cuda_cold_prefetch_run(ctx, dst)) {
            return false;
        }
        ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
        return false;
    }

    if (ggml_cuda_mmid_vec_kq_sm60_supported(src0, src1, ids, dst)) {
        ggml_cuda_mmid_vec_kq_sm60(ctx, src0, src1, ids, dst);
        ggml_cuda_mmid_check_pairs(ctx, dst, nullptr, 0, /*hot_only =*/ false,
                                   ggml_cuda_mmid_vec_kq_sm60_last_hit() ? "sm60 kernel, cache hit" : "sm60 kernel, converted");
        return false;
    }

    if (ggml_cuda_mmid_vec_iq_sm60_supported(src0, src1, ids, dst)) {
        ggml_cuda_mmid_vec_iq_sm60(ctx, src0, src1, ids, dst);
        ggml_cuda_mmid_check_pairs(ctx, dst, nullptr, 0, /*hot_only =*/ false,
                                   ggml_cuda_mmid_vec_iq_sm60_last_hit() ? "sm60 iq kernel, cache hit" : "sm60 iq kernel, converted");
        return false;
    }

    // i-quant experts, prompt batches: the sm_60 HFMA2 GEMM (resident experts: no hot/cold split)
    if (ggml_cuda_mmid_iq_type(src0->type) && dst->ne[2] > MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmid_f16_sm60_supported(src0, src1, ids, dst)) {
        ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
        return false;
    }

    const bool scale_folded = ggml_cuda_mul_mat_id_generic(ctx, dst);
    if (src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K ||
            src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ3_S ||
            src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ1_S ||
            src0->type == GGML_TYPE_IQ1_M) {
        // the same oracle on the generic path, to compare the two numerics (GGML_CUDA_MMID_KQ_SM60=0, GGML_CUDA_MMID_IQ_SM60=0)
        ggml_cuda_mmid_check_pairs(ctx, dst, nullptr, 0, /*hot_only =*/ false, "generic");
    }
    return scale_folded;
}

static bool ggml_cuda_mul_mat_id_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);


    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = !ggml_cuda_mmid_cold(dst) && ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (ggml_cuda_mmid_cold(dst)) {
        if (ggml_cuda_moe_host_ktype(src0->type)) {
            if (!ggml_cuda_moe_host_active(ctx, dst) && ggml_cuda_mmid_iq_prompt(dst)) {
                if (ggml_cuda_cold_prefetch_run(ctx, dst)) {
                    return false;
                }
                ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
                return false;
            }
            if (ggml_cuda_moe_host_active(ctx, dst) && ggml_cuda_mmid_iq_prompt(dst) &&
                ggml_cuda_moe_host_partitions((int) dst->ne[2])) {
                ggml_cuda_moe_host_part((int) dst->ne[2], &ctx.mmid_part_h, &ctx.mmid_part_k);
                if (!ggml_cuda_cold_prefetch_run(ctx, dst)) {
                    ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
                }
                ctx.mmid_part_h = ctx.mmid_part_k = 0;
                return false;
            }
            GGML_ASSERT(ggml_cuda_moe_host_active(ctx, dst) &&
                        "cold IQ/K-quant experts in decode need the host tier (GGML_CUDA_MOE_HOST=1)");
            if (ggml_cuda_mmid_vec_iq_sm60_supported(src0, src1, ids, dst)) {
                ggml_cuda_mmid_vec_iq_sm60(ctx, src0, src1, ids, dst);
                return false;
            }
            GGML_ABORT("unsupported cold expert type %s for node %s (n_tokens=%lld)",
                       ggml_type_name(src0->type), dst->name, (long long) ne2);
        }
        if (ggml_cuda_moe_host_active(ctx, dst)) {
            if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
                ggml_cuda_mmid_vec_f16_sm60(ctx, src0, src1, ids, dst, /*skip_cold =*/ true);
            } else if (ggml_cuda_moe_host_partitions((int) ne2)) {
                ggml_cuda_moe_host_part((int) ne2, &ctx.mmid_part_h, &ctx.mmid_part_k);
                if (!ggml_cuda_cold_prefetch_run(ctx, dst)) {
                    ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
                }
                ctx.mmid_part_h = ctx.mmid_part_k = 0;
            } else {
                ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst, /*skip_cold =*/ true);
            }
            return false;
        }
        if (ne2 <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmid_vec_f16_sm60_supported(src0, src1, ids, dst)) {
            ggml_cuda_mmid_vec_f16_sm60(ctx, src0, src1, ids, dst);
            return false;
        }
        GGML_ASSERT(ggml_cuda_mmid_f16_sm60_supported(src0, src1, ids, dst) && "cold experts need the sm_60 MUL_MAT_ID kernels");
        if (ggml_cuda_cold_prefetch_run(ctx, dst)) {
            return false;
        }
        ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst);
        return false;
    }

    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) && !ctx.mmid_force_fallback) {
        if (ne2 <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_fn_moe_kq_mmid_supported(src0, src1, ids, dst)) {
            ggml_cuda_fn_moe_kq_mmid(ctx, src0, src1, ids, dst);
            return false;
        }
        if (ne2 <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmid_vec_f16_sm60_supported(src0, src1, ids, dst)) {
            ggml_cuda_mmid_vec_f16_sm60(ctx, src0, src1, ids, dst, /*skip_cold =*/ false,
                    scale_fold ? (const float *) fusion.x_scale->data : nullptr);
            return scale_fold;
        }

        if (ggml_cuda_mmid_vec_iq_sm60_supported(src0, src1, ids, dst)) {
            ggml_cuda_mmid_vec_iq_sm60(ctx, src0, src1, ids, dst);
            return false;
        }
        if (ggml_cuda_mmid_mxfp4_sm60_supported(src0, src1, ids, dst)) {
            ggml_cuda_mmid_mxfp4_sm60(ctx, src0, src1, ids, dst);
            return false;
        }
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ctx.mmid_skip_from < 0 && ggml_cuda_mmid_f16_sm60_supported(src0, src1, ids, dst)) {
            ggml_cuda_mmid_f16_sm60(ctx, src0, src1, ids, dst, /*skip_cold =*/ false, /*cold_vram =*/ nullptr,
                    scale_fold ? (const float *) fusion.x_scale->data : nullptr);
            return scale_fold;
        }

        if (!ctx.mmid_no_mmq && ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ctx.mmid_no_mmq || ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02 + (ctx.mmid_cold_data != nullptr ? ctx.mmid_n_cold : 0));

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int64_t skip_from = ctx.mmid_skip_from >= 0 ? ctx.mmid_skip_from : INT64_MAX;
    const int64_t ne02_all  = ne02 + (ctx.mmid_cold_data != nullptr ? ctx.mmid_n_cold : 0);

    bool cold_staged = false;
    if (ctx.mmid_cold_stage && ctx.mmid_cold_data != nullptr) {
        std::vector<char> routed(ne02_all - ne02, 0);
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t e = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                if (e >= ne02 && e < ne02_all) {
                    routed[e - ne02] = 1;
                }
            }
        }
        std::vector<int32_t> used;
        for (size_t j = 0; j < routed.size(); ++j) {
            if (routed[j]) {
                used.push_back((int32_t) j);
            }
        }
        const size_t reserve = (size_t) ne00*ne01*sizeof(half) + (size_t) ne12*(ne10 + ne0)*sizeof(half);
        cold_staged = ggml_cuda_cold_kq_begin(ctx, ctx.mmid_cold_data, used, nb02, reserve, ctx.mmid_n_cold);
    }
    for (int64_t i02 = 0; i02 < ne02_all; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02_all);
                if (expert_to_use < 0 || expert_to_use >= skip_from) {
                    continue;
                }
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows, 0);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_sorted*ne10*ts_src1_sorted, ne_sorted*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02_all; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = i02 < ne02 ? (char *) src0->data + i02*nb02
                            : cold_staged ? ggml_cuda_cold_kq_next(ctx)
                                          : (char *) ctx.mmid_cold_data + (i02 - ne02)*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        static const bool slices_cublas = getenv("GGML_CUDA_MMID_CUBLAS") != nullptr && atoi(getenv("GGML_CUDA_MMID_CUBLAS")) != 0;
        if (slices_cublas) {
            ggml_cuda_mul_mat_cublas(ctx, &src0_slice, &src1_slice, &dst_slice);
        } else {
            ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        }
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, (ne_sorted + 1)*ne0*ts_dst_sorted, (ne_sorted + 1)*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    if (cold_staged) {
        ggml_cuda_cold_kq_end(ctx);
    }
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_cold = ggml_cuda_mmid_cold(dst);
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (!is_cold && ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}


// LIFO-scoped ctx.pool() reuse of F32->F16 src1 conversion across >= 2 consecutive planar prompt MUL_MATs (W3-K7).
int ggml_cuda_try_cublas_f16_group(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool enabled = getenv("GGML_CUDA_CUBLAS_F16_REUSE") == nullptr ||
                                atoi(getenv("GGML_CUDA_CUBLAS_F16_REUSE")) != 0;
    if (!enabled || i + 1 >= cgraph->n_nodes) {
        return 0;
    }

    auto is_cand = [&](const ggml_tensor * n, const ggml_tensor * want_src1) {
        if (!n || n->op != GGML_OP_MUL_MAT || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                ggml_cuda_is_view_or_noop(n) || ggml_is_empty(n)) {
            return false;
        }
        const ggml_tensor * s0 = n->src[0];
        const ggml_tensor * s1 = n->src[1];
        if (!s0 || !s1 || n->src[2] != nullptr || n->src[3] != nullptr) {
            return false;
        }
        if (want_src1 != nullptr && s1 != want_src1) {
            return false;
        }
        if (ggml_get_src_scale(n, 0) != nullptr || ggml_get_src_scale(n, 1) != nullptr) {
            return false;
        }
        if (s1->type != GGML_TYPE_F32 || s1->ne[1] <= MMVQ_MAX_BATCH_SIZE || !ggml_is_contiguously_allocated(s1)) {
            return false;
        }
        if (!ggml_cuda_any_fn_planar(s0) || ggml_cuda_fn_mul_mat_supported(s0, s1, n) || ggml_cuda_fn_nm_mul_mat_supported(s0, s1, n)) {
            return false;
        }
        return ggml_cuda_cublas_compute_type(ctx, s0, s1, n) == GGML_TYPE_F16;
    };

    ggml_tensor * n0 = cgraph->nodes[i];
    if (!is_cand(n0, nullptr)) {
        return 0;
    }
    const ggml_tensor * src1 = n0->src[1];
    auto overlaps_src1 = [&](const ggml_tensor * d) {
        const char * a0 = (const char *) d->data;
        const char * b0 = (const char *) src1->data;
        return a0 < b0 + ggml_nbytes(src1) && b0 < a0 + ggml_nbytes(d);
    };
    if (overlaps_src1(n0)) {
        return 0;
    }

    ggml_tensor * group[16];
    int n_group  = 1;
    int last_idx = i;
    group[0] = n0;
    for (int k = i + 1; k < cgraph->n_nodes && n_group < 16; ++k) {
        ggml_tensor * nk = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(nk) || (nk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!is_cand(nk, src1)) {
            break;
        }
        group[n_group++] = nk;
        last_idx         = k;
        if (overlaps_src1(nk)) {
            break;
        }
    }
    if (n_group < 2) {
        return 0;
    }

    using traits = batched_mul_mat_traits<GGML_TYPE_F16>;
    ggml_cuda_pool_alloc<half> shared_src1(ctx.pool(), ggml_nelements(src1));
    const auto convert_func = traits::convert(src1->type);
    GGML_ASSERT(convert_func != nullptr);
    convert_func(src1->data, shared_src1.get(), ggml_nelements(src1), ctx.stream());

    for (int m = 0; m < n_group; ++m) {
        ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, group[m]->src[0], src1, group[m], shared_src1.get());
    }
    return last_idx - i;
}


// ============================================================================
// Fused multi (2..6) same-input prefill MUL_MAT (Q5_0 / F16 / Q8_0>=64 weights, ne11 >= 64)
// Stacks weights into one contiguous FP16 slot in q5_0_f16_cache, converts src1
// once (reusing f16_src1_cache), runs one cublasGemmEx, and scatters rows back
// to F32 dst[0..k-1] via f16_to_f32_split_k.
// Env kill-switch: GGML_CUDA_FN_MULTI_MM_PREFILL (default 1 on sm_60, 0 disables).
// ============================================================================

struct ggml_cuda_multi_mm_split_args {
    float * dst[GGML_CUDA_MAX_MULTI_MM];
    int64_t ldd[GGML_CUDA_MAX_MULTI_MM];
    int     off[GGML_CUDA_MAX_MULTI_MM];
    int     k;
};

static __global__ void f16_to_f32_split_k_vec4(
        const half * __restrict__ src,
        const ggml_cuda_multi_mm_split_args args,
        const int sum_M,
        const int64_t N) {
    const int64_t n_vec     = sum_M / 4;
    const int64_t total_vec = n_vec * N;
    const int64_t stride    = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec; idx += stride) {
        const int64_t n    = idx / n_vec;
        const int     row4 = (int) (idx - n * n_vec);
        const int     row  = row4 * 4;
        float * dst_seg;
        int64_t ldd_seg;
        int     off_seg;
        if (args.k > 5 && row >= args.off[5]) {
            dst_seg = args.dst[5]; ldd_seg = args.ldd[5]; off_seg = args.off[5];
        } else if (args.k > 4 && row >= args.off[4]) {
            dst_seg = args.dst[4]; ldd_seg = args.ldd[4]; off_seg = args.off[4];
        } else if (args.k > 3 && row >= args.off[3]) {
            dst_seg = args.dst[3]; ldd_seg = args.ldd[3]; off_seg = args.off[3];
        } else if (args.k > 2 && row >= args.off[2]) {
            dst_seg = args.dst[2]; ldd_seg = args.ldd[2]; off_seg = args.off[2];
        } else if (args.k > 1 && row >= args.off[1]) {
            dst_seg = args.dst[1]; ldd_seg = args.ldd[1]; off_seg = args.off[1];
        } else {
            dst_seg = args.dst[0]; ldd_seg = args.ldd[0]; off_seg = 0;
        }
        const int local_row = row - off_seg;
        const uint2 raw = __ldg((const uint2 *) (src + n * sum_M + row));
        half2 h0;
        half2 h1;
        memcpy(&h0, &raw.x, sizeof(h0));
        memcpy(&h1, &raw.y, sizeof(h1));
        const float2 lo = __half22float2(h0);
        const float2 hi = __half22float2(h1);
        float4 out;
        out.x = lo.x; out.y = lo.y; out.z = hi.x; out.w = hi.y;
        *((float4 *) (dst_seg + n * ldd_seg + local_row)) = out;
    }
}

static __global__ void f16_to_f32_split_k_scalar(
        const half * __restrict__ src,
        const ggml_cuda_multi_mm_split_args args,
        const int sum_M,
        const int64_t N) {
    const int64_t total  = (int64_t) sum_M * N;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t n   = idx / sum_M;
        const int     row = (int) (idx - n * sum_M);
        float * dst_seg;
        int64_t ldd_seg;
        int     off_seg;
        if (args.k > 5 && row >= args.off[5]) {
            dst_seg = args.dst[5]; ldd_seg = args.ldd[5]; off_seg = args.off[5];
        } else if (args.k > 4 && row >= args.off[4]) {
            dst_seg = args.dst[4]; ldd_seg = args.ldd[4]; off_seg = args.off[4];
        } else if (args.k > 3 && row >= args.off[3]) {
            dst_seg = args.dst[3]; ldd_seg = args.ldd[3]; off_seg = args.off[3];
        } else if (args.k > 2 && row >= args.off[2]) {
            dst_seg = args.dst[2]; ldd_seg = args.ldd[2]; off_seg = args.off[2];
        } else if (args.k > 1 && row >= args.off[1]) {
            dst_seg = args.dst[1]; ldd_seg = args.ldd[1]; off_seg = args.off[1];
        } else {
            dst_seg = args.dst[0]; ldd_seg = args.ldd[0]; off_seg = 0;
        }
        const int local_row = row - off_seg;
        dst_seg[n * ldd_seg + local_row] = __half2float(__ldg(src + idx));
    }
}

static bool ggml_cuda_cublas_compute_allows_f16() {
    static const bool ok = []() -> bool {
        const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        if (env_c == nullptr) {
            return true;
        }
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        return env_cpp == "auto" || env_cpp == "f16" || env_cpp == "fp16";
    }();
    return ok;
}

bool ggml_cuda_multi_mul_mat_prefill_supported(
        const ggml_tensor * const * mms, const int k, const int cc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool enabled = getenv("GGML_CUDA_FN_MULTI_MM_PREFILL") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_PREFILL")) != 0;
    if (!enabled || !ggml_cuda_cublas_compute_allows_f16() || mms == nullptr || k < 2 || k > GGML_CUDA_MAX_MULTI_MM) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A ||
            !fast_fp16_hardware_available(cc)) {
        return false;
    }
    const ggml_tensor * first = mms[0];
    if (first == nullptr || first->op != GGML_OP_MUL_MAT ||
            first->src[0] == nullptr || first->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1->type != GGML_TYPE_F32 || src1->data == nullptr ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->ne[0] < 32 || src1->ne[1] < 64 ||
            src1->nb[0] != sizeof(float) || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int64_t K = src1->ne[0];
    const int64_t N = src1->ne[1];
    const uintptr_t s1_0 = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1_1 = s1_0 + ggml_nbytes(src1);
    int64_t sum_M = 0;

    for (int idx = 0; idx < k; ++idx) {
        const ggml_tensor * mm = mms[idx];
        if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
                mm->src[0] == nullptr || mm->src[1] != src1 || mm->data == nullptr) {
            return false;
        }
        if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
            return false;
        }
        const ggml_prec prec = ggml_prec_get_acc(mm);
        if (prec == GGML_PREC_F32 || prec == GGML_PREC_BF16) {
            return false;
        }
        const ggml_tensor * w = mm->src[0];
        if ((w->type != GGML_TYPE_Q5_0 && w->type != GGML_TYPE_F16 &&
                    !(w->type == GGML_TYPE_Q8_0 && w->ne[1] >= 64)) ||
                w->data == nullptr || w->buffer == nullptr ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        if (w->type == GGML_TYPE_Q8_0 && (K % QK8_0) != 0) {
            return false;
        }
        if (w->ne[0] != K || w->ne[1] < 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
                mm->ne[0] != w->ne[1] || mm->ne[1] != N || mm->ne[2] != 1 || mm->ne[3] != 1) {
            return false;
        }
        if (!ggml_is_contiguously_allocated(w) || !ggml_is_contiguous(w) ||
                w->nb[0] != ggml_type_size(w->type) ||
                w->nb[1] != ggml_row_size(w->type, K)) {
            return false;
        }
        if (w->type == GGML_TYPE_F16 && (reinterpret_cast<uintptr_t>(w->data) % sizeof(half)) != 0) {
            return false;
        }
        if (!ggml_is_contiguous(mm) || mm->nb[0] != sizeof(float) || (mm->nb[1] % sizeof(float)) != 0) {
            return false;
        }
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(mm->data);
        const uintptr_t d1 = d0 + ggml_nbytes(mm);
        if (d0 < s1_1 && s1_0 < d1) {
            return false;
        }
        for (int j = 0; j < k; ++j) {
            const uintptr_t w0 = reinterpret_cast<uintptr_t>(mms[j]->src[0]->data);
            const uintptr_t w1 = w0 + ggml_nbytes(mms[j]->src[0]);
            if (d0 < w1 && w0 < d1) {
                return false;
            }
            if (j < idx) {
                const uintptr_t o0 = reinterpret_cast<uintptr_t>(mms[j]->data);
                const uintptr_t o1 = o0 + ggml_nbytes(mms[j]);
                if (d0 < o1 && o0 < d1) {
                    return false;
                }
            }
        }
        if (w->ne[1] > INT32_MAX - sum_M) {
            return false;
        }
        sum_M += w->ne[1];
    }

    if (sum_M <= 0 || (size_t) K > (SIZE_MAX - 255) / sizeof(half) / (size_t) sum_M) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(mms, k, cc);
    return false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

void ggml_cuda_op_multi_mul_mat_prefill(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * mms, const int k) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(k >= 2 && k <= GGML_CUDA_MAX_MULTI_MM);
    auto run_individual = [&]() {
        for (int idx = 0; idx < k; ++idx) {
            ggml_cuda_op_mul_mat(ctx, mms[idx]);
        }
    };

    if (ctx.curr_stream_no != 0 || ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
        run_individual();
        return;
    }

    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t K = src1->ne[0];
    const int64_t N = src1->ne[1];
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h  = ctx.cublas_handle();

    ggml_cuda_multi_mm_cache_key key;
    key.k = k;
    key.K = K;
    int64_t sum_M = 0;
    for (int idx = 0; idx < k; ++idx) {
        const ggml_tensor * w = mms[idx]->src[0];
        key.buffer[idx] = w->buffer;
        key.data[idx]   = w->data;
        key.ne01[idx]   = w->ne[1];
        key.type[idx]   = w->type;
        sum_M += w->ne[1];
    }

    const int64_t nelem_w        = K * sum_M;
    const size_t  nbytes_w_f16   = (size_t) nelem_w * sizeof(half);
    const size_t  aligned_nbytes = (nbytes_w_f16 + 255) & ~(size_t) 255;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(main_stream, &cap_status));

    auto & cache = ctx.q5_0_f16_cache;
    const size_t q5_0_cache_budget_bytes = ggml_cuda_q5_0_cache_budget_bytes();
    const half * stacked_w_ptr = nullptr;
    ggml_cuda_pool_alloc<half> stacked_w_tmp(ctx.pool());

    bool any_planar = false;
    for (int idx = 0; idx < k; ++idx) {
        if (ggml_cuda_any_fn_planar(mms[idx]->src[0])) {
            any_planar = true;
            break;
        }
    }

    if (!any_planar &&
            q5_0_cache_budget_bytes > 0 &&
            nbytes_w_f16 <= q5_0_cache_budget_bytes &&
            (cache.device == -1 || cache.device == ctx.device)) {
        if (cache.device == -1) {
            cache.device = ctx.device;
        }
        const ggml_cuda_multi_mm_lookup_key mkey = { key, main_stream };
        const int hit_idx = ggml_cuda_q5_0_index_find_multi(&cache, mkey);
        if (hit_idx >= 0) {
            auto & e = cache.entries[hit_idx];
            e.last_use = ++cache.clock;
            stacked_w_ptr = reinterpret_cast<const half *>(e.ptr);
        } else if (cap_status == cudaStreamCaptureStatusNone) {
            char * reuse_ptr       = nullptr;
            size_t reuse_cap       = 0;
            bool   reuse_from_slab = false;
            ggml_cuda_q5_0_cache_alloc_slot(
                    ctx, aligned_nbytes, nbytes_w_f16, main_stream,
                    reuse_ptr, reuse_cap, reuse_from_slab);
            if (reuse_ptr != nullptr) {
                int64_t off_rows = 0;
                for (int idx = 0; idx < k; ++idx) {
                    const ggml_tensor * w = mms[idx]->src[0];
                    const int64_t nelem_i = w->ne[0] * w->ne[1];
                    half * dst_h = reinterpret_cast<half *>(reuse_ptr) + off_rows * K;
                    if (w->type == GGML_TYPE_Q5_0 || w->type == GGML_TYPE_Q8_0) {
                        const auto convert_func = ggml_get_to_fp16_cuda(w->type);
                        GGML_ASSERT(convert_func != nullptr);
                        convert_func(w->data, dst_h, nelem_i, main_stream);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(dst_h, w->data, (size_t) nelem_i * sizeof(half), cudaMemcpyDeviceToDevice, main_stream));
                    }
                    off_rows += w->ne[1];
                }
                ggml_backend_cuda_context::q5_0_f16_cache_entry entry;
                entry.ptr       = reuse_ptr;
                entry.cap       = reuse_cap;
                entry.buffer    = nullptr;
                entry.data      = ggml_cuda_multi_mm_key_insert(&cache, key);
                entry.ne[0]     = sum_M;
                entry.ne[1]     = K;
                entry.ne[2]     = k;
                entry.ne[3]     = 0;
                entry.stream    = main_stream;
                entry.last_use  = ++cache.clock;
                entry.from_slab = reuse_from_slab;
                cache.entries.push_back(entry);
                ggml_cuda_q5_0_index_insert_multi(&cache, mkey, cache.entries.size() - 1);
                cache.used_bytes += reuse_cap;
                stacked_w_ptr = reinterpret_cast<const half *>(reuse_ptr);
            }
        } else {
            run_individual();
            return;
        }
    } else if (cap_status != cudaStreamCaptureStatusNone) {
        run_individual();
        return;
    }

    if (stacked_w_ptr == nullptr) {
        stacked_w_tmp.alloc((size_t) nelem_w);
        int64_t off_rows = 0;
        for (int idx = 0; idx < k; ++idx) {
            const ggml_tensor * w = mms[idx]->src[0];
            const int64_t nelem_i = w->ne[0] * w->ne[1];
            half * dst_h = stacked_w_tmp.get() + off_rows * K;
            if (ggml_cuda_any_fn_planar(w)) {
                ggml_cuda_any_fn_dequantize(w, dst_h, GGML_TYPE_F16, main_stream);
            } else if (w->type == GGML_TYPE_Q5_0 || w->type == GGML_TYPE_Q8_0) {
                const auto convert_func = ggml_get_to_fp16_cuda(w->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(w->data, dst_h, nelem_i, main_stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dst_h, w->data, (size_t) nelem_i * sizeof(half), cudaMemcpyDeviceToDevice, main_stream));
            }
            off_rows += w->ne[1];
        }
        stacked_w_ptr = stacked_w_tmp.get();
    }

    // Convert src1 F32 -> F16 once, reusing f16_src1_cache when safe.
    const half * src1_ptr = nullptr;
    ggml_cuda_pool_alloc<half> src1_alloc(ctx.pool());
    bool used_f16_cache = false;
    static const bool f16_reuse_enabled =
        getenv("GGML_CUDA_CUBLAS_F16_REUSE") == nullptr ||
        atoi(getenv("GGML_CUDA_CUBLAS_F16_REUSE")) != 0;
    const bool cache_stream_ok = ctx.curr_stream_no == 0 &&
        (ctx.f16_src1_cache_stream == nullptr || ctx.f16_src1_cache_stream == main_stream);
    if (f16_reuse_enabled && cache_stream_ok) {
        const int64_t nelem      = ggml_nelements(src1);
        const size_t  nbytes_f16 = (size_t) nelem * sizeof(half);
        const size_t  src1_bytes = ggml_nbytes(src1);
        const bool hit = ctx.f16_src1_cache_mem    != nullptr &&
                         ctx.f16_src1_cache_src1   == src1 &&
                         ctx.f16_src1_cache_data   == src1->data &&
                         ctx.f16_src1_cache_nelem  == nelem &&
                         ctx.f16_src1_cache_stream == main_stream;
        if (hit) {
            src1_ptr = reinterpret_cast<const half *>(ctx.f16_src1_cache_mem);
            used_f16_cache = true;
        } else if (cap_status == cudaStreamCaptureStatusNone) {
            if (nbytes_f16 > ctx.f16_src1_cache_cap) {
                ctx.f16_src1_cache_clear();
                if (ctx.f16_src1_cache_mem != nullptr) {
#ifdef USE_CUDA_GRAPH
                    if (ctx.any_cuda_graph_has_instance()) {
                        ctx.retire_cache_mem(ctx.f16_src1_cache_mem, ctx.f16_src1_cache_cap);
                    } else
#endif
                    {
                        ctx.f16_src1_cache_free();
                    }
                }
                ggml_cuda_set_device(ctx.device);
                CUDA_CHECK(cudaMalloc((void **) &ctx.f16_src1_cache_mem, nbytes_f16));
                ctx.f16_src1_cache_cap = nbytes_f16;
            }
            const auto convert_func = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, reinterpret_cast<half *>(ctx.f16_src1_cache_mem), nelem, main_stream);
            src1_ptr = reinterpret_cast<const half *>(ctx.f16_src1_cache_mem);
            ctx.f16_src1_cache_src1       = src1;
            ctx.f16_src1_cache_data       = src1->data;
            ctx.f16_src1_cache_src1_bytes = src1_bytes;
            ctx.f16_src1_cache_nelem      = nelem;
            ctx.f16_src1_cache_stream     = main_stream;
            used_f16_cache = true;
        }
    }
    if (!used_f16_cache) {
        const int64_t nelem = ggml_nelements(src1);
        src1_alloc.alloc((size_t) nelem);
        const auto convert_func = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        GGML_ASSERT(convert_func != nullptr);
        convert_func(src1->data, src1_alloc.get(), nelem, main_stream);
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<half> dst_tmp(ctx.pool(), (size_t) sum_M * N);

    using traits = batched_mul_mat_traits<GGML_TYPE_F16>;
    const void * alpha = traits::get_alpha();
    const void * beta  = traits::get_beta();

    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    bool allow_algo_fallback = false;
    static const bool sm60_hgemm_enabled =
        getenv("GGML_CUDA_SM60_HGEMM") == nullptr ||
        atoi(getenv("GGML_CUDA_SM60_HGEMM")) != 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (sm60_hgemm_enabled &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_DP4A &&
            N >= 256 && sum_M >= 256 && K >= 256) {
        algo = ggml_cuda_sm60_hgemm_algo(sum_M, N, K);
        allow_algo_fallback = (algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP && algo != CUBLAS_GEMM_DEFAULT);
    }

    cublasStatus_t st = cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            (int) sum_M, (int) N, (int) K,
            alpha, stacked_w_ptr, CUDA_R_16F, (int) K,
                   src1_ptr,      CUDA_R_16F, (int) K,
            beta,  dst_tmp.get(), CUDA_R_16F, (int) sum_M,
            CUBLAS_COMPUTE_16F, algo);
    if (allow_algo_fallback && (st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_ARCH_MISMATCH)) {
        st = cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                (int) sum_M, (int) N, (int) K,
                alpha, stacked_w_ptr, CUDA_R_16F, (int) K,
                       src1_ptr,      CUDA_R_16F, (int) K,
                beta,  dst_tmp.get(), CUDA_R_16F, (int) sum_M,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
    }
    CUBLAS_CHECK(st);

    ggml_cuda_multi_mm_split_args split_args = {};
    split_args.k = k;
    int off_rows = 0;
    bool vec4_ok = (sum_M % 4 == 0) && ((reinterpret_cast<uintptr_t>(dst_tmp.get()) & 7u) == 0);
    for (int idx = 0; idx < k; ++idx) {
        ggml_tensor * d = mms[idx];
        const int m_i     = (int) d->ne[0];
        const int64_t ldd = (int64_t) (d->nb[1] / sizeof(float));
        split_args.dst[idx] = (float *) d->data;
        split_args.ldd[idx] = ldd;
        split_args.off[idx] = off_rows;
        off_rows += m_i;
        if ((m_i % 4 != 0) || (ldd % 4 != 0) || ((reinterpret_cast<uintptr_t>(d->data) & 15u) != 0)) {
            vec4_ok = false;
        }
    }

    if (vec4_ok) {
        const int64_t total_vec = (int64_t) (sum_M / 4) * N;
        const unsigned grid_x = (unsigned) std::min<int64_t>((total_vec + 255) / 256, 65535);
        f16_to_f32_split_k_vec4<<<grid_x, 256, 0, main_stream>>>(dst_tmp.get(), split_args, (int) sum_M, N);
    } else {
        const int64_t total = (int64_t) sum_M * N;
        const unsigned grid_x = (unsigned) std::min<int64_t>((total + 255) / 256, 65535);
        f16_to_f32_split_k_scalar<<<grid_x, 256, 0, main_stream>>>(dst_tmp.get(), split_args, (int) sum_M, N);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, mms, k);
    GGML_ABORT("multi_mul_mat_prefill is only implemented for CUDA");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// ============================================================================
// Fused multi (2..6) same-input decode MUL_MAT on sm_60 (ne11 <= 8).
// Supports mixed Q5_0 + native F16 + pinned FP16-cached small Q8_0 (ne[1] <= 128),
// e.g. GDN 6-way (wq/wk/wv/wg Q5_0 + beta/alpha Q8_0->F16) and MQA indexer 2-way
// (indexer_attn_k [128] + indexer_proj [4] Q8_0->F16) in one HFMA2 kernel launch,
// reusing ctx.a16_cache populated by dsv4-hc/norm producers.
// Env kill-switches:
//   GGML_CUDA_FN_MULTI_MM_DECODE     (default 1 on sm_60, 0 disables)
//   GGML_CUDA_Q8_0_SMALL_F16_CACHE   (default 1, 0 disables small Q8_0 -> F16 caching)
//   GGML_CUDA_MULTI_MM_DECODE_SM60_ALL (default 0, 1 also routes <=4-seg non-Q8 groups here)
// ============================================================================

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int MM_A16_QK     = 32;
static constexpr int MM_A16_NWARPS = 4;
static constexpr int MM_A16_QG     = 8;
static constexpr int MM_A16_QBLOCK = 128;

struct mm_a16_multi6_args {
    const void * vx[GGML_CUDA_MAX_MULTI_MM];
    float *      dst[GGML_CUDA_MAX_MULTI_MM];
    int          row_off[GGML_CUDA_MAX_MULTI_MM];
    int          stride_row[GGML_CUDA_MAX_MULTI_MM];
    int          stride_dst[GGML_CUDA_MAX_MULTI_MM];
    uint8_t      is_f16[GGML_CUDA_MAX_MULTI_MM];
    int          k;
};

static __device__ __forceinline__ half mm_a16_u16_to_half(const uint16_t bits) {
    half h;
    memcpy(&h, &bits, sizeof(h));
    return h;
}

static __device__ __forceinline__ float mm_a16_dequant_q5_halfblock(
        const char * __restrict__ xr, const int kb, const int kh,
        const half2 magic, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    static_assert(MM_A16_QK == QK5_0 && sizeof(block_q5_0) == 22, "unexpected block_q5_0 layout");
    const int boff  = kb * (int) sizeof(block_q5_0);
    const int shift = (kb & 1) ? 0 : 2;
    const int sel   = shift ? 0x5432 : 0x3210;
    const int offQH = boff + 2 - shift;
    const int offQ  = boff + 6 + 8 * kh - shift;

    const int * pQH = (const int *) (xr + offQH);
    const int uQH0  = __ldg(pQH + 0);
    const int uQH1  = shift ? __ldg(pQH + 1) : 0;
    const uint16_t d_bits = shift ? (uint16_t) uQH0 : __ldg((const uint16_t *) (xr + boff));
    const unsigned int qh = (unsigned int) __byte_perm(uQH0, uQH1, sel);

    const int * pQ = (const int *) (xr + offQ);
    const int u0 = __ldg(pQ + 0);
    const int u1 = __ldg(pQ + 1);
    const int u2 = shift ? __ldg(pQ + 2) : 0;

    const unsigned int q0    = (unsigned int) __byte_perm(u0, u1, sel);
    const unsigned int q1    = (unsigned int) __byte_perm(u1, u2, sel);
    const unsigned int qh_lo = qh >> (8 * kh);
    const unsigned int qh_hi = qh >> (8 * kh + 16);
    const unsigned int h0    = (( qh_lo       & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int h1    = (((qh_lo >> 4) & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int h2    = (( qh_hi       & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int h3    = (((qh_hi >> 4) & 0xFu) * 0x02040810u) & 0x10101010u;
    const unsigned int lo0   = ( q0       & 0x0F0F0F0Fu) | h0;
    const unsigned int hi0   = ((q0 >> 4) & 0x0F0F0F0Fu) | h2;
    const unsigned int lo1   = ( q1       & 0x0F0F0F0Fu) | h1;
    const unsigned int hi1   = ((q1 >> 4) & 0x0F0F0F0Fu) | h3;

    const int t0 = __byte_perm(lo0, 0x64646464, 0x5240);
    const int t1 = __byte_perm(hi0, 0x64646464, 0x5240);
    const int t2 = __byte_perm(lo0, 0x64646464, 0x5341);
    const int t3 = __byte_perm(hi0, 0x64646464, 0x5341);
    const int t4 = __byte_perm(lo1, 0x64646464, 0x5240);
    const int t5 = __byte_perm(hi1, 0x64646464, 0x5240);
    const int t6 = __byte_perm(lo1, 0x64646464, 0x5341);
    const int t7 = __byte_perm(hi1, 0x64646464, 0x5341);
    w[0] = __hsub2(*((const half2 *) &t0), magic);
    w[1] = __hsub2(*((const half2 *) &t1), magic);
    w[2] = __hsub2(*((const half2 *) &t2), magic);
    w[3] = __hsub2(*((const half2 *) &t3), magic);
    w[4] = __hsub2(*((const half2 *) &t4), magic);
    w[5] = __hsub2(*((const half2 *) &t5), magic);
    w[6] = __hsub2(*((const half2 *) &t6), magic);
    w[7] = __hsub2(*((const half2 *) &t7), magic);

    return __half2float(mm_a16_u16_to_half(d_bits));
#else
    GGML_UNUSED_VARS(xr, kb, kh, magic, w);
    NO_DEVICE_CODE;
    return 0.0f;
#endif
}

static __device__ __forceinline__ void mm_a16_load_f16_halfblock(
        const char * __restrict__ xr, const int kb, const int kh, half2 w[8]) {
#if defined(FP16_AVAILABLE)
    const uint4 * xp = (const uint4 *) ((const uint16_t *) xr + kb * MM_A16_QK + kh * 8);
    const uint4 lo = __ldg(xp);
    const uint4 hi = __ldg(xp + 2);
    const int t0 = __byte_perm(lo.x, lo.y, 0x5410);
    const int t1 = __byte_perm(hi.x, hi.y, 0x5410);
    const int t2 = __byte_perm(lo.x, lo.y, 0x7632);
    const int t3 = __byte_perm(hi.x, hi.y, 0x7632);
    const int t4 = __byte_perm(lo.z, lo.w, 0x5410);
    const int t5 = __byte_perm(hi.z, hi.w, 0x5410);
    const int t6 = __byte_perm(lo.z, lo.w, 0x7632);
    const int t7 = __byte_perm(hi.z, hi.w, 0x7632);
    w[0] = *((const half2 *) &t0);
    w[1] = *((const half2 *) &t1);
    w[2] = *((const half2 *) &t2);
    w[3] = *((const half2 *) &t3);
    w[4] = *((const half2 *) &t4);
    w[5] = *((const half2 *) &t5);
    w[6] = *((const half2 *) &t6);
    w[7] = *((const half2 *) &t7);
#else
    GGML_UNUSED_VARS(xr, kb, kh, w);
    NO_DEVICE_CODE;
#endif
}

template <bool vec4>
static __global__ void __launch_bounds__(MM_A16_QBLOCK)
mm_quantize_a16_kernel(
        const float * __restrict__ x, half2 * __restrict__ aq, half2 * __restrict__ ads,
        const int64_t s01, const int nblocks) {
#if defined(FP16_AVAILABLE)
    constexpr int G = MM_A16_QG;
    constexpr int E = MM_A16_QK / G;
    const int tid = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int ib  = tid / G;
    const int l   = tid % G;
    const int row = (int) blockIdx.y;
    if (ib >= nblocks) {
        return;
    }
    const unsigned int gmask = ((1u << G) - 1) << ((threadIdx.x & (WARP_SIZE - 1)) & ~(G - 1));
    const float * xp = x + (size_t) row * (size_t) s01 + ib * MM_A16_QK + l * E;
    float v0, v1, v2, v3;
    if constexpr (vec4) {
        const float4 t = *((const float4 *) xp);
        v0 = t.x; v1 = t.y; v2 = t.z; v3 = t.w;
    } else {
        v0 = xp[0]; v1 = xp[1]; v2 = xp[2]; v3 = xp[3];
    }
    ggml_cuda_a16_quantize_reg4(
            v0, v1, v2, v3,
            aq + (size_t) row * nblocks * (MM_A16_QK / 2),
            ads + (size_t) row * nblocks,
            ib, l, gmask);
#else
    GGML_UNUSED_VARS(x, aq, ads, s01, nblocks);
    NO_DEVICE_CODE;
#endif
}

template <bool IS_F16, int ncols_dst, int nwarps, int nrows_block>
static __device__ __forceinline__ void mm_a16_multi6_k_loop(
        const char * const xbase, const int stride_row_bytes,
        const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int stride_col_aq, const int stride_col_ads,
        const int tid, const int nthreads,
        float (&sumf)[ncols_dst][nrows_block]) {
#if defined(FP16_AVAILABLE)
    const half2 magic = __float2half2_rn(1040.0f);
    if constexpr (IS_F16) {
        GGML_UNUSED(magic);
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            sumf[j][i] = 0.0f;
        }
    }

    const size_t aq_col_step  = (size_t) stride_col_aq;
    const size_t ads_col_step = (size_t) stride_col_ads;
    const size_t row_step     = (size_t) stride_row_bytes;
    if constexpr (ncols_dst == 1) {
        GGML_UNUSED_VARS(aq_col_step, ads_col_step);
    }
    if constexpr (nrows_block == 1) {
        GGML_UNUSED(row_step);
    }
    const half2 * aq_t  = aq  + (size_t) tid * (MM_A16_QK / 4);
    const half2 * ads_t = ads + (tid >> 1);

    for (int t = tid; t < 2 * nblocks; t += nthreads, aq_t += (size_t) nthreads * (MM_A16_QK / 4), ads_t += (nthreads >> 1)) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];
        const half2 * ap   = aq_t;
        const half2 * adsp = ads_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int4 av = __ldg((const int4 *) (ap + 4 * c2));
                a[j][4 * c2 + 0] = *((const half2 *) &av.x);
                a[j][4 * c2 + 1] = *((const half2 *) &av.y);
                a[j][4 * c2 + 2] = *((const half2 *) &av.z);
                a[j][4 * c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __half2float(mm_a16_u16_to_half(__ldg((const uint16_t *) adsp)));
            if constexpr (ncols_dst > 1) {
                if (j + 1 < ncols_dst) {
                    ap   += aq_col_step;
                    adsp += ads_col_step;
                }
            }
        }

        const char * xr = xbase;
#pragma unroll
        for (int i = 0; i < nrows_block; ++i) {
            half2 w[8];
            float d = 1.0f;
            if constexpr (IS_F16) {
                GGML_UNUSED(d);
                mm_a16_load_f16_halfblock(xr, kb, kh, w);
            } else {
                d = mm_a16_dequant_q5_halfblock(xr, kb, kh, magic, w);
            }

#pragma unroll
            for (int j = 0; j + 1 < ncols_dst; j += 2) {
                half2 s0 = __hmul2(w[0], a[j + 0][0]);
                half2 s1 = __hmul2(w[0], a[j + 1][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    s0 = __hfma2(w[c], a[j + 0][c], s0);
                    s1 = __hfma2(w[c], a[j + 1][c], s1);
                }
                const half2 lo2 = make_half2(__low2half(s0), __low2half(s1));
                const half2 hi2 = make_half2(__high2half(s0), __high2half(s1));
                const float2 f2 = __half22float2(__hadd2(lo2, hi2));
                if constexpr (IS_F16) {
                    sumf[j + 0][i] += yd[j + 0] * f2.x;
                    sumf[j + 1][i] += yd[j + 1] * f2.y;
                } else {
                    sumf[j + 0][i] += yd[j + 0] * (d * f2.x);
                    sumf[j + 1][i] += yd[j + 1] * (d * f2.y);
                }
            }
            if constexpr ((ncols_dst & 1) != 0) {
                constexpr int jt = ncols_dst - 1;
                half2 sacc = __hmul2(w[0], a[jt][0]);
#pragma unroll
                for (int c = 1; c < 8; ++c) {
                    sacc = __hfma2(w[c], a[jt][c], sacc);
                }
                const float af = __half2float(__hadd(__low2half(sacc), __high2half(sacc)));
                if constexpr (IS_F16) {
                    sumf[jt][i] += yd[jt] * af;
                } else {
                    sumf[jt][i] += yd[jt] * (d * af);
                }
            }
            if constexpr (nrows_block > 1) {
                if (i + 1 < nrows_block) {
                    xr += row_step;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    NO_DEVICE_CODE;
#endif
}

template <bool ALL_F16, int ncols_dst, int nwarps, int nrows_block>
static __global__ void __launch_bounds__(WARP_SIZE * nwarps,
        (ncols_dst >= 5 ? 2 : 4) * (MM_A16_NWARPS / nwarps))
mul_mat_vec_a16_multi6_sm60_kernel(
        const mm_a16_multi6_args args, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int stride_col_aq, const int stride_col_ads) {
#if defined(FP16_AVAILABLE)
    const int g_row0   = (int) blockIdx.x * nrows_block;
    const int tid      = (int) threadIdx.x + (int) threadIdx.y * WARP_SIZE;
    const int nthreads = WARP_SIZE * nwarps;

    const void * vx;
    float *      dst;
    int          row0;
    int          stride_row_bytes;
    int          stride_col_dst;
    bool         seg_is_f16;
    if (args.k > 5 && g_row0 >= args.row_off[5]) {
        vx = args.vx[5]; dst = args.dst[5]; row0 = g_row0 - args.row_off[5];
        stride_row_bytes = args.stride_row[5]; stride_col_dst = args.stride_dst[5];
        seg_is_f16 = args.is_f16[5] != 0;
    } else if (args.k > 4 && g_row0 >= args.row_off[4]) {
        vx = args.vx[4]; dst = args.dst[4]; row0 = g_row0 - args.row_off[4];
        stride_row_bytes = args.stride_row[4]; stride_col_dst = args.stride_dst[4];
        seg_is_f16 = args.is_f16[4] != 0;
    } else if (args.k > 3 && g_row0 >= args.row_off[3]) {
        vx = args.vx[3]; dst = args.dst[3]; row0 = g_row0 - args.row_off[3];
        stride_row_bytes = args.stride_row[3]; stride_col_dst = args.stride_dst[3];
        seg_is_f16 = args.is_f16[3] != 0;
    } else if (args.k > 2 && g_row0 >= args.row_off[2]) {
        vx = args.vx[2]; dst = args.dst[2]; row0 = g_row0 - args.row_off[2];
        stride_row_bytes = args.stride_row[2]; stride_col_dst = args.stride_dst[2];
        seg_is_f16 = args.is_f16[2] != 0;
    } else if (args.k > 1 && g_row0 >= args.row_off[1]) {
        vx = args.vx[1]; dst = args.dst[1]; row0 = g_row0 - args.row_off[1];
        stride_row_bytes = args.stride_row[1]; stride_col_dst = args.stride_dst[1];
        seg_is_f16 = args.is_f16[1] != 0;
    } else {
        vx = args.vx[0]; dst = args.dst[0]; row0 = g_row0;
        stride_row_bytes = args.stride_row[0]; stride_col_dst = args.stride_dst[0];
        seg_is_f16 = args.is_f16[0] != 0;
    }

    float sumf[ncols_dst][nrows_block];
    const char * const xbase = (const char *) vx + (size_t) row0 * (size_t) stride_row_bytes;

    if constexpr (ALL_F16) {
        GGML_UNUSED(seg_is_f16);
        mm_a16_multi6_k_loop<true, ncols_dst, nwarps, nrows_block>(
            xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
    } else {
        if (seg_is_f16) {
            mm_a16_multi6_k_loop<true, ncols_dst, nwarps, nrows_block>(
                xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
        } else {
            mm_a16_multi6_k_loop<false, ncols_dst, nwarps, nrows_block>(
                xbase, stride_row_bytes, aq, ads, nblocks, stride_col_aq, stride_col_ads, tid, nthreads, sumf);
        }
    }

    if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == (unsigned int) i) {
                    dst[(size_t) j * (size_t) stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][nrows_block];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < nrows_block; ++i) {
                if (threadIdx.x == (unsigned int) i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        acc += tmp[w][j][i];
                    }
                    dst[(size_t) j * (size_t) stride_col_dst + row0 + i] = acc;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(args, aq, ads, nblocks, stride_col_aq, stride_col_ads);
    NO_DEVICE_CODE;
#endif
}

static bool mm_a16_f16_seg_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || (src0->ne[0] % MM_A16_QK) != 0 || (src0->ne[1] % 4) != 0) {
        return false;
    }
    if (src0->ne[0] / MM_A16_QK > INT_MAX || src0->ne[1] > INT_MAX || src0->nb[1] > (size_t) INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src0->nb[0] != sizeof(ggml_fp16_t) || (src0->nb[1] % 16) != 0) {
        return false;
    }
    if (src0->data == nullptr || (((uintptr_t) src0->data) % 16) != 0) {
        return false;
    }
    if ((src1->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    return src1->ne[1] >= 1 && src1->ne[1] <= 8;
}

static bool mm_a16_prepare_activations(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        const bool any_dst_overlaps_src1,
        ggml_cuda_pool_alloc<half2> & aq_scoped,
        ggml_cuda_pool_alloc<half2> & ads_scoped,
        const half2 * & aq_out,
        const half2 * & ads_out) {
    static const bool a16_cache_enabled = getenv("GGML_CUDA_MMVQ_A16_CACHE") == nullptr ||
        atoi(getenv("GGML_CUDA_MMVQ_A16_CACHE")) != 0;
    cudaStream_t stream = ctx.stream();
    const int64_t ne00    = src1->ne[0];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / MM_A16_QK);
    const size_t  aq_size    = (size_t) ne11 * nblocks * (MM_A16_QK / 2) * sizeof(half2);
    const size_t  ads_size   = (size_t) ne11 * nblocks * sizeof(half2);
    const size_t  total_size = aq_size + ads_size;
    const size_t  src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const int64_t s11        = (int64_t) (src1->nb[1] / sizeof(float));

    const bool cacheable = a16_cache_enabled &&
                           ctx.curr_stream_no == 0 &&
                           (ctx.a16_cache_stream == nullptr || ctx.a16_cache_stream == stream);
    const bool hit = cacheable &&
                     ctx.a16_cache_mem        != nullptr &&
                     ctx.a16_cache_src1       != nullptr &&
                     ctx.a16_cache_data       == src1->data &&
                     ctx.a16_cache_src1_bytes == src1_bytes &&
                     ctx.a16_cache_stream     == stream &&
                     ctx.a16_cache_aq_size    == aq_size &&
                     ctx.a16_cache_ads_size   == ads_size &&
                     ctx.a16_cache_s[0]       == nblocks &&
                     ctx.a16_cache_s[1]       == ne11 &&
                     ctx.a16_cache_s[2]       == 1 &&
                     ctx.a16_cache_s[3]       == s11 &&
                     ctx.a16_cache_s[4]       == 0;
    if (hit) {
        aq_out  = (const half2 *) ctx.a16_cache_mem;
        ads_out = (const half2 *) (ctx.a16_cache_mem + aq_size);
        return true;
    }

    bool use_cache = false;
    half2 * aq_dst  = nullptr;
    half2 * ads_dst = nullptr;
    if (cacheable) {
        if (ctx.a16_cache_mem != nullptr && total_size <= ctx.a16_cache_cap) {
            use_cache = true;
        } else {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
            if (cap_status == cudaStreamCaptureStatusNone) {
                ctx.a16_cache_clear();
                if (ctx.a16_cache_mem != nullptr) {
#ifdef USE_CUDA_GRAPH
                    if (ctx.any_cuda_graph_has_instance()) {
                        ctx.retire_cache_mem(ctx.a16_cache_mem, ctx.a16_cache_cap);
                    } else
#endif
                    {
                        ctx.a16_cache_free();
                    }
                }
                ggml_cuda_set_device(ctx.device);
                if (cudaMalloc((void **) &ctx.a16_cache_mem, total_size) == cudaSuccess) {
                    ctx.a16_cache_cap = total_size;
                    use_cache = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    }

    if (use_cache) {
        aq_dst  = (half2 *) ctx.a16_cache_mem;
        ads_dst = (half2 *) (ctx.a16_cache_mem + aq_size);
        if (!any_dst_overlaps_src1) {
            ctx.a16_cache_src1       = src1;
            ctx.a16_cache_data       = src1->data;
            ctx.a16_cache_src1_bytes = src1_bytes;
            ctx.a16_cache_stream     = stream;
            ctx.a16_cache_aq_size    = aq_size;
            ctx.a16_cache_ads_size   = ads_size;
            ctx.a16_cache_s[0]       = nblocks;
            ctx.a16_cache_s[1]       = ne11;
            ctx.a16_cache_s[2]       = 1;
            ctx.a16_cache_s[3]       = s11;
            ctx.a16_cache_s[4]       = 0;
        } else {
            ctx.a16_cache_clear();
        }
    } else {
        aq_scoped.alloc((size_t) ne11 * nblocks * (MM_A16_QK / 2));
        ads_scoped.alloc((size_t) ne11 * nblocks);
        aq_dst  = aq_scoped.get();
        ads_dst = ads_scoped.get();
    }

    const bool vec4 = (((uintptr_t) src1->data) % 16 == 0) && ((src1->nb[1] % 16) == 0);
    const dim3 qgrid((unsigned) ((nblocks * MM_A16_QG + MM_A16_QBLOCK - 1) / MM_A16_QBLOCK), (unsigned) ne11, 1);
    const dim3 qblock(MM_A16_QBLOCK, 1, 1);
    if (vec4) {
        mm_quantize_a16_kernel<true><<<qgrid, qblock, 0, stream>>>(
                (const float *) src1->data, aq_dst, ads_dst, s11, nblocks);
    } else {
        mm_quantize_a16_kernel<false><<<qgrid, qblock, 0, stream>>>(
                (const float *) src1->data, aq_dst, ads_dst, s11, nblocks);
    }
    CUDA_CHECK(cudaGetLastError());
    aq_out  = aq_dst;
    ads_out = ads_dst;
    return use_cache;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_multi_mul_mat_decode_sm60_supported(
        const ggml_tensor * const * mms, const int k, const int cc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool opt_in = getenv("GGML_CUDA_MULTI_MM_DECODE_SM60") != nullptr &&
        atoi(getenv("GGML_CUDA_MULTI_MM_DECODE_SM60")) != 0;
    static const bool enabled = getenv("GGML_CUDA_FN_MULTI_MM_DECODE") == nullptr ||
        atoi(getenv("GGML_CUDA_FN_MULTI_MM_DECODE")) != 0;
    static const bool route_all = getenv("GGML_CUDA_MULTI_MM_DECODE_SM60_ALL") != nullptr &&
        atoi(getenv("GGML_CUDA_MULTI_MM_DECODE_SM60_ALL")) != 0;
    if (!opt_in || !enabled || mms == nullptr || k < 2 || k > GGML_CUDA_MAX_MULTI_MM) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A ||
            !fast_fp16_hardware_available(cc)) {
        return false;
    }
    const ggml_tensor * first = mms[0];
    if (first == nullptr || first->op != GGML_OP_MUL_MAT ||
            first->src[0] == nullptr || first->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1->type != GGML_TYPE_F32 || src1->data == nullptr ||
            src1->ne[1] < 1 || src1->ne[1] > 8 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(src1)) {
        return false;
    }
    const bool q8_small_ok = ggml_cuda_q8_0_small_f16_cache_enabled() && ggml_cuda_q5_0_cache_budget_bytes() > 0;
    bool has_q8 = false;
    int64_t sum_M = 0;
    for (int idx = 0; idx < k; ++idx) {
        const ggml_tensor * mm = mms[idx];
        if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
                mm->src[0] == nullptr || mm->src[1] != src1 || mm->data == nullptr) {
            return false;
        }
        if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
            return false;
        }
        const ggml_tensor * w = mm->src[0];
        if (w->buffer == nullptr ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        bool seg_ok = false;
        if (w->type == GGML_TYPE_F16) {
            seg_ok = mm_a16_f16_seg_ok(w, src1, mm);
        } else if (w->type == GGML_TYPE_Q5_0) {
            seg_ok = ggml_cuda_mul_mat_vec_q5_0_a16_supported(w, src1, mm, cc);
        } else if (w->type == GGML_TYPE_Q8_0) {
            has_q8 = true;
            seg_ok = q8_small_ok &&
                     ggml_cuda_q8_0_small_f16_weight_ok(w) &&
                     (w->ne[1] % 4) == 0 &&
                     w->ne[0] == src1->ne[0] &&
                     mm->ne[0] == w->ne[1] &&
                     mm->ne[1] == src1->ne[1] &&
                     mm->ne[2] == 1 && mm->ne[3] == 1 &&
                     ggml_is_contiguous(mm) &&
                     mm->nb[0] == sizeof(float) &&
                     (mm->nb[1] % sizeof(float)) == 0 &&
                     (w->ne[0] * (int64_t) sizeof(half)) <= (int64_t) INT_MAX;
        }
        if (!seg_ok) {
            return false;
        }
        if (w->ne[1] > INT_MAX - sum_M) {
            return false;
        }
        sum_M += w->ne[1];
    }
    if (sum_M < 64 || (sum_M % 4) != 0) {
        return false;
    }
    return route_all || k > 4 || has_q8;
#else
    GGML_UNUSED_VARS(mms, k, cc);
    return false;
#endif
}

void ggml_cuda_op_multi_mul_mat_decode_sm60(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * mms, const int k) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(k >= 2 && k <= GGML_CUDA_MAX_MULTI_MM);
    auto run_individual = [&]() {
        for (int idx = 0; idx < k; ++idx) {
            ggml_cuda_op_mul_mat(ctx, mms[idx]);
        }
    };

    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t ne00    = src1->ne[0];
    const int64_t ne11    = src1->ne[1];
    const int     nblocks = (int) (ne00 / MM_A16_QK);
    cudaStream_t  stream  = ctx.stream();

    mm_a16_multi6_args args = {};
    args.k = k;
    int  sum_M   = 0;
    bool all_f16 = true;
    const size_t src1_bytes = (size_t) (ne11 - 1) * src1->nb[1] + (size_t) ne00 * sizeof(float);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1 = s0 + src1_bytes;
    bool any_dst_overlaps_src1 = false;

    for (int idx = 0; idx < k; ++idx) {
        const ggml_tensor * w = mms[idx]->src[0];
        ggml_tensor *       d = mms[idx];
        const void * vx_ptr = nullptr;
        int stride_row = 0;
        bool seg_f16 = false;
        if (w->type == GGML_TYPE_F16) {
            vx_ptr     = w->data;
            stride_row = (int) w->nb[1];
            seg_f16    = true;
        } else if (w->type == GGML_TYPE_Q8_0) {
            const half * f16_ptr = ggml_cuda_q8_0_small_f16_cache_get(
                    ctx, w, stream, /*allow_populate=*/ true);
            if (f16_ptr == nullptr) {
                run_individual();
                return;
            }
            vx_ptr     = f16_ptr;
            stride_row = (int) (w->ne[0] * (int64_t) sizeof(half));
            seg_f16    = true;
        } else {
            vx_ptr     = w->data;
            stride_row = (int) w->nb[1];
            seg_f16    = false;
        }
        all_f16 &= seg_f16;
        GGML_ASSERT((((uintptr_t) vx_ptr) % (seg_f16 ? 16 : 4)) == 0);
        args.vx[idx]         = vx_ptr;
        args.dst[idx]        = (float *) d->data;
        args.row_off[idx]    = sum_M;
        args.stride_row[idx] = stride_row;
        args.stride_dst[idx] = (int) (d->nb[1] / ggml_type_size(d->type));
        args.is_f16[idx]     = seg_f16 ? 1u : 0u;
        sum_M += (int) w->ne[1];

        const uintptr_t d0 = reinterpret_cast<uintptr_t>(d->data);
        const uintptr_t d1 = d0 + ggml_nbytes(d);
        if (d0 < s1 && s0 < d1) {
            any_dst_overlaps_src1 = true;
        }
    }
    GGML_ASSERT(sum_M > 0 && (sum_M % 4) == 0);

    ggml_cuda_pool_alloc<half2> aq_scoped(ctx.pool());
    ggml_cuda_pool_alloc<half2> ads_scoped(ctx.pool());
    const half2 * aq  = nullptr;
    const half2 * ads = nullptr;
    const bool use_cache = mm_a16_prepare_activations(
            ctx, src1, any_dst_overlaps_src1, aq_scoped, ads_scoped, aq, ads);

    static const bool nw1_enabled = getenv("GGML_CUDA_A16_MULTI_NW1") == nullptr ||
        atoi(getenv("GGML_CUDA_A16_MULTI_NW1")) != 0;
    const int  stride_col_aq  = nblocks * (MM_A16_QK / 2);
    const int  stride_col_ads = nblocks;
    const int  n_ctas         = sum_M / 4;
    const dim3 grid((unsigned) n_ctas, 1, 1);

    if (all_f16) {
        if (n_ctas <= 56) {
            const dim3 block(WARP_SIZE, 4, 1);
            switch ((int) ne11) {
#define MM_F16_MULTI6_NW4_CASE(N)                                                                \
                case N:                                                                          \
                    mul_mat_vec_a16_multi6_sm60_kernel<true, N, 4, 4><<<grid, block, 0, stream>>>( \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                  \
                    break;
                MM_F16_MULTI6_NW4_CASE(1) MM_F16_MULTI6_NW4_CASE(2)
                MM_F16_MULTI6_NW4_CASE(3) MM_F16_MULTI6_NW4_CASE(4)
                MM_F16_MULTI6_NW4_CASE(5) MM_F16_MULTI6_NW4_CASE(6)
                MM_F16_MULTI6_NW4_CASE(7) MM_F16_MULTI6_NW4_CASE(8)
#undef MM_F16_MULTI6_NW4_CASE
                default:
                    GGML_ABORT("unsupported width for multi6 f16 nw4 mat-vec");
            }
        } else if (nw1_enabled && ne11 <= 4 && n_ctas >= 112) {
            const dim3 block(WARP_SIZE, 1, 1);
            switch ((int) ne11) {
#define MM_F16_MULTI6_NW1_CASE(N)                                                                \
                case N:                                                                          \
                    mul_mat_vec_a16_multi6_sm60_kernel<true, N, 1, 4><<<grid, block, 0, stream>>>( \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                  \
                    break;
                MM_F16_MULTI6_NW1_CASE(1) MM_F16_MULTI6_NW1_CASE(2)
                MM_F16_MULTI6_NW1_CASE(3) MM_F16_MULTI6_NW1_CASE(4)
#undef MM_F16_MULTI6_NW1_CASE
                default:
                    GGML_ABORT("unsupported width for multi6 f16 nw1 mat-vec");
            }
        } else {
            const dim3 block(WARP_SIZE, 2, 1);
            switch ((int) ne11) {
#define MM_F16_MULTI6_NW2_CASE(N)                                                                \
                case N:                                                                          \
                    mul_mat_vec_a16_multi6_sm60_kernel<true, N, 2, 4><<<grid, block, 0, stream>>>( \
                        args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                  \
                    break;
                MM_F16_MULTI6_NW2_CASE(1) MM_F16_MULTI6_NW2_CASE(2)
                MM_F16_MULTI6_NW2_CASE(3) MM_F16_MULTI6_NW2_CASE(4)
                MM_F16_MULTI6_NW2_CASE(5) MM_F16_MULTI6_NW2_CASE(6)
                MM_F16_MULTI6_NW2_CASE(7) MM_F16_MULTI6_NW2_CASE(8)
#undef MM_F16_MULTI6_NW2_CASE
                default:
                    GGML_ABORT("unsupported width for multi6 f16 nw2 mat-vec");
            }
        }
    } else if (nw1_enabled && ne11 <= 4 && n_ctas >= 112) {
        const dim3 block(WARP_SIZE, 1, 1);
        switch ((int) ne11) {
#define MM_Q5_MULTI6_NW1_CASE(N)                                                                 \
            case N:                                                                              \
                mul_mat_vec_a16_multi6_sm60_kernel<false, N, 1, 4><<<grid, block, 0, stream>>>(  \
                    args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                      \
                break;
            MM_Q5_MULTI6_NW1_CASE(1) MM_Q5_MULTI6_NW1_CASE(2)
            MM_Q5_MULTI6_NW1_CASE(3) MM_Q5_MULTI6_NW1_CASE(4)
#undef MM_Q5_MULTI6_NW1_CASE
            default:
                GGML_ABORT("unsupported width for multi6 q5/f16 nw1 mat-vec");
        }
    } else {
        const dim3 block(WARP_SIZE, 2, 1);
        switch ((int) ne11) {
#define MM_Q5_MULTI6_NW2_CASE(N)                                                                 \
            case N:                                                                              \
                mul_mat_vec_a16_multi6_sm60_kernel<false, N, 2, 4><<<grid, block, 0, stream>>>(  \
                    args, aq, ads, nblocks, stride_col_aq, stride_col_ads);                      \
                break;
            MM_Q5_MULTI6_NW2_CASE(1) MM_Q5_MULTI6_NW2_CASE(2)
            MM_Q5_MULTI6_NW2_CASE(3) MM_Q5_MULTI6_NW2_CASE(4)
            MM_Q5_MULTI6_NW2_CASE(5) MM_Q5_MULTI6_NW2_CASE(6)
            MM_Q5_MULTI6_NW2_CASE(7) MM_Q5_MULTI6_NW2_CASE(8)
#undef MM_Q5_MULTI6_NW2_CASE
            default:
                GGML_ABORT("unsupported width for multi6 q5/f16 nw2 mat-vec");
        }
    }

    if (use_cache && any_dst_overlaps_src1) {
        ctx.a16_cache_clear();
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, mms, k);
    GGML_ABORT("multi_mul_mat_decode_sm60 is only implemented for CUDA");
#endif
}

// ============================================================================
// FP16-cached FP32-acc small-M Q8_0 prefill (sm_60, ne11 >= 64, m_a + m_b <= 32).
// Stacks [w_a; w_b] into q5_0_f16_cache (key k=2, or single lookup when m_b=0),
// reuses f16_src1_cache for x, and writes F32 dst_a/dst_b directly.
// Env kill-switch: GGML_CUDA_DUAL_MM_Q8_F16_SM60 (default 1 on sm_60, 0 disables).
// ============================================================================

void ggml_cuda_op_dual_mm_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * mm_b,
        ggml_tensor * dst_a, ggml_tensor * dst_b);

static bool ggml_cuda_dual_mm_q8_f16_sm60_enabled() {
    static const bool enabled = getenv("GGML_CUDA_DUAL_MM_Q8_F16_SM60") == nullptr ||
        atoi(getenv("GGML_CUDA_DUAL_MM_Q8_F16_SM60")) != 0;
    return enabled;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// 4-warp Split-K exact-FP32 kernel for M <= 4 (e.g. w_proj [3072, 4] Q8_0 prefill, or tiny dual m_a+m_b <= 4).
// Reads cached FP32 weights (dequantized once from Q8_0) and FP32 activations directly; zero f16 conversion.
template <int TN>
static __global__ void __launch_bounds__(128)
mm_f16_m4_splitk_prefill_sm60_kernel(
        const float * __restrict__ w_f32,
        const float * __restrict__ x_f32,
        float * __restrict__       dst_a,
        float * __restrict__       dst_b,
        const int                  K,
        const int                  n_tok,
        const int                  m_a,
        const int                  m_b,
        const int64_t              ldd_a,
        const int64_t              ldd_b) {
    static_assert(TN == 8, "unsupported TN");
    const int tok0 = blockIdx.x * TN;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int M    = m_a + m_b;

    float acc[4][TN];
    #pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            acc[dm][t] = 0.0f;
        }
    }

    const bool full_tok = (tok0 + TN - 1 < n_tok);
    for (int k = wid * 32 + lane; k < K; k += 128) {
        float wf[4];
        #pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
            wf[dm] = (dm < M) ? __ldg(w_f32 + (int64_t) dm * K + k) : 0.0f;
        }
        if (full_tok) {
            #pragma unroll
            for (int t = 0; t < TN; ++t) {
                const float xf = __ldg(x_f32 + (int64_t) (tok0 + t) * K + k);
                #pragma unroll
                for (int dm = 0; dm < 4; ++dm) {
                    acc[dm][t] = fmaf(wf[dm], xf, acc[dm][t]);
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < TN; ++t) {
                if (tok0 + t < n_tok) {
                    const float xf = __ldg(x_f32 + (int64_t) (tok0 + t) * K + k);
                    #pragma unroll
                    for (int dm = 0; dm < 4; ++dm) {
                        acc[dm][t] = fmaf(wf[dm], xf, acc[dm][t]);
                    }
                }
            }
        }
    }

    __shared__ float s_red[4][4][TN];
    #pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
        if (dm < M) {
            #pragma unroll
            for (int t = 0; t < TN; ++t) {
                const float s = warp_reduce_sum<32>(acc[dm][t]);
                if (lane == 0) {
                    s_red[wid][dm][t] = s;
                }
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        const int dm  = lane >> 3;
        const int t   = lane & 7;
        const int tok = tok0 + t;
        if (dm < M && tok < n_tok) {
            const float sum = s_red[0][dm][t] + s_red[1][dm][t] + s_red[2][dm][t] + s_red[3][dm][t];
            if (dm < m_a) {
                dst_a[(int64_t) tok * ldd_a + dm] = sum;
            } else {
                dst_b[(int64_t) tok * ldd_b + (dm - m_a)] = sum;
            }
        }
    }
}

// Double-buffered shared-x exact-FP32 kernel for 1 <= m_a + m_b <= NW * 4 (m_b may be 0).
// NW = 4 (128 thr) for M <= 16; NW = 8 (256 thr) for 17 <= M <= 32; TN = 8.
template <int NW, int TN>
static __global__ void __launch_bounds__(NW * 32)
dual_mm_f16_small_m_prefill_sm60_kernel(
        const float * __restrict__ w_f32,
        const float * __restrict__ x_f32,
        float * __restrict__       dst_a,
        float * __restrict__       dst_b,
        const int                  K,
        const int                  n_tok,
        const int                  m_a,
        const int                  m_b,
        const int64_t              ldd_a,
        const int64_t              ldd_b) {
    static_assert((NW == 4 || NW == 8) && TN == 8, "unsupported NW/TN");
    constexpr int NTHR     = NW * 32;
    constexpr int K_STEP   = 128;               // 4 x 32 floats per token (8,448 B double-buffered SMEM)
    constexpr int N_F4     = TN * (K_STEP / 4); // 8 * 32 = 256 float4 loads per tile
    constexpr int F4_PER_T = N_F4 / NTHR;       // 2 (NW=4) or 1 (NW=8)

    const int tok0 = blockIdx.x * TN;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0   = wid * 4;
    const int M    = m_a + m_b;

    const float * w_row[4];
    #pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
        const int m = m0 + dm;
        w_row[dm] = (m < M) ? (w_f32 + (int64_t) m * K) : nullptr;
    }

    // 132 floats = 528 B/row (16B-aligned rows for float4, bank-conflict-free lane reads).
    __shared__ __align__(16) float s_x[2][TN][132];

    float acc[4][TN];
    #pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            acc[dm][t] = 0.0f;
        }
    }

    float4 rx[F4_PER_T];
    #pragma unroll
    for (int u = 0; u < F4_PER_T; ++u) {
        const int idx = threadIdx.x + u * NTHR;
        const int t   = idx >> 5;
        const int c4  = idx & 31;
        const int tok = tok0 + t;
        const int kk  = c4 * 4;
        if (tok < n_tok && kk < K) {
            const float4 * xp = reinterpret_cast<const float4 *>(x_f32 + (int64_t) tok * K) + c4;
            rx[u] = __ldg(xp);
        } else {
            rx[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    #pragma unroll
    for (int u = 0; u < F4_PER_T; ++u) {
        const int idx = threadIdx.x + u * NTHR;
        const int t   = idx >> 5;
        const int c4  = idx & 31;
        *reinterpret_cast<float4 *>(&s_x[0][t][c4 * 4]) = rx[u];
    }
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += K_STEP) {
        const int nxt_k0 = k0 + K_STEP;
        const bool has_nxt = (nxt_k0 < K);
        if (has_nxt) {
            const int k_f4_off = nxt_k0 >> 2;
            #pragma unroll
            for (int u = 0; u < F4_PER_T; ++u) {
                const int idx = threadIdx.x + u * NTHR;
                const int t   = idx >> 5;
                const int c4  = idx & 31;
                const int tok = tok0 + t;
                const int kk  = nxt_k0 + c4 * 4;
                if (tok < n_tok && kk < K) {
                    const float4 * xp = reinterpret_cast<const float4 *>(x_f32 + (int64_t) tok * K) + k_f4_off + c4;
                    rx[u] = __ldg(xp);
                } else {
                    rx[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int k_base = k0 + b * 32;
            if (k_base < K) {
                float wf[4];
                const int k_off = k_base + lane;
                #pragma unroll
                for (int dm = 0; dm < 4; ++dm) {
                    wf[dm] = (w_row[dm] != nullptr) ? __ldg(w_row[dm] + k_off) : 0.0f;
                }
                const int s_off = b * 32 + lane;
                #pragma unroll
                for (int t = 0; t < TN; ++t) {
                    const float xf = s_x[cur][t][s_off];
                    #pragma unroll
                    for (int dm = 0; dm < 4; ++dm) {
                        acc[dm][t] = fmaf(wf[dm], xf, acc[dm][t]);
                    }
                }
            }
        }

        if (has_nxt) {
            const int nxt_buf = cur ^ 1;
            #pragma unroll
            for (int u = 0; u < F4_PER_T; ++u) {
                const int idx = threadIdx.x + u * NTHR;
                const int t   = idx >> 5;
                const int c4  = idx & 31;
                *reinterpret_cast<float4 *>(&s_x[nxt_buf][t][c4 * 4]) = rx[u];
            }
            cur = nxt_buf;
            __syncthreads();
        }
    }

    #pragma unroll
    for (int dm = 0; dm < 4; ++dm) {
        const int m = m0 + dm;
        if (m < M) {
            const bool is_a = (m < m_a);
            float * dst = is_a ? (dst_a + m) : (dst_b + (m - m_a));
            const int64_t ldd = is_a ? ldd_a : ldd_b;
            #pragma unroll
            for (int t = 0; t < TN; ++t) {
                const float s = warp_reduce_sum<32>(acc[dm][t]);
                const int tok = tok0 + t;
                if (lane == 0 && tok < n_tok) {
                    dst[(int64_t) tok * ldd] = s;
                }
            }
        }
    }
}

static bool ggml_cuda_q8_f16_ranges_overlap(
        const void * a_ptr, const size_t a_bytes,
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

static bool ggml_cuda_q8_f16_weight_ok(const ggml_tensor * w, const int64_t K) {
    return w != nullptr &&
           !ggml_cuda_any_fn_planar(w) &&
           w->type == GGML_TYPE_Q8_0 &&
           w->buffer != nullptr &&
           ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           w->ne[0] == K && w->ne[1] >= 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
           ggml_is_contiguously_allocated(w) &&
           ggml_is_contiguous(w) &&
           w->nb[0] == sizeof(block_q8_0) &&
           w->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, K);
}

static void ggml_cuda_q8_0_f16_prefill_sm60_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_a, const ggml_tensor * w_b,
        const ggml_tensor * x,
        ggml_tensor * dst_a, ggml_tensor * dst_b,
        const std::function<void()> & fallback) {
    if (ctx.curr_stream_no != 0 || ggml_cuda_info().devices[ctx.device].prefer_fp32_acc ||
            w_a->data == nullptr || x->data == nullptr || dst_a->data == nullptr ||
            (w_b != nullptr && (w_b->data == nullptr || dst_b == nullptr || dst_b->data == nullptr))) {
        fallback();
        return;
    }
    if (((uintptr_t) x->data & 15u) != 0) {
        fallback();
        return;
    }

    const int64_t K     = w_a->ne[0];
    const int     m_a   = (int) w_a->ne[1];
    const int     m_b   = w_b != nullptr ? (int) w_b->ne[1] : 0;
    const int     M     = m_a + m_b;
    const int64_t n_tok = x->ne[1];
    cudaStream_t main_stream = ctx.stream();

    // Cache Q8_0 weights dequantized once to exact FP32 (~6.5 MiB total across all GDN + indexer layers).
    // Uses multi_mm lookup key with type=GGML_TYPE_F32 so entries never collide with FP16 cache entries.
    const int64_t nelem_w        = K * (int64_t) M;
    const size_t  nbytes_w_f32   = (size_t) nelem_w * sizeof(float);
    const size_t  aligned_nbytes = (nbytes_w_f32 + 255) & ~(size_t) 255;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(main_stream, &cap_status));

    auto & cache = ctx.q5_0_f16_cache;
    const size_t q5_0_cache_budget_bytes = ggml_cuda_q5_0_cache_budget_bytes();
    const float * w_f32_ptr = nullptr;
    ggml_cuda_pool_alloc<float> w_tmp(ctx.pool());

    const bool any_planar = ggml_cuda_any_fn_planar(w_a) || (w_b != nullptr && ggml_cuda_any_fn_planar(w_b));

    if (!any_planar &&
            q5_0_cache_budget_bytes > 0 &&
            nbytes_w_f32 <= q5_0_cache_budget_bytes &&
            (cache.device == -1 || cache.device == ctx.device)) {
        if (cache.device == -1) {
            cache.device = ctx.device;
        }
        ggml_cuda_multi_mm_cache_key key;
        key.k         = w_b != nullptr ? 2 : 1;
        key.K         = K;
        key.buffer[0] = w_a->buffer;
        key.data[0]   = w_a->data;
        key.ne01[0]   = m_a;
        key.type[0]   = GGML_TYPE_F32;
        if (w_b != nullptr) {
            key.buffer[1] = w_b->buffer;
            key.data[1]   = w_b->data;
            key.ne01[1]   = m_b;
            key.type[1]   = GGML_TYPE_F32;
        }
        const ggml_cuda_multi_mm_lookup_key mkey = { key, main_stream };
        const int hit_idx = ggml_cuda_q5_0_index_find_multi(&cache, mkey);
        if (hit_idx >= 0) {
            auto & e = cache.entries[hit_idx];
            e.last_use = ++cache.clock;
            w_f32_ptr = reinterpret_cast<const float *>(e.ptr);
        } else if (cap_status == cudaStreamCaptureStatusNone) {
            char * reuse_ptr       = nullptr;
            size_t reuse_cap       = 0;
            bool   reuse_from_slab = false;
            ggml_cuda_q5_0_cache_alloc_slot(
                    ctx, aligned_nbytes, nbytes_w_f32, main_stream,
                    reuse_ptr, reuse_cap, reuse_from_slab);
            if (reuse_ptr != nullptr) {
                const auto convert_func = ggml_get_to_fp32_cuda(GGML_TYPE_Q8_0);
                GGML_ASSERT(convert_func != nullptr);
                float * dst_f = reinterpret_cast<float *>(reuse_ptr);
                convert_func(w_a->data, dst_f, K * m_a, main_stream);
                if (w_b != nullptr) {
                    convert_func(w_b->data, dst_f + K * m_a, K * m_b, main_stream);
                }
                ggml_backend_cuda_context::q5_0_f16_cache_entry entry;
                entry.ptr       = reuse_ptr;
                entry.cap       = reuse_cap;
                entry.buffer    = nullptr;
                entry.data      = ggml_cuda_multi_mm_key_insert(&cache, key);
                entry.ne[0]     = M;
                entry.ne[1]     = K;
                entry.ne[2]     = key.k;
                entry.ne[3]     = 0;
                entry.stream    = main_stream;
                entry.last_use  = ++cache.clock;
                entry.from_slab = reuse_from_slab;
                cache.entries.push_back(entry);
                ggml_cuda_q5_0_index_insert_multi(&cache, mkey, cache.entries.size() - 1);
                cache.used_bytes += reuse_cap;
                w_f32_ptr = dst_f;
            }
        } else {
            fallback();
            return;
        }
    } else if (cap_status != cudaStreamCaptureStatusNone) {
        fallback();
        return;
    }

    if (w_f32_ptr == nullptr) {
        w_tmp.alloc((size_t) nelem_w);
        if (ggml_cuda_any_fn_planar(w_a)) {
            ggml_cuda_any_fn_dequantize(w_a, w_tmp.get(), GGML_TYPE_F32, main_stream);
        } else {
            const auto convert_func = ggml_get_to_fp32_cuda(GGML_TYPE_Q8_0);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(w_a->data, w_tmp.get(), K * m_a, main_stream);
        }
        if (w_b != nullptr) {
            if (ggml_cuda_any_fn_planar(w_b)) {
                ggml_cuda_any_fn_dequantize(w_b, w_tmp.get() + K * m_a, GGML_TYPE_F32, main_stream);
            } else {
                const auto convert_func = ggml_get_to_fp32_cuda(GGML_TYPE_Q8_0);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(w_b->data, w_tmp.get() + K * m_a, K * m_b, main_stream);
            }
        }
        w_f32_ptr = w_tmp.get();
    }

    // Read FP32 activations directly (zero F32->F16 rounding drift, zero f16_src1_cache conversion/touch).
    const float * x_f32_ptr = reinterpret_cast<const float *>(x->data);
    GGML_ASSERT(((uintptr_t) w_f32_ptr & 3u) == 0 && ((uintptr_t) x_f32_ptr & 15u) == 0);

    const int64_t ldd_a = (int64_t) (dst_a->nb[1] / sizeof(float));
    const int64_t ldd_b = dst_b != nullptr ? (int64_t) (dst_b->nb[1] / sizeof(float)) : 0;
    float * dst_a_ptr = (float *) dst_a->data;
    float * dst_b_ptr = dst_b != nullptr ? (float *) dst_b->data : nullptr;
    const unsigned grid_x = (unsigned) ((n_tok + 7) / 8);

    if (M <= 4) {
        mm_f16_m4_splitk_prefill_sm60_kernel<8><<<grid_x, 128, 0, main_stream>>>(
                w_f32_ptr, x_f32_ptr, dst_a_ptr, dst_b_ptr,
                (int) K, (int) n_tok, m_a, m_b, ldd_a, ldd_b);
    } else if (M <= 16) {
        dual_mm_f16_small_m_prefill_sm60_kernel<4, 8><<<grid_x, 128, 0, main_stream>>>(
                w_f32_ptr, x_f32_ptr, dst_a_ptr, dst_b_ptr,
                (int) K, (int) n_tok, m_a, m_b, ldd_a, ldd_b);
    } else {
        dual_mm_f16_small_m_prefill_sm60_kernel<8, 8><<<grid_x, 256, 0, main_stream>>>(
                w_f32_ptr, x_f32_ptr, dst_a_ptr, dst_b_ptr,
                (int) K, (int) n_tok, m_a, m_b, ldd_a, ldd_b);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static bool ggml_cuda_single_mm_q8_0_f16_prefill_sm60_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_dual_mm_q8_f16_sm60_enabled() || !ggml_cuda_cublas_compute_allows_f16()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A ||
            !fast_fp16_hardware_available(cc)) {
        return false;
    }
    if (src0 == nullptr || src1 == nullptr || dst == nullptr ||
            dst->op != GGML_OP_MUL_MAT || dst->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_F32 ||
            ggml_get_src_scale(dst, 0) != nullptr || ggml_get_src_scale(dst, 1) != nullptr) {
        return false;
    }
    const ggml_prec prec = ggml_prec_get_acc(dst);
    if (prec == GGML_PREC_F32 || prec == GGML_PREC_BF16) {
        return false;
    }
    if (src0->data == nullptr || src1->data == nullptr || dst->data == nullptr) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->ne[1] < 64 || src1->ne[1] > INT32_MAX ||
            src1->nb[0] != sizeof(float) || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int64_t K = src1->ne[0];
    if (K < 64 || (K % 64) != 0 || K > INT32_MAX || !ggml_cuda_q8_f16_weight_ok(src0, K)) {
        return false;
    }
    const int64_t m_a = src0->ne[1];
    if (m_a < 1 || m_a > 16 || dst->ne[0] != m_a || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    if ((size_t) K > (SIZE_MAX - 255) / sizeof(half) / (size_t) m_a) {
        return false;
    }
    if (ggml_cuda_q8_f16_ranges_overlap(dst->data, ggml_nbytes(dst), src0->data, ggml_nbytes(src0))) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#endif
}

static void ggml_cuda_op_single_mm_q8_0_f16_prefill_sm60(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_q8_0_f16_prefill_sm60_launch(ctx, src0, nullptr, src1, dst, nullptr, [&]() {
        if (ggml_cuda_any_fn_planar(src0)) {
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        } else {
            ggml_cuda_mul_mat_q8_small_m_sm60(ctx, src0, src1, dst);
        }
    });
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
#endif
}

bool ggml_cuda_dual_mm_q8_0_f16_prefill_sm60_supported(
        const ggml_tensor * mm_a, const ggml_tensor * mm_b, const int cc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_dual_mm_q8_f16_sm60_enabled() || !ggml_cuda_cublas_compute_allows_f16()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_DP4A ||
            !fast_fp16_hardware_available(cc)) {
        return false;
    }
    if (mm_a == nullptr || mm_b == nullptr ||
            mm_a->op != GGML_OP_MUL_MAT || mm_b->op != GGML_OP_MUL_MAT ||
            mm_a->type != GGML_TYPE_F32 || mm_b->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_src_scale(mm_a, 0) != nullptr || ggml_get_src_scale(mm_a, 1) != nullptr ||
            ggml_get_src_scale(mm_b, 0) != nullptr || ggml_get_src_scale(mm_b, 1) != nullptr) {
        return false;
    }
    const ggml_prec prec_a = ggml_prec_get_acc(mm_a);
    const ggml_prec prec_b = ggml_prec_get_acc(mm_b);
    if (prec_a == GGML_PREC_F32 || prec_a == GGML_PREC_BF16 ||
            prec_b == GGML_PREC_F32 || prec_b == GGML_PREC_BF16) {
        return false;
    }
    const ggml_tensor * w_a = mm_a->src[0];
    const ggml_tensor * w_b = mm_b->src[0];
    const ggml_tensor * x   = mm_a->src[1];
    if (w_a == nullptr || w_b == nullptr || x == nullptr || mm_b->src[1] != x) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->ne[1] < 64 || x->ne[1] > INT32_MAX ||
            x->nb[0] != sizeof(float) || !ggml_is_contiguous(x)) {
        return false;
    }
    const int64_t K = w_a->ne[0];
    if (K < 64 || (K % 64) != 0 || K > INT32_MAX || x->ne[0] != K ||
            !ggml_cuda_q8_f16_weight_ok(w_a, K) || !ggml_cuda_q8_f16_weight_ok(w_b, K)) {
        return false;
    }
    const int64_t m_a = w_a->ne[1];
    const int64_t m_b = w_b->ne[1];
    const int64_t n_tok = x->ne[1];
    if (m_a < 1 || m_b < 1 || (m_a + m_b) > 32) {
        return false;
    }
    if (mm_a->ne[0] != m_a || mm_b->ne[0] != m_b ||
            mm_a->ne[1] != n_tok || mm_b->ne[1] != n_tok ||
            mm_a->ne[2] != 1 || mm_a->ne[3] != 1 ||
            mm_b->ne[2] != 1 || mm_b->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(mm_a) || !ggml_is_contiguous(mm_b) ||
            mm_a->nb[0] != sizeof(float) || mm_b->nb[0] != sizeof(float) ||
            (mm_a->nb[1] % sizeof(float)) != 0 || (mm_b->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    if ((size_t) K > (SIZE_MAX - 255) / sizeof(half) / (size_t) (m_a + m_b)) {
        return false;
    }
    // Skip overlap checks when data is null (e.g. graph-optimization / alloc-deps passes).
    const size_t da_b = ggml_nbytes(mm_a);
    const size_t db_b = ggml_nbytes(mm_b);
    const size_t wa_b = ggml_nbytes(w_a);
    const size_t wb_b = ggml_nbytes(w_b);
    if (ggml_cuda_q8_f16_ranges_overlap(mm_a->data, da_b, mm_b->data, db_b) ||
            ggml_cuda_q8_f16_ranges_overlap(mm_a->data, da_b, w_a->data, wa_b) ||
            ggml_cuda_q8_f16_ranges_overlap(mm_a->data, da_b, w_b->data, wb_b) ||
            ggml_cuda_q8_f16_ranges_overlap(mm_b->data, db_b, w_a->data, wa_b) ||
            ggml_cuda_q8_f16_ranges_overlap(mm_b->data, db_b, w_b->data, wb_b)) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(mm_a, mm_b, cc);
    return false;
#endif
}

void ggml_cuda_op_dual_mm_q8_0_f16_prefill_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_a, const ggml_tensor * mm_b,
        ggml_tensor * dst_a, ggml_tensor * dst_b) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_q8_0_f16_prefill_sm60_launch(
            ctx, mm_a->src[0], mm_b->src[0], mm_a->src[1], dst_a, dst_b, [&]() {
                if (ggml_cuda_any_fn_planar(mm_a->src[0]) || ggml_cuda_any_fn_planar(mm_b->src[0])) {
                    ggml_cuda_mul_mat_cublas(ctx, mm_a->src[0], mm_a->src[1], dst_a);
                    ggml_cuda_mul_mat_cublas(ctx, mm_b->src[0], mm_b->src[1], dst_b);
                } else {
                    ggml_cuda_op_dual_mm_q8_0(ctx, mm_a, mm_b, dst_a, dst_b);
                }
            });
#else
    GGML_UNUSED_VARS(ctx, mm_a, mm_b, dst_a, dst_b);
    GGML_ABORT("dual_mm_q8_0_f16_prefill_sm60 is only implemented for CUDA");
#endif
}
