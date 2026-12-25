#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fn-nemochonk.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/k3-ibverbs.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmid-f16-sm60.cuh"
#include "ggml-cuda/mmid-iq-sm60.cuh"
#include "ggml-cuda/mmid-mxfp4-sm60.cuh"
#include "ggml-cuda/moe-host.cuh"
#include "ggml-cuda/expert-cache.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-kquant-sm60.cuh"
#include "ggml-cuda/mmid-f16-sm60.cuh"
#include "ggml-cuda/mmid-kq-sm60.cuh"
#include "ggml-cuda/mmid-iq-sm60.cuh"
#include "ggml-cuda/cold-kq.cuh"
#include "ggml-cuda/moe-host.cuh"
#include "ggml-cuda/moe-host-cpu.h"
#include "ggml-cuda/hc-mix.cuh"
#include "ggml-cuda/fn-engine.cuh"
#include "ggml-cuda/fn-moe-kq.cuh"
#include "ggml-cuda/fattn-sel.cuh"
#include "ggml-cuda/expert-cache.cuh"
#include "fn-prof.h"
FN_PROF_DECL("cuda");
#include "ggml-cuda/shexp-fuse.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/mmvq-f16-sm60.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
extern "C" void    ggml_cuda_set_kv_valid_hint(int32_t n_kv_valid);
extern "C" int32_t ggml_cuda_get_kv_valid_hint(void);
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

// set while this thread captures a CUDA graph: a pool allocation cannot synchronize then
static thread_local bool ggml_cuda_capturing = false;

// GGML_CUDA_GRAPH_RECOVER=1: a CUDA error while a graph is captured (ggml_backend_cuda_graph_compute) throws this instead of
// aborting, and the graph is computed without capture
struct ggml_cuda_capture_failure {};
static thread_local bool ggml_cuda_graph_capture = false;

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    if (ggml_cuda_graph_capture && ggml_cuda_capturing) {
        throw ggml_cuda_capture_failure();
    }
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

// one block fills n16 16-byte words and ntail bytes after them (the small fills of the prompt graphs: a memset node
// waits on the copy engine's queue, a kernel does not)
static __global__ void k_fill_bytes(uint4 * __restrict__ p, const uint32_t v4, const int n16, uint8_t * __restrict__ tail, const uint8_t v, const int ntail) {
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
        p[i] = make_uint4(v4, v4, v4, v4);
    }
    if (threadIdx.x < ntail) {
        tail[threadIdx.x] = v;
    }
}

static __global__ void k_fill_bytes_unaligned(uint8_t * __restrict__ p, const uint8_t v, const int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        p[i] = v;
    }
}

void ggml_cuda_fill_async(void * ptr, uint8_t value, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    static const bool memset_env = getenv("GGML_CUDA_FILL_MEMSET") != nullptr && atoi(getenv("GGML_CUDA_FILL_MEMSET")) != 0;
    if (n > 65536 || memset_env) {
        CUDA_CHECK(cudaMemsetAsync(ptr, value, n, stream));
        return;
    }
    if (((uintptr_t) ptr) % 16 == 0) {
        const int n16 = (int) (n / 16), ntail = (int) (n % 16);
        k_fill_bytes<<<1, 256, 0, stream>>>((uint4 *) ptr, 0x01010101u * value, n16, (uint8_t *) ptr + (size_t) n16*16, value, ntail);
    } else {
        k_fill_bytes_unaligned<<<1, 256, 0, stream>>>((uint8_t *) ptr, value, (int) n);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static __global__ void k_fill_bytes(uint4 * dst, uint32_t pat, int n16, uint8_t * tail, uint8_t val, int ntail) {
    const uint4 v = make_uint4(pat, pat, pat, pat);
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
        dst[i] = v;
    }
    for (int i = threadIdx.x; i < ntail; i += blockDim.x) {
        tail[i] = val;
    }
}

static __global__ void k_fill_bytes_unaligned(uint8_t * dst, uint8_t val, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = val;
    }
}

void ggml_cuda_fill_async(void * ptr, uint8_t value, size_t n, cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    if (n > 65536) {
        CUDA_CHECK(cudaMemsetAsync(ptr, value, n, stream));
        return;
    }
    if (((uintptr_t) ptr) % 16 == 0) {
        const int n16 = (int) (n / 16), ntail = (int) (n % 16);
        k_fill_bytes<<<1, 256, 0, stream>>>((uint4 *) ptr, 0x01010101u * value, n16, (uint8_t *) ptr + (size_t) n16*16, value, ntail);
    } else {
        k_fill_bytes_unaligned<<<1, 256, 0, stream>>>((uint8_t *) ptr, value, (int) n);
    }
    CUDA_CHECK(cudaGetLastError());
}

#if defined(__linux__)
static int ggml_cuda_default_mempolicy() {
    static int def = -1;
    if (def < 0) {
        int mode = 0;
        if (syscall(SYS_get_mempolicy, &mode, nullptr, 0, nullptr, 0) != 0) {
            mode = 0;
        }
        def = mode;
    }
    return def;
}

static void ggml_cuda_host_numa_bind(const bool on, const int node_override = -1) {
    static const int node_env = getenv("GGML_CUDA_HOST_NUMA") != nullptr ? atoi(getenv("GGML_CUDA_HOST_NUMA")) : -1;
    const int node = node_override >= 0 ? node_override : node_env;
    if (node < 0 || node >= 64) {
        return;
    }
    const bool inter = node == 7;
    const unsigned long mask = on ? (inter ? 3ul : 1ul << node) : 0;
    static const int mode_pref = getenv("GGML_CUDA_HOST_NUMA_STRICT") != nullptr && atoi(getenv("GGML_CUDA_HOST_NUMA_STRICT")) != 0 ? 2 : 1;
    const int mode = inter ? 3 : mode_pref;
    if (syscall(SYS_set_mempolicy, on ? mode : ggml_cuda_default_mempolicy(), on ? &mask : nullptr, on ? 64 : 0) != 0) {
        GGML_LOG_WARN("%s: set_mempolicy failed for NUMA node %d\n", __func__, node);
    }
}
#else
static void ggml_cuda_host_numa_bind(const bool, const int = -1) {}
#endif

static bool ggml_cuda_host_numa_pools() {
    static const bool on = getenv("GGML_CUDA_MOE_HOST_NUMA_POOLS") != nullptr && atoi(getenv("GGML_CUDA_MOE_HOST_NUMA_POOLS")) != 0;
    return on;
}

int ggml_cuda_host_numa_node_of_device(const int device) {
    if (getenv("GGML_CUDA_MOE_HOST_NUMA_INTERLEAVE") != nullptr && atoi(getenv("GGML_CUDA_MOE_HOST_NUMA_INTERLEAVE")) != 0) {
        return 7;
    }
    if (!ggml_cuda_host_numa_pools()) {
        return -1;
    }
    static const std::vector<int> nodes = [] {
        std::vector<int> v;
        const char * e = getenv("GGML_CUDA_MOE_HOST_NUMA_NODES");
        for (const char * p = e != nullptr ? e : "0,1"; *p != 0;) {
            char * end = nullptr;
            const long c = strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            v.push_back((int) c);
            p = *end == ',' ? end + 1 : end;
        }
        if (v.empty()) {
            v = { 0, 1 };
        }
        return v;
    }();
    return nodes[(size_t) device % nodes.size()];
}

bool ggml_cuda_moe_host_mirror() {
    static const bool on = ggml_cuda_host_numa_pools() && getenv("GGML_CUDA_MOE_HOST_MIRROR") != nullptr &&
                           atoi(getenv("GGML_CUDA_MOE_HOST_MIRROR")) != 0;
    return on;
}

void ggml_cuda_host_numa_bind_node(const bool on, const int node) {
    ggml_cuda_host_numa_bind(on, node);
}

static void * ggml_cuda_host_malloc(size_t size, const int node = -1) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    ggml_cuda_host_numa_bind(true, node);
    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    ggml_cuda_host_numa_bind(false);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

#if defined(__linux__)
#include <execinfo.h>
#endif

// temporary: GGML_CUDA_MEM_TRACE=<MiB> prints the device allocations of at least that size and the free memory after each
static void ggml_cuda_mem_trace(const char * what, size_t size, int device, bool always = false) {
    static const long thold = getenv("GGML_CUDA_MEM_TRACE") != nullptr ? atol(getenv("GGML_CUDA_MEM_TRACE")) : -1;
    if (thold < 0 || (!always && size < (size_t) thold*1024*1024)) {
        return;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    GGML_LOG_WARN("mem-trace dev%d: %s %.1f MiB, free %.0f MiB\n", device, what, size/1048576.0, free_b/1048576.0);
#if defined(__linux__)
    if (getenv("GGML_CUDA_MEM_TRACE_BT") != nullptr && !always) {
        void * bt[24];
        const int n = backtrace(bt, 24);
        backtrace_symbols_fd(bt, n, 2);
    }
#endif
}

// temporary: with GGML_CUDA_MEM_TRACE, prints when the free memory of the device moved by 2 MiB or more since the last call
static void ggml_cuda_mem_checkpoint(int device, const char * what, const char * name) {
    static const bool on = getenv("GGML_CUDA_MEM_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static size_t last[GGML_CUDA_MAX_DEVICES] = {};
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const long d = (long) last[device] - (long) free_b;
    if (last[device] != 0 && (d >= 2*1024*1024 || d <= -2*1024*1024)) {
        GGML_LOG_WARN("mem-check dev%d: %+.1f MiB by %s %s, free %.0f MiB\n", device, d/1048576.0, what, name, free_b/1048576.0);
    }
    last[device] = free_b;
}

// temporary: GGML_CUDA_NODE_TIMING=1 waits for the device after every node that is not run from a captured graph and adds
// the time to its op and name (layer numbers removed). Printed when a backend is freed. For the prompt path. A fault is
// reported at the node that ran it (named), which makes this the way to find the kernel of an asynchronous illegal access.
static std::mutex                                               ggml_cuda_node_time_mutex;
static std::map<std::string, std::pair<double, int64_t>>        ggml_cuda_node_time[GGML_CUDA_MAX_DEVICES];

static bool ggml_cuda_node_timing() {
    static const bool on = getenv("GGML_CUDA_NODE_TIMING") != nullptr && atoi(getenv("GGML_CUDA_NODE_TIMING")) != 0;
    return on;
}

static std::string ggml_cuda_node_stem(const char * name) {
    std::string res;
    for (const char * c = name; *c != 0; ++c) {
        if (*c >= '0' && *c <= '9') {
            if (res.empty() || res.back() != '#') {
                res += '#';
            }
        } else {
            res += *c;
        }
    }
    return res;
}

static void ggml_cuda_node_time_add(int device, const ggml_tensor * node, double us) {
    std::string key = ggml_op_name(node->op);
    key += " " + ggml_cuda_node_stem(node->name);
    if (node->src[0] != nullptr && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_GET_ROWS)) {
        key += " <- " + ggml_cuda_node_stem(node->src[0]->name);
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_node_time_mutex);
    auto & e = ggml_cuda_node_time[device][key];
    e.first  += us;
    e.second += 1;
}

static void ggml_cuda_node_time_print(int device) {
    std::lock_guard<std::mutex> lock(ggml_cuda_node_time_mutex);
    auto & m = ggml_cuda_node_time[device];
    if (m.empty()) {
        return;
    }
    std::vector<std::pair<std::string, std::pair<double, int64_t>>> v(m.begin(), m.end());
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
    double total = 0.0;
    for (const auto & e : v) {
        total += e.second.first;
    }
    fprintf(stderr, "node-timing dev%d: %.1f ms in %zu kinds of nodes\n", device, total/1000.0, v.size());
    for (size_t i = 0; i < v.size() && i < 60; ++i) {
        fprintf(stderr, "node-timing dev%d: %9.1f ms %5.1f%% n %6lld %9.1f us  %s\n", device, v[i].second.first/1000.0, 100.0*v[i].second.first/total,
                (long long) v[i].second.second, v[i].second.first/v[i].second.second, v[i].first.c_str());
    }
    m.clear();
}

// temporary: GGML_CUDA_CHECK_FINITE=N waits after every node (not in a captured graph) and scans its float output for
// NaN; the first N nodes with a NaN are reported with the stats of their inputs (NaN / inf counts, max |x|), which names
// the op that produced the NaN and tells an overflowed input (inf) from a kernel's own NaN. Debugging only, slow.
static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer);
static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft);

static int ggml_cuda_check_finite_limit() {
    static const int n = getenv("GGML_CUDA_CHECK_FINITE") != nullptr ? atoi(getenv("GGML_CUDA_CHECK_FINITE")) : 0;
    return n;
}

// GGML_CUDA_CHECK_FINITE_END=1: the scan runs once after the whole graph instead of after every node (one wait where the
// scheduler waits anyway, so the timing between the kernels stays as it is: for a NaN that a wait after every node hides)
static bool ggml_cuda_check_finite_at_end() {
    static const bool on = getenv("GGML_CUDA_CHECK_FINITE_END") != nullptr && atoi(getenv("GGML_CUDA_CHECK_FINITE_END")) != 0;
    return on;
}

// =2: only the wait after the graph (no scan, no allocation); =3: only a 16-byte cudaMalloc at the first graph (the scan's
// stats buffer), no wait, no scan: which of the end scan's side effects changes a result
static int ggml_cuda_check_finite_end_mode() {
    static const int m = getenv("GGML_CUDA_CHECK_FINITE_END") != nullptr ? atoi(getenv("GGML_CUDA_CHECK_FINITE_END")) : 0;
    return m;
}

static __global__ void k_check_finite(const char * __restrict__ data, const int type,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const int64_t nb0, const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const int64_t n, int * __restrict__ n_nan, int * __restrict__ n_inf, int * __restrict__ amax_bits) {
    int   nnan = 0;
    int   ninf = 0;
    float amax = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t i0 = i % ne0;
        int64_t t = i / ne0;
        const int64_t i1 = t % ne1;
        t /= ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        const char * p = data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3;
        float v;
        if (type == GGML_TYPE_F32) {
            v = *(const float *) p;
        } else if (type == GGML_TYPE_F16) {
            v = __half2float(*(const half *) p);
        } else {
            v = __bfloat162float(*(const nv_bfloat16 *) p);
        }
        if (isnan(v)) {
            nnan++;
        } else if (isinf(v)) {
            ninf++;
        } else {
            amax = fmaxf(amax, fabsf(v));
        }
    }
    nnan = warp_reduce_sum(nnan);
    ninf = warp_reduce_sum(ninf);
    amax = warp_reduce_max(amax);
    if (threadIdx.x % WARP_SIZE == 0) {
        atomicAdd(n_nan, nnan);
        atomicAdd(n_inf, ninf);
        atomicMax(amax_bits, __float_as_int(amax));   // non-negative floats order as ints
    }
}

struct ggml_cuda_finite_stats {
    bool    checked = false;
    int64_t n_nan = 0;
    int64_t n_inf = 0;   // -inf is legitimate in masks and masked scores: only a NaN triggers a report
    float   amax = 0.0f;
};

static ggml_cuda_finite_stats ggml_cuda_tensor_finite_stats(const ggml_tensor * t, cudaStream_t stream) {
    ggml_cuda_finite_stats s;
    if (t == nullptr || t->data == nullptr || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)) {
        return s;
    }
    if (t->buffer == nullptr || (!ggml_backend_buffer_is_cuda(t->buffer) && !ggml_backend_buft_is_cuda_host(t->buffer->buft))) {
        return s;
    }
    static int * dev_stats[GGML_CUDA_MAX_DEVICES] = { nullptr };
    const int device = ggml_cuda_get_device();
    if (dev_stats[device] == nullptr) {
        CUDA_CHECK(cudaMalloc(&dev_stats[device], 3*sizeof(int)));
    }
    const int64_t n = ggml_nelements(t);
    if (n == 0) {
        return s;
    }
    CUDA_CHECK(cudaMemsetAsync(dev_stats[device], 0, 3*sizeof(int), stream));
    const int blocks = (int) std::min<int64_t>((n + 255)/256, 4096);
    k_check_finite<<<blocks, 256, 0, stream>>>((const char *) t->data, t->type, t->ne[0], t->ne[1], t->ne[2], t->ne[3],
            t->nb[0], t->nb[1], t->nb[2], t->nb[3], n, dev_stats[device], dev_stats[device] + 1, dev_stats[device] + 2);
    int host[3];
    CUDA_CHECK(cudaMemcpyAsync(host, dev_stats[device], 3*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    s.checked = true;
    s.n_nan = host[0];
    s.n_inf = host[1];
    memcpy(&s.amax, &host[2], sizeof(float));
    return s;
}

// GGML_CUDA_CHECK_FINITE_SNAP=1: no wait after the nodes; each node's output is copied on the stream into a scratch arena
// (an ordered copy, the timing between the kernels stays), and the copies are scanned once after the graph. The first
// NaN node named this way is the real one, which the per-node wait (that hides a race) and the end scan (that sees
// buffers reused by later nodes) cannot give.
static bool ggml_cuda_check_finite_snap() {
    static const bool on = getenv("GGML_CUDA_CHECK_FINITE_SNAP") != nullptr && atoi(getenv("GGML_CUDA_CHECK_FINITE_SNAP")) != 0;
    return on;
}

struct ggml_cuda_finite_snap {
    const ggml_tensor * node;
    int                 index;
    char *              copy;
};

struct ggml_cuda_finite_snap_arena {
    char *  base  = nullptr;
    size_t  size  = 0;
    size_t  used  = 0;
    bool    full  = false;
    std::vector<ggml_cuda_finite_snap> snaps;
};

static ggml_cuda_finite_snap_arena & ggml_cuda_finite_arena(int device) {
    static ggml_cuda_finite_snap_arena arenas[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_finite_snap_arena & a = arenas[device];
    if (a.base == nullptr) {
        const size_t mb = getenv("GGML_CUDA_CHECK_FINITE_SNAP_MB") != nullptr ? (size_t) atoi(getenv("GGML_CUDA_CHECK_FINITE_SNAP_MB")) : 1024;
        a.size = mb*1024*1024;
        ggml_cuda_set_device(device);
        if (atoi(getenv("GGML_CUDA_CHECK_FINITE_SNAP")) == 2) {
            // pinned host memory (read by the scan over PCIe): the device's own allocations stay where they are
            CUDA_CHECK(cudaMallocHost((void **) &a.base, a.size));
        } else {
            CUDA_CHECK(cudaMalloc((void **) &a.base, a.size));
        }
    }
    return a;
}

static void ggml_cuda_check_finite_snap_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node, int node_index) {
    if (node->data == nullptr || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16 && node->type != GGML_TYPE_BF16)) {
        return;
    }
    ggml_cuda_finite_snap_arena & a = ggml_cuda_finite_arena(ctx.device);
    const size_t bytes = (ggml_nbytes(node) + 255) & ~(size_t) 255;
    if (a.used + bytes > a.size) {
        a.full = true;
        return;
    }
    char * copy = a.base + a.used;
    a.used += bytes;
    CUDA_CHECK(cudaMemcpyAsync(copy, node->data, ggml_nbytes(node), cudaMemcpyDeviceToDevice, ctx.stream()));
    a.snaps.push_back({ node, node_index, copy });
}

static void ggml_cuda_check_finite_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node, int graph_nodes, int node_index);

static void ggml_cuda_check_finite_snap_scan(ggml_backend_cuda_context & ctx, int graph_nodes) {
    static std::atomic<int> reported{0};
    ggml_cuda_finite_snap_arena & a = ggml_cuda_finite_arena(ctx.device);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    const auto stats_of = [&](const ggml_tensor * t) {
        // the snapshot of t if it was taken (its value when its node was done), else its buffer as it is now
        for (const auto & sn : a.snaps) {
            if (sn.node == t) {
                ggml_tensor tmp = *t;
                tmp.data = sn.copy;
                return std::make_pair(ggml_cuda_tensor_finite_stats(&tmp, ctx.stream()), true);
            }
        }
        return std::make_pair(ggml_cuda_tensor_finite_stats(t, ctx.stream()), false);
    };
    const auto desc = [](const ggml_tensor * t, const ggml_cuda_finite_stats & fs, bool snap) {
        char b[512];
        snprintf(b, sizeof(b), "%s (%s%s%s) %s ne[%lld,%lld,%lld,%lld] nb[%zu,%zu,%zu,%zu] nan %lld inf %lld amax %g%s%s",
                t->name, ggml_op_name(t->op), t->op == GGML_OP_UNARY ? " " : "", t->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(t)) : "",
                ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3], (long long) fs.n_nan, (long long) fs.n_inf, fs.amax, fs.checked ? "" : " (not checked)",
                snap ? " [snapshot]" : " [live]");
        return std::string(b);
    };
    for (const auto & sn : a.snaps) {
        if (reported.load() >= ggml_cuda_check_finite_limit()) {
            break;
        }
        ggml_tensor tmp = *sn.node;
        tmp.data = sn.copy;
        const ggml_cuda_finite_stats st = ggml_cuda_tensor_finite_stats(&tmp, ctx.stream());
        if (!st.checked || st.n_nan == 0) {
            continue;
        }
        reported.fetch_add(1);
        GGML_LOG_ERROR("check-finite-snap dev%d: node %d/%d: %s\n", ctx.device, sn.index, graph_nodes, desc(sn.node, st, true).c_str());
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * src = sn.node->src[j];
            if (src == nullptr) {
                continue;
            }
            const auto ss = stats_of(src);
            GGML_LOG_ERROR("  src[%d] %s buffer %s\n", j, desc(src, ss.first, ss.second).c_str(), src->buffer != nullptr ? ggml_backend_buffer_name(src->buffer) : "none");
        }
    }
    if (a.full) {
        GGML_LOG_WARN("check-finite-snap dev%d: the arena of %zu MB was full, later nodes of the graph were not snapshotted\n", ctx.device, a.size/1024/1024);
    }
    a.snaps.clear();
    a.used = 0;
    a.full = false;
}

static void ggml_cuda_check_finite_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node, int graph_nodes, int node_index) {
    static std::atomic<int> reported{0};
    if (reported.load() >= ggml_cuda_check_finite_limit()) {
        return;
    }
    const ggml_cuda_finite_stats st = ggml_cuda_tensor_finite_stats(node, ctx.stream());
    if (!st.checked || st.n_nan == 0) {
        return;
    }
    if (reported.fetch_add(1) >= ggml_cuda_check_finite_limit()) {
        return;
    }
    const auto desc = [](const ggml_tensor * t, const ggml_cuda_finite_stats & fs) {
        char b[512];
        snprintf(b, sizeof(b), "%s (%s%s%s) %s ne[%lld,%lld,%lld,%lld] nb[%zu,%zu,%zu,%zu] nan %lld inf %lld amax %g%s",
                t->name, ggml_op_name(t->op), t->op == GGML_OP_UNARY ? " " : "", t->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(t)) : "",
                ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3], (long long) fs.n_nan, (long long) fs.n_inf, fs.amax, fs.checked ? "" : " (not checked)");
        return std::string(b);
    };
    GGML_LOG_ERROR("check-finite dev%d: node %d/%d: %s\n", ctx.device, node_index, graph_nodes, desc(node, st).c_str());
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * src = node->src[j];
        if (src == nullptr) {
            continue;
        }
        const ggml_cuda_finite_stats ss = ggml_cuda_tensor_finite_stats(src, ctx.stream());
        GGML_LOG_ERROR("  src[%d] %s buffer %s\n", j, desc(src, ss).c_str(), src->buffer != nullptr ? ggml_backend_buffer_name(src->buffer) : "none");
    }
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    ggml_cuda_mem_trace(err == cudaSuccess ? "alloc" : "alloc FAILED", size, device);
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

// GGML_NUMA_SCAN_OFF=1: the calling thread (and the threads it creates later) allocates with MPOL_LOCAL instead of the
// default policy. Placement is the same (first touch on the allocating CPU's node), but the kernel's automatic NUMA
// balancing only scans the memory of tasks whose policy allows migrate-on-fault (MPOL_F_MOF, which the default policy
// carries): with it on (kernel.numa_balancing=1, billions of failed migrations of pinned pages) the PLE table,
// the host tier's buffers and the CUDA host buffers take NUMA hint faults (page-table updates and a fault per page and
// scan period) in the decode loop. 0 when the call failed or is off; the mode that ggml_cuda_host_numa_bind restores.
static int ggml_cuda_default_mempolicy() {
    static const int mode = [] {
#if defined(__linux__)
        const char * e = getenv("GGML_NUMA_SCAN_OFF");
        if (e != nullptr && atoi(e) != 0) {
            if (syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0) == 0) {
                GGML_LOG_WARN("%s: MPOL_LOCAL for this thread and its children (no automatic NUMA balancing scans)\n", __func__);
                return 4;
            }
            GGML_LOG_WARN("%s: set_mempolicy(MPOL_LOCAL) failed\n", __func__);
        }
#endif
        return 0;
    }();
    return mode;
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};
    (void) ggml_cuda_default_mempolicy();

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    GGML_LOG_INFO("%s: driver %d.%d, runtime %d.%d\n", __func__,
                  info.driver_version / 1000, info.driver_version % 1000 / 10,
                  info.runtime_version / 1000, info.runtime_version % 1000 / 10);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#elif defined(GGML_USE_HGGC)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_HGGC + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        const bool want_spin = (prop.major == 12 && prop.minor == 1) ||
            ggml_cuda_k3_enabled() ||
            (getenv("GGML_CUDA_SPIN") != nullptr && atoi(getenv("GGML_CUDA_SPIN")) != 0);
        if (info.devices[id].virtual_index == 0 && want_spin) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            const cudaError_t fe = cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleSpin);
            if (fe != cudaSuccess && fe != cudaErrorSetOnActiveProcess) {
                CUDA_CHECK(fe);
            } else if (fe == cudaErrorSetOnActiveProcess) {
                (void) cudaGetLastError();
            }
        }
        // GGML_CUDA_SCHED_SPIN=0 to leave the driver's choice: with "auto" the driver sleeps in a synchronization when
        // it sees fewer processors than CUDA contexts (a process pinned to two cores with two devices and two
        // llama contexts), and on the P100 box a woken thread runs slowly for a while: the MTP window's decode took
        // 5.8 ms instead of 1.3. Spinning is what the decode loop wants everywhere.
        {
            static const bool spin = getenv("GGML_CUDA_SCHED_SPIN") == nullptr || atoi(getenv("GGML_CUDA_SCHED_SPIN")) != 0;
            if (spin && !(prop.major == 12 && prop.minor == 1)) {
                CUDA_CHECK(cudaSetDevice(physical_id));
                const cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
                if (err != cudaSuccess) {
                    (void) cudaGetLastError(); // a context already set up: its flags stay
                }
            }
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation && ggml_cuda_capturing) {
            GGML_ABORT("%s: out of VRAM for %.2f MiB while capturing a CUDA graph, where the pool cannot be flushed "
                       "(prompt graphs: GGML_CUDA_PROMPT_GRAPHS=0 or a smaller ubatch)", __func__, look_ahead_size/1048576.0);
        }
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaMalloc((void **) &w3_sync_mem, 2048));
    CUDA_CHECK(cudaMemset(w3_sync_mem, 0, 2048));
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    static const int64_t evict_us = []() -> int64_t {
        const char * e = getenv("GGML_CUDA_GRAPH_EVICT_S");
        if (!e) {
            return int64_t(10'000'000);
        }
        const int64_t s = atoll(e);
        return s <= 0 ? int64_t(0) : s * 1'000'000;
    }();
    if (evict_us > 0) {
        const int64_t sweep_us = std::max<int64_t>(evict_us / 2, 1'000'000);
        // Give all cached graphs evict_us to be reused after an idle period, without updating each graph.
        if (!cuda_graphs.empty() && time_now - last_graph_use_time >= evict_us) {
            next_graph_eviction_time = time_now + evict_us;
        }
        last_graph_use_time = time_now;

        // Sweep every sweep_us during active use, evicting graphs unused for at least evict_us.
        if (time_now >= next_graph_eviction_time) {
            next_graph_eviction_time = time_now + sweep_us;
            for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
                if (it->first != first_node_ptr && time_now - it->second->last_used_time >= evict_us) {
                    it = cuda_graphs.erase(it);
                } else {
                    ++it;
                }
            }
        }
    } else {
        last_graph_use_time = time_now;
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

// temporary: the time from the last fused AllReduce of a window to its end
static __global__ void k_fn_mark_end(unsigned long long * dbg, unsigned int * probe) {
    const unsigned long long now = (unsigned long long) clock64();
    if (probe != nullptr) {
        probe[1] = (unsigned int) dbg[261];
    }
    if (dbg[4] != 0) {
        dbg[256] += now - dbg[4];
        dbg[257] += 1;
    }
    dbg[258] = now;
}

static __global__ void k_fn_clock(unsigned long long * out) {
    *out = (unsigned long long) clock64();
}

unsigned long long * ggml_backend_cuda_context::fn_dbg_get() {
    static const bool enabled = getenv("GGML_CUDA_FN_WAITS") != nullptr;
    if (!enabled) {
        return nullptr;
    }
    if (fn_dbg == nullptr) {
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(stream(), &status));
        if (status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc((void **) &fn_dbg, 272*sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(fn_dbg, 0, 272*sizeof(unsigned long long)));
        // temporary: the first context of device 0 gets the probe; a thread stamps the changes of its two words
        static std::atomic<bool> probe_taken { false };
        if (getenv("GGML_CUDA_FN_PROBE") != nullptr && device == atoi(getenv("GGML_CUDA_FN_PROBE")) - 1 && !probe_taken.exchange(true)) {
            CUDA_CHECK(cudaHostAlloc((void **) &fn_probe, 64, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(fn_probe, 0, 64);
            const volatile unsigned int * p = fn_probe;
            std::thread([p] {
                unsigned int last0 = 0, last1 = 0;
                while (true) {
                    const unsigned int v0 = p[0], v1 = p[1];
                    if (v0 != last0) {
                        last0 = v0;
                        ggml_fn_probe_ns[0] = fn_prof_now();
                    }
                    if (v1 != last1) {
                        last1 = v1;
                        ggml_fn_probe_ns[1] = fn_prof_now();
                    }
                }
            }).detach();
        }
    }
    return fn_dbg;
}

void ggml_backend_cuda_context::fn_dbg_report() {
    if (fn_dbg == nullptr) {
        return;
    }
    ggml_cuda_set_device(device);
    unsigned long long v[272], c0 = 0, c1 = 0;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(v, fn_dbg, sizeof(v), cudaMemcpyDeviceToHost));
    // ticks per microsecond
    k_fn_clock<<<1, 1>>>(fn_dbg);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int64_t t0 = ggml_time_us();
    CUDA_CHECK(cudaMemcpy(&c0, fn_dbg, sizeof(c0), cudaMemcpyDeviceToHost));
    while (ggml_time_us() - t0 < 50000) {
    }
    k_fn_clock<<<1, 1>>>(fn_dbg);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int64_t t1 = ggml_time_us();
    CUDA_CHECK(cudaMemcpy(&c1, fn_dbg, sizeof(c1), cudaMemcpyDeviceToHost));
    const double tpu = (double) (c1 - c0)/(double) (t1 - t0);
    fprintf(stderr, "fn-waits dev%d: %.1f ticks/us; collect: n %llu, mean wait %.1f us, total %.1f ms; allreduce: n %llu, mean wait %.1f us, total %.1f ms\n",
            device, tpu, v[1], v[1] ? v[0]/tpu/v[1] : 0.0, v[0]/tpu/1000.0, v[3], v[3] ? v[2]/tpu/v[3] : 0.0, v[2]/tpu/1000.0);
    // the routing of the 3-token windows (mh_route): how many of a layer's pairs share an expert with an earlier pair
    if (v[264] != 0) {
        fprintf(stderr, "fn-route dev%d: %llu routings of 3 tokens: pairs %.2f, distinct experts %.2f; hot pairs %.2f, distinct hot experts %.2f per routing\n",
                device, v[264], (double) v[267]/v[264], (double) v[268]/v[264], (double) v[265]/v[264], (double) v[266]/v[264]);
    }
    // the segments between the AllReduce sites of a window: mean us since the site before (temporary)
    std::string seg;
    for (int site = 1; site < 126; ++site) {
        if (v[9 + 2*site] > 20) {
            char buf[32];
            snprintf(buf, sizeof(buf), " %d:%.0f", site, v[8 + 2*site]/tpu/v[9 + 2*site]);
            seg += buf;
        }
    }
    if (!seg.empty()) {
        fprintf(stderr, "fn-sites dev%d: start to site 0: %.0f us (n %llu); last site to the end of the window: %.0f us (n %llu); end to the next window's start: %.0f us (n %llu);%s\n", device,
                v[9] ? v[8]/tpu/v[9] : 0.0, v[9], v[257] ? v[256]/tpu/v[257] : 0.0, v[257], v[260] ? v[259]/tpu/v[260] : 0.0, v[260], seg.c_str());
    }
    CUDA_CHECK(cudaFree(fn_dbg));
    fn_dbg = nullptr;
}

int32_t * ggml_backend_cuda_context::get_d_kv_valid_hint() {
    if (d_kv_valid_hint == nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&d_kv_valid_hint, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_kv_valid_hint, 0, sizeof(int32_t)));
        last_kv_valid_hint = 0;
    }
    return d_kv_valid_hint;
}

void ggml_backend_cuda_context::sync_kv_valid_hint_async(cudaStream_t s) {
    const int32_t hint = ggml_cuda_get_kv_valid_hint();
    if (d_kv_valid_hint == nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&d_kv_valid_hint, sizeof(int32_t)));
    }
    if (h_kv_valid_hint == nullptr) {
        CUDA_CHECK(cudaHostAlloc(&h_kv_valid_hint, 64 * sizeof(int32_t), cudaHostAllocDefault));
    }
    if (hint != last_kv_valid_hint) {
        const uint32_t slot = (kv_valid_hint_idx++) & 63u;
        h_kv_valid_hint[slot] = hint;
        CUDA_CHECK(cudaMemcpyAsync(d_kv_valid_hint, &h_kv_valid_hint[slot], sizeof(int32_t), cudaMemcpyHostToDevice, s));
        last_kv_valid_hint = hint;
    }
}

void ggml_backend_cuda_context::kv_valid_hint_free() {
    if (d_kv_valid_hint != nullptr) {
        ggml_cuda_set_device(device);
        cudaFree(d_kv_valid_hint);
        d_kv_valid_hint = nullptr;
    }
    if (h_kv_valid_hint != nullptr) {
        cudaFreeHost(h_kv_valid_hint);
        h_kv_valid_hint = nullptr;
    }
    last_kv_valid_hint = -1;
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    fn_dbg_report();
    ggml_cuda_expert_cache_context_free(*this);
    a16_cache_free();
    gdn_gather_free();
    mmid16_cache_free();
    fn_act_free();
    if (fn_moe_mem != nullptr) {
        cudaFree(fn_moe_mem);
    }
    if (fn_qsa_part != nullptr) {
        cudaFree(fn_qsa_part);
    }
    if (fn_qsa_cells != nullptr) {
        cudaFree(fn_qsa_cells);
    }
    if (fn_gdn_pre_mem != nullptr) {
        cudaFree(fn_gdn_pre_mem);
    }
    if (fn_router_mem != nullptr) {
        cudaFree(fn_router_mem);
    }
    if (fn_hc_inj_buf != nullptr) {
        cudaFree(fn_hc_inj_buf);
    }
    if (w3_sync_mem != nullptr) {
        cudaFree(w3_sync_mem);
    }
    if (in_host != nullptr) {
        cudaFreeHost(in_host);
        cudaFree(in_dev);
    }
    if (in_flag_dev != nullptr) {
        cudaFree(in_flag_dev);
        cudaFree(in_seen_dev);
        cudaFreeHost(in_flag_host);
        cudaEventDestroy(in_copy_event);
    }
    for (void * mem : retired_mem) {
        cudaFree(mem);
    }
    ggml_cuda_moe_host_free(*this);
    ggml_cuda_cold_prefetch_free(*this);
    ggml_cuda_cold_kq_free(*this);
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    a16_cache_free();
    f16_src1_cache_free();
    q8_cache_free();
    mmid16_cache_free();
    kv_valid_hint_free();
    free_retired_cache_mem();
    for (void * mem : retired_mem) {
        cudaFree(mem);
    }
    retired_mem.clear();
    ggml_cuda_moe_host_free(*this);
    ggml_cuda_cold_prefetch_free(*this);

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (copy_in_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_in_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        char       * dst;
        const char * src;
        size_t       row_size;
        size_t       stride_src;
        size_t       n_rows;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        if (c->stride_src == c->row_size || c->n_rows == 1) {
            memcpy(c->dst, c->src, c->row_size * c->n_rows);
        } else {
            for (size_t r = 0; r < c->n_rows; r++) {
                memcpy(c->dst + r*c->row_size, c->src + r*c->stride_src, c->row_size);
            }
        }
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        cudaStream_t strm[2] = { stream, staged_stream };
        std::vector<upload_chunk> chunks;

        if (row_size < staged_memcpy_chunk_size && n_rows > 1) {
            const size_t rows_per_chunk = staged_memcpy_chunk_size / row_size;
            const size_t n_chunks       = (n_rows + rows_per_chunk - 1) / rows_per_chunk;
            chunks.reserve(n_chunks);

            for (size_t r = 0, i = 0; r < n_rows; r += rows_per_chunk, i++) {
                const size_t chunk_rows = std::min(rows_per_chunk, n_rows - r);
                const int    s          = i % 2;
                char *       h          = staged_host_buf + s*staged_memcpy_chunk_size;

                chunks.push_back({ h, src + r*stride_src, row_size, stride_src, chunk_rows });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                if (stride_dst == row_size) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + r*stride_dst, h, row_size*chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst + r*stride_dst, stride_dst, h, row_size, row_size, chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        } else {
            const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
            const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
            chunks.reserve(n_rows * chunks_per_row);

            for (size_t r = 0; r < n_rows; r++) {
                for (size_t c = 0; c < chunks_per_row; c++) {
                    const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                    const int    s      = (r*chunks_per_row + c) % 2;
                    char *       h      = staged_host_buf + s*staged_memcpy_chunk_size;

                    chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes, nbytes, 1 });
                    CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                    CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_mem_trace("buffer free", buffer->size, ((ggml_backend_cuda_buffer_context *) buffer->context)->device);
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    if (ctx && ctx->dev_ptr != nullptr && buffer->size > 0) {
        ggml_cuda_fn_planes_release(ctx->dev_ptr, buffer->size);
        ggml_cuda_pmx4_release(ctx->dev_ptr, buffer->size);
        ggml_cuda_expert_cache_release(ctx->dev_ptr, buffer->size);
    }
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (tensor->type == GGML_TYPE_F16 &&
            ggml_cuda_try_fill_causal_mask_f16(ctx->device, tensor->data, data, offset, size, cudaStreamPerThread)) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// a fraction of the bus as cudaMemcpy2D. They go through a pinned bounce buffer instead: one contiguous copy of the
// device span per chunk, the rows (un)packed on the host. GGML_CUDA_2D_STAGED=0 keeps cudaMemcpy2D.
static bool ggml_cuda_2d_staged_ok(size_t size, size_t n_copies, size_t stride_tensor, bool to_device) {
    // 1 = reads only (measured, x13: a 128K state's save 3184 -> 1431 ms; its restore 786 -> 1598 ms, so writes keep
    // cudaMemcpy2D), 2 = reads and writes, 0 = off
    static const int mode = getenv("GGML_CUDA_2D_STAGED") != nullptr ? atoi(getenv("GGML_CUDA_2D_STAGED")) : 1;
    // the device span holds the rows' gaps too: only for dense spans, and a write must not touch the gaps
    return (to_device ? mode >= 2 : mode >= 1) && n_copies >= 64 && size <= 2048 &&
           (to_device ? stride_tensor == size : stride_tensor <= 2*size);
}

static std::mutex ggml_cuda_2d_stage_mutex;

static char * ggml_cuda_2d_stage(size_t & cap) {
    static char * buf = nullptr;
    static const size_t n = 64u << 20;
    if (buf == nullptr) {
        if (cudaMallocHost((void **) &buf, n) != cudaSuccess) {
            (void) cudaGetLastError();
            buf = nullptr;
            cap = 0;
            return nullptr;
        }
    }
    cap = n;
    return buf;
}

static bool ggml_cuda_2d_staged_copy(char * dev, char * host, size_t size, size_t n_copies, size_t stride_dev, size_t stride_host, bool to_device) {
    std::lock_guard<std::mutex> lock(ggml_cuda_2d_stage_mutex);
    size_t cap = 0;
    char * stage = ggml_cuda_2d_stage(cap);
    // two halves: the copy of one chunk runs while the host (un)packs the other
    const size_t half_cap = cap/2;
    if (stage == nullptr || half_cap < stride_dev + size) {
        return false;
    }
    // events belong to a device: one pair per device
    static cudaEvent_t evs[GGML_CUDA_MAX_DEVICES][2] = {};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaEvent_t * ev = evs[device];
    if (ev[0] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
    }
    const size_t rows_per_chunk = (half_cap - size) / stride_dev + 1;
    const size_t n_chunks = (n_copies + rows_per_chunk - 1) / rows_per_chunk;
    const cudaStream_t st = cudaStreamPerThread;
    auto span_of = [&](size_t c) { return (std::min(rows_per_chunk, n_copies - c*rows_per_chunk) - 1)*stride_dev + size; };
    if (to_device) {
        for (size_t c = 0; c < n_chunks; ++c) {
            char * buf = stage + (c % 2)*half_cap;
            if (c >= 2) {
                CUDA_CHECK(cudaEventSynchronize(ev[c % 2]));
            }
            const size_t r0 = c*rows_per_chunk;
            const size_t nr = std::min(rows_per_chunk, n_copies - r0);
            for (size_t i = 0; i < nr; ++i) {
                memcpy(buf + i*stride_dev, host + (r0 + i)*stride_host, size);
            }
            CUDA_CHECK(cudaMemcpyAsync(dev + r0*stride_dev, buf, span_of(c), cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaEventRecord(ev[c % 2], st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(stage, dev, span_of(0), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaEventRecord(ev[0], st));
        for (size_t c = 0; c < n_chunks; ++c) {
            if (c + 1 < n_chunks) {
                CUDA_CHECK(cudaMemcpyAsync(stage + ((c + 1) % 2)*half_cap, dev + (c + 1)*rows_per_chunk*stride_dev, span_of(c + 1),
                    cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaEventRecord(ev[(c + 1) % 2], st));
            }
            CUDA_CHECK(cudaEventSynchronize(ev[c % 2]));
            const char * buf = stage + (c % 2)*half_cap;
            const size_t r0 = c*rows_per_chunk;
            const size_t nr = std::min(rows_per_chunk, n_copies - r0);
            for (size_t i = 0; i < nr; ++i) {
                memcpy(host + (r0 + i)*stride_host, buf + i*stride_dev, size);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    return true;
}


static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#else
    // Pack strided pageable host rows into a reusable pinned bounce buffer on CPU before DMA
    // (dramatically speeds up TP=6 down_exps / gate / up loading from Meta_CUDA / llama-model-loader).
    if (!ggml_cuda_pinned_memory_disabled() && stride_data != size && n_copies > 1 && size * n_copies >= (1u << 20)) {
        static std::mutex bounce_mu;
        static char * bounce = nullptr;
        static constexpr size_t bounce_bytes = 32ull * 1024 * 1024;
        std::lock_guard<std::mutex> lock(bounce_mu);
        if (bounce == nullptr) {
            bounce = (char *) ggml_cuda_host_malloc(bounce_bytes);
        }
        if (bounce != nullptr && size <= bounce_bytes) {
            const size_t rows_per_chunk = std::max<size_t>(1, bounce_bytes / size);
            char * dst_base = (char *) tensor->data + offset;
            const char * src_base = (const char *) data;
            for (size_t r0 = 0; r0 < n_copies; r0 += rows_per_chunk) {
                const size_t rc = std::min(rows_per_chunk, n_copies - r0);
                for (size_t r = 0; r < rc; ++r) {
                    memcpy(bounce + r * size, src_base + (r0 + r) * stride_data, size);
                }
                if (stride_tensor == size) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + r0 * stride_tensor, bounce, rc * size, cudaMemcpyHostToDevice, cudaStreamPerThread));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(dst_base + r0 * stride_tensor, stride_tensor, bounce, size, size, rc, cudaMemcpyHostToDevice, cudaStreamPerThread));
                }
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
            return;
        }
    }
#endif // GGML_USE_HIP
    if (ggml_cuda_2d_staged_ok(size, n_copies, stride_tensor, true) &&
            ggml_cuda_2d_staged_copy((char *) tensor->data + offset, (char *) data, size, n_copies, stride_tensor, stride_data, true)) {
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_2d_staged_ok(size, n_copies, stride_tensor, false) &&
            ggml_cuda_2d_staged_copy((char *) tensor->data + offset, (char *) data, size, n_copies, stride_tensor, stride_data, false)) {
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        ggml_cuda_release_q5_0_f16_cache_device(buft_ctx->device);
        ggml_cuda_set_device(buft_ctx->device);
        err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Non-owning pointer to process-singleton K3 ibverbs engine (SPMD TP=6 across 3 nodes).
    ggml_cuda_k3_ctx *          k3_ctx      = nullptr;
    int                         k3_rank     = -1;
    size_t                      k3_slot0    = 0;
    size_t                      k3_slot1    = 1;

    // High-priority secondary streams and events for K3 single-graph AR overlap (slot 0/1 -> backends[0/1]).
    cudaStream_t                k3_sg_ar_stream[2] = { nullptr, nullptr };
    cudaEvent_t                 k3_sg_ev_fork[2]   = { nullptr, nullptr };
    cudaEvent_t                 k3_sg_ev_join[2]   = { nullptr, nullptr };
    int                         k3_sg_ar_dev[2]    = { -1, -1 };
    bool                        k3_sg_ov_inited    = false;
    bool                        k3_sg_ov_ok        = false;

    // Persistent PCIe P2P swap counters/flags for graph-captured 2-GPU local indexer sharding.
    static constexpr int        K3_P2P_IDX_SLOTS   = 32;
    uint32_t *                  k3_p2p_idx_gen[2]  = { nullptr, nullptr };
    uint32_t *                  k3_p2p_idx_flag[2] = { nullptr, nullptr };
    int                         k3_p2p_idx_dev[2]  = { -1, -1 };
    bool                        k3_p2p_idx_inited  = false;
    bool                        k3_p2p_idx_ok      = false;

    // Shared process-wide persistent GPU1 worker thread is managed via k3_par_singleton()
    // so ctx_tgt and ctx_dft never fight on GGML_CUDA_K3_PAR_CPU.
    enum k3_par_job : int {
        K3_PAR_NONE              = 0,
        K3_PAR_GRAPH_LAUNCH      = 1,
        K3_PAR_EAGER_EVAL        = 2,
        K3_PAR_GRAPH_INSTANTIATE = 3,
    };
    bool                        par_registered = false;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

    // a window is open (ggml_backend_cuda_comm_window_begin): the AllReduces are window-mode ones, and with
    // window_capture the streams of the devices are capturing
    bool                        window_active  = false;
    bool                        window_capture = false;

    // Launching a captured window takes the host about a microsecond per node. A helper thread launches the second
    // device's graph while the calling thread launches the first one, so that both devices start together. One
    // launcher thread serves every comm context of the process (ggml_backend_cuda_window_launcher_get): the contexts
    // of a process launch their windows from one thread, one after the other, and a spinning launcher per context
    // would cost a core each.
    struct window_launcher {
        std::thread             thread;
        std::mutex              mutex;
        std::condition_variable cv;
        cudaGraphExec_t         exec    = nullptr;
        cudaStream_t            stream  = nullptr;
        int                     device  = -1;
        bool                    pending = false;
        bool                    done    = false;
        bool                    stop    = false;
        // the hand-off and the wait, spinning (ggml_backend_cuda_window_spin)
        std::atomic<int>        spin_pending { 0 };
        std::atomic<int>        spin_done    { 0 };
        int64_t                 launch_ns = 0; // the last launch's duration on the launcher thread (FN_PROF)
        std::atomic<bool>       in_use { false }; // a window launch is in progress (two contexts must not overlap)
    };
    std::shared_ptr<window_launcher> launcher;
    bool window_gated = false; // the window being captured begins with the input gate

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
        launcher.reset(); // the last context stops the thread
        int prev_dev = -1;
        if (par_registered) {
            extern void ggml_cuda_k3_par_unregister();
            ggml_cuda_k3_par_unregister();
            par_registered = false;
        }
        (void) cudaGetDevice(&prev_dev);
        for (int s = 0; s < 2; ++s) {
            if (k3_sg_ar_dev[s] >= 0 &&
                    (k3_sg_ar_stream[s] != nullptr || k3_sg_ev_fork[s] != nullptr || k3_sg_ev_join[s] != nullptr)) {
                ggml_cuda_set_device(k3_sg_ar_dev[s]);
                if (k3_sg_ev_join[s] != nullptr) {
                    (void) cudaEventDestroy(k3_sg_ev_join[s]);
                    k3_sg_ev_join[s] = nullptr;
                }
                if (k3_sg_ev_fork[s] != nullptr) {
                    (void) cudaEventDestroy(k3_sg_ev_fork[s]);
                    k3_sg_ev_fork[s] = nullptr;
                }
                if (k3_sg_ar_stream[s] != nullptr) {
                    (void) cudaStreamDestroy(k3_sg_ar_stream[s]);
                    k3_sg_ar_stream[s] = nullptr;
                }
                k3_sg_ar_dev[s] = -1;
            }
        }
        for (int s = 0; s < 2; ++s) {
            if (k3_p2p_idx_dev[s] >= 0 &&
                    (k3_p2p_idx_gen[s] != nullptr || k3_p2p_idx_flag[s] != nullptr)) {
                ggml_cuda_set_device(k3_p2p_idx_dev[s]);
                if (k3_p2p_idx_gen[s] != nullptr) {
                    (void) cudaFree(k3_p2p_idx_gen[s]);
                    k3_p2p_idx_gen[s] = nullptr;
                }
                if (k3_p2p_idx_flag[s] != nullptr) {
                    (void) cudaFree(k3_p2p_idx_flag[s]);
                    k3_p2p_idx_flag[s] = nullptr;
                }
                k3_p2p_idx_dev[s] = -1;
            }
        }
        if (prev_dev >= 0) {
            (void) cudaSetDevice(prev_dev);
        }
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    // On pre-Ampere GPUs (e.g. Pascal sm_60), BF16 is not fast/native in NCCL kernels, so compress large F32 tensors
    // to FP16 (ncclHalf) instead. Env overrides: GGML_CUDA_NCCL_WIRE_F32=1, GGML_CUDA_NCCL_HALF_MIN=<elems>.
    static const bool wire_f32 = getenv("GGML_CUDA_NCCL_WIRE_F32") != nullptr && atoi(getenv("GGML_CUDA_NCCL_WIRE_F32")) != 0;
    static const int64_t half_min_env = getenv("GGML_CUDA_NCCL_HALF_MIN") != nullptr ? atoll(getenv("GGML_CUDA_NCCL_HALF_MIN")) : -1;
    const int cc0 = ggml_cuda_info().devices[comm_ctx->dev_ids[0]].cc;
    const bool use_bf16_wire = fast_bf16_hardware_available(cc0);
    const int64_t compress_min = half_min_env >= 0 ? half_min_env :
        (n_ranks <= 2 ? 32768 : (n_ranks == 3 ? 131072 : (use_bf16_wire ? 262144 : 32768)));
    const bool small = (type == GGML_TYPE_F32 && wire_f32) || ne < compress_min;
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large F32 tensors it's faster to compress them to 16-bit (BF16 when fast, else FP16 for Pascal sm_60):
    if (use_bf16_wire) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

        ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            tmp[i].pool = &cuda_ctx->pool();
            tmp[i].alloc(ne);

            ggml_cuda_set_device(cuda_ctx->device);
            if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
                to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
            } else {
                CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
            }
            CUDA_CHECK(cudaGetLastError());
        }

        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());

        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

            ggml_cuda_set_device(cuda_ctx->device);
            to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_F16);

        ggml_cuda_pool_alloc<half> tmp[GGML_CUDA_MAX_DEVICES];
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            tmp[i].pool = &cuda_ctx->pool();
            tmp[i].alloc(ne);

            ggml_cuda_set_device(cuda_ctx->device);
            if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
                to_fp16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
            } else {
                CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(half), cuda_ctx->stream()));
            }
            CUDA_CHECK(cudaGetLastError());
        }

        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclHalf, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());

        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

            ggml_cuda_set_device(cuda_ctx->device);
            to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
            CUDA_CHECK(cudaGetLastError());
        }
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static bool ggml_backend_cuda_comm_try_allreduce_k3_on_streams(
        ggml_backend_cuda_comm_context * comm_ctx,
        struct ggml_tensor * t0,
        struct ggml_tensor * t1,
        cudaStream_t s0,
        cudaStream_t s1) {
    if (comm_ctx == nullptr || comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    if (t0 == nullptr || t1 == nullptr) {
        return false;
    }
    const int64_t ne = ggml_nelements(t0);
    if (ne == 0) {
        return true;
    }
    const ggml_type type = t0->type;
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16) {
        return false;
    }
    if (t1->type != type || ggml_nelements(t1) != ne ||
            !ggml_is_contiguously_allocated(t0) || !ggml_is_contiguously_allocated(t1)) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    if ((t0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        ggml_cuda_set_device(ctx0->device);
        CUDA_CHECK(cudaMemsetAsync(t0->data, 0, ggml_nbytes(t0), s0));
    }
    if ((t1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        ggml_cuda_set_device(ctx1->device);
        CUDA_CHECK(cudaMemsetAsync(t1->data, 0, ggml_nbytes(t1), s1));
    }
    return ggml_cuda_k3_allreduce_launch(
        comm_ctx->k3_ctx,
        t0->data, t1->data,
        t0->data, t1->data,
        (size_t) ne,
        type == GGML_TYPE_F32,
        s0, s1);
}

static bool ggml_backend_cuda_comm_try_allreduce_k3(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    if (comm_ctx == nullptr || comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    return ggml_backend_cuda_comm_try_allreduce_k3_on_streams(
        comm_ctx,
        tensors[comm_ctx->k3_slot0],
        tensors[comm_ctx->k3_slot1],
        ctx0->stream(),
        ctx1->stream());
}

static int ggml_backend_cuda_comm_k3_rank(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return -1;
    }
    return static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v)->k3_rank;
}

static bool ggml_backend_cuda_comm_k3_gather_topk(
        void * comm_ctx_v,
        int n_outputs,
        int k,
        const int32_t * local_ids,
        const float * local_vals,
        const int32_t * local_nan,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    return ggml_cuda_k3_gather_topk(
        comm_ctx->k3_ctx, n_outputs, k, local_ids, local_vals, local_nan, out_ids, out_vals, out_nan);
}

static bool ggml_backend_cuda_comm_k3_allgather_bytes(
        void * comm_ctx_v, const void * send_buf, size_t send_bytes, void * recv_buf, int root_or_neg1) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    return ggml_cuda_k3_allgather_bytes(comm_ctx->k3_ctx, send_buf, send_bytes, recv_buf, root_or_neg1);
}

static bool ggml_backend_cuda_comm_k3_broadcast_bytes(
        void * comm_ctx_v, void * buf, size_t n_bytes, int root) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    return ggml_cuda_k3_broadcast_bytes(comm_ctx->k3_ctx, buf, n_bytes, root);
}

static bool ggml_backend_cuda_comm_k3_barrier(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    return ggml_cuda_k3_barrier(comm_ctx->k3_ctx);
}

static bool ggml_cuda_k3_broadcast_global(void * buf, size_t n_bytes, int root) {
    ggml_cuda_k3_ctx * k3 = ggml_cuda_k3_get_or_init(0, 1);
    return k3 != nullptr && ggml_cuda_k3_broadcast_bytes(k3, buf, n_bytes, root);
}

static bool ggml_cuda_k3_barrier_global(void) {
    ggml_cuda_k3_ctx * k3 = ggml_cuda_k3_get_or_init(0, 1);
    return k3 != nullptr && ggml_cuda_k3_barrier(k3);
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    std::vector<ggml_backend_t> real_backends;
    std::vector<size_t>         real_slots;
    real_backends.reserve(n_backends);
    real_slots.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        if (ggml_backend_is_cuda(backends[i])) {
            real_backends.push_back(backends[i]);
            real_slots.push_back(i);
        } else if (!ggml_backend_is_phantom(backends[i])) {
            return nullptr;
        }
    }

    if (real_backends.size() < n_backends) {
        if (n_backends != 6 || real_backends.size() != 2 || !ggml_cuda_k3_enabled()) {
            GGML_LOG_ERROR("%s: phantom SPMD Meta requires n_backends=6, real_cuda=2, GGML_CUDA_K3_RANK=0..2 (got n=%zu real=%zu)\n",
                           __func__, n_backends, real_backends.size());
            return nullptr;
        }
        const int rank = ggml_cuda_k3_rank();
        if (real_slots[0] != (size_t) (2 * rank) || real_slots[1] != (size_t) (2 * rank + 1)) {
            GGML_LOG_ERROR("%s: rank %d expected CUDA slots (%d,%d), got (%zu,%zu)\n",
                           __func__, rank, 2 * rank, 2 * rank + 1, real_slots[0], real_slots[1]);
            return nullptr;
        }
        const int dev0 = static_cast<ggml_backend_cuda_context *>(real_backends[0]->context)->device;
        const int dev1 = static_cast<ggml_backend_cuda_context *>(real_backends[1]->context)->device;
        ggml_cuda_k3_ctx * k3 = ggml_cuda_k3_get_or_init(dev0, dev1);
        if (k3 == nullptr) {
            GGML_LOG_ERROR("%s: ggml_cuda_k3_get_or_init(%d,%d) failed on rank %d\n", __func__, dev0, dev1, rank);
            return nullptr;
        }
        auto * ret = new ggml_backend_cuda_comm_context;
        ret->backends   = real_backends;
        ret->dev_ids    = { dev0, dev1 };
        ret->k3_ctx     = k3;
        ret->k3_rank    = rank;
        ret->k3_slot0   = real_slots[0];
        ret->k3_slot1   = real_slots[1];
        ret->world_size = 6;
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_k3;
        GGML_LOG_INFO("%s: K3 ibverbs SPMD TP=6 active rank=%d slots=(%zu,%zu) devs=(%d,%d)\n",
                      __func__, rank, ret->k3_slot0, ret->k3_slot1, dev0, dev1);
        return ret;
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->window_active) {
        // no fallback inside a window: the meta backend only opens one for graphs the window mode can reduce
        for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
            const ggml_tensor * t = tensors[i];
            GGML_ASSERT(t != nullptr && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16));
            GGML_ASSERT(ggml_are_same_shape(t, tensors[0]) && t->type == tensors[0]->type);
            GGML_ASSERT(ggml_is_contiguously_allocated(t) && ((uintptr_t) t->data & 0xF) == 0 && (ggml_nbytes(t) & 0xF) == 0);
        }
        if (ggml_nelements(tensors[0]) == 0) {
            return true;
        }
        return ggml_cuda_ar_window_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
    }
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// AllReduce fused with the residual ADD -> RMS_NORM -> MUL chain (internal transport only).
static bool ggml_backend_cuda_comm_allreduce_add_rms_norm_mul_supported(void * comm_ctx_v, int64_t ncols, int64_t nrows) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal || comm_ctx->ar_pipeline == nullptr) {
        return false;
    }
    return ggml_cuda_ar_allreduce_add_rms_norm_mul_supported(comm_ctx->ar_pipeline, ncols, nrows);
}

static bool ggml_backend_cuda_comm_allreduce_tensor_add_rms_norm_mul(
        void * comm_ctx_v, struct ggml_tensor ** tensors, struct ggml_tensor ** residuals,
        struct ggml_tensor ** add_outputs, struct ggml_tensor ** norm_weights, struct ggml_tensor ** norm_outputs,
        float eps) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal || comm_ctx->ar_pipeline == nullptr) {
        return false;
    }
    if (comm_ctx->window_active) {
        return false; // the caller reduces and then runs the chain as nodes
    }
    const size_t n_backends = comm_ctx->backends.size();
    if (n_backends != 2) {
        return false;
    }
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_tensor * t[5] = { tensors[i], residuals[i], add_outputs[i], norm_weights[i], norm_outputs[i] };
        for (ggml_tensor * x : t) {
            if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || (((uintptr_t) x->data) & 0xF) != 0) {
                return false;
            }
        }
        if (!ggml_are_same_shape(tensors[i], tensors[0]) || !ggml_are_same_shape(residuals[i], tensors[0]) ||
            !ggml_are_same_shape(add_outputs[i], tensors[0]) || !ggml_are_same_shape(norm_outputs[i], tensors[0]) ||
            norm_weights[i]->ne[0] != tensors[0]->ne[0] || ggml_nrows(norm_weights[i]) != 1) {
            return false;
        }
    }
    return ggml_cuda_ar_allreduce_add_rms_norm_mul(comm_ctx->ar_pipeline, comm_ctx->backends.data(),
        tensors, residuals, add_outputs, norm_weights, norm_outputs, eps);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

#if defined(__linux__)
#include <sys/mman.h>
#include <map>
// the pinned host buffers that are registered mappings of 2 MB pages (ggml_cuda_host_malloc), by address
static std::mutex                           ggml_cuda_host_huge_mtx;
static std::map<void *, size_t>             ggml_cuda_host_huge;
#endif

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
#if defined(__linux__)
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_host_huge_mtx);
        auto it = ggml_cuda_host_huge.find(buffer->context);
        if (it != ggml_cuda_host_huge.end()) {
            CUDA_CHECK(cudaHostUnregister(it->first));
            munmap(it->first, it->second);
            ggml_cuda_host_huge.erase(it);
            return;
        }
    }
#endif
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
static void ggml_cuda_host_numa_bind(const bool on, const int node_override = -1) {
    static const int node_env = getenv("GGML_CUDA_HOST_NUMA") != nullptr ? atoi(getenv("GGML_CUDA_HOST_NUMA")) : -1;
    const int node = node_override >= 0 ? node_override : node_env;
    if (node < 0 || node >= 64) {
        return;
    }
    const bool inter = node == 7;
    const unsigned long mask = on ? (inter ? 3ul : 1ul << node) : 0;
    static const int mode_pref = getenv("GGML_CUDA_HOST_NUMA_STRICT") != nullptr && atoi(getenv("GGML_CUDA_HOST_NUMA_STRICT")) != 0 ? 2 : 1;
    const int mode = inter ? 3 : mode_pref;
    if (syscall(SYS_set_mempolicy, on ? mode : ggml_cuda_default_mempolicy(), on ? &mask : nullptr, on ? 64 : 0) != 0) {
        GGML_LOG_WARN("%s: set_mempolicy failed for NUMA node %d\n", __func__, node);
    }
}
#else
static void ggml_cuda_host_numa_bind(const bool, const int = -1) {}
#endif

static bool ggml_cuda_host_numa_pools() {
    static const bool on = getenv("GGML_CUDA_MOE_HOST_NUMA_POOLS") != nullptr && atoi(getenv("GGML_CUDA_MOE_HOST_NUMA_POOLS")) != 0;
    return on;
}

int ggml_cuda_host_numa_node_of_device(const int device) {
    if (getenv("GGML_CUDA_MOE_HOST_NUMA_INTERLEAVE") != nullptr && atoi(getenv("GGML_CUDA_MOE_HOST_NUMA_INTERLEAVE")) != 0) {
        return 7;
    }
    if (!ggml_cuda_host_numa_pools()) {
        return -1;
    }
    static const std::vector<int> nodes = [] {
        std::vector<int> v;
        const char * e = getenv("GGML_CUDA_MOE_HOST_NUMA_NODES");
        for (const char * p = e != nullptr ? e : "0,1"; *p != 0;) {
            char * end = nullptr;
            const long c = strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            v.push_back((int) c);
            p = *end == ',' ? end + 1 : end;
        }
        if (v.empty()) {
            v = { 0, 1 };
        }
        return v;
    }();
    return nodes[(size_t) device % nodes.size()];
}

bool ggml_cuda_moe_host_mirror() {
    static const bool on = ggml_cuda_host_numa_pools() && getenv("GGML_CUDA_MOE_HOST_MIRROR") != nullptr &&
                           atoi(getenv("GGML_CUDA_MOE_HOST_MIRROR")) != 0;
    return on;
}

void ggml_cuda_host_numa_bind_node(const bool on, const int node) {
    ggml_cuda_host_numa_bind(on, node);
}

#if defined(__linux__)
static void * ggml_cuda_host_malloc_huge(const size_t size, const int node) {
    static const bool huge = getenv("GGML_CUDA_HOST_HUGE") != nullptr && atoi(getenv("GGML_CUDA_HOST_HUGE")) != 0;
    const size_t align = (size_t) 2 << 20;
    if (!huge || size < (size_t) 64 << 20) {
        return nullptr;
    }
    const size_t len  = (size + align - 1)/align*align;
    void *       base = mmap(nullptr, len + align, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        return nullptr;
    }
    char * p = (char *) (((uintptr_t) base + align - 1) & ~(uintptr_t) (align - 1));
    if (p != base) {
        munmap(base, p - (char *) base);
    }
    if (p + len != (char *) base + len + align) {
        munmap(p + len, (char *) base + len + align - (p + len));
    }
    madvise(p, len, MADV_HUGEPAGE);
    ggml_cuda_host_numa_bind(true, node);
    {
        const size_t n_threads = 4;
        std::vector<std::thread> workers;
        for (size_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([=] {
                const size_t a = len*t/n_threads, b = len*(t + 1)/n_threads;
                for (size_t o = a; o < b; o += 4096) {
                    p[o] = 0;
                }
            });
        }
        for (auto & w : workers) {
            w.join();
        }
    }
    ggml_cuda_host_numa_bind(false);
    const cudaError_t err = cudaHostRegister(p, len, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: cudaHostRegister of %.1f GB of 2 MB pages failed (%s), falling back to cudaMallocHost\n", __func__,
                      len/1e9, cudaGetErrorString(err));
        munmap(p, len);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_host_huge_mtx);
    ggml_cuda_host_huge[p] = len;
    return p;
}
#else
static void * ggml_cuda_host_malloc_huge(size_t, int) { return nullptr; }
#endif

#if defined(__linux__)
static void * ggml_cuda_host_malloc_striped(const size_t size) {
    static const size_t stripe = [] {
        const char * e = getenv("GGML_CUDA_MOE_HOST_STRIPE");
        return e != nullptr ? (size_t) strtoull(e, nullptr, 10)/4096*4096 : (size_t) 0;
    }();
    if (stripe == 0 || size < (size_t) 64 << 20) {
        return nullptr;
    }
    static const std::vector<int> nodes = [] {
        std::vector<int> v;
        const char * e = getenv("GGML_CUDA_MOE_HOST_STRIPE_NODES");
        for (const char * p = e != nullptr ? e : "0,1"; *p != 0;) {
            char * end = nullptr;
            const long c = strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            if (c >= 0 && c < 64) {
                v.push_back((int) c);
            }
            p = *end == ',' ? end + 1 : end;
        }
        if (v.empty()) {
            v = { 0, 1 };
        }
        return v;
    }();
    const size_t len = (size + 4095)/4096*4096;
    char * p = (char *) mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    const size_t n_stripes = (len + stripe - 1)/stripe;
    const size_t n_threads = 8;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([=] {
            const size_t a = n_stripes*t/n_threads, b = n_stripes*(t + 1)/n_threads;
            for (size_t i = a; i < b; ++i) {
                const unsigned long mask = 1ul << nodes[i % nodes.size()];
                if (syscall(SYS_set_mempolicy, 1 /* MPOL_PREFERRED */, &mask, 64) != 0) {
                    GGML_LOG_WARN("%s: set_mempolicy failed\n", __func__);
                }
                const size_t o1 = std::min(len, (i + 1)*stripe);
                for (size_t o = i*stripe; o < o1; o += 4096) {
                    p[o] = 0;
                }
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
    const cudaError_t err = cudaHostRegister(p, len, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: cudaHostRegister of %.1f GB failed (%s), falling back to cudaMallocHost\n", __func__, len/1e9, cudaGetErrorString(err));
        munmap(p, len);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_host_huge_mtx);
    ggml_cuda_host_huge[p] = len;
    return p;
}
#else
static void * ggml_cuda_host_malloc_striped(size_t) { return nullptr; }
#endif

static void * ggml_cuda_host_malloc_node(size_t size, const int node) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = ggml_cuda_host_malloc_huge(size, node);
    if (ptr != nullptr) {
        return ptr;
    }
    if ((ptr = ggml_cuda_host_malloc_striped(size)) != nullptr) {
        return ptr;
    }
    ggml_cuda_host_numa_bind(true, node);
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    ggml_cuda_host_numa_bind(false);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // a per-node buffer type (ggml_backend_cuda_host_buffer_type_node) carries its NUMA node + 1 in the context
    void * ptr = ggml_cuda_host_malloc_node(size, (int) ((intptr_t) buft->context) - 1);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed.
    // The hot/cold expert engine keeps a layer's cold experts in one pinned tensor per projection (tens of GB in all) that
    // the kernels and the host threads address as a single range, so the cap is Windows-only by default and
    // GGML_CUDA_HOST_MAX_SIZE_MB overrides it (0 = unlimited)
    static const size_t max_size = [] {
        const char * env = getenv("GGML_CUDA_HOST_MAX_SIZE_MB");
        if (env != nullptr) {
            const unsigned long long mb = strtoull(env, nullptr, 10);
            return mb == 0 ? SIZE_MAX : (size_t) (mb << 20);
        }
#ifdef _WIN32
        return (size_t) 4ull*1024*1024*1024;
#else
        return (size_t) SIZE_MAX;
#endif
    }();
    return max_size;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // planar weights (fn-engine.cuh) keep their ggml type but only MUL_MAT can read them, as src0
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * src = dst->src[j];
        if (src != nullptr && (src->type == GGML_TYPE_Q8_0 || src->type == GGML_TYPE_Q4_0 || src->type == GGML_TYPE_Q6_K) && !(dst->op == GGML_OP_MUL_MAT && j == 0) && ggml_cuda_fn_planar(src)) {
            GGML_ABORT("%s: %s reads the planar weight %s\n", __func__, ggml_op_name(dst->op), src->name);
        }
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        case GGML_OP_FLASH_ATTN_SEL:
            ggml_cuda_flash_attn_sel(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_cuda_in_flush(ggml_backend_cuda_context & ctx);

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    // whatever was staged or enqueued lands before the context (its streams, its stage blob) goes away
    if (!cuda_ctx->in_gate_pending) {
        ggml_cuda_in_flush(*cuda_ctx);
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    }
    ggml_cuda_node_time_print(cuda_ctx->device);
    delete cuda_ctx;
    delete backend;
}

// ---------------------------------------------------------------------------
// staged inputs (ggml_backend_cuda_context::in_host)
// ---------------------------------------------------------------------------
#define GGML_CUDA_IN_SMALL ((size_t) 4 << 20)   // everything a decode window takes is staged (the k-pool mask of a 200K context is 640 KB)
#define GGML_CUDA_IN_MAX   128
#define GGML_CUDA_IN_DATA  ((size_t) 8 << 20)

struct ggml_cuda_in_entry {
    char *   dst;
    uint32_t off;  // in the blob
    uint32_t size;
};
#define GGML_CUDA_IN_TABLE (GGML_CUDA_IN_MAX*sizeof(ggml_cuda_in_entry))

// one block per entry; the data of an entry starts at a multiple of 16 bytes
static __global__ void k_in_scatter(const char * __restrict__ blob) {
    const ggml_cuda_in_entry e = ((const ggml_cuda_in_entry *) blob)[blockIdx.x];
    const uint32_t n16 = ((uintptr_t) e.dst & 15) == 0 ? e.size/16 : 0;
    for (uint32_t i = threadIdx.x; i < n16; i += blockDim.x) {
        ((uint4 *) e.dst)[i] = ((const uint4 *) (blob + e.off))[i];
    }
    for (uint32_t i = 16*n16 + threadIdx.x; i < e.size; i += blockDim.x) {
        e.dst[i] = blob[e.off + i];
    }
}

// The gate of a captured window, its first node: waits until the host has fired (the flag, set on the input
// stream after the blob's copy to in_dev, differs from what the device consumed last), then scatters the entries
// of the table in in_dev, one block per entry. Everything it reads is device memory: a kernel reading the host's
// memory over PCIe starves the GPU's fetch of the commands the host is still submitting (measured: the launch of
// the same window took 2.3 ms instead of 1.2). A window launched before its inputs are staged waits here.
// k_in_seen, the node after it, records the flag the window consumed.
#define GGML_CUDA_IN_STREAM (GGML_CUDA_MAX_STREAMS - 2)

// one warp waits (one resident block: a gate of a block per entry, 128 of them spinning, slowed the kernels of
// another context running meanwhile three times), the scatter is the node after it
static __global__ void k_in_gate(const volatile unsigned int * __restrict__ flag, const unsigned int * __restrict__ seen) {
    if (threadIdx.x == 0) {
        const unsigned int last = *seen;
        while (*flag == last) {
            // a pause between the polls: the flag comes from the copy engine, microseconds apart
            const long long t0 = clock64();
            while (clock64() - t0 < 500) {
            }
        }
        __threadfence();
    }
}

// the entries of the table in the device copy of the blob, one block per entry (after the gate)
static __global__ void k_in_gate_scatter(const char * __restrict__ blob) {
    __shared__ char *   s_dst;
    __shared__ uint32_t s_off, s_size;
    if (threadIdx.x == 0) {
        const volatile ggml_cuda_in_entry * tab = (const volatile ggml_cuda_in_entry *) blob;
        s_dst  = (char *) tab[blockIdx.x].dst;
        s_off  = tab[blockIdx.x].off;
        s_size = tab[blockIdx.x].size;
    }
    __syncthreads();
    char *         dst  = s_dst;
    const uint32_t off  = s_off;
    const uint32_t size = s_size;
    if (size == 0) {
        return;
    }
    const uint32_t n16 = ((uintptr_t) dst & 15) == 0 ? size/16 : 0;
    for (uint32_t i = threadIdx.x; i < n16; i += blockDim.x) {
        ((uint4 *) dst)[i] = __ldcg((const uint4 *) (blob + off) + i);
    }
    for (uint32_t i = 16*n16 + threadIdx.x; i < size; i += blockDim.x) {
        dst[i] = __ldcg((const unsigned char *) blob + off + i);
    }
}

static __global__ void k_in_seen(const volatile unsigned int * __restrict__ flag, unsigned int * __restrict__ seen,
                                 volatile unsigned int * __restrict__ seen_host) {
    const unsigned int f = *flag;
    *seen      = f;
    *seen_host = f; // for the host: the scatter before this node has run, in_dev may be written again
}

// (the flag was set by a kernel on the input stream: it never ran while a window's gate was spinning on the main
// stream, the two streams sharing a hardware queue; a copy on the copy engine does)

static bool ggml_cuda_in_alloc(ggml_backend_cuda_context & ctx);

// records the gate as the first nodes of the window being captured on the context's stream
static void ggml_cuda_in_gate_record(ggml_backend_cuda_context & ctx) {
    GGML_ASSERT(ggml_cuda_in_alloc(ctx));
    ggml_cuda_set_device(ctx.device);
    if (ctx.in_flag_dev == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &ctx.in_flag_dev, 64));
        CUDA_CHECK(cudaMemset(ctx.in_flag_dev, 0, 64));
        CUDA_CHECK(cudaMalloc((void **) &ctx.in_seen_dev, 64));
        CUDA_CHECK(cudaMemset(ctx.in_seen_dev, 0, 64));
        CUDA_CHECK(cudaMallocHost((void **) &ctx.in_flag_host, 16*sizeof(unsigned int)));
        memset(ctx.in_flag_host, 0, 16*sizeof(unsigned int));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.in_copy_event, cudaEventDisableTiming));
        ctx.in_fired = 0;
    }
    if (ctx.in_seen_host == nullptr) {
        CUDA_CHECK(cudaHostAlloc((void **) &ctx.in_seen_host, 64, cudaHostAllocMapped));
        memset(ctx.in_seen_host, 0, 64);
        CUDA_CHECK(cudaHostGetDevicePointer((void **) &ctx.in_seen_host_dev, ctx.in_seen_host, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.in_scatter_event, cudaEventDisableTiming));
    }
    k_in_gate<<<1, 32, 0, ctx.stream()>>>(ctx.in_flag_dev, ctx.in_seen_dev);
    k_in_gate_scatter<<<GGML_CUDA_IN_MAX, 256, 0, ctx.stream()>>>(ctx.in_dev);
    k_in_seen<<<1, 1, 0, ctx.stream()>>>(ctx.in_flag_dev, ctx.in_seen_dev, ctx.in_seen_host_dev);
    CUDA_CHECK(cudaGetLastError());
}

// before a copy into in_dev: the scatter of the blob that is there has run (see in_seen_host)
static void ggml_cuda_in_dev_free(ggml_backend_cuda_context & ctx) {
    if (ctx.in_last_fire) {
        if (ctx.in_seen_host != nullptr && ctx.in_fired != 0) {
            FN_PROF_T(tw);
            const int64_t t0 = ggml_time_us();
            while (*(volatile unsigned int *) ctx.in_seen_host != ctx.in_fired) {
                if (ggml_time_us() - t0 > 5000000) {
                    GGML_ABORT("%s: the gate of the last fired window (%u) did not pass in 5 s (seen %u)\n", __func__,
                               ctx.in_fired, *(volatile unsigned int *) ctx.in_seen_host);
                }
            }
            FN_PROF_ADD("in.fire_wait", tw);
        }
    } else if (ctx.in_scatter_event != nullptr) {
        FN_PROF_T(tw);
        CUDA_CHECK(cudaEventSynchronize(ctx.in_scatter_event));
        FN_PROF_ADD("in.flush_wait", tw);
    }
}

// The table is complete: the blob goes to in_dev on the input stream and the flag follows it there, so the gate of
// the next window to pass (or waiting) scatters it. The main stream is not touched: a window may be queued on it.
static void ggml_cuda_in_fire_now(ggml_backend_cuda_context & ctx) {
    GGML_ASSERT(ctx.in_flag_dev != nullptr);
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_in_entry * e = (ggml_cuda_in_entry *) ctx.in_host;
    for (int i = ctx.in_n; i < GGML_CUDA_IN_MAX; ++i) {
        e[i] = { nullptr, 0, 0 };
    }
    ggml_cuda_in_dev_free(ctx);
    ctx.in_last_fire = true;
    cudaStream_t is = ctx.stream(ctx.device, GGML_CUDA_IN_STREAM);
    CUDA_CHECK(cudaMemcpyAsync(ctx.in_dev, ctx.in_host, GGML_CUDA_IN_TABLE + ctx.in_used, cudaMemcpyHostToDevice, is));
    CUDA_CHECK(cudaEventRecord(ctx.in_copy_event, is));
    // the flag follows the blob on the copy engine (a kernel would wait behind a spinning gate: the streams share
    // hardware queues); the value comes from a pinned ring, one word per fire in flight
    ++ctx.in_fired;
    unsigned int * flag_src = ctx.in_flag_host + (ctx.in_fired % 16);
    *flag_src = ctx.in_fired;
    CUDA_CHECK(cudaMemcpyAsync(ctx.in_flag_dev, flag_src, sizeof(unsigned int), cudaMemcpyHostToDevice, is));
    ctx.in_n    = 0;
    ctx.in_used = 0;
    ctx.in_busy = true;
}

// The staged inputs are complete. A window launched before them (waiting at its gate) may read them now; else the
// next gated window fires itself as it is launched, so that the device passes the gate as soon as it reaches it
// and keeps running the window while the host is still submitting the rest of it.
static void ggml_cuda_in_fire(ggml_backend_cuda_context & ctx) {
    if (ctx.in_gate_pending) {
        ctx.in_gate_pending = false;
        ggml_cuda_in_fire_now(ctx);
        return;
    }
    ctx.in_fire_armed = true;
}

// The staged inputs go to the device, on the context's stream: before anything else is put on it that may read them.
static void ggml_cuda_in_flush(ggml_backend_cuda_context & ctx) {
    if (ctx.in_gated_capture) {
        // the staged inputs are what the gate of the window being captured scatters when fired
        return;
    }
    // the inputs go to the stream now: a fire armed for a window launch has nothing left to fire
    ctx.in_fire_armed = false;
    if (ctx.in_n == 0) {
        // nothing staged
        return;
    }
    // a window waits for its inputs ahead of anything put on the stream now: the copy would never run
    GGML_ASSERT(!ctx.in_gate_pending && "staged inputs flushed while a window waits for them (ggml_cuda_in_fire)");
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_in_dev_free(ctx);
    ctx.in_last_fire = false;
    CUDA_CHECK(cudaMemcpyAsync(ctx.in_dev, ctx.in_host, GGML_CUDA_IN_TABLE + ctx.in_used, cudaMemcpyHostToDevice, ctx.stream()));
    // the blob's copy is waited for through this event before the blob is written again (ggml_cuda_in_stage), the
    // same as a fire's copy on the input stream: a prompt's flush after a gated window left the event on the
    // fire's copy and the host overwrote the blob under the main stream's copy (an illegal memory access at 16K)
    if (ctx.in_copy_event != nullptr) {
        CUDA_CHECK(cudaEventRecord(ctx.in_copy_event, ctx.stream()));
    }
    k_in_scatter<<<ctx.in_n, 256, 0, ctx.stream()>>>(ctx.in_dev);
    CUDA_CHECK(cudaGetLastError());
    if (ctx.in_scatter_event != nullptr) {
        CUDA_CHECK(cudaEventRecord(ctx.in_scatter_event, ctx.stream()));
    }
    ctx.in_n    = 0;
    ctx.in_used = 0;
    ctx.in_busy = true;
}

static bool ggml_cuda_in_alloc(ggml_backend_cuda_context & ctx) {
    if (ctx.in_host != nullptr) {
        return true;
    }
    ggml_cuda_set_device(ctx.device);
    void * hp = nullptr;
    if (cudaMallocHost(&hp, GGML_CUDA_IN_TABLE + GGML_CUDA_IN_DATA) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ctx.in_host = (char *) hp;
    memset(ctx.in_host, 0, GGML_CUDA_IN_TABLE);
    CUDA_CHECK(cudaMalloc((void **) &ctx.in_dev, GGML_CUDA_IN_TABLE + GGML_CUDA_IN_DATA));
    return true;
}

// false: the caller copies it itself
static bool ggml_cuda_in_stage(ggml_backend_cuda_context & ctx, char * dst, const void * data, const size_t size) {
    static const bool enabled = getenv("GGML_CUDA_IN_STAGE") == nullptr || atoi(getenv("GGML_CUDA_IN_STAGE")) != 0;
    if (!enabled || size == 0 || size > GGML_CUDA_IN_SMALL || ggml_cuda_capturing) {
        return false;
    }
    if (!ggml_cuda_in_alloc(ctx)) {
        return false;
    }
    // the blob is written again: its last copy must be done (it is, where the scheduler synchronized after the
    // inputs; a fire's copy on the input stream is waited for through its event)
    const auto blob_wait = [&ctx]() {
        if (ctx.in_busy) {
            if (ctx.in_copy_event != nullptr) {
                CUDA_CHECK(cudaEventSynchronize(ctx.in_copy_event));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            }
            ctx.in_busy = false;
        }
    };
    if (ctx.in_n == 0) {
        blob_wait();
    }
    ggml_cuda_in_entry * e = (ggml_cuda_in_entry *) ctx.in_host;
    for (int i = 0; i < ctx.in_n; ++i) {
        if (e[i].dst == dst && e[i].size == size) {
            // set again before the copy: the new data replaces the old
            memcpy(ctx.in_host + e[i].off, data, size);
            return true;
        }
        if (dst < e[i].dst + e[i].size && e[i].dst < dst + size) {
            // overlaps a staged one: in the order they were set
            FN_PROF_COUNT("in.flush_overlap");
            ggml_cuda_in_flush(ctx);
            break;
        }
    }
    if (ctx.in_n == GGML_CUDA_IN_MAX || ctx.in_used + size > GGML_CUDA_IN_DATA) {
        FN_PROF_COUNT("in.flush_full");
        ggml_cuda_in_flush(ctx);
    }
    // a flush here put the blob's copy on the stream behind whatever runs there: the blob is written again only
    // when that copy is done (the wait above is for the blob as it was on entry)
    if (ctx.in_n == 0) {
        blob_wait();
    }
    e[ctx.in_n] = { dst, (uint32_t) (GGML_CUDA_IN_TABLE + ctx.in_used), (uint32_t) size };
    memcpy(ctx.in_host + e[ctx.in_n].off, data, size);
    ctx.in_used += (size + 15) & ~(size_t) 15;
    ctx.in_n++;
    return true;
}

// puts the staged inputs on the stream without waiting for them (the meta backend, before it synchronizes its devices
// one after the other)
static void ggml_backend_cuda_flush(ggml_backend_t backend) {
    ggml_cuda_in_flush(*(ggml_backend_cuda_context *) backend->context);
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    // the staging is for the inputs of a graph (a few small copies the window scatters at once); the model
    // loader's staged uploads of weights (1 MB chunks through this call) must go straight to the stream: the
    // loader waits on events it recorded before the stage's flush, then frees the upload backend with the last
    // blob's scatter still pending (glm5-next: the tail of a few dense tensors never arrived)
    if (ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_cuda_in_stage(*cuda_ctx, (char *) tensor->data + offset, data, size)) {
        return;
    }
    GGML_ASSERT(!cuda_ctx->in_gate_pending && "an input too large to stage while a window waits for its inputs");
    ggml_cuda_in_flush(*cuda_ctx);
    cuda_ctx->in_direct = true;
    if (tensor->type == GGML_TYPE_F16) {
        ggml_cuda_set_device(cuda_ctx->device);
        if (ggml_cuda_try_fill_causal_mask_f16(cuda_ctx->device, tensor->data, data, offset, size, cuda_ctx->stream())) {
            return;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_inputs_staged(ggml_backend_t backend) {
    return !((const ggml_backend_cuda_context *) backend->context)->in_direct;
}

static void ggml_backend_cuda_fire(ggml_backend_t backend) {
    ggml_cuda_in_fire(*(ggml_backend_cuda_context *) backend->context);
}

static bool ggml_backend_cuda_gate_pending(ggml_backend_t backend) {
    return ((const ggml_backend_cuda_context *) backend->context)->in_gate_pending;
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_in_flush(*cuda_ctx);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    // while a window waits for its inputs, a small strided input (the rows of a tensor split along its first axis) is
    // staged row by row for the gate, like the others; otherwise the copy goes to the stream as before
    if (cuda_ctx->in_gate_pending && n_copies <= 16 && size*n_copies <= GGML_CUDA_IN_SMALL) {
        bool staged = true;
        for (size_t i = 0; i < n_copies && staged; ++i) {
            staged = ggml_cuda_in_stage(*cuda_ctx, (char *) tensor->data + offset + i*stride_tensor, (const char *) data + i*stride_data, size);
        }
        if (staged) {
            return;
        }
    }
    GGML_ASSERT(!cuda_ctx->in_gate_pending && "an input too large to stage while a window waits for its inputs");
    ggml_cuda_in_flush(*cuda_ctx);
    cuda_ctx->in_direct = true;
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_in_flush(*cuda_ctx);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
    ggml_cuda_in_flush(*cuda_ctx_src);
    ggml_cuda_in_flush(*cuda_ctx_dst);

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    FN_PROF_T(t_sy0);
    GGML_ASSERT(!cuda_ctx->in_gate_pending && "synchronize while a window waits for its inputs (fire first)");
    ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
    ggml_cuda_flush_ar_wred(*cuda_ctx);
    ggml_cuda_in_flush(*cuda_ctx);
    ggml_cuda_internal_async_serve(*cuda_ctx);

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    cuda_ctx->in_busy   = false;
    cuda_ctx->in_direct = false;
    FN_PROF_ADD("cuda.sync", t_sy0);

    // the graphs are done: the experts they routed to may take the VRAM slots of idle ones (on a thread)
    FN_PROF_T(t_sy1);
    ggml_cuda_expert_cache_update_async(*cuda_ctx);
    FN_PROF_ADD("cuda.sync.ec_update", t_sy1);
    // an exchange rewrites cold experts on the host: the pieces copied ahead for the next graphs are stale
    ggml_cuda_cold_prefetch_sync(*cuda_ctx, cuda_ctx->ec_pend);

    ggml_cuda_expert_cache_update_async(*cuda_ctx);
    ggml_cuda_cold_prefetch_sync(*cuda_ctx, cuda_ctx->ec_pend);

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph, const ggml_tensor ** blocker = nullptr) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (blocker != nullptr) {
                    *blocker = node;
                }
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    // TODO: upper bound once fixed in the CUDA runtime
    if (ggml_cuda_info().runtime_version < 11080 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

// instantiate `cuda_graph` into `exec`. With allow_fail, an out-of-memory failure (the VRAM margin after a long agent
// load: an image prompt's new graphs) returns false instead of aborting; GGML_CUDA_GRAPH_INSTANTIATE_FAIL=N fails
// every N-th allowed instantiation on purpose (the gate's test of the fallback).
static bool ggml_cuda_graph_instantiate(cudaGraphExec_t & exec, cudaGraph_t cuda_graph, bool allow_fail) {
    static const int fail_every = getenv("GGML_CUDA_GRAPH_INSTANTIATE_FAIL") != nullptr ? atoi(getenv("GGML_CUDA_GRAPH_INSTANTIATE_FAIL")) : 0;
    static int       n_inst     = 0;
    exec = nullptr;
    cudaError_t err;
    if (allow_fail && fail_every > 0 && ++n_inst % fail_every == 0) {
        err = cudaErrorMemoryAllocation;
    } else {
        err = cudaGraphInstantiate(&exec, cuda_graph, nullptr, nullptr, 0);
    }
    if (err == cudaSuccess) {
        return true;
    }
    if (!allow_fail || err != cudaErrorMemoryAllocation) {
        CUDA_CHECK(err);
    }
    (void) cudaGetLastError();
    exec = nullptr;
    return false;
}

// update the executable of `instance` from `cuda_graph`, re-instantiating when the update is not possible; false when
// a re-instantiation failed with allow_fail (the instance's executable is gone then)
static bool ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device, bool allow_fail = false) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        if (!ggml_cuda_graph_instantiate(instance.handle, cuda_graph, allow_fail)) {
            return false;
        }
        instance.clusters = std::move(clusters);
        return true;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        if (!ggml_cuda_graph_instantiate(instance.handle, cuda_graph, allow_fail)) {
            return false;
        }
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
    return true;
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
// (default 0 on Pascal and older: the decode graphs of the hot/cold engine are launched as one, and a cold-prompt
// capture forks a copy stream that must join before the capture ends)
static int ggml_cuda_graph_chunk_size(int device) {
    static const int env_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : -1;
    }();
    if (env_size >= 0) {
        return env_size;
    }
    return ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_VOLTA ? 0 : 512;
}

// end the capture of chunk `idx`, update or create its executable and launch it. With allow_fail, an executable that
// cannot be instantiated returns false instead of aborting.
static bool ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx, bool allow_fail = false) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    bool ok = true;
    if (idx < graph->instances.size()) {
        ok = ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device, allow_fail);
        if (!ok) {
            for (size_t i = idx + 1; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(idx);
        }
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        cudaGraphExec_t exec = nullptr;
        ok = ggml_cuda_graph_instantiate(exec, cuda_graph, allow_fail);
        if (ok) {
            graph->instances.emplace_back();
            graph->instances[idx].handle = exec;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
            graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
        }
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));
    if (!ok) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: device %d: the executable of a CUDA graph could not be instantiated (out of memory): the graph runs without a graph\n", __func__, cuda_ctx->device);
            warned = true;
        }
        return false;
    }

    // a hot/cold layer registered during the capture: its table goes to the device before the launch
    ggml_cuda_expert_cache_wait(*cuda_ctx);
    cuda_ctx->sync_kv_valid_hint_async(cuda_ctx->stream());
    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
    return true;
}
#endif // USE_CUDA_GRAPH

static int ggml_cuda_op_profile_level() {
    static const int level = getenv("GGML_CUDA_OP_PROFILE") ? atoi(getenv("GGML_CUDA_OP_PROFILE")) : 0;
    return level;
}

static int ggml_cuda_op_profile_dev() {
    static const int dev = getenv("GGML_CUDA_OP_PROFILE_DEV") ? atoi(getenv("GGML_CUDA_OP_PROFILE_DEV")) : 0;
    return dev;
}

static bool ggml_cuda_op_profile_dev_match(int dev) {
    const int prof_dev = ggml_cuda_op_profile_dev();
    return prof_dev == -1 || (prof_dev >= 0 && dev == prof_dev);
}

static size_t ggml_cuda_tensor_write_span(const ggml_tensor * t) {
    if (t == nullptr || ggml_is_empty(t)) {
        return 0;
    }
    if (ggml_is_contiguous(t)) {
        return ggml_nbytes(t);
    }
    size_t span = (ggml_blck_size(t->type) == 1 && t->nb[0] > ggml_type_size(t->type))
        ? (size_t) (t->ne[0] - 1) * t->nb[0] + ggml_type_size(t->type)
        : ggml_row_size(t->type, t->ne[0]);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            span += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ggml_nbytes(t));
}

static void ggml_cuda_invalidate_caches_for_node(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * n, const bool skip_a16 = false) {
    if (n == nullptr || ggml_cuda_is_view_or_noop(n)) {
        return;
    }
    const size_t nbytes = ggml_cuda_tensor_write_span(n);
    if (!skip_a16) {
        cuda_ctx->a16_cache_invalidate_overlap(n->data, nbytes);
    }
    ggml_cuda_fn_act_invalidate(*cuda_ctx, n->data, nbytes);
    cuda_ctx->f16_src1_cache_invalidate_overlap(n->data, nbytes);
    cuda_ctx->q8_cache_invalidate_overlap(n->data, nbytes);
    if (n->op != GGML_OP_MUL_MAT_ID && n->op != GGML_OP_GLU && n->op != GGML_OP_MUL && n->op != GGML_OP_UNARY) {
        cuda_ctx->mmid_iq_grp_ids = nullptr;
    }
    if (n->op == GGML_OP_CPY && n->src[1] != nullptr) {
        const size_t db = ggml_cuda_tensor_write_span(n->src[1]);
        if (!skip_a16) {
            cuda_ctx->a16_cache_invalidate_overlap(n->src[1]->data, db);
        }
        ggml_cuda_fn_act_invalidate(*cuda_ctx, n->src[1]->data, db);
        cuda_ctx->f16_src1_cache_invalidate_overlap(n->src[1]->data, db);
        cuda_ctx->q8_cache_invalidate_overlap(n->src[1]->data, db);
    } else if (n->op == GGML_OP_SET_ROWS && n->src[2] != nullptr) {
        const size_t db = ggml_cuda_tensor_write_span(n->src[2]);
        if (!skip_a16) {
            cuda_ctx->a16_cache_invalidate_overlap(n->src[2]->data, db);
        }
        ggml_cuda_fn_act_invalidate(*cuda_ctx, n->src[2]->data, db);
        cuda_ctx->f16_src1_cache_invalidate_overlap(n->src[2]->data, db);
        cuda_ctx->q8_cache_invalidate_overlap(n->src[2]->data, db);
    }
}

struct k3_sg_ar_overlap_state {
    bool                pending   = false;
    const ggml_tensor * target    = nullptr;
    cudaEvent_t         ev_join   = nullptr;
    cudaStream_t        ar_stream = nullptr;
};

static bool k3_sg_resolve_tensor_range(
        const ggml_tensor * t,
        uintptr_t * out_start,
        uintptr_t * out_end) {
    if (t == nullptr) {
        return false;
    }
    const ggml_tensor * root = t;
    size_t total_offs = 0;
    int depth = 0;
    while (root->view_src != nullptr) {
        if (++depth > 32) {
            return false;
        }
        if (root->view_offs > SIZE_MAX - total_offs) {
            return false;
        }
        total_offs += root->view_offs;
        root = root->view_src;
    }
    if (t->buffer != nullptr && root->buffer != nullptr && t->buffer != root->buffer) {
        return false;
    }
    const ggml_backend_buffer_t buf = t->buffer != nullptr ? t->buffer : root->buffer;
    if (buf == nullptr || t->data == nullptr || root->data == nullptr) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(root->data);
    const uintptr_t ptr  = reinterpret_cast<uintptr_t>(t->data);
    if (total_offs > UINTPTR_MAX - base || base + total_offs != ptr) {
        return false;
    }
    const size_t span = ggml_cuda_tensor_write_span(t);
    if (span > UINTPTR_MAX - ptr) {
        return false;
    }
    *out_start = ptr;
    *out_end   = ptr + span;
    return true;
}

static bool k3_sg_tensors_touch(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (ggml_is_empty(a) || ggml_is_empty(b)) {
        return false;
    }
    if (a == b) {
        return true;
    }
    uintptr_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    if (!k3_sg_resolve_tensor_range(a, &a0, &a1) ||
        !k3_sg_resolve_tensor_range(b, &b0, &b1)) {
        // Conservative: treat unknown/aliased tensors or null buffers as touching.
        return true;
    }
    if (a0 == a1 || b0 == b1) {
        return false;
    }
    return a0 < b1 && b0 < a1;
}

static bool k3_sg_node_touches_tensor(const ggml_tensor * node, const ggml_tensor * target) {
    if (node == nullptr || target == nullptr) {
        return false;
    }
    if (k3_sg_tensors_touch(node, target)) {
        return true;
    }
    if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(node)) {
        if (k3_sg_tensors_touch(scratch, target)) {
            return true;
        }
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * s = node->src[j];
        if (s == nullptr) {
            continue;
        }
        if (k3_sg_tensors_touch(s, target)) {
            return true;
        }
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(s)) {
            if (k3_sg_tensors_touch(scratch, target)) {
                return true;
            }
        }
    }
    return false;
}

static bool k3_sg_wait_needed_at(
        const ggml_backend_cuda_context * cuda_ctx,
        const ggml_cgraph * cgraph,
        int i,
        const ggml_tensor * target) {
    if (target == nullptr || cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (k3_sg_node_touches_tensor(node, target)) {
        return true;
    }
    if (cuda_ctx != nullptr) {
        for (int k = 0; k < cuda_ctx->gdn_rep_gather_n; ++k) {
            if (k3_sg_node_touches_tensor(cuda_ctx->gdn_rep_gather[k], target)) {
                return true;
            }
        }
    }
    if (node == nullptr) {
        return false;
    }
    const ggml_op op = node->op;
    if (op == GGML_OP_MUL_MAT || op == GGML_OP_ADD) {
        // Look ahead i+1..i+4 (counting up to 4 compute ops, raw cap i+16) for MUL_MAT / ADD fusions
        // (MUL_MAT+ADD, gate+bias+up+bias+GLU, HC write+read). Extend consecutive ADD chains up to 7 more
        // ADDs to cover multi-ADD fusion.
        int compute_seen = 0;
        bool add_chain = (op == GGML_OP_ADD);
        int add_seen = 0;
        for (int j = i + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * next = cgraph->nodes[j];
            if (next == nullptr || ggml_cuda_is_view_or_noop(next) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                if (j > i + 24) {
                    break;
                }
                continue;
            }
            if (j <= i + 16 && compute_seen < 4) {
                if (k3_sg_node_touches_tensor(next, target)) {
                    return true;
                }
                ++compute_seen;
                if (add_chain) {
                    if (next->op == GGML_OP_ADD && add_seen < 7) {
                        ++add_seen;
                    } else {
                        add_chain = false;
                    }
                }
                continue;
            }
            if (!add_chain || add_seen >= 7 || j > i + 24) {
                break;
            }
            if (next->op != GGML_OP_ADD) {
                break;
            }
            if (k3_sg_node_touches_tensor(next, target)) {
                return true;
            }
            ++add_seen;
        }
    } else if (op == GGML_OP_MUL_MAT_ID) {
        // Cover shared_expert (6), gate+bias+up+bias+GLU (5), relu_sqr (6), add_id (2), and PMX4_WRED (1 MUL + <=15 ADD + <=15 VIEW).
        int compute_seen = 0;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 32 && compute_seen < 16; ++j) {
            const ggml_tensor * next = cgraph->nodes[j];
            if (next == nullptr || ggml_cuda_is_view_or_noop(next) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (k3_sg_node_touches_tensor(next, target)) {
                return true;
            }
            ++compute_seen;
        }
    } else if (op == GGML_OP_MUL) {
        // Cover multi-MUL chains (up to 8 compute ops).
        int mul_seen = 0;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16 && mul_seen < 7; ++j) {
            const ggml_tensor * next = cgraph->nodes[j];
            if (next == nullptr || ggml_cuda_is_view_or_noop(next) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (next->op != GGML_OP_MUL) {
                break;
            }
            if (k3_sg_node_touches_tensor(next, target)) {
                return true;
            }
            ++mul_seen;
        }
    } else if (op == GGML_OP_RMS_NORM || op == GGML_OP_NORM) {
        // Cover RMS_NORM/NORM + MUL + ADD/SCALE/ROPE(+SET_ROWS/CPY).
        int compute_seen = 0;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16 && compute_seen < 4; ++j) {
            const ggml_tensor * next = cgraph->nodes[j];
            if (next == nullptr || ggml_cuda_is_view_or_noop(next) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            const ggml_op nop = next->op;
            if (nop != GGML_OP_MUL && nop != GGML_OP_ADD && nop != GGML_OP_SCALE &&
                    nop != GGML_OP_ROPE && nop != GGML_OP_CPY && nop != GGML_OP_SET_ROWS) {
                break;
            }
            if (k3_sg_node_touches_tensor(next, target)) {
                return true;
            }
            ++compute_seen;
        }
    } else if (op == GGML_OP_GATED_DELTA_NET) {
        // Cover GDN_CACHE + optional GDP_POST_NORM (up to 31 nodes of views/CPY/CONT/UNARY/MUL/RMS_NORM).
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 31; ++j) {
            const ggml_tensor * next = cgraph->nodes[j];
            if (next == nullptr || ggml_cuda_is_view_or_noop(next) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            const ggml_op nop = next->op;
            if (nop != GGML_OP_CPY && nop != GGML_OP_CONT && nop != GGML_OP_UNARY &&
                    nop != GGML_OP_MUL && nop != GGML_OP_RMS_NORM) {
                break;
            }
            if (k3_sg_node_touches_tensor(next, target)) {
                return true;
            }
        }
    }
    return false;
}

static void k3_sg_ov_join(ggml_backend_cuda_context * cuda_ctx, k3_sg_ar_overlap_state * ov) {
    if (ov == nullptr || !ov->pending) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    const int saved_stream_no = cuda_ctx->curr_stream_no;
    cuda_ctx->curr_stream_no = 0;
    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ov->ev_join, 0));
    cuda_ctx->curr_stream_no = saved_stream_no;
    ov->pending = false;
    ov->target  = nullptr;
}

static bool k3_tensor_used_after(const ggml_cgraph * cg, int start_idx, const ggml_tensor * target);

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key, k3_sg_ar_overlap_state * k3_ov = nullptr) {
    // Deferred GET_ROWS folding crosses node boundaries on one stream; disable it
    // whenever concurrent stream events are in play.
    bool allow_defer = true;
    bool graph_evaluated_or_captured = false;
    bool use_cuda_graph_now = use_cuda_graph;
    const int op_prof_level = (!use_cuda_graph && ggml_cuda_op_profile_dev_match(cuda_ctx->device)) ? ggml_cuda_op_profile_level() : 0;
    struct op_prof_rec {
        cudaEvent_t ev_s;
        cudaEvent_t ev_e;
        std::string key;
    };
    static std::vector<cudaEvent_t> op_prof_pool[GGML_CUDA_MAX_DEVICES];
    std::vector<op_prof_rec> op_prof_recs;
    size_t op_prof_ev_cursor = 0;
    auto op_prof_get_event = [&]() -> cudaEvent_t {
        const int dev = cuda_ctx->device;
        GGML_ASSERT(dev >= 0 && dev < GGML_CUDA_MAX_DEVICES);
        auto & pool = op_prof_pool[dev];
        if (op_prof_ev_cursor >= pool.size()) {
            ggml_cuda_set_device(dev);
            cudaEvent_t ev = nullptr;
            CUDA_CHECK(cudaEventCreate(&ev));
            pool.push_back(ev);
        }
        return pool[op_prof_ev_cursor++];
    };
    auto op_prof_key = [](const ggml_tensor * n) -> std::string {
        const ggml_tensor * s0 = n->src[0];
        const ggml_tensor * s1 = n->src[1];
        char buf[256];
        const char * op_s = ggml_op_name(n->op);
        const char * t0 = s0 ? ggml_type_name(s0->type) : "-";
        const char * t1 = (s1 && s1->type != GGML_TYPE_F32) ? ggml_type_name(s1->type) : "";
        if (s0 && s1) {
            if (t1[0] != '\0') {
                snprintf(buf, sizeof(buf), "%s | %s/%s | [%lld,%lld,%lld] x [%lld,%lld]",
                         op_s, t0, t1,
                         (long long) s0->ne[0], (long long) s0->ne[1], (long long) s0->ne[2],
                         (long long) s1->ne[1], (long long) s1->ne[2]);
            } else {
                snprintf(buf, sizeof(buf), "%s | %s | [%lld,%lld,%lld] x [%lld,%lld]",
                         op_s, t0,
                         (long long) s0->ne[0], (long long) s0->ne[1], (long long) s0->ne[2],
                         (long long) s1->ne[1], (long long) s1->ne[2]);
            }
        } else if (s0) {
            snprintf(buf, sizeof(buf), "%s | %s | [%lld,%lld,%lld]",
                     op_s, t0,
                     (long long) s0->ne[0], (long long) s0->ne[1], (long long) s0->ne[2]);
        } else {
            snprintf(buf, sizeof(buf), "%s | - | [%lld,%lld,%lld]",
                     op_s,
                     (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2]);
        }
        return std::string(buf);
    };
    auto op_prof_fused_key = [](const ggml_cgraph * cg, int start_i, int skip) -> std::string {
        const ggml_tensor * first = cg->nodes[start_i];
        const ggml_tensor * last  = cg->nodes[start_i + skip];
        bool has_rms = false, has_rope = false, has_ssm_conv = false, has_gdn = false;
        bool has_hc_post = false, has_cont = false, has_silu = false, has_argsort = false;
        bool has_add = false;
        int  n_rms   = 0;
        for (int k = start_i; k <= start_i + skip; ++k) {
            const ggml_tensor * t = cg->nodes[k];
            has_rms      |= (t->op == GGML_OP_RMS_NORM);
            n_rms        += (t->op == GGML_OP_RMS_NORM);
            has_add      |= (t->op == GGML_OP_ADD);
            has_rope     |= (t->op == GGML_OP_ROPE);
            has_ssm_conv |= (t->op == GGML_OP_SSM_CONV);
            has_gdn      |= (t->op == GGML_OP_GATED_DELTA_NET);
            has_hc_post  |= (t->op == GGML_OP_DSV4_HC_POST);
            has_cont     |= (t->op == GGML_OP_CONT);
            has_silu     |= (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU);
            has_argsort  |= (t->op == GGML_OP_ARGSORT);
        }
        const char * tag = "FUSED_OTHER";
        bool has_pad = false;
        for (int k = start_i; k <= start_i + skip; ++k) {
            has_pad |= (cg->nodes[k]->op == GGML_OP_PAD);
        }
        if (first->op == GGML_OP_MUL_MAT && last->op == GGML_OP_ADD &&
                first->src[0] &&
                ((first->src[0]->ne[0] == 3 && first->src[0]->ne[1] == 3) ||
                 (first->src[0]->ne[0] == 1 && first->src[0]->ne[1] == 3))) {
            tag = "FUSED_NEMOCHONK_HC_WRITE";
        } else if (first->op == GGML_OP_MUL_MAT && last->op == GGML_OP_MUL && has_rms && has_add &&
                first->src[0] &&
                ((first->src[0]->ne[0] == 3 && first->src[0]->ne[1] == 3) ||
                 (first->src[0]->ne[0] == 1 && first->src[0]->ne[1] == 3))) {
            tag = (n_rms >= 2) ? "FUSED_NEMOCHONK_HC_WRITE_READ_DUAL" : "FUSED_NEMOCHONK_HC_WRITE_READ";
        } else if (first->op == GGML_OP_MUL_MAT && last->op == GGML_OP_MUL && has_rms) {
            tag = (skip >= 5 || n_rms >= 2) ? "FUSED_NEMOCHONK_HC_READ_DUAL" : "FUSED_NEMOCHONK_HC_READ";
        } else if (first->op == GGML_OP_RMS_NORM && last->op == GGML_OP_CONCAT && has_pad && skip >= 10) {
            tag = "FUSED_NEMOCHONK_GDP_PREP_R3";
        } else if (first->op == GGML_OP_RMS_NORM && last->op == GGML_OP_CONCAT && skip == 4 && n_rms == 2) {
            tag = "FUSED_DUAL_NORM_CONCAT";
        } else if ((first->op == GGML_OP_CONT ||
                    (first->op == GGML_OP_UNARY && ggml_get_unary_op(first) == GGML_UNARY_OP_SILU)) &&
                   last->op == GGML_OP_MUL && has_rms && has_silu) {
            tag = has_cont ? "FUSED_NEMOCHONK_GDP_POST_CONT" : "FUSED_NEMOCHONK_GDP_POST";
        } else if (first->op == GGML_OP_MUL_MAT_ID && skip == 5 && last->op == GGML_OP_ADD) {
            tag = "FUSED_MMID_GLU_SHARED";
        } else if (last->op == GGML_OP_GLU) {
            tag = (first->op == GGML_OP_MUL_MAT_ID) ? "FUSED_MMID_GLU" : "FUSED_MM_GLU";
        } else if (first->op == GGML_OP_MUL_MAT_ID && skip >= 2 && last->op == GGML_OP_ADD &&
                   cg->nodes[start_i + 1]->op == GGML_OP_MUL) {
            tag = "FUSED_PMX4_WRED";
        } else if ((first->op == GGML_OP_MUL_MAT || first->op == GGML_OP_MUL_MAT_ID) &&
                   (last->op == GGML_OP_ADD || last->op == GGML_OP_ADD_ID)) {
            tag = (first->op == GGML_OP_MUL_MAT_ID) ? "FUSED_MMID_ADD" : "FUSED_MM_ADD";
        } else if (has_ssm_conv && has_gdn && last->op == GGML_OP_MUL) {
            tag = "FUSED_GDN_MEGA_R3";
        } else if (first->op == GGML_OP_CONCAT && has_ssm_conv) {
            tag = "FUSED_SSM_CONV_STATE";
        } else if (first->op == GGML_OP_CONCAT && last->op == GGML_OP_CONCAT) {
            tag = "FUSED_CONCAT3";
        } else if (first->op == GGML_OP_GET_ROWS && has_ssm_conv) {
            tag = "FUSED_SSM_CONV_HIST";
        } else if (first->op == GGML_OP_RMS_NORM && last->op == GGML_OP_MUL_MAT) {
            tag = "FUSED_NORM768_LATENT_UP";
        } else if (first->op == GGML_OP_MUL_MAT && has_argsort) {
            tag = "FUSED_ROUTER_LATENT_TOPK";
        } else if (first->op == GGML_OP_RMS_NORM && has_gdn) {
            tag = "FUSED_GDN_PROLOGUE";
        } else if (first->op == GGML_OP_GATED_DELTA_NET) {
            tag = (last->op == GGML_OP_MUL) ? "FUSED_GDN_CACHE_POST" : "FUSED_GDN_CACHE";
        } else if (first->op == GGML_OP_SSM_SCAN) {
            tag = "FUSED_SSM_SCAN_CACHE";
        } else if (has_hc_post) {
            tag = "FUSED_DSV4_HC_POST";
        } else if (first->op == GGML_OP_MUL && last->op == GGML_OP_SCALE) {
            tag = "FUSED_HC_WEIGHTS";
        } else if (first->op == GGML_OP_MUL && last->op == GGML_OP_ADD) {
            tag = (skip >= 1 && cg->nodes[start_i + 1]->op == GGML_OP_SIN) ? "FUSED_SNAKE" : "FUSED_MOE_WEIGHTED_RED";
        } else if (first->op == GGML_OP_RMS_NORM && has_rope) {
            tag = "FUSED_RMS_NORM_ROPE";
        } else if (first->op == GGML_OP_ROPE) {
            tag = "FUSED_ROPE";
        } else if (first->op == GGML_OP_NORM) {
            tag = "FUSED_NORM";
        } else if (first->op == GGML_OP_ADD && skip == 2 && cg->nodes[start_i + 1]->op == GGML_OP_RMS_NORM && last->op == GGML_OP_MUL) {
            tag = "FUSED_ADD_RMS_NORM_MUL";
        } else if (first->op == GGML_OP_RMS_NORM && last->op == GGML_OP_ADD) {
            tag = "FUSED_RMS_NORM_MUL_ADD";
        } else if (first->op == GGML_OP_RMS_NORM && last->op == GGML_OP_MUL) {
            tag = "FUSED_RMS_NORM_MUL";
        } else if (first->op == GGML_OP_RMS_NORM && last->op == GGML_OP_SCALE) {
            tag = "FUSED_RMS_NORM_SCALE";
        } else if (first->op == GGML_OP_SSM_CONV) {
            tag = "FUSED_SSM_CONV_SILU";
        } else if (first->op == GGML_OP_UNARY && last->op == GGML_OP_MUL) {
            tag = "FUSED_UNARY_MUL";
        } else if (first->op == GGML_OP_UNARY && last->op == GGML_OP_SQR) {
            tag = "FUSED_RELU_SQR";
        } else if (first->op == GGML_OP_SCALE && last->op == GGML_OP_SQR) {
            tag = "FUSED_SOFTCAP_RELU_SQR";
        } else if (first->op == GGML_OP_SCALE && last->op == GGML_OP_SCALE) {
            tag = "FUSED_SOFTCAP";
        } else if (first->op == GGML_OP_MUL_MAT_ID && last->op == GGML_OP_SQR) {
            tag = "FUSED_MMID_MXFP4_RELU_SQR";
        } else if (first->op == GGML_OP_MUL_MAT && last->op == GGML_OP_SQR) {
            tag = (first->src[0] && first->src[0]->type == GGML_TYPE_Q4_0) ? "FUSED_MM_Q4_RELU_SQR" : "FUSED_MM_Q5_RELU_SQR";
        } else if (first->op == GGML_OP_MUL_MAT && last->op == GGML_OP_CONCAT) {
            tag = "FUSED_MM_Q5_CONCAT";
        } else if (has_argsort && (first->op == GGML_OP_UNARY || first->op == GGML_OP_SOFT_MAX || first->op == GGML_OP_ARGSORT)) {
            tag = "FUSED_TOPK_MOE";
        } else if (first->op == GGML_OP_MUL_MAT && last->op == GGML_OP_MUL_MAT && skip >= 1) {
            int n_mm = 0;
            bool all_mm_or_view = true;
            for (int k = start_i; k <= start_i + skip; ++k) {
                const ggml_op op = cg->nodes[k]->op;
                if (op == GGML_OP_MUL_MAT) {
                    n_mm++;
                } else if (op != GGML_OP_VIEW && op != GGML_OP_RESHAPE && op != GGML_OP_PERMUTE &&
                           op != GGML_OP_TRANSPOSE && op != GGML_OP_NONE) {
                    all_mm_or_view = false;
                    break;
                }
            }
            if (all_mm_or_view && n_mm >= 2) {
                tag = (n_mm == 2 && first->src[0] && first->src[0]->type == GGML_TYPE_Q8_0)
                    ? "FUSED_DUAL_MM_Q8_0"
                    : "FUSED_MULTI_MM";
            }
        }
        if (strcmp(tag, "FUSED_OTHER") == 0 && first->op == GGML_OP_ADD && last->op == GGML_OP_MUL && n_rms >= 1) {
            static const ggml_op hc_add_wr_ops[10] = {
                GGML_OP_ADD,
                GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD,
                GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
                GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,
            };
            int n_seq = 0;
            bool seq_ok = true;
            const ggml_tensor * mm0 = nullptr;
            const ggml_tensor * mm1 = nullptr;
            const ggml_tensor * add_wr = nullptr;
            for (int k = start_i; k <= start_i + skip; ++k) {
                const ggml_tensor * t = cg->nodes[k];
                if (ggml_cuda_is_view_or_noop(t)) {
                    continue;
                }
                if (n_seq >= 10 || t->op != hc_add_wr_ops[n_seq]) {
                    seq_ok = false;
                    break;
                }
                if (n_seq == 1) {
                    mm0 = t;
                } else if (n_seq == 2) {
                    mm1 = t;
                } else if (n_seq == 3) {
                    add_wr = t;
                }
                ++n_seq;
            }
            auto is_mm_shape = [](const ggml_tensor * mm, int64_t ne0, int64_t ne1) -> bool {
                return mm && mm->src[0] && mm->src[0]->ne[0] == ne0 && mm->src[0]->ne[1] == ne1;
            };
            const bool hc_pair = (is_mm_shape(mm0, 3, 3) && is_mm_shape(mm1, 1, 3)) ||
                                 (is_mm_shape(mm0, 1, 3) && is_mm_shape(mm1, 3, 3));
            const bool wr_src_ok = add_wr &&
                                   ((add_wr->src[0] == mm0 && add_wr->src[1] == mm1) ||
                                    (add_wr->src[0] == mm1 && add_wr->src[1] == mm0));
            if (seq_ok && (n_seq == 7 || n_seq == 10) && hc_pair && wr_src_ok) {
                tag = (n_seq == 10) ? "FUSED_ADD_HC_WRITE_READ_DUAL" : "FUSED_ADD_HC_WRITE_READ";
            }
        }
        const ggml_tensor * s0 = first->src[0];
        const char * t0 = s0 ? ggml_type_name(s0->type) : "-";
        char buf[256];
        if (strcmp(tag, "FUSED_OTHER") == 0) {
            snprintf(buf, sizeof(buf), "%s | %s..%s (n=%d) | [%lld,%lld,%lld]",
                     tag, ggml_op_name(first->op), ggml_op_name(last->op), skip + 1,
                     (long long) last->ne[0], (long long) last->ne[1], (long long) last->ne[2]);
        } else {
            snprintf(buf, sizeof(buf), "%s | %s | [%lld,%lld,%lld]",
                     tag, t0,
                     (long long) last->ne[0], (long long) last->ne[1], (long long) last->ne[2]);
        }
        return std::string(buf);
    };

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    allow_defer = stream_ctx.concurrent_events.empty();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size(cuda_ctx->device);
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;
            cuda_ctx->q8_cache_clear();

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph_now || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;
            if (!cuda_ctx->window_active) {
                cuda_ctx->fn_ar_wred_clear();
            }

            ggml_cuda_cold_prefetch_start(*cuda_ctx);

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph_now && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active &&
                        !ggml_cuda_internal_async_open(*cuda_ctx) && !cuda_ctx->cold_pf.started &&
                        cuda_ctx->gdn_rep_gather_n == 0 && (k3_ov == nullptr || !k3_ov->pending)) {
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    cuda_ctx->sync_kv_valid_hint_async(cuda_ctx->stream());
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        cuda_ctx->q8_cache_clear();
                        ggml_cuda_fn_act_clear(*cuda_ctx);
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    if (k3_ov != nullptr && k3_ov->pending && stream_ctx.concurrent_events.find(prev_node) != stream_ctx.concurrent_events.end()) {
                        k3_sg_ov_join(cuda_ctx, k3_ov);
                    }
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                if (k3_ov != nullptr && k3_ov->pending && k3_sg_wait_needed_at(cuda_ctx, cgraph, i, k3_ov->target)) {
                    if (cuda_ctx->q8_cache_valid) {
                        cuda_ctx->q8_cache_clear();
                    }
                    ggml_cuda_fn_act_clear(*cuda_ctx);
                    k3_sg_ov_join(cuda_ctx, k3_ov);
                }

                if (cuda_ctx->q8_cache_valid && ggml_cuda_internal_async_open(*cuda_ctx) && ggml_cuda_internal_async_reads(*cuda_ctx, node)) {
                    cuda_ctx->q8_cache_clear();
                }
                if (op_prof_level > 0 && ggml_cuda_internal_async_reads(*cuda_ctx, node)) {
                    cudaEvent_t join_ev_s = op_prof_get_event();
                    cudaEvent_t join_ev_e = op_prof_get_event();
                    CUDA_CHECK(cudaEventRecord(join_ev_s, cuda_ctx->stream()));
                    ggml_cuda_internal_async_join(*cuda_ctx, node);
                    CUDA_CHECK(cudaEventRecord(join_ev_e, cuda_ctx->stream()));
                    op_prof_recs.push_back({ join_ev_s, join_ev_e, "ASYNC_AR_JOIN" });
                } else {
                    ggml_cuda_internal_async_join(*cuda_ctx, node);
                }

                cudaEvent_t prof_ev_s = nullptr;
                cudaEvent_t prof_ev_e = nullptr;
                if (op_prof_level > 0) {
                    prof_ev_s = op_prof_get_event();
                    prof_ev_e = op_prof_get_event();
                    CUDA_CHECK(cudaEventRecord(prof_ev_s, cuda_ctx->stream()));
                }

                if (cuda_ctx->gdn_rep_gather_n > 0 && node->op == GGML_OP_GATED_DELTA_NET) {
                    ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
                }

                // expert cache: the ids of a hot/cold MoE layer become the positions of its experts
                if (node->op == GGML_OP_MUL_MAT_ID) {
                    ggml_cuda_moe_host_register(*cuda_ctx, cgraph, i);
                    ggml_cuda_expert_cache_remap(*cuda_ctx, node);
                }

                // cold experts of a hot/cold MoE layer on the host: rings the doorbell before the triple's first node
                const bool moe_host = ggml_cuda_moe_host_begin(*cuda_ctx, cgraph, i);

                ggml_cuda_a16_cache_take_produced(*cuda_ctx);
                ggml_cuda_fn_act_clear_just_produced(*cuda_ctx);

                int nodes_to_skip = moe_host ? ggml_cuda_fn_moe(cuda_ctx, cgraph, i) : ggml_cuda_fn_moe_hot(cuda_ctx, cgraph, i);
                if (nodes_to_skip == 0 && !ggml_cuda_fusion_disabled()) {
                    if (moe_host && node->op == GGML_OP_MUL_MAT_ID) {
                        int j1 = i + 1;
                        while (j1 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j1])) {
                            ++j1;
                        }
                        int j2 = j1 + 1;
                        while (j2 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j2])) {
                            ++j2;
                        }
                        bool matched_gug = false;
                        if (j2 < cgraph->n_nodes &&
                                cgraph->nodes[j1]->op == GGML_OP_MUL_MAT_ID &&
                                cgraph->nodes[j2]->op == GGML_OP_GLU) {
                            ggml_tensor * n0  = cgraph->nodes[i];
                            ggml_tensor * n1  = cgraph->nodes[j1];
                            ggml_tensor * glu = cgraph->nodes[j2];
                            ggml_tensor * gate_n = (glu->src[0] == n0 && glu->src[1] == n1) ? n0 :
                                                   (glu->src[0] == n1 && glu->src[1] == n0) ? n1 : nullptr;
                            ggml_tensor * up_n   = (gate_n == n0) ? n1 : (gate_n == n1) ? n0 : nullptr;
                            bool view_ok = true;
                            for (int jv = i + 1; jv < j2 && view_ok; ++jv) {
                                if (jv == j1) {
                                    continue;
                                }
                                ggml_tensor * vn = cgraph->nodes[jv];
                                if ((vn->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                        k3_tensor_used_after(cgraph, j2 + 1, vn)) {
                                    view_ok = false;
                                }
                            }
                            if (view_ok && gate_n != nullptr && up_n != nullptr &&
                                    (n0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                    (n1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                    !k3_tensor_used_after(cgraph, j2 + 1, n0) &&
                                    !k3_tensor_used_after(cgraph, j2 + 1, n1) &&
                                    !ggml_cuda_tensors_overlap(glu, gate_n->src[0]) &&
                                    !ggml_cuda_tensors_overlap(glu, up_n->src[0]) &&
                                    !ggml_cuda_tensors_overlap(glu, gate_n->src[1]) &&
                                    !ggml_cuda_tensors_overlap(glu, gate_n->src[2]) &&
                                    ggml_cuda_mmid_iq_gate_up_glu_supported(gate_n, up_n, glu)) {
                                ggml_tensor * pad_n = nullptr;
                                int j3 = j2 + 1;
                                while (j3 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j3])) {
                                    ++j3;
                                }
                                if (j3 < cgraph->n_nodes &&
                                        cgraph->nodes[j3]->op == GGML_OP_PAD &&
                                        ggml_get_op_params_i32(cgraph->nodes[j3], 9) == 0x33383445 &&
                                        cgraph->nodes[j3]->src[0] == glu &&
                                        (glu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                        !k3_tensor_used_after(cgraph, j3 + 1, glu)) {
                                    bool pad_view_ok = true;
                                    for (int jv = j2 + 1; jv < j3 && pad_view_ok; ++jv) {
                                        ggml_tensor * vn = cgraph->nodes[jv];
                                        if ((vn->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                                k3_tensor_used_after(cgraph, j3 + 1, vn)) {
                                            pad_view_ok = false;
                                        }
                                    }
                                    ggml_tensor * cand_pad = cgraph->nodes[j3];
                                    if (pad_view_ok &&
                                            !ggml_cuda_tensors_overlap(cand_pad, gate_n->src[0]) &&
                                            !ggml_cuda_tensors_overlap(cand_pad, up_n->src[0]) &&
                                            !ggml_cuda_tensors_overlap(cand_pad, gate_n->src[1]) &&
                                            !ggml_cuda_tensors_overlap(cand_pad, gate_n->src[2]) &&
                                            ggml_cuda_mmid_iq_gate_up_glu_supported(gate_n, up_n, glu, cand_pad)) {
                                        pad_n = cand_pad;
                                    }
                                }
                                ggml_cuda_mmid_iq_gate_up_glu(*cuda_ctx, gate_n, up_n, glu, pad_n);
                                nodes_to_skip = (pad_n != nullptr ? j3 : j2) - i;
                                matched_gug = true;
                                static bool logged_gug = false;
                                if (!logged_gug) {
                                    logged_gug = true;
                                    fprintf(stderr, "[FUSED_MMID_IQ_GLU] matched j1=%d j2=%d pad=%d type=%s shape=[%lld,%lld,%lld] T=%lld used=%lld glu=%d\n",
                                            j1 - i, j2 - i, pad_n != nullptr ? (j3 - i) : 0, ggml_type_name(gate_n->src[0]->type),
                                            (long long) gate_n->src[0]->ne[0], (long long) gate_n->src[0]->ne[1],
                                            (long long) gate_n->src[0]->ne[2], (long long) gate_n->src[1]->ne[2],
                                            (long long) gate_n->src[2]->ne[0], (int) ggml_get_glu_op(glu));
                                }
                            }
                        }
                        if (!matched_gug && op_prof_level > 0) {
                            static int miss_gug_n = 0;
                            if (miss_gug_n++ < 4) {
                                fprintf(stderr, "[FUSED_MMID_IQ_GLU_MISS] i=%d j1=%d(%s) j2=%d(%s) n0=%s/%s T=%lld used=%lld ops=[",
                                        i, j1 - i, j1 < cgraph->n_nodes ? ggml_op_name(cgraph->nodes[j1]->op) : "END",
                                        j2 - i, j2 < cgraph->n_nodes ? ggml_op_name(cgraph->nodes[j2]->op) : "END",
                                        node->name, ggml_type_name(node->src[0]->type),
                                        (long long) node->src[1]->ne[2], (long long) node->src[2]->ne[0]);
                                for (int q = i; q < std::min(cgraph->n_nodes, i + 7); ++q) {
                                    fprintf(stderr, "%s%s", q > i ? "," : "", ggml_op_name(cgraph->nodes[q]->op));
                                }
                                fprintf(stderr, "] sup=%d\n",
                                        (j2 < cgraph->n_nodes && cgraph->nodes[j1]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j2]->op == GGML_OP_GLU)
                                            ? (int) ggml_cuda_mmid_iq_gate_up_glu_supported(cgraph->nodes[j2]->src[0], cgraph->nodes[j2]->src[1], cgraph->nodes[j2])
                                            : -1);
                            }
                        }
                    } else if (!moe_host) {
                        nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i, allow_defer);
                    }
                }
                if (nodes_to_skip == 0 && !moe_host && !is_concurrent_event_active && !ggml_cuda_fusion_disabled() &&
                        node->op == GGML_OP_MUL_MAT) {
                    nodes_to_skip = ggml_cuda_try_cublas_f16_group(*cuda_ctx, cgraph, i);
                }

                if (nodes_to_skip == GGML_CUDA_FUSE_DEFERRED) {
                    continue;
                }

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    if (op_prof_level > 0) {
                        CUDA_CHECK(cudaEventRecord(prof_ev_e, cuda_ctx->stream()));
                        op_prof_recs.push_back({ prof_ev_s, prof_ev_e, op_prof_fused_key(cgraph, i, nodes_to_skip) });
                    }
                    static const bool verify_gdp = getenv("GGML_CUDA_VERIFY_GDP_PREP_R3") != nullptr &&
                                                   atoi(getenv("GGML_CUDA_VERIFY_GDP_PREP_R3")) != 0;
                    if (verify_gdp && cuda_ctx->device == 0 &&
                            node->op == GGML_OP_RMS_NORM && nodes_to_skip >= 10 &&
                            cgraph->nodes[i + nodes_to_skip]->op == GGML_OP_CONCAT) {
                        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(cuda_ctx->stream(), &cap_status) == cudaSuccess &&
                                cap_status == cudaStreamCaptureStatusNone) {
                            static int checked_small = 0;
                            static int checked_large = 0;
                            const int64_t t_tok = node->ne[3];
                            const bool want = (t_tok <= 4 && checked_small < 2) || (t_tok >= 512 && checked_large < 2);
                            if (want) {
                                ggml_tensor * q_pad = nullptr;
                                ggml_tensor * k_sc  = nullptr;
                                ggml_tensor * v_c2  = nullptr;
                                ggml_tensor * g_pad = nullptr;
                                ggml_tensor * b_c2  = cgraph->nodes[i + nodes_to_skip];
                                int n_pad = 0, n_sc = 0, n_cat = 0;
                                for (int j = i; j <= i + nodes_to_skip; ++j) {
                                    ggml_tensor * tn = cgraph->nodes[j];
                                    if (tn->op == GGML_OP_PAD) {
                                        ++n_pad;
                                        if (n_pad == 1) q_pad = tn;
                                        else if (n_pad == 2) g_pad = tn;
                                    } else if (tn->op == GGML_OP_SCALE) {
                                        ++n_sc;
                                        if (n_sc == 2) k_sc = tn;
                                    } else if (tn->op == GGML_OP_CONCAT) {
                                        ++n_cat;
                                        if (n_cat == 4) v_c2 = tn;
                                    }
                                }
                                if (q_pad && k_sc && v_c2 && g_pad && b_c2) {
                                    ggml_tensor * outs[5] = { q_pad, k_sc, v_c2, g_pad, b_c2 };
                                    const char * names[5] = { "q_pad", "k_sc", "v_c2", "g_pad", "b_c2" };
                                    std::vector<float> fused[5], ref[5];
                                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                                    for (int o = 0; o < 5; ++o) {
                                        const size_t ne = (size_t) ggml_nelements(outs[o]);
                                        fused[o].resize(ne);
                                        CUDA_CHECK(cudaMemcpy(fused[o].data(), outs[o]->data, ne * sizeof(float), cudaMemcpyDeviceToHost));
                                    }
                                    for (int j = i; j <= i + nodes_to_skip; ++j) {
                                        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                                            GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[j]));
                                        }
                                    }
                                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                                    for (int o = 0; o < 5; ++o) {
                                        const size_t ne = (size_t) ggml_nelements(outs[o]);
                                        ref[o].resize(ne);
                                        CUDA_CHECK(cudaMemcpy(ref[o].data(), outs[o]->data, ne * sizeof(float), cudaMemcpyDeviceToHost));
                                    }
                                    double max_abs[5] = {};
                                    size_t n_gt[5] = {};
                                    size_t n_nan[5] = {};
                                    size_t first_idx[5] = {};
                                    float first_f[5] = {}, first_r[5] = {};
                                    for (int o = 0; o < 5; ++o) {
                                        for (size_t idx = 0; idx < fused[o].size(); ++idx) {
                                            const float a = fused[o][idx];
                                            const float b = ref[o][idx];
                                            if (!std::isfinite(a) || !std::isfinite(b)) {
                                                if (n_nan[o] == 0) { first_idx[o] = idx; first_f[o] = a; first_r[o] = b; }
                                                ++n_nan[o];
                                                continue;
                                            }
                                            const double d = std::fabs((double) a - (double) b);
                                            if (d > max_abs[o]) max_abs[o] = d;
                                            if (d > 1e-5) {
                                                if (n_gt[o] == 0 && n_nan[o] == 0) { first_idx[o] = idx; first_f[o] = a; first_r[o] = b; }
                                                ++n_gt[o];
                                            }
                                        }
                                    }
                                    fprintf(stderr,
                                            "[GDP_VERIFY] dev=%d t=%lld q_max=%.3e(gt=%zu,nan=%zu) k_max=%.3e(gt=%zu,nan=%zu) v_max=%.3e(gt=%zu,nan=%zu) g_max=%.3e(gt=%zu,nan=%zu) b_max=%.3e(gt=%zu,nan=%zu)\n",
                                            cuda_ctx->device, (long long) t_tok,
                                            max_abs[0], n_gt[0], n_nan[0],
                                            max_abs[1], n_gt[1], n_nan[1],
                                            max_abs[2], n_gt[2], n_nan[2],
                                            max_abs[3], n_gt[3], n_nan[3],
                                            max_abs[4], n_gt[4], n_nan[4]);
                                    for (int o = 0; o < 5; ++o) {
                                        if (n_gt[o] > 0 || n_nan[o] > 0) {
                                            fprintf(stderr, "  [GDP_VERIFY_DETAIL] %s first_idx=%zu fused=%.9g ref=%.9g (n=%zu)\n",
                                                    names[o], first_idx[o], first_f[o], first_r[o], fused[o].size());
                                        }
                                    }
                                    if (t_tok <= 4) ++checked_small;
                                    else if (t_tok >= 512) ++checked_large;
                                }
                            }
                        }
                    }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    if (ggml_cuda_check_finite_limit() > 0 && !ggml_cuda_capturing && !cuda_ctx->window_active) {
                        if (ggml_cuda_check_finite_snap()) {
                            ggml_cuda_check_finite_snap_node(*cuda_ctx, cgraph->nodes[i + nodes_to_skip], i + nodes_to_skip);
                        } else if (!ggml_cuda_check_finite_at_end()) {
                            ggml_cuda_check_finite_node(*cuda_ctx, cgraph->nodes[i + nodes_to_skip], cgraph->n_nodes, i + nodes_to_skip);
                        }
                    }
                    const bool a16_produced = ggml_cuda_a16_cache_take_produced(*cuda_ctx);
                    for (int j = i; j <= i + nodes_to_skip; ++j) {
                        ggml_cuda_invalidate_caches_for_node(cuda_ctx, cgraph->nodes[j], /*skip_a16 =*/ a16_produced);
                    }
                    ggml_cuda_fn_act_clear_just_produced(*cuda_ctx);
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                const int64_t t_node = ggml_cuda_node_timing() && !ggml_cuda_capturing && !cuda_ctx->window_active ? ggml_time_us() : 0;
                bool ok = false;
                if (node->op == GGML_OP_LIGHTNING_INDEXER) {
                    static const bool topk_kv_clamp = getenv("GGML_CUDA_TOPK_SM60_KV_CLAMP") == nullptr ||
                                                      atoi(getenv("GGML_CUDA_TOPK_SM60_KV_CLAMP")) != 0;
                    int32_t skip_le = 0;
                    if (topk_kv_clamp && i + 1 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_TOP_K &&
                            cgraph->nodes[i + 1]->src[0] == node &&
                            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            !k3_tensor_used_after(cgraph, i + 2, node) &&
                            cgraph->nodes[i + 1]->ne[0] >= 1 &&
                            cgraph->nodes[i + 1]->ne[0] <= 2048 &&
                            node->ne[0] > cgraph->nodes[i + 1]->ne[0]) {
                        skip_le = (int32_t) cgraph->nodes[i + 1]->ne[0];
                    }
                    ggml_cuda_lightning_indexer(*cuda_ctx, node, skip_le);
                    ok = true;
                } else {
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                }
                ggml_cuda_mem_checkpoint(cuda_ctx->device, ggml_op_name(node->op), node->name);
                if (t_node != 0) {
                    // a fault of this node (or of the fused ones since the last wait) is named here, not at a later sync of the caller
                    const cudaError_t err_node = cudaStreamSynchronize(cuda_ctx->stream());
                    if (err_node != cudaSuccess) {
                        GGML_LOG_ERROR("%s: dev%d: node %s (%s) of a graph of %d nodes: %s\n", __func__, cuda_ctx->device, node->name,
                                ggml_op_name(node->op), cgraph->n_nodes, cudaGetErrorString(err_node));
                        {
                            // the shapes of the faulting node and its inputs: the fault is data- or shape-dependent
                            const auto desc = [](const ggml_tensor * t) {
                                char b[256];
                                snprintf(b, sizeof(b), "%s %s ne[%lld,%lld,%lld,%lld] nb[%zu,%zu,%zu,%zu] data %p", t->name, ggml_type_name(t->type),
                                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                                        t->nb[0], t->nb[1], t->nb[2], t->nb[3], t->data);
                                return std::string(b);
                            };
                            GGML_LOG_ERROR("  dst %s\n", desc(node).c_str());
                            for (int j = 0; j < GGML_MAX_SRC; j++) {
                                if (node->src[j] != nullptr) {
                                    GGML_LOG_ERROR("  src[%d] %s\n", j, desc(node->src[j]).c_str());
                                }
                            }
                        }
                    }
                    CUDA_CHECK(err_node);
                    ggml_cuda_node_time_add(cuda_ctx->device, node, (double) (ggml_time_us() - t_node));
                }
                if (op_prof_level > 0) {
                    CUDA_CHECK(cudaEventRecord(prof_ev_e, cuda_ctx->stream()));
                    op_prof_recs.push_back({ prof_ev_s, prof_ev_e, op_prof_key(node) });
                }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                if (moe_host) {
                    ggml_cuda_moe_host_end(*cuda_ctx, node);
                }
                if (ggml_cuda_check_finite_limit() > 0 && !ggml_cuda_capturing && !cuda_ctx->window_active) {
                    if (ggml_cuda_check_finite_snap()) {
                        ggml_cuda_check_finite_snap_node(*cuda_ctx, node, i);
                    } else if (!ggml_cuda_check_finite_at_end()) {
                        ggml_cuda_check_finite_node(*cuda_ctx, node, cgraph->n_nodes, i);
                    }
                }

                ggml_cuda_invalidate_caches_for_node(cuda_ctx, node);

                if (!is_concurrent_event_active) {
                    if (k3_ov != nullptr && k3_ov->pending && stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
                        k3_sg_ov_join(cuda_ctx, k3_ov);
                    }
                    try_launch_concurrent_event(node);
                }
            }

            ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
            k3_sg_ov_join(cuda_ctx, k3_ov);
            ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
            if (cuda_ctx->q8_cache_valid && ggml_cuda_internal_async_open(*cuda_ctx)) {
                cuda_ctx->q8_cache_clear();
            }
            if (op_prof_level > 0 && ggml_cuda_internal_async_open(*cuda_ctx)) {
                cudaEvent_t join_ev_s = op_prof_get_event();
                cudaEvent_t join_ev_e = op_prof_get_event();
                CUDA_CHECK(cudaEventRecord(join_ev_s, cuda_ctx->stream()));
                ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
                CUDA_CHECK(cudaEventRecord(join_ev_e, cuda_ctx->stream()));
                op_prof_recs.push_back({ join_ev_s, join_ev_e, "ASYNC_AR_JOIN" });
            } else {
                ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
            }
            if (op_prof_level > 0 && !op_prof_recs.empty()) {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                std::map<std::string, std::pair<float, int>> buckets;
                float total_ms = 0.0f;
                for (const auto & r : op_prof_recs) {
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, r.ev_s, r.ev_e));
                    auto & b = buckets[r.key];
                    b.first  += ms;
                    b.second += 1;
                    total_ms += ms;
                }
                if (total_ms >= 1.5f || op_prof_level >= 2) {
                    std::vector<std::pair<std::string, std::pair<float, int>>> sorted(buckets.begin(), buckets.end());
                    std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) {
                        return a.second.first > b.second.first;
                    });
                    fprintf(stderr, "[OP_PROFILE] dev=%d nodes=%d timed=%zu TOTAL_OP_MS=%.3f\n",
                            cuda_ctx->device, cgraph->n_nodes, op_prof_recs.size(), total_ms);
                    const size_t n_show = std::min<size_t>(25, sorted.size());
                    for (size_t k = 0; k < n_show; ++k) {
                        const auto & kv = sorted[k];
                        fprintf(stderr, "  %7.3f ms (%5.1f%%) x%3d  %s\n",
                                kv.second.first, total_ms > 0.0f ? 100.0f * kv.second.first / total_ms : 0.0f,
                                kv.second.second, kv.first.c_str());
                    }
                    fflush(stderr);
                }
                op_prof_recs.clear();
            }
        }

        ggml_cuda_cold_prefetch_finish(*cuda_ctx);

        if (ggml_cuda_check_finite_limit() > 0 && ggml_cuda_check_finite_snap() && !ggml_cuda_capturing && !cuda_ctx->window_active) {
            ggml_cuda_check_finite_snap_scan(*cuda_ctx, cgraph->n_nodes);
        }
        if (ggml_cuda_check_finite_limit() > 0 && ggml_cuda_check_finite_at_end() && !ggml_cuda_check_finite_snap() && !ggml_cuda_capturing && !cuda_ctx->window_active) {
            // the first nodes with a NaN, in graph order (an output the allocator reused by now is not seen)
            const int mode = ggml_cuda_check_finite_end_mode();
            if (mode == 3) {
                static void * probe[GGML_CUDA_MAX_DEVICES] = { nullptr };
                if (probe[cuda_ctx->device] == nullptr) {
                    CUDA_CHECK(cudaMalloc(&probe[cuda_ctx->device], 16));
                }
            } else {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            }
            for (int i = 0; mode == 1 && i < cgraph->n_nodes; i++) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[i])) {
                    ggml_cuda_check_finite_node(*cuda_ctx, cgraph->nodes[i], cgraph->n_nodes, i);
                }
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph_now && cuda_graph_update_required) { // End CUDA graph capture
            // (a whole-graph capture, chunk_size 0, may fail to instantiate at the VRAM margin: its kernels never ran,
            // the graph is evaluated again without a graph; a chunked capture's earlier chunks already ran, so a
            // mid-graph failure still aborts)
            const bool launched = ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks, /*allow_fail =*/ n_chunks == 0);
            if (launched) {
                n_chunks++;
                // drop the chunks left over from a longer graph
                for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                    CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
                }
                graph->instances.resize(n_chunks);
                graph_evaluated_or_captured = true; // CUDA graph has been captured
            } else {
                use_cuda_graph_now = false;       // the next pass of the loop evaluates the nodes directly
                n_chunks = 0;
            }
            ggml_cuda_capturing = false;

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph_now && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        ggml_cuda_expert_cache_wait(*cuda_ctx);
        cuda_ctx->sync_kv_valid_hint_async(cuda_ctx->stream());
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        // GGML_CUDA_GRAPHS_PRE_VOLTA=1 opts Pascal and older back in; the arch gate predates the per-subgraph graph cache
        static const bool graphs_pre_volta = ggml_cuda_env_flag("GGML_CUDA_GRAPHS_PRE_VOLTA");
        if (!graphs_pre_volta && ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// the capture failed (ggml_cuda_capture_failure): nothing of the graph ran. End the capture, forget what the aborted node loop
// left in the context and stop capturing this graph; the caller computes it directly.
static void ggml_cuda_graph_capture_abort(ggml_backend_cuda_context * cuda_ctx, const void * graph_key, const int n_nodes) {
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->curr_stream_no = 0;
    // an invalidated capture returns an error here and is over; a stream that is not capturing (any more) returns one too
    cudaGraph_t partial = nullptr;
    (void) cudaStreamEndCapture(cuda_ctx->stream(), &partial);
    if (partial != nullptr) {
        (void) cudaGraphDestroy(partial);
    }
    (void) cudaGetLastError();
    if (ggml_cuda_capturing) {
        ggml_cuda_capturing = false;
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }
    cuda_ctx->moe_host = {};
    cuda_ctx->mmid_no_mmq         = false;
    cuda_ctx->mmid_skip_from      = -1;
    cuda_ctx->mmid_cold_data      = nullptr;
    cuda_ctx->mmid_n_cold         = 0;
    cuda_ctx->mmid_force_fallback = false;
    cuda_ctx->mmid_cold_stage     = false;
#ifdef USE_CUDA_GRAPH
    // the flag is named after the GPU arch, any reason to leave a graph out of capture sets it
    cuda_ctx->cuda_graph(graph_key)->disable_due_to_gpu_arch = true;
#endif // USE_CUDA_GRAPH
    GGML_UNUSED(graph_key);
    GGML_LOG_WARN("%s: capture of a CUDA graph (%d nodes) failed on device %d, it runs without capture from now on\n",
                  __func__, n_nodes, cuda_ctx->device);
}

// GGML_CUDA_GRAPH_STATS=n: every n graph computes of a device, a line on stderr with how they ran, and the node that
// kept a graph out of capture (the first 16 times)
enum ggml_cuda_graph_run {
    GGML_CUDA_GRAPH_RUN_REPLAY,  // launched a captured graph
    GGML_CUDA_GRAPH_RUN_CAPTURE, // captured, then launched
    GGML_CUDA_GRAPH_RUN_WARMUP,  // direct: the first call, or the properties changed
    GGML_CUDA_GRAPH_RUN_NOCAP,   // direct: a node of the graph cannot be captured
    GGML_CUDA_GRAPH_RUN_OFF,     // direct: graphs are off
    GGML_CUDA_GRAPH_RUN_FAILED,  // a capture failed (it is also counted as captured, its direct run as off)
    GGML_CUDA_GRAPH_RUN_COUNT,
};

static int ggml_cuda_graph_stats_every() {
    static const int every = getenv("GGML_CUDA_GRAPH_STATS") != nullptr ? atoi(getenv("GGML_CUDA_GRAPH_STATS")) : 0;
    return every;
}

static void ggml_cuda_graph_stat(const int device, const ggml_cuda_graph_run run) {
    static std::atomic<unsigned long long> n[GGML_CUDA_MAX_DEVICES][GGML_CUDA_GRAPH_RUN_COUNT];
    const int every = ggml_cuda_graph_stats_every();
    if (every <= 0) {
        return;
    }
    n[device][run]++;
    unsigned long long total = 0;
    for (int k = 0; k < GGML_CUDA_GRAPH_RUN_FAILED; ++k) {
        total += n[device][k];
    }
    if (run != GGML_CUDA_GRAPH_RUN_FAILED && total % every == 0) {
        fprintf(stderr, "cuda-graph dev%d: %llu computes: %llu replayed, %llu captured (%llu failed), direct: %llu warming up, %llu not capturable, %llu graphs off\n",
                device, total, (unsigned long long) n[device][GGML_CUDA_GRAPH_RUN_REPLAY], (unsigned long long) n[device][GGML_CUDA_GRAPH_RUN_CAPTURE],
                (unsigned long long) n[device][GGML_CUDA_GRAPH_RUN_FAILED], (unsigned long long) n[device][GGML_CUDA_GRAPH_RUN_WARMUP],
                (unsigned long long) n[device][GGML_CUDA_GRAPH_RUN_NOCAP], (unsigned long long) n[device][GGML_CUDA_GRAPH_RUN_OFF]);
    }
}

static void ggml_cuda_graph_log_blocker(const int device, const int n_nodes, const ggml_tensor * node) {
    static std::atomic<int> n_logged { 0 };
    if (node != nullptr && ggml_cuda_graph_stats_every() > 0 && n_logged.fetch_add(1) < 16) {
        fprintf(stderr, "cuda-graph dev%d: %d nodes not captured because of %s (%s, ne2 %lld)\n", device, n_nodes, node->name,
                ggml_op_name(node->op), (long long) node->ne[2]);
    }
}

// GGML_CUDA_NODE_TIMING_PRINT_S=S: also print (and reset) the node timing table every S seconds, at the next graph of
// the device: for processes that never free their backends (the rpc-server)
static void ggml_cuda_node_time_maybe_print(int device) {
    static const double every_s = getenv("GGML_CUDA_NODE_TIMING_PRINT_S") != nullptr ? atof(getenv("GGML_CUDA_NODE_TIMING_PRINT_S")) : 0.0;
    static int64_t last_us[GGML_CUDA_MAX_DEVICES] = {};
    if (every_s <= 0.0 || !ggml_cuda_node_timing()) {
        return;
    }
    const int64_t now = ggml_time_us();
    if (last_us[device] == 0) {
        last_us[device] = now;
    } else if (now - last_us[device] >= (int64_t) (every_s*1e6)) {
        ggml_cuda_node_time_print(device);
        last_us[device] = now;
    }
}


static void ggml_cuda_prepare_planar_cgraph(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool allow_reorder) {
    if (!cuda_ctx || !cgraph) {
        return;
    }
    if (cgraph->uid == 0 || cuda_ctx->fn_planes_seen(cgraph->uid)) {
        ggml_cuda_fn_planes_optimize(*cuda_ctx, cgraph);
        ggml_cuda_pmx4_optimize(*cuda_ctx, cgraph);
    }
    if (allow_reorder) {
        ggml_cuda_fn_reorder(cgraph);
    }
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_node_time_maybe_print(cuda_ctx->device);
    ggml_cuda_mem_checkpoint(cuda_ctx->device, "before graph_compute", "");
    ggml_cuda_in_flush(*cuda_ctx);
    FN_PROF_T(t_gc0);
    ggml_cuda_prepare_planar_cgraph(cuda_ctx, cgraph, false);

    // The sm_60 activation cache keys on a tensor pointer a later graph may reuse.
    cuda_ctx->a16_cache_clear();
    ggml_cuda_fn_act_clear(*cuda_ctx);
    cuda_ctx->f16_src1_cache_clear();
    cuda_ctx->q8_cache_clear();
    if (!cuda_ctx->window_active) {
        // the parts of a window share its input tensors: the row-index snapshot of the folded GET_ROWS (one 4-byte
        // copy, 2.7 us as a graph node) is taken once per window (ggml_backend_cuda_comm_window_begin), not per part
        cuda_ctx->gdn_gather_reset_graph();
    } else {
        cuda_ctx->gdn_gather_clear();
    }
    cuda_ctx->mmid16_cache_clear();
    cuda_ctx->gdn_rep_gather_clear();
    cuda_ctx->fn_dflash2_conv_clear();
    if (!cuda_ctx->window_active) {
        // within a window the graphs are the parts of one graph, and an AllReduce epilogue leaves activations for
        // the part that follows it
        cuda_ctx->fn_act_clear();
    }
    cuda_ctx->moe_host = {};
    cuda_ctx->fn_moe_groups = nullptr;
    cuda_ctx->ec_last_ids = nullptr;
    cuda_ctx->ec_pending  = true;
    cuda_ctx->fn_router_node = nullptr;
    cuda_ctx->fn_moe_down = nullptr;
    cuda_ctx->fn_gdn_pre_conv = nullptr;
    // a graph that reads the hot expert slices (or streams the cold ones) waits for a pending exchange; the draft
    // context's graphs and the dense parts of a window do not, so the exchange overlaps them. A captured part of a
    // window marks the window instead: its launches wait (ggml_backend_cuda_comm_window_launch).
    {
        bool needs_ec = false;
        bool prompt_ec = false;   // the first hot/cold node is a prompt batch of K-quants (the layers of a graph have the same tokens)
        for (int i = 0; i < cgraph->n_nodes && !needs_ec; ++i) {
            needs_ec  = ggml_cuda_mmid_cold(cgraph->nodes[i]);
            prompt_ec = needs_ec && (ggml_cuda_cold_kq_node(cgraph->nodes[i]) || ggml_cuda_mmid_iq_prompt(cgraph->nodes[i]));
        }
        if (needs_ec && cuda_ctx->window_active) {
            cuda_ctx->window_needs_ec = true;
        }
        if (needs_ec && !ggml_cuda_capturing) {
            // a prompt batch right behind another one: the ids may name a slot whose slice an exchange has not written yet
            // (the patch of the positions does not wait for the copies, and the spare slots do not make a graph wait)
            if (prompt_ec && cuda_ctx->ec_pend) {
                cuda_ctx->ec_wait = true;
            }
            ggml_cuda_expert_cache_wait(*cuda_ctx);
        }
    }
    ggml_cuda_expert_cache_prepare(*cuda_ctx, cgraph);
    {
        // temporary: the nodes of the first graphs of device 0 (GGML_CUDA_FN_DUMP=<number of graphs>)
        static const int n_dump = getenv("GGML_CUDA_FN_DUMP") != nullptr ? atoi(getenv("GGML_CUDA_FN_DUMP")) : 0;
        static int n_dumped = 0;
        static const int dump_t = getenv("GGML_CUDA_FN_DUMP_T") != nullptr ? atoi(getenv("GGML_CUDA_FN_DUMP_T")) : 3;
        bool dump = n_dumped < n_dump && cuda_ctx->device == 0 && cgraph->n_nodes > 1;
        if (dump) {
            dump = false;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                    dump = t->src[1]->ne[t->op == GGML_OP_MUL_MAT ? 1 : 2] == dump_t;
                    break;
                }
            }
        }
        if (dump) {
            fprintf(stderr, "fn-dump: graph %d, %d nodes\n", n_dumped, cgraph->n_nodes);
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * t = cgraph->nodes[i];
                fprintf(stderr, "fn-dump:  %3d %-16s %-28s [%lld,%lld,%lld,%lld] %s <-", i, ggml_op_name(t->op), t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], ggml_type_name(t->type));
                for (int j = 0; j < GGML_MAX_SRC && t->src[j] != nullptr; ++j) {
                    fprintf(stderr, " %s(%s)", t->src[j]->name, ggml_type_name(t->src[j]->type));
                }
                fprintf(stderr, "\n");
            }
            n_dumped++;
        }
    }
    // graphs that did not pass through graph_optimize (the per-device graphs of a tensor-split device): their
    // weights are repacked before their first compute
    if (cgraph->uid == 0 || cuda_ctx->fn_planes_seen(cgraph->uid)) {
        ggml_cuda_fn_planes_optimize(*cuda_ctx, cgraph);
    }
    // prompt batches of a hot/cold MoE: one ubatch is thousands of kernels, more than the launch queue holds, so
    // launched one by one the host blocks in the launches and cannot feed another GPU of a pipeline meanwhile.
    // They are captured as a CUDA graph on every call instead (their node properties change between ubatches).
    [[maybe_unused]] static const bool prompt_graphs = getenv("GGML_CUDA_PROMPT_GRAPHS") == nullptr || atoi(getenv("GGML_CUDA_PROMPT_GRAPHS")) != 0;
    [[maybe_unused]] const bool cold_prompt = ggml_cuda_cold_prefetch_prepare(*cuda_ctx, cgraph);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;
    ggml_cuda_graph_run graph_run = GGML_CUDA_GRAPH_RUN_OFF;

#ifdef USE_CUDA_GRAPH
    if (cuda_ctx->window_active) {
        // part of a tensor-split window (ggml_backend_cuda_comm_window_begin): the nodes go straight to the stream,
        // which the window may be capturing
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, ggml_cuda_graph_get_key(cgraph));
        return GGML_STATUS_SUCCESS;
    }

    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    bool cg_incompat = false;
    if (graph->is_enabled() && !(ggml_cuda_op_profile_dev_match(cuda_ctx->device) && ggml_cuda_op_profile_level() > 0)) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const ggml_tensor * blocker = nullptr;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph, &blocker);
        graph_run = graph_compatible ? GGML_CUDA_GRAPH_RUN_WARMUP : GGML_CUDA_GRAPH_RUN_NOCAP;
        ggml_cuda_graph_log_blocker(cuda_ctx->device, cgraph->n_nodes, blocker);
        if (!graph_compatible) {
            cg_incompat = true;
        }
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (cold_prompt && prompt_graphs) {
                // the first prompt graph of a ubatch size runs directly: the pool grows outside of a capture,
                // where an allocation that runs out of memory can still flush the pool and retry
                if (!cuda_ctx->prompt_graph_ntok.insert(cuda_ctx->cold_pf.ntok).second) {
                    use_cuda_graph             = true;
                    cuda_graph_update_required = true;
                }
            } else if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
    static const bool cg_stats = getenv("GGML_CUDA_GRAPH_STATS") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_STATS")) != 0;
    if (cg_stats) {
        static std::atomic<uint64_t> n_calls{0}, n_replay{0}, n_capture{0}, n_eager{0}, n_incompat{0};
        const uint64_t c = n_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (use_cuda_graph && cuda_graph_update_required) {
            n_capture.fetch_add(1, std::memory_order_relaxed);
        } else if (use_cuda_graph) {
            n_replay.fetch_add(1, std::memory_order_relaxed);
        } else {
            n_eager.fetch_add(1, std::memory_order_relaxed);
        }
        if (cg_incompat) {
            n_incompat.fetch_add(1, std::memory_order_relaxed);
        }
        if ((c % 500) == 0) {
            fprintf(stderr, "[CUDA_GRAPH_STATS] dev=%d calls=%llu replay=%llu capture=%llu eager=%llu incompat=%llu\n",
                    cuda_ctx->device,
                    (unsigned long long) c,
                    (unsigned long long) n_replay.load(std::memory_order_relaxed),
                    (unsigned long long) n_capture.load(std::memory_order_relaxed),
                    (unsigned long long) n_eager.load(std::memory_order_relaxed),
                    (unsigned long long) n_incompat.load(std::memory_order_relaxed));
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph) {
        graph_run = cuda_graph_update_required ? GGML_CUDA_GRAPH_RUN_CAPTURE : GGML_CUDA_GRAPH_RUN_REPLAY;
    }
    ggml_cuda_graph_stat(cuda_ctx->device, graph_run);

    FN_PROF_ADD("gc.pre", t_gc0);
    FN_PROF_T(t_gc1);
#ifdef USE_CUDA_GRAPH
    if (use_cuda_graph && cuda_graph_update_required) {
        // a new or changed graph at the VRAM margin runs without a graph (GGML_CUDA_GRAPH_MIN_FREE_MIB, 256; 0 = off):
        // an image prompt's graphs after a long agent load left ~200 MiB on card 0 and cudaGraphInstantiate failed.
        // The graph's executables are dropped then: ggml_cuda_graph_update_required has already stored the changed
        // node properties, so a kept executable (captured for the old pointers) would be replayed on the next call
        // with unchanged properties (r22 #2: an illegal memory access in the 64K prefill after the agent load).
        static const size_t min_free = (getenv("GGML_CUDA_GRAPH_MIN_FREE_MIB") != nullptr ? (size_t) std::max(0, atoi(getenv("GGML_CUDA_GRAPH_MIN_FREE_MIB"))) : 256)*1024*1024;
        if (min_free > 0) {
            size_t free_mem = 0, total_mem = 0;
            ggml_cuda_set_device(cuda_ctx->device);
            if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && free_mem < min_free) {
                static int n_skip = 0;
                n_skip++;
                if (n_skip <= 3 || n_skip % 1000 == 0) {
                    GGML_LOG_WARN("%s: device %d: %.0f MiB free: this graph runs without a CUDA graph (%d skipped so far, %zu executables dropped)\n", __func__, cuda_ctx->device, free_mem/1024.0/1024.0, n_skip, graph->instances.size());
                }
                for (size_t i = 0; i < graph->instances.size(); ++i) {
                    CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
                }
                graph->instances.clear();
                use_cuda_graph = false;
            }
            (void) cudaGetLastError();
        }
    }
#endif // USE_CUDA_GRAPH
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        cuda_ctx->sync_kv_valid_hint_async(cuda_ctx->stream());
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
        ggml_cuda_capturing = true;
        static const bool recover = ggml_cuda_env_flag("GGML_CUDA_GRAPH_RECOVER");
        ggml_cuda_graph_capture = recover;
    }

    bool capture_failed = false;
    try {
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    } catch (const ggml_cuda_capture_failure &) {
        capture_failed = true;
    }
    ggml_cuda_graph_capture = false;
    if (capture_failed) {
        ggml_cuda_graph_capture_abort(cuda_ctx, graph_key, cgraph->n_nodes);
        ggml_cuda_graph_stat(cuda_ctx->device, GGML_CUDA_GRAPH_RUN_FAILED);
        return ggml_backend_cuda_graph_compute(backend, cgraph);
    }
    FN_PROF_ADD(use_cuda_graph ? (cuda_graph_update_required ? "gc.capture+launch" : "gc.launch") : "gc.direct", t_gc1);

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();
    cuda_ctx->a16_cache_clear();
    ggml_cuda_fn_act_clear(*cuda_ctx);
    cuda_ctx->f16_src1_cache_clear();
    cuda_ctx->q8_cache_clear();
    cuda_ctx->f16_src1_cache_clear();
    cuda_ctx->q8_cache_clear();
    cuda_ctx->gdn_rep_gather_clear();

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// GGML_CUDA_GRAPH_OPT=1 turns on the concurrent stream interleave of graph_optimize
static bool ggml_cuda_graph_opt_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GRAPH_OPT", 0) == 1;
    return enabled;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_prepare_planar_cgraph(cuda_ctx, cgraph, true);
    ggml_cuda_moe_host_reorder(cgraph);
    ggml_cuda_internal_async_reorder(cgraph);

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!ggml_cuda_graph_opt_enabled()) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!ggml_cuda_graph_opt_enabled()) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

// graph_optimize with the MMVQ group reorder, which GGML_CUDA_DISABLE_FUSION=1 turns off
static void ggml_backend_cuda_graph_optimize_mmvq_groups(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    // without the interleave the reorder runs first, so the deps pass and the convert scratch lifetimes see the final order
    if (!ggml_cuda_fusion_disabled() && !ggml_cuda_graph_opt_enabled()) {
        ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph);
    }
    ggml_backend_cuda_graph_optimize(backend, cgraph, params);
    // with GGML_CUDA_GRAPH_OPT=1 (no convert scratch) the reorder runs after the interleave, and only if it added no concurrent events
    if (!ggml_cuda_fusion_disabled() && ggml_cuda_graph_opt_enabled() && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph)) {
        // the reorder can make other fusions adjacent, add their alloc deps for the new order (deps may repeat a tensor)
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize_mmvq_groups,
    /* .inputs_staged           = */ ggml_backend_cuda_inputs_staged,
    /* .fire                    = */ ggml_backend_cuda_fire,
    /* .gate_pending            = */ ggml_backend_cuda_gate_pending,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

// with GGML_CUDA_MOE_HOST_NUMA_POOLS=1 the host buffer type of a device allocates on that device's NUMA node
static ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type_node(int node) {
    constexpr int max_nodes = 8;
    static std::mutex mtx;
    static ggml_backend_buffer_type types[max_nodes];
    static bool init[max_nodes] = { false };
    if (node < 0 || node >= max_nodes) {
        return ggml_backend_cuda_host_buffer_type();
    }
    std::lock_guard<std::mutex> lock(mtx);
    if (!init[node]) {
        types[node]         = *ggml_backend_cuda_host_buffer_type();
        types[node].context = (void *) (intptr_t) (node + 1);
        init[node]          = true;
    }
    return &types[node];
}

// GGML_CUDA_MOE_HOST_NUMA_POOLS=1 places a device's cold experts on its pool's NUMA node. Its other host buffers (the
// context's outputs, the CPU compute buffers, the staging of uploads) stay next to the GPUs (GGML_CUDA_HOST_NUMA): on
// the node of a pool on the other socket the draft context's output reads took 0.8 ms instead of 16 us and the gap
// between two target windows doubled (Q262 z19). GGML_CUDA_MOE_HOST_NUMA_COLD_ONLY=0: every host buffer of the device
// on its pool's node, as before.
static bool ggml_cuda_host_numa_cold_only() {
    static const bool on = getenv("GGML_CUDA_MOE_HOST_NUMA_COLD_ONLY") == nullptr || atoi(getenv("GGML_CUDA_MOE_HOST_NUMA_COLD_ONLY")) != 0;
    return on;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    const int node = ggml_cuda_host_numa_node_of_device(ctx->device);
    if (node >= 0 && node != 7 && ggml_cuda_host_numa_cold_only()) {
        return ggml_backend_cuda_host_buffer_type();
    }
    return node >= 0 ? ggml_backend_cuda_host_buffer_type_node(node) : ggml_backend_cuda_host_buffer_type();
}

// the host buffer type of a device's cold experts (ggml_backend_meta_device_host_split_buffer_type asks for it)
static ggml_backend_buffer_type_t ggml_backend_cuda_device_cold_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    // GGML_CUDA_MOE_HOST_MIRROR: the primary next to the GPUs (the prompt path's copies), the pool reads its own copy
    const int node = ggml_cuda_moe_host_mirror() ? -1 : ggml_cuda_host_numa_node_of_device(ctx->device);
    return node >= 0 ? ggml_backend_cuda_host_buffer_type_node(node) : ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                // the BF16 result paths are not tested on AMD and Moore Threads GPUs
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                // the BF16 result paths are not tested on NVIDIA GPUs below compute capability 8.0
                if (op->type == GGML_TYPE_BF16 && GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE) {
                    return false;
                }
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) &&
                    (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                    ggml_cuda_should_use_mmvf(a, b->type, op->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16 ||
                       (src0_type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_Q8_0 && op->ne[0] == op->src[0]->ne[0]);
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            // bitonic path: the row padded to a power of 2 must fit in an int
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
        case GGML_OP_FLASH_ATTN_SEL:
            return ggml_cuda_flash_attn_sel_supported(op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// AllReduce fused with the nodes that follow the reduced tensor (window mode, fn-engine.cuh).
// next[j]: the nodes after the reduced tensor on device j. Returns how many of them the reduction computes.
static int ggml_backend_cuda_comm_allreduce_epilogue_match(void * comm_ctx_v, struct ggml_tensor ** reduced, struct ggml_tensor *** next, int n_next) {
    if (comm_ctx_v == nullptr) {
        return 0;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal || comm_ctx->backends.size() != 2 ||
            !ggml_cuda_ar_window_supported(comm_ctx->ar_pipeline, ggml_nbytes(reduced[0]))) {
        return 0;
    }
    int n = 0;
    for (size_t j = 0; j < comm_ctx->backends.size(); ++j) {
        if ((reduced[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        const int nj = ggml_cuda_fn_ar_epilogue_match(reduced[j], next[j], n_next);
        if (getenv("GGML_CUDA_FN_DEBUG") != nullptr && j == 0) {
            fprintf(stderr, "fn-debug: epilogue after %s (%s [%lld,%lld]) n_next %d -> %d:", reduced[j]->name, ggml_op_name(reduced[j]->op),
                    (long long) reduced[j]->ne[0], (long long) reduced[j]->ne[1], n_next, nj);
            for (int q = 0; q < n_next && q < 12; ++q) {
                fprintf(stderr, " %s", ggml_op_name(next[j][q]->op));
            }
            fprintf(stderr, "\n");
        }
        if (j > 0 && nj != n) {
            return 0;
        }
        n = nj;
    }
    return n;
}

static bool ggml_backend_cuda_comm_allreduce_epilogue(void * comm_ctx_v, struct ggml_tensor ** reduced, struct ggml_tensor *** next, int n_next, int n_fused) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(comm_ctx->window_active);
    ggml_cuda_ar_window_io io[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_window_next(comm_ctx->ar_pipeline, io);
    for (size_t j = 0; j < comm_ctx->backends.size(); ++j) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[j]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        ggml_cuda_fn_ar_epilogue(*cuda_ctx, reduced[j], next[j], n_next, n_fused, io[j]);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Tensor-split windows
//
// The meta backend computes a graph as a sequence of per-device subgraphs with an AllReduce between them. For a decode
// window that is a hundred small launches per device, paced by the host. A window brackets the whole sequence: the
// devices run the subgraphs without CUDA graphs of their own and the AllReduces synchronize on the devices
// (allreduce.cuh, window mode). With capture, each device's part becomes one CUDA graph that
// ggml_backend_cuda_comm_window_launch replays as long as the meta graph does not change.
// ---------------------------------------------------------------------------
struct ggml_backend_cuda_comm_window {
    std::vector<cudaGraph_t>     graphs;
    std::vector<cudaGraphExec_t> execs;
    bool                         needs_ec = false; // reads the hot expert slices: a launch waits for a pending exchange
    bool                         gated    = false; // begins with the input gate: a launch waits for fire() on the device
};

static bool ggml_backend_cuda_comm_window_supported(void * comm_ctx_v, struct ggml_cgraph * cgraph, size_t max_bytes) {
#ifdef USE_CUDA_GRAPH
    static const bool enabled = getenv("GGML_CUDA_WINDOW") == nullptr || atoi(getenv("GGML_CUDA_WINDOW")) != 0;
    if (!enabled || comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal ||
            !ggml_cuda_ar_window_supported(comm_ctx->ar_pipeline, max_bytes)) {
        return false;
    }
    static const bool graphs_pre_volta = getenv("GGML_CUDA_GRAPHS_PRE_VOLTA") != nullptr && atoi(getenv("GGML_CUDA_GRAPHS_PRE_VOLTA")) != 0;
    for (ggml_backend_t backend : comm_ctx->backends) {
        const ggml_backend_cuda_context * cuda_ctx = (const ggml_backend_cuda_context *) backend->context;
        if (!graphs_pre_volta && ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            return false;
        }
    }
    // prompt-sized MoE batches have host-driven paths (expert staging, the cold-expert prefetch)
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID && node->ne[2] > MMVQ_MAX_BATCH_SIZE) {
            return false;
        }
    }
    ggml_cuda_set_device(((const ggml_backend_cuda_context *) comm_ctx->backends[0]->context)->device);
    return ggml_cuda_graph_check_compability(cgraph);
#else
    GGML_UNUSED_VARS(comm_ctx_v, cgraph, max_bytes);
    return false;
#endif // USE_CUDA_GRAPH
}

static void ggml_backend_cuda_comm_window_begin(void * comm_ctx_v, bool capture) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(!comm_ctx->window_active);
    static const bool gate = getenv("GGML_CUDA_WINDOW_GATE") == nullptr || atoi(getenv("GGML_CUDA_WINDOW_GATE")) != 0;
    for (ggml_backend_t backend : comm_ctx->backends) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
        cuda_ctx->window_active   = true;
        cuda_ctx->window_needs_ec = false;
        cuda_ctx->fn_act_clear();
        cuda_ctx->gdn_gather_reset_graph();
        cuda_ctx->fn_dflash2_conv_clear();
        cuda_ctx->fn_ar_wred_clear();
        if (!(capture && gate)) {
            ggml_cuda_in_flush(*cuda_ctx);
        }
#ifdef USE_CUDA_GRAPH
        if (capture) {
            ggml_cuda_set_device(cuda_ctx->device);
            {
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
            }
            CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
            if (gate) {
                // the window's inputs stay staged: its first node scatters them when the host fires
                ggml_cuda_in_gate_record(*cuda_ctx);
                cuda_ctx->in_gated_capture = true;
            }
        }
#endif // USE_CUDA_GRAPH
    }
    comm_ctx->window_gated = capture && gate;
    ggml_cuda_capturing      = capture;
    comm_ctx->window_active  = true;
    comm_ctx->window_capture = capture;
    ggml_cuda_ar_window_begin(comm_ctx->ar_pipeline, comm_ctx->backends.data());
}

// returns the captured window, or NULL if the window was not capturing
static void * ggml_backend_cuda_comm_window_end(void * comm_ctx_v) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(comm_ctx->window_active);
    ggml_backend_cuda_comm_window * window = nullptr;
#ifdef USE_CUDA_GRAPH
    if (comm_ctx->window_capture) {
        window = new ggml_backend_cuda_comm_window;
        window->gated = comm_ctx->window_gated;
        for (ggml_backend_t backend : comm_ctx->backends) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
            ggml_cuda_set_device(cuda_ctx->device);
            ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
    ggml_cuda_flush_ar_wred(*cuda_ctx);
            cudaGraph_t     graph = nullptr;
            cudaGraphExec_t exec  = nullptr;
            if (cuda_ctx->fn_dbg != nullptr) {
                k_fn_mark_end<<<1, 1, 0, cuda_ctx->stream()>>>(cuda_ctx->fn_dbg, cuda_ctx->fn_probe); // temporary: the end of the window
            }
            FN_PROF_T(t_ec);
            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph));
            cuda_ctx->in_gated_capture = false;
            FN_PROF_ADD("window.end_capture", t_ec);
            FN_PROF_T(t_in);
            ggml_cuda_mem_checkpoint(cuda_ctx->device, "window capture", "");
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, NULL, NULL, 0));
            FN_PROF_ADD("window.instantiate", t_in);
            ggml_cuda_mem_checkpoint(cuda_ctx->device, "window instantiate", "");
            window->graphs.push_back(graph);
            window->execs.push_back(exec);
            window->needs_ec = window->needs_ec || cuda_ctx->window_needs_ec;

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        }
    }
#endif // USE_CUDA_GRAPH
    ggml_cuda_capturing = false;
    for (ggml_backend_t backend : comm_ctx->backends) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
        if (cuda_ctx->fn_ar_wred_dst != nullptr || cuda_ctx->gdn_rep_gather_n > 0) {
            ggml_cuda_set_device(cuda_ctx->device);
            ggml_cuda_flush_gdn_rep_gather(*cuda_ctx);
            ggml_cuda_flush_ar_wred(*cuda_ctx);
        }
        cuda_ctx->window_active = false;
    }
    comm_ctx->window_active  = false;
    comm_ctx->window_capture = false;
    return window;
}

#ifdef USE_CUDA_GRAPH
// GGML_CUDA_WINDOW_SPIN=0: the hand-off to the second device's launcher and the wait for it through a condition
// variable instead of spinning. On the P100 box a woken thread runs slowly for a while: with the condition variable
// the target window's launch took 1.38 ms of wall time and the MTP window's 0.24 for 0.95 and 0.125 spinning (the
// 1K round 32.3 -> 30.9 ms).
static bool ggml_backend_cuda_window_spin() {
    static const bool spin = getenv("GGML_CUDA_WINDOW_SPIN") == nullptr || atoi(getenv("GGML_CUDA_WINDOW_SPIN")) != 0;
    return spin;
}

static void ggml_backend_cuda_comm_window_launcher_main(ggml_backend_cuda_comm_context::window_launcher * l) {
    if (ggml_backend_cuda_window_spin()) {
        while (true) {
            while (l->spin_pending.load(std::memory_order_acquire) == 0) {
                if (*(volatile bool *) &l->stop) {
                    return;
                }
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            l->spin_pending.store(0, std::memory_order_relaxed);
            ggml_cuda_set_device(l->device);
            const int64_t t_l0 = fn_prof_now();
            CUDA_CHECK(cudaGraphLaunch(l->exec, l->stream));
            l->launch_ns = fn_prof_now() - t_l0;
            l->spin_done.store(1, std::memory_order_release);
        }
    }
    std::unique_lock<std::mutex> lock(l->mutex);
    while (true) {
        l->cv.wait(lock, [l] { return l->pending || l->stop; });
        if (l->stop) {
            return;
        }
        ggml_cuda_set_device(l->device);
        CUDA_CHECK(cudaGraphLaunch(l->exec, l->stream));
        l->pending = false;
        l->done    = true;
        l->cv.notify_all();
    }
}

// the process's launcher thread, started by the first comm context that launches a window and stopped by the last
// one that goes away
static std::shared_ptr<ggml_backend_cuda_comm_context::window_launcher> ggml_backend_cuda_window_launcher_get() {
    using window_launcher = ggml_backend_cuda_comm_context::window_launcher;
    static std::mutex                  mutex;
    static std::weak_ptr<window_launcher> weak;
    std::lock_guard<std::mutex> lock(mutex);
    std::shared_ptr<window_launcher> l = weak.lock();
    if (l) {
        return l;
    }
    l = std::shared_ptr<window_launcher>(new window_launcher, [](window_launcher * l) {
        {
            std::lock_guard<std::mutex> lock(l->mutex);
            l->stop = true;
        }
        l->cv.notify_all();
        l->thread.join();
        delete l;
    });
    l->thread = std::thread(ggml_backend_cuda_comm_window_launcher_main, l.get());
#if defined(__linux__)
    // GGML_CUDA_PIN_LAUNCH=0 to leave it: the thread that launches the windows (this one) and the launcher are each
    // pinned to a CPU of the allowed set, on different cores, away from the cores the host tier's spinning threads
    // own (mh_pinned_cpus), so that the two launches of a window never share a core with a spinning thread and the
    // driver's own threads keep the other CPUs. Unpinned, the scheduler put the spinning launcher on the launching
    // thread's sibling hyperthread (both launches 2.4 ms instead of 0.9); on a core of the host tier, 10 ms.
    static const bool pin = getenv("GGML_CUDA_PIN_LAUNCH") == nullptr || atoi(getenv("GGML_CUDA_PIN_LAUNCH")) != 0;
    if (pin) {
        auto core_of = [](const int cpu) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
            int id = -1;
            if (FILE * f = fopen(path, "r")) {
                if (fscanf(f, "%d", &id) != 1) {
                    id = -1;
                }
                fclose(f);
            }
            return id;
        };
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        const int here = sched_getcpu();
        std::vector<int> free_cpus; // allowed, not a host thread's CPU nor a hyperthread of one
        if (here >= 0 && sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            const std::vector<int> busy = mh_pinned_cpus();
            std::vector<int> busy_cores;
            for (const int c : busy) {
                busy_cores.push_back(core_of(c));
            }
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (!CPU_ISSET(c, &allowed) || std::find(busy.begin(), busy.end(), c) != busy.end()) {
                    continue;
                }
                const int core = core_of(c);
                if (core >= 0 && std::find(busy_cores.begin(), busy_cores.end(), core) != busy_cores.end()) {
                    continue;
                }
                free_cpus.push_back(c);
            }
        }
        if (free_cpus.size() >= 2) {
            // the launching thread stays where it is when that CPU is free, the launcher takes the first free CPU
            // of another core (or any other free CPU)
            const int main_cpu = std::find(free_cpus.begin(), free_cpus.end(), here) != free_cpus.end() ? here : free_cpus[0];
            const int core_main = core_of(main_cpu);
            int other = -1;
            for (const int c : free_cpus) {
                if (c != main_cpu && (core_main < 0 || core_of(c) != core_main)) {
                    other = c;
                    break;
                }
            }
            if (other < 0) {
                for (const int c : free_cpus) {
                    if (c != main_cpu) {
                        other = c;
                        break;
                    }
                }
            }
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(main_cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            CPU_ZERO(&set);
            CPU_SET(other, &set);
            pthread_setaffinity_np(l->thread.native_handle(), sizeof(set), &set);
            GGML_LOG_INFO("%s: the window launches pinned: the launching thread on CPU %d, the launcher on CPU %d (%zu free CPUs)\n", __func__, main_cpu, other, free_cpus.size());
        } else {
            GGML_LOG_WARN("%s: the window launches are not pinned: %zu CPUs free of the host threads\n", __func__, free_cpus.size());
        }
    }
#endif
    weak = l;
    return l;
}
#endif // USE_CUDA_GRAPH

static void ggml_backend_cuda_comm_window_launch(void * comm_ctx_v, void * window_v) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    auto * window   = static_cast<ggml_backend_cuda_comm_window *>(window_v);
    static const bool threaded = getenv("GGML_CUDA_WINDOW_THREADS") == nullptr || atoi(getenv("GGML_CUDA_WINDOW_THREADS")) != 0;
    for (ggml_backend_t backend : comm_ctx->backends) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
        cuda_ctx->ec_pending = true;
        if (window->gated) {
            // the inputs stay in the blob for the window's gate: fired now if the caller said they are complete
            // (ggml_cuda_in_fire before the launch), else when it fires after the launch
            GGML_ASSERT(!cuda_ctx->in_gate_pending && "a window launched while another waits for its inputs");
            if (cuda_ctx->in_fire_armed) {
                cuda_ctx->in_fire_armed = false;
                ggml_cuda_in_fire_now(*cuda_ctx);
            } else {
                cuda_ctx->in_gate_pending = true;
            }
        } else {
            ggml_cuda_in_flush(*cuda_ctx);
        }
        if (window->needs_ec) {
            ggml_cuda_expert_cache_wait(*cuda_ctx);
        }
    }
    bool probe = false;
    for (ggml_backend_t backend : comm_ctx->backends) {
        probe = probe || ((ggml_backend_cuda_context *) backend->context)->fn_probe != nullptr;
    }
    if (probe) {
        ggml_fn_probe_ns[2] = fn_prof_now();
    }
    struct probe_end {
        bool on;
        ~probe_end() {
            if (on) {
                ggml_fn_probe_ns[3] = fn_prof_now();
            }
        }
    } probe_end_guard { probe };
    if (threaded && comm_ctx->backends.size() == 2) {
        if (!comm_ctx->launcher) {
            comm_ctx->launcher = ggml_backend_cuda_window_launcher_get();
        }
        auto * l = comm_ctx->launcher.get();
        ggml_backend_cuda_context * ctx0 = (ggml_backend_cuda_context *) comm_ctx->backends[0]->context;
        ggml_backend_cuda_context * ctx1 = (ggml_backend_cuda_context *) comm_ctx->backends[1]->context;
        cudaStream_t stream1 = ctx1->stream();
        GGML_ASSERT(!l->in_use.exchange(true) && "two contexts launch windows at the same time");
        struct in_use_guard {
            std::atomic<bool> & flag;
            ~in_use_guard() { flag.store(false); }
        } in_use_guard_ { l->in_use };
        if (ggml_backend_cuda_window_spin()) {
            l->exec   = window->execs[1];
            l->stream = stream1;
            l->device = ctx1->device;
            l->spin_done.store(0, std::memory_order_relaxed);
            l->spin_pending.store(1, std::memory_order_release);
            ggml_cuda_set_device(ctx0->device);
            FN_PROF_T(t_l0);
            CUDA_CHECK(cudaGraphLaunch(window->execs[0], ctx0->stream()));
            FN_PROF_ADD("window.launch0", t_l0);
            FN_PROF_T(t_j0);
            while (l->spin_done.load(std::memory_order_acquire) == 0) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            FN_PROF_ADD("window.join1", t_j0);
            if (g_fn_prof.on) { g_fn_prof.add("window.launch1", l->launch_ns); }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(l->mutex);
            l->exec    = window->execs[1];
            l->stream  = stream1;
            l->device  = ctx1->device;
            l->done    = false;
            l->pending = true;
        }
        l->cv.notify_all();
        ggml_cuda_set_device(ctx0->device);
        CUDA_CHECK(cudaGraphLaunch(window->execs[0], ctx0->stream()));
        std::unique_lock<std::mutex> lock(l->mutex);
        l->cv.wait(lock, [l] { return l->done; });
        return;
    }
    for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaGraphLaunch(window->execs[i], cuda_ctx->stream()));
    }
#else
    GGML_UNUSED_VARS(comm_ctx_v, window_v);
#endif // USE_CUDA_GRAPH
}

static void ggml_backend_cuda_comm_window_free(void * comm_ctx_v, void * window_v) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    auto * window   = static_cast<ggml_backend_cuda_comm_window *>(window_v);
    if (window == nullptr) {
        return;
    }
    for (size_t i = 0; i < comm_ctx->backends.size() && i < window->execs.size(); ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        // a launch of the window may still be running
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        CUDA_CHECK(cudaGraphExecDestroy(window->execs[i]));
        CUDA_CHECK(cudaGraphDestroy(window->graphs[i]));
    }
    delete window;
#else
    GGML_UNUSED_VARS(comm_ctx_v, window_v);
#endif // USE_CUDA_GRAPH
}


// Defined in topk-logits-sm60.cu
bool ggml_backend_cuda_topk_f32_launch(
        ggml_backend_t backend,
        const ggml_tensor * t,
        int n_outputs,
        int k,
        int vocab_offset,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan);
bool ggml_backend_cuda_topk_f32_launch_pinned(
        ggml_backend_t backend,
        const ggml_tensor * t,
        int n_outputs,
        int k,
        int vocab_offset);
bool ggml_backend_cuda_topk_f32_read(
        ggml_backend_t backend,
        int n_outputs,
        int k,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan);

static void ggml_backend_cuda_invalidate_graphs(ggml_backend_t backend) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_synchronize(backend);
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->cuda_graphs.clear();
    cuda_ctx->graph_epoch++;
#endif
}

static inline void k3_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

struct k3_par_singleton {
    enum job_kind : int {
        NONE              = 0,
        GRAPH_LAUNCH      = 1,
        EAGER_EVAL        = 2,
        GRAPH_INSTANTIATE = 3,
    };
    std::mutex                  submit_mu;
    std::mutex                  lifecycle_mu;
    int                         ref_count   = 0;
    std::thread                 thr;
    std::mutex                  mu;
    std::condition_variable     cv;
    std::atomic<uint64_t>       req_seq{0};
    std::atomic<uint64_t>       done_seq{0};
    std::atomic<bool>           stop{false};
    std::atomic<bool>           sleeping{false};
    bool                        started     = false;
    job_kind                    job         = NONE;
    cudaGraph_t                 graph1      = nullptr;
    cudaGraphExec_t             exec1       = nullptr;
    cudaStream_t                stream1     = nullptr;
    ggml_backend_cuda_context * ctx1        = nullptr;
    ggml_cgraph *               cg1         = nullptr;
    cudaError_t                 err1        = cudaSuccess;

    void stop_worker_locked() {
        if (!started) {
            return;
        }
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(mu);
            cv.notify_all();
        }
        if (thr.joinable()) {
            thr.join();
        }
        started = false;
    }

    ~k3_par_singleton() {
        std::lock_guard<std::mutex> lock(lifecycle_mu);
        stop_worker_locked();
    }
};

static k3_par_singleton & k3_par_get() {
    static k3_par_singleton inst;
    return inst;
}

static void k3_par_worker_main(k3_par_singleton * p) {
#if defined(__linux__)
    static const int par_cpu = getenv("GGML_CUDA_K3_PAR_CPU") != nullptr ? atoi(getenv("GGML_CUDA_K3_PAR_CPU")) : 55;
    if (par_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(par_cpu, &set);
        (void) sched_setaffinity(0, sizeof(set), &set);
    }
#endif
    uint64_t seen = 0;
    int spins = 0;
    constexpr int MAX_SPINS = 2000000;
    while (!p->stop.load(std::memory_order_relaxed)) {
        const uint64_t req = p->req_seq.load(std::memory_order_acquire);
        if (req == seen) {
            if (++spins < MAX_SPINS) {
                k3_cpu_pause();
                continue;
            }
            p->sleeping.store(true, std::memory_order_release);
            if (p->req_seq.load(std::memory_order_acquire) == seen &&
                    !p->stop.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lock(p->mu);
                p->cv.wait(lock, [&]() {
                    return p->stop.load(std::memory_order_relaxed) ||
                           p->req_seq.load(std::memory_order_acquire) != seen;
                });
            }
            p->sleeping.store(false, std::memory_order_release);
            spins = 0;
            if (p->stop.load(std::memory_order_relaxed)) {
                break;
            }
            continue;
        }
        seen = req;
        spins = 0;
        if (p->job == k3_par_singleton::GRAPH_LAUNCH) {
#ifdef USE_CUDA_GRAPH
            ggml_cuda_set_device(p->ctx1->device);
            p->err1 = cudaGraphLaunch(p->exec1, p->stream1);
#else
            p->err1 = cudaErrorNotSupported;
#endif
        } else if (p->job == k3_par_singleton::EAGER_EVAL) {
            auto * ctx1 = p->ctx1;
            ggml_cuda_set_device(ctx1->device);
            ctx1->a16_cache_clear();
            ggml_cuda_fn_act_clear(*ctx1);
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx1, p->cg1, false, false, nullptr);
            ctx1->convert_scratch_clear();
            ctx1->a16_cache_clear();
            ggml_cuda_fn_act_clear(*ctx1);
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
            p->err1 = cudaSuccess;
        } else if (p->job == k3_par_singleton::GRAPH_INSTANTIATE) {
#ifdef USE_CUDA_GRAPH
            ggml_cuda_set_device(p->ctx1->device);
            p->err1 = cudaGraphInstantiate(&p->exec1, p->graph1, nullptr, nullptr, 0);
            cudaGraphDestroy(p->graph1);
            p->graph1 = nullptr;
#else
            p->err1 = cudaErrorNotSupported;
#endif
        }
        p->done_seq.store(seen, std::memory_order_release);
    }
}

static void k3_par_register_comm_ctx(ggml_backend_cuda_comm_context * comm_ctx) {
    if (comm_ctx == nullptr || comm_ctx->par_registered) {
        return;
    }
    auto & p = k3_par_get();
    std::lock_guard<std::mutex> lock(p.lifecycle_mu);
    p.ref_count++;
    comm_ctx->par_registered = true;
}

void ggml_cuda_k3_par_unregister() {
    auto & p = k3_par_get();
    std::lock_guard<std::mutex> lock(p.lifecycle_mu);
    if (p.ref_count > 0 && --p.ref_count == 0) {
        p.stop_worker_locked();
    }
}

static void k3_par_ensure_started(ggml_backend_cuda_comm_context * comm_ctx) {
    k3_par_register_comm_ctx(comm_ctx);
    auto & p = k3_par_get();
    std::lock_guard<std::mutex> lock(p.lifecycle_mu);
    if (!p.started) {
        p.stop.store(false, std::memory_order_release);
        p.sleeping.store(false, std::memory_order_release);
        p.thr = std::thread(k3_par_worker_main, &p);
        p.started = true;
    }
}

template <typename Fn0>
static cudaError_t k3_par_submit_and_run(
        ggml_backend_cuda_comm_context * comm_ctx,
        k3_par_singleton::job_kind job,
        ggml_backend_cuda_context * ctx1,
        cudaGraph_t graph1,
        cudaGraphExec_t * inout_exec1,
        cudaStream_t stream1,
        ggml_cgraph * cg1,
        Fn0 && fn0) {
    auto & p = k3_par_get();
    std::lock_guard<std::mutex> submit_lock(p.submit_mu);
    k3_par_ensure_started(comm_ctx);
    p.job     = job;
    p.ctx1    = ctx1;
    p.graph1  = graph1;
    p.exec1   = inout_exec1 ? *inout_exec1 : nullptr;
    p.stream1 = stream1;
    p.cg1     = cg1;
    p.err1    = cudaSuccess;
    const uint64_t seq = p.req_seq.load(std::memory_order_relaxed) + 1;
    p.req_seq.store(seq, std::memory_order_release);
    if (p.sleeping.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(p.mu);
        p.cv.notify_one();
    }
    fn0();
    while (p.done_seq.load(std::memory_order_acquire) != seq) {
        k3_cpu_pause();
    }
    if (inout_exec1) {
        *inout_exec1 = p.exec1;
    }
    return p.err1;
}

static bool k3_par_enabled() {
    static const bool enabled = getenv("GGML_CUDA_K3_SG_PAR_LAUNCH") == nullptr || atoi(getenv("GGML_CUDA_K3_SG_PAR_LAUNCH")) != 0;
    return enabled;
}

static bool k3_par_eager_enabled() {
    static const bool enabled = getenv("GGML_CUDA_K3_PAR_EAGER") == nullptr || atoi(getenv("GGML_CUDA_K3_PAR_EAGER")) != 0;
    return enabled;
}

static int k3_shard_indexer_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_K3_SHARD_INDEXER");
        if (v == nullptr || v[0] == '\0') {
            return 6;
        }
        const int m = atoi(v);
        return (m == 0 || m == 2 || m == 6) ? m : 6;
    }();
    return mode;
}

static bool k3_local_p2p_swap_rows_i32(
        ggml_backend_cuda_context * ctx0,
        ggml_backend_cuda_context * ctx1,
        int32_t * d0,
        int32_t * d1,
        int64_t row_len,
        int64_t r0_off,
        int64_t r0_cnt,
        int64_t r1_off,
        int64_t r1_cnt) {
    struct p2p_events {
        bool        ready = false;
        bool        ok    = false;
        cudaEvent_t ev0_a = nullptr;
        cudaEvent_t ev0_b = nullptr;
        cudaEvent_t ev1_a = nullptr;
        cudaEvent_t ev1_b = nullptr;
    };
    static std::mutex mu;
    static std::map<std::pair<int, int>, p2p_events> cache;

    const int dev0 = ctx0->device;
    const int dev1 = ctx1->device;
    if (dev0 == dev1 || row_len <= 0) {
        return false;
    }

    p2p_events evs;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto & st = cache[{ dev0, dev1 }];
        if (!st.ready) {
            st.ready = true;
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, dev0, dev1);
            cudaDeviceCanAccessPeer(&can10, dev1, dev0);
            if (can01 && can10) {
                bool ok = true;
                ggml_cuda_set_device(dev0);
                cudaError_t e = cudaDeviceEnablePeerAccess(dev1, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e = cudaSuccess; }
                ok = ok && (e == cudaSuccess);
                ok = ok && (cudaEventCreateWithFlags(&st.ev0_a, cudaEventDisableTiming) == cudaSuccess);
                ok = ok && (cudaEventCreateWithFlags(&st.ev0_b, cudaEventDisableTiming) == cudaSuccess);

                ggml_cuda_set_device(dev1);
                e = cudaDeviceEnablePeerAccess(dev0, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e = cudaSuccess; }
                ok = ok && (e == cudaSuccess);
                ok = ok && (cudaEventCreateWithFlags(&st.ev1_a, cudaEventDisableTiming) == cudaSuccess);
                ok = ok && (cudaEventCreateWithFlags(&st.ev1_b, cudaEventDisableTiming) == cudaSuccess);
                st.ok = ok;
            }
        }
        evs = st;
    }
    if (!evs.ok) {
        return false;
    }

    cudaStream_t s0 = ctx0->stream();
    cudaStream_t s1 = ctx1->stream();
    ggml_cuda_set_device(dev0);
    CUDA_CHECK(cudaEventRecord(evs.ev0_a, s0));
    ggml_cuda_set_device(dev1);
    CUDA_CHECK(cudaEventRecord(evs.ev1_a, s1));

    ggml_cuda_set_device(dev0);
    CUDA_CHECK(cudaStreamWaitEvent(s0, evs.ev1_a, 0));
    if (r0_cnt > 0) {
        const size_t off0_e = (size_t) r0_off * (size_t) row_len;
        const size_t b0     = (size_t) r0_cnt * (size_t) row_len * sizeof(int32_t);
        CUDA_CHECK(cudaMemcpyPeerAsync(d1 + off0_e, dev1, d0 + off0_e, dev0, b0, s0));
    }
    CUDA_CHECK(cudaEventRecord(evs.ev0_b, s0));

    ggml_cuda_set_device(dev1);
    CUDA_CHECK(cudaStreamWaitEvent(s1, evs.ev0_a, 0));
    if (r1_cnt > 0) {
        const size_t off1_e = (size_t) r1_off * (size_t) row_len;
        const size_t b1     = (size_t) r1_cnt * (size_t) row_len * sizeof(int32_t);
        CUDA_CHECK(cudaMemcpyPeerAsync(d0 + off1_e, dev0, d1 + off1_e, dev1, b1, s1));
    }
    CUDA_CHECK(cudaEventRecord(evs.ev1_b, s1));

    ggml_cuda_set_device(dev0);
    CUDA_CHECK(cudaStreamWaitEvent(s0, evs.ev1_b, 0));
    ggml_cuda_set_device(dev1);
    CUDA_CHECK(cudaStreamWaitEvent(s1, evs.ev0_b, 0));
    return true;
}

static bool k3_tensor_used_after(const ggml_cgraph * cg, int start_idx, const ggml_tensor * target) {
    for (int i = start_idx; i < cg->n_nodes; ++i) {
        const ggml_tensor * n = cg->nodes[i];
        if (n->view_src == target) {
            return true;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == target) {
                return true;
            }
        }
    }
    return false;
}

static bool k3_indexer_pair_shardable(
        const ggml_backend_cuda_context * ctx0,
        const ggml_backend_cuda_context * ctx1,
        const ggml_cgraph * cg0,
        const ggml_cgraph * cg1,
        int k,
        int64_t min_rows = 256) {
    if (k + 1 >= cg0->n_nodes || k + 1 >= cg1->n_nodes) {
        return false;
    }
    const ggml_tensor * sc0  = cg0->nodes[k];
    const ggml_tensor * idx0 = cg0->nodes[k + 1];
    const ggml_tensor * sc1  = cg1->nodes[k];
    const ggml_tensor * idx1 = cg1->nodes[k + 1];
    if (sc0->op != GGML_OP_LIGHTNING_INDEXER || sc1->op != GGML_OP_LIGHTNING_INDEXER ||
            idx0->op != GGML_OP_TOP_K || idx1->op != GGML_OP_TOP_K) {
        return false;
    }
    if (idx0->src[0] != sc0 || idx1->src[0] != sc1) {
        return false;
    }
    if ((sc0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sc1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (idx0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (idx1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if ((sc0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (sc1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (sc0->ne[1] < min_rows || sc0->ne[2] != 1 || sc0->ne[3] != 1 ||
            sc1->ne[2] != 1 || sc1->ne[3] != 1 ||
            sc0->ne[0] != sc1->ne[0] || sc0->ne[1] != sc1->ne[1] || sc0->ne[0] > INT_MAX) {
        return false;
    }
    if (idx0->type != GGML_TYPE_I32 || idx1->type != GGML_TYPE_I32 ||
            idx0->ne[0] != idx1->ne[0] || idx0->ne[0] <= 0 ||
            idx0->ne[1] != sc0->ne[1] || idx1->ne[1] != sc1->ne[1] ||
            idx0->ne[2] != 1 || idx0->ne[3] != 1 || idx1->ne[2] != 1 || idx1->ne[3] != 1) {
        return false;
    }
    if (sc0->type != GGML_TYPE_F32 || sc1->type != GGML_TYPE_F32 ||
            !sc0->data || !sc1->data || !idx0->data || !idx1->data) {
        return false;
    }
    if (!ggml_is_contiguous(sc0) || !ggml_is_contiguous(sc1) ||
            !ggml_is_contiguous(idx0) || !ggml_is_contiguous(idx1)) {
        return false;
    }
    if (sc0->nb[0] != sizeof(float) || sc1->nb[0] != sizeof(float) ||
            idx0->nb[0] != sizeof(int32_t) || idx1->nb[0] != sizeof(int32_t) ||
            sc0->nb[0] > sc0->nb[1] || sc0->nb[1] > sc0->nb[2] || sc0->nb[2] > sc0->nb[3] ||
            sc1->nb[0] > sc1->nb[1] || sc1->nb[1] > sc1->nb[2] || sc1->nb[2] > sc1->nb[3]) {
        return false;
    }
    for (const ggml_tensor * sc : { sc0, sc1 }) {
        const ggml_tensor * q = sc->src[0];
        const ggml_tensor * kk = sc->src[1];
        const ggml_tensor * w = sc->src[2];
        const ggml_tensor * m = sc->src[3];
        if (!q || !kk || !w || !m) {
            return false;
        }
        if (q->ne[3] != 1 || kk->ne[3] != 1 || w->ne[3] != 1 || m->ne[3] != 1) {
            return false;
        }
        if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16) {
            return false;
        }
        if (q->ne[2] != sc->ne[1] || w->ne[1] != sc->ne[1] || m->ne[1] != sc->ne[1]) {
            return false;
        }
        if (q->nb[0] != ggml_type_size(q->type) || kk->nb[0] != ggml_type_size(kk->type) ||
                w->nb[0] != ggml_type_size(w->type) || m->nb[0] != ggml_type_size(m->type)) {
            return false;
        }
    }
    if (!ggml_cuda_lightning_indexer_supported(ctx0->device, sc0) ||
            !ggml_cuda_lightning_indexer_supported(ctx1->device, sc1)) {
        return false;
    }
    if (k3_tensor_used_after(cg0, k + 2, sc0) || k3_tensor_used_after(cg1, k + 2, sc1)) {
        return false;
    }
    return true;
}

static void k3_par_submit_graph_launch(
        ggml_backend_cuda_comm_context * comm_ctx,
        ggml_backend_cuda_context * ctx0,
        ggml_backend_cuda_context * ctx1,
        cudaGraphExec_t exec0,
        cudaGraphExec_t exec1) {
#ifdef USE_CUDA_GRAPH
    if (!k3_par_enabled()) {
        ggml_cuda_set_device(ctx0->device);
        CUDA_CHECK(cudaGraphLaunch(exec0, ctx0->stream()));
        ggml_cuda_set_device(ctx1->device);
        CUDA_CHECK(cudaGraphLaunch(exec1, ctx1->stream()));
        return;
    }
    cudaGraphExec_t exec1_tmp = exec1;
    const cudaError_t err1 = k3_par_submit_and_run(
        comm_ctx, k3_par_singleton::GRAPH_LAUNCH, ctx1, nullptr, &exec1_tmp, ctx1->stream(), nullptr,
        [&]() {
            ggml_cuda_set_device(ctx0->device);
            CUDA_CHECK(cudaGraphLaunch(exec0, ctx0->stream()));
        });
    CUDA_CHECK(err1);
#else
    GGML_UNUSED(comm_ctx); GGML_UNUSED(ctx0); GGML_UNUSED(ctx1); GGML_UNUSED(exec0); GGML_UNUSED(exec1);
#endif
}

static size_t ggml_backend_cuda_comm_k3_small_max_bytes(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return 0;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->k3_ctx ? ggml_cuda_k3_small_max_bytes(comm_ctx->k3_ctx) : 0;
}

static ggml_cgraph k3_graph_view(const ggml_cgraph * cgraph0, int i0, int i1) {
    ggml_cgraph cgraph = {};
    cgraph.size             = 0;
    cgraph.n_nodes          = i1 - i0;
    cgraph.n_leafs          = 0;
    cgraph.nodes            = cgraph0->nodes + i0;
    cgraph.grads            = nullptr;
    cgraph.grad_accs        = nullptr;
    cgraph.leafs            = nullptr;
    cgraph.use_counts       = cgraph0->use_counts;
    cgraph.visited_hash_set = cgraph0->visited_hash_set;
    cgraph.order            = cgraph0->order;
    cgraph.uid              = 0;
    return cgraph;
}

static bool ggml_backend_cuda_comm_k3_eval_eager_pair_ex(
        void * comm_ctx_v,
        ggml_cgraph * cg0,
        ggml_cgraph * cg1,
        bool (*before_ag_cb)(void *),
        void * before_ag_ud) {
    if (comm_ctx_v == nullptr || cg0 == nullptr || cg1 == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->backends.size() < 2) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);

    ggml_cuda_set_device(ctx0->device);
    ggml_cuda_prepare_planar_cgraph(ctx0, cg0, true);
    ggml_cuda_set_device(ctx1->device);
    ggml_cuda_prepare_planar_cgraph(ctx1, cg1, true);

    auto eval_pair_raw = [&](ggml_cgraph * a0, ggml_cgraph * a1) {
        if (!k3_par_eager_enabled() || ggml_cuda_op_profile_level() > 0) {
            ggml_cuda_set_device(ctx0->device);
            ctx0->a16_cache_clear();
            ggml_cuda_fn_act_clear(*ctx0);
            ctx0->f16_src1_cache_clear();
            ctx0->q8_cache_clear();
            ctx0->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx0, a0, false, false, nullptr);
            ctx0->convert_scratch_clear();
            ctx0->a16_cache_clear();
            ggml_cuda_fn_act_clear(*ctx0);
            ctx0->f16_src1_cache_clear();
            ctx0->q8_cache_clear();
            ctx0->gdn_rep_gather_clear();

            ggml_cuda_set_device(ctx1->device);
            ctx1->a16_cache_clear();
            ggml_cuda_fn_act_clear(*ctx1);
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx1, a1, false, false, nullptr);
            ctx1->convert_scratch_clear();
            ctx1->a16_cache_clear();
            ggml_cuda_fn_act_clear(*ctx1);
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
            return;
        }
        k3_par_submit_and_run(
            comm_ctx, k3_par_singleton::EAGER_EVAL, ctx1, nullptr, nullptr, nullptr, a1,
            [&]() {
                ggml_cuda_set_device(ctx0->device);
                ctx0->a16_cache_clear();
                ggml_cuda_fn_act_clear(*ctx0);
                ctx0->f16_src1_cache_clear();
                ctx0->q8_cache_clear();
                ctx0->gdn_rep_gather_clear();
                ggml_cuda_graph_evaluate_and_capture(ctx0, a0, false, false, nullptr);
                ctx0->convert_scratch_clear();
                ctx0->a16_cache_clear();
                ggml_cuda_fn_act_clear(*ctx0);
                ctx0->f16_src1_cache_clear();
                ctx0->q8_cache_clear();
                ctx0->gdn_rep_gather_clear();
            });
    };

    int shard_mode = k3_shard_indexer_mode();
    if (shard_mode == 6 && (comm_ctx->k3_ctx == nullptr || comm_ctx->k3_rank < 0 || comm_ctx->k3_rank >= 3)) {
        shard_mode = 2;
    }
    if (shard_mode == 0 || ggml_cuda_op_profile_level() > 0 ||
            cg0->n_nodes != cg1->n_nodes || cg0->n_nodes < 2) {
        eval_pair_raw(cg0, cg1);
        return true;
    }

    const int n_nodes = cg0->n_nodes;
    int seg_start = 0;
    for (int k = 0; k + 1 < n_nodes; ++k) {
        if (!k3_indexer_pair_shardable(ctx0, ctx1, cg0, cg1, k)) {
            continue;
        }
        ggml_tensor * sc0  = cg0->nodes[k];
        ggml_tensor * idx0 = cg0->nodes[k + 1];
        ggml_tensor * sc1  = cg1->nodes[k];
        ggml_tensor * idx1 = cg1->nodes[k + 1];

        const int64_t n_rows  = sc0->ne[1];
        const int64_t row_len = idx0->ne[0];
        const bool    use_u16 = (sc0->ne[0] <= 65536);

        int use_mode = shard_mode;
        int64_t r0_off[3] = {}, r0_cnt[3] = {}, r1_off[3] = {}, r1_cnt[3] = {};
        if (use_mode == 6) {
            const int64_t base = n_rows / 3;
            const int64_t rem  = n_rows % 3;
            int64_t off = 0;
            int64_t max_node_rows = 0;
            for (int r = 0; r < 3; ++r) {
                const int64_t ncnt = base + (r < rem ? 1 : 0);
                r0_off[r] = off;
                r0_cnt[r] = (ncnt + 1) / 2;
                r1_off[r] = off + r0_cnt[r];
                r1_cnt[r] = ncnt - r0_cnt[r];
                off += ncnt;
                if (ncnt > max_node_rows) {
                    max_node_rows = ncnt;
                }
            }
            const size_t max_node_bytes = (size_t) max_node_rows * (size_t) row_len * (use_u16 ? 2u : 4u);
            if (max_node_bytes > ggml_cuda_k3_large_max_bytes(comm_ctx->k3_ctx) / 3u) {
                use_mode = 2;
            }
        }

        if (k > seg_start) {
            ggml_cgraph sub0 = k3_graph_view(cg0, seg_start, k);
            ggml_cgraph sub1 = k3_graph_view(cg1, seg_start, k);
            eval_pair_raw(&sub0, &sub1);
        }

        const int32_t kv_hint = ggml_cuda_get_kv_valid_hint();
        if (kv_hint > 0 && kv_hint <= row_len) {
            // Valid KV fits inside top-k width: all GPUs produce identical iota [0..row_len-1],
            // so skip lightning_indexer and IDX-AG / P2P swap. Still invoke before_ag_cb to
            // finish any overlapped AR from the prior subgraph before tail0/tail1 run.
            ggml_cuda_set_device(ctx0->device);
            ggml_cuda_op_top_k(*ctx0, idx0);
            ggml_cuda_set_device(ctx1->device);
            ggml_cuda_op_top_k(*ctx1, idx1);
            if (before_ag_cb != nullptr && !before_ag_cb(before_ag_ud)) {
                return false;
            }
            seg_start = k + 2;
            ++k; // skip idx node
            continue;
        }

        if (use_mode == 6) {
            const int rank = comm_ctx->k3_rank;
            if (r0_cnt[rank] > 0) {
                ggml_cuda_set_device(ctx0->device);
                GGML_ASSERT(ggml_cuda_op_lightning_indexer_slice(*ctx0, sc0, r0_off[rank], r0_cnt[rank]));
                GGML_ASSERT(ggml_cuda_op_top_k_slice(*ctx0, idx0, r0_off[rank], r0_cnt[rank]));
            }
            if (r1_cnt[rank] > 0) {
                ggml_cuda_set_device(ctx1->device);
                GGML_ASSERT(ggml_cuda_op_lightning_indexer_slice(*ctx1, sc1, r1_off[rank], r1_cnt[rank]));
                GGML_ASSERT(ggml_cuda_op_top_k_slice(*ctx1, idx1, r1_off[rank], r1_cnt[rank]));
            }
            if (before_ag_cb != nullptr && !before_ag_cb(before_ag_ud)) {
                return false;
            }
            if (!ggml_cuda_k3_allgather_rows_i32(
                    comm_ctx->k3_ctx,
                    (int32_t *) idx0->data, (int32_t *) idx1->data,
                    row_len, n_rows,
                    r0_off, r0_cnt, r1_off, r1_cnt,
                    use_u16,
                    ctx0->stream(), ctx1->stream())) {
                return false;
            }
        } else {
            const int64_t l0_off = 0;
            const int64_t l0_cnt = n_rows / 2;
            const int64_t l1_off = l0_cnt;
            const int64_t l1_cnt = n_rows - l0_cnt;
            if (l0_cnt > 0) {
                ggml_cuda_set_device(ctx0->device);
                GGML_ASSERT(ggml_cuda_op_lightning_indexer_slice(*ctx0, sc0, l0_off, l0_cnt));
                GGML_ASSERT(ggml_cuda_op_top_k_slice(*ctx0, idx0, l0_off, l0_cnt));
            }
            if (l1_cnt > 0) {
                ggml_cuda_set_device(ctx1->device);
                GGML_ASSERT(ggml_cuda_op_lightning_indexer_slice(*ctx1, sc1, l1_off, l1_cnt));
                GGML_ASSERT(ggml_cuda_op_top_k_slice(*ctx1, idx1, l1_off, l1_cnt));
            }
            if (!k3_local_p2p_swap_rows_i32(
                    ctx0, ctx1,
                    (int32_t *) idx0->data, (int32_t *) idx1->data,
                    row_len, l0_off, l0_cnt, l1_off, l1_cnt)) {
                // Fallback if P2P is unavailable: run full mirrored ops.
                ggml_cuda_set_device(ctx0->device);
                ggml_cuda_lightning_indexer(*ctx0, sc0);
                ggml_cuda_op_top_k(*ctx0, idx0);
                ggml_cuda_set_device(ctx1->device);
                ggml_cuda_lightning_indexer(*ctx1, sc1);
                ggml_cuda_op_top_k(*ctx1, idx1);
            }
        }

        seg_start = k + 2;
        ++k; // skip idx node
    }

    if (seg_start == 0) {
        eval_pair_raw(cg0, cg1);
    } else if (seg_start < n_nodes) {
        ggml_cgraph tail0 = k3_graph_view(cg0, seg_start, n_nodes);
        ggml_cgraph tail1 = k3_graph_view(cg1, seg_start, n_nodes);
        eval_pair_raw(&tail0, &tail1);
    }
    return true;
}

static bool ggml_backend_cuda_comm_k3_eval_eager_pair(
        void * comm_ctx_v,
        ggml_cgraph * cg0,
        ggml_cgraph * cg1) {
    return ggml_backend_cuda_comm_k3_eval_eager_pair_ex(comm_ctx_v, cg0, cg1, nullptr, nullptr);
}

static bool ggml_backend_cuda_comm_k3_large_submit(
        void * comm_ctx_v,
        ggml_tensor * t0,
        ggml_tensor * t1,
        void * req_buf,
        size_t req_buf_sz) {
    if (comm_ctx_v == nullptr || t0 == nullptr || t1 == nullptr || req_buf == nullptr ||
            req_buf_sz < sizeof(ggml_cuda_k3_large_req)) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    const int64_t ne = ggml_nelements(t0);
    if (ne <= 0 || t0->type != t1->type || ggml_nelements(t1) != ne ||
            (t0->type != GGML_TYPE_F32 && t0->type != GGML_TYPE_F16) ||
            !ggml_is_contiguously_allocated(t0) || !ggml_is_contiguously_allocated(t1) ||
            (t0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (t1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const size_t small_max = ggml_cuda_k3_small_max_bytes(comm_ctx->k3_ctx);
    const bool fp16_wire   = ggml_cuda_k3_fp16_wire(comm_ctx->k3_ctx);
    const size_t elem_sz   = (t0->type == GGML_TYPE_F16 || fp16_wire) ? 2u : 4u;
    if ((size_t) ne * elem_sz <= small_max) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    return ggml_cuda_k3_allreduce_large_submit(
        comm_ctx->k3_ctx,
        t0->data, t1->data,
        t0->data, t1->data,
        (size_t) ne,
        t0->type == GGML_TYPE_F32,
        ctx0->stream(), ctx1->stream(),
        (ggml_cuda_k3_large_req *) req_buf);
}

static bool ggml_backend_cuda_comm_k3_large_wait(
        void * comm_ctx_v,
        void * req_buf) {
    if (comm_ctx_v == nullptr || req_buf == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    return ggml_cuda_k3_allreduce_large_wait(
        comm_ctx->k3_ctx,
        (ggml_cuda_k3_large_req *) req_buf,
        ctx0->stream(), ctx1->stream());
}

static bool ggml_backend_cuda_comm_k3_sg_check(
        void * comm_ctx_v,
        ggml_cgraph ** cgraphs0,
        ggml_cgraph ** cgraphs1,
        size_t n_sg,
        ggml_tensor ** ar_t0,
        ggml_tensor ** ar_t1) {
#ifdef USE_CUDA_GRAPH
    if (comm_ctx_v == nullptr || cgraphs0 == nullptr || cgraphs1 == nullptr || n_sg == 0) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx == nullptr || ggml_cuda_op_profile_level() > 0) {
        return false;
    }
    static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
    static const bool pre_volta = getenv("GGML_CUDA_GRAPHS_PRE_VOLTA") != nullptr && atoi(getenv("GGML_CUDA_GRAPHS_PRE_VOLTA")) != 0;
    if (disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled()) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    if ((ggml_cuda_info().devices[ctx0->device].cc < GGML_CUDA_CC_VOLTA ||
         ggml_cuda_info().devices[ctx1->device].cc < GGML_CUDA_CC_VOLTA) && !pre_volta) {
        return false;
    }
    static const bool sg_debug = getenv("GGML_META_K3_SG_DEBUG") != nullptr && atoi(getenv("GGML_META_K3_SG_DEBUG")) != 0;
    static int sg_debug_cnt = 0;
    const bool log_sg = sg_debug && n_sg <= 16 && sg_debug_cnt < 8;
    // Check wire_bytes <= small_max BEFORE scanning all 202 subgraphs for CUDA graph compatibility.
    const size_t small_max = ggml_cuda_k3_small_max_bytes(comm_ctx->k3_ctx);
    const bool fp16_wire   = ggml_cuda_k3_fp16_wire(comm_ctx->k3_ctx);
    for (size_t i = 0; i + 1 < n_sg; ++i) {
        ggml_tensor * t0 = ar_t0 ? ar_t0[i] : nullptr;
        ggml_tensor * t1 = ar_t1 ? ar_t1[i] : nullptr;
        if (t0 == nullptr || t1 == nullptr) {
            if (log_sg) {
                fprintf(stderr, "[K3_SG_DEBUG] n_sg=%zu fail sg=%zu null t0=%p t1=%p\n", n_sg, i, (void *) t0, (void *) t1);
                sg_debug_cnt++;
            }
            return false;
        }
        const int64_t ne = ggml_nelements(t0);
        if (ne == 0) {
            continue;
        }
        const ggml_type type = t0->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_F16) ||
                t1->type != type || ggml_nelements(t1) != ne ||
                !ggml_is_contiguously_allocated(t0) || !ggml_is_contiguously_allocated(t1)) {
            if (log_sg) {
                fprintf(stderr, "[K3_SG_DEBUG] n_sg=%zu fail sg=%zu type=%d/%d ne=%lld/%lld contig=%d/%d name=%s\n",
                        n_sg, i, (int) type, (int) t1->type, (long long) ne, (long long) ggml_nelements(t1),
                        (int) ggml_is_contiguously_allocated(t0), (int) ggml_is_contiguously_allocated(t1), t0->name);
                sg_debug_cnt++;
            }
            return false;
        }
        const size_t elem_sz = (type == GGML_TYPE_F16 || fp16_wire) ? 2u : 4u;
        if ((size_t) ne * elem_sz > small_max) {
            if (log_sg) {
                fprintf(stderr, "[K3_SG_DEBUG] n_sg=%zu fail sg=%zu wire_bytes=%zu > small_max=%zu ne=%lld type=%d name=%s\n",
                        n_sg, i, (size_t) ne * elem_sz, small_max, (long long) ne, (int) type, t0->name);
                sg_debug_cnt++;
            }
            return false;
        }
    }
    auto debug_log_compat = [&](const char * side, size_t i, ggml_cgraph * cg) {
        if (!log_sg) {
            return;
        }
        if (cg == nullptr) {
            fprintf(stderr, "[K3_SG_DEBUG] n_sg=%zu fail %s sg=%zu cgraph=null\n", n_sg, side, i);
            sg_debug_cnt++;
            return;
        }
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        for (int ni = 0; ni < cg->n_nodes; ++ni) {
            ggml_tensor * node = cg->nodes[ni];
            if (!ggml_cuda_is_view_or_noop(node) && node->op == GGML_OP_MUL_MAT_ID &&
                    ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                fprintf(stderr, "[K3_SG_DEBUG] n_sg=%zu fail %s sg=%zu n_nodes=%d node=%d op=%s type=%d name=%s\n",
                        n_sg, side, i, cg->n_nodes, ni, ggml_op_name(node->op), (int) node->type, node->name);
                sg_debug_cnt++;
                return;
            }
        }
        fprintf(stderr, "[K3_SG_DEBUG] n_sg=%zu fail %s sg=%zu n_nodes=%d reason=unknown\n", n_sg, side, i, cg->n_nodes);
        sg_debug_cnt++;
    };
    ggml_cuda_set_device(ctx0->device);
    for (size_t i = 0; i < n_sg; ++i) {
        if (cgraphs0[i] == nullptr || !ggml_cuda_graph_check_compability(cgraphs0[i])) {
            debug_log_compat("d0", i, cgraphs0[i]);
            return false;
        }
    }
    ggml_cuda_set_device(ctx1->device);
    for (size_t i = 0; i < n_sg; ++i) {
        if (cgraphs1[i] == nullptr || !ggml_cuda_graph_check_compability(cgraphs1[i])) {
            debug_log_compat("d1", i, cgraphs1[i]);
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(cgraphs0); GGML_UNUSED(cgraphs1);
    GGML_UNUSED(n_sg); GGML_UNUSED(ar_t0); GGML_UNUSED(ar_t1);
    return false;
#endif
}

static bool ggml_backend_cuda_comm_k3_sg_eval_eager(
        void * comm_ctx_v,
        ggml_cgraph ** cgraphs0,
        ggml_cgraph ** cgraphs1,
        size_t n_sg,
        ggml_tensor ** ar_t0,
        ggml_tensor ** ar_t1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx || !comm_ctx->k3_ctx) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    for (size_t i = 0; i < n_sg; ++i) {
        ggml_cuda_set_device(ctx0->device);
        ggml_cuda_prepare_planar_cgraph(ctx0, cgraphs0[i], true);
        ggml_cuda_expert_cache_prepare(*ctx0, cgraphs0[i]);
        ggml_cuda_set_device(ctx1->device);
        ggml_cuda_prepare_planar_cgraph(ctx1, cgraphs1[i], true);
        ggml_cuda_expert_cache_prepare(*ctx1, cgraphs1[i]);
    }
    ggml_cuda_set_device(ctx0->device);
    ggml_cuda_expert_cache_wait(*ctx0);
    ggml_cuda_set_device(ctx1->device);
    ggml_cuda_expert_cache_wait(*ctx1);
    const bool use_par_eager = k3_par_eager_enabled();
    for (size_t i = 0; i < n_sg; ++i) {
        if (use_par_eager) {
            k3_par_submit_and_run(
                comm_ctx, k3_par_singleton::EAGER_EVAL, ctx1, nullptr, nullptr, nullptr, cgraphs1[i],
                [&]() {
                    ggml_cuda_set_device(ctx0->device);
                    ctx0->a16_cache_clear();
                    ctx0->f16_src1_cache_clear();
                    ctx0->q8_cache_clear();
                    ctx0->gdn_rep_gather_clear();
                    ggml_cuda_graph_evaluate_and_capture(ctx0, cgraphs0[i], false, false, nullptr);
                    ctx0->convert_scratch_clear();
                    ctx0->a16_cache_clear();
                    ctx0->f16_src1_cache_clear();
                    ctx0->q8_cache_clear();
                    ctx0->gdn_rep_gather_clear();
                });
        } else {
            ggml_cuda_set_device(ctx0->device);
            ctx0->a16_cache_clear();
            ctx0->f16_src1_cache_clear();
            ctx0->q8_cache_clear();
            ctx0->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx0, cgraphs0[i], false, false, nullptr);
            ctx0->convert_scratch_clear();
            ctx0->a16_cache_clear();
            ctx0->f16_src1_cache_clear();
            ctx0->q8_cache_clear();
            ctx0->gdn_rep_gather_clear();

            ggml_cuda_set_device(ctx1->device);
            ctx1->a16_cache_clear();
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx1, cgraphs1[i], false, false, nullptr);
            ctx1->convert_scratch_clear();
            ctx1->a16_cache_clear();
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
        }

        if (i + 1 < n_sg) {
            ggml_tensor * tmp_nodes[6] = {};
            tmp_nodes[comm_ctx->k3_slot0] = ar_t0[i];
            tmp_nodes[comm_ctx->k3_slot1] = ar_t1[i];
            if (!ggml_backend_cuda_comm_try_allreduce_k3(comm_ctx, tmp_nodes)) {
                return false;
            }
        }
    }
    return true;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(cgraphs0); GGML_UNUSED(cgraphs1);
    GGML_UNUSED(n_sg); GGML_UNUSED(ar_t0); GGML_UNUSED(ar_t1);
    return false;
#endif
}

#ifdef USE_CUDA_GRAPH
static bool k3_sg_ar_overlap_enabled() {
    static const bool enabled = getenv("GGML_CUDA_K3_SG_AR_OVERLAP") == nullptr ||
                                atoi(getenv("GGML_CUDA_K3_SG_AR_OVERLAP")) != 0;
    return enabled;
}

static bool k3_sg_ov_ensure_init(
        ggml_backend_cuda_comm_context * comm_ctx,
        ggml_backend_cuda_context * ctx0,
        ggml_backend_cuda_context * ctx1) {
    if (!k3_sg_ar_overlap_enabled()) {
        return false;
    }
    if (comm_ctx->k3_sg_ov_inited) {
        return comm_ctx->k3_sg_ov_ok &&
               comm_ctx->k3_sg_ar_dev[0] == ctx0->device &&
               comm_ctx->k3_sg_ar_dev[1] == ctx1->device;
    }
    // Never create streams/events while a capture is active on either stream.
    cudaStreamCaptureStatus cap0 = cudaStreamCaptureStatusNone;
    cudaStreamCaptureStatus cap1 = cudaStreamCaptureStatusNone;
    ggml_cuda_set_device(ctx0->device);
    if (cudaStreamIsCapturing(ctx0->stream(), &cap0) != cudaSuccess || cap0 != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    ggml_cuda_set_device(ctx1->device);
    if (cudaStreamIsCapturing(ctx1->stream(), &cap1) != cudaSuccess || cap1 != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    comm_ctx->k3_sg_ov_inited = true;
    comm_ctx->k3_sg_ov_ok     = false;
    ggml_backend_cuda_context * ctxs[2] = { ctx0, ctx1 };
    bool ok = true;
    for (int s = 0; s < 2 && ok; ++s) {
        const int dev = ctxs[s]->device;
        comm_ctx->k3_sg_ar_dev[s] = dev;
        ggml_cuda_set_device(dev);
        int least_prio = 0, greatest_prio = 0;
        cudaError_t err = cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            greatest_prio = 0;
        }
        err = cudaStreamCreateWithPriority(&comm_ctx->k3_sg_ar_stream[s], cudaStreamNonBlocking, greatest_prio);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            break;
        }
        err = cudaEventCreateWithFlags(&comm_ctx->k3_sg_ev_fork[s], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            break;
        }
        err = cudaEventCreateWithFlags(&comm_ctx->k3_sg_ev_join[s], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            break;
        }
    }
    if (!ok) {
        for (int s = 0; s < 2; ++s) {
            if (comm_ctx->k3_sg_ar_dev[s] >= 0) {
                ggml_cuda_set_device(comm_ctx->k3_sg_ar_dev[s]);
                if (comm_ctx->k3_sg_ev_join[s] != nullptr)   { (void) cudaEventDestroy(comm_ctx->k3_sg_ev_join[s]);   comm_ctx->k3_sg_ev_join[s]   = nullptr; }
                if (comm_ctx->k3_sg_ev_fork[s] != nullptr)   { (void) cudaEventDestroy(comm_ctx->k3_sg_ev_fork[s]);   comm_ctx->k3_sg_ev_fork[s]   = nullptr; }
                if (comm_ctx->k3_sg_ar_stream[s] != nullptr) { (void) cudaStreamDestroy(comm_ctx->k3_sg_ar_stream[s]); comm_ctx->k3_sg_ar_stream[s] = nullptr; }
                comm_ctx->k3_sg_ar_dev[s] = -1;
            }
        }
        return false;
    }
    comm_ctx->k3_sg_ov_ok = true;
    return true;
}

static int k3_sg_count_indep_prefix(
        const ggml_backend_cuda_context * cuda_ctx,
        const ggml_cgraph * cg,
        const ggml_tensor * target) {
    if (cg == nullptr || target == nullptr || ggml_is_empty(target)) {
        return 0;
    }
    int count = 0;
    for (int i = 0; i < cg->n_nodes; ++i) {
        const ggml_tensor * node = cg->nodes[i];
        if (node == nullptr || ggml_cuda_is_view_or_noop(node) ||
                (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (k3_sg_wait_needed_at(cuda_ctx, cg, i, target)) {
            break;
        }
        ++count;
    }
    return count;
}
#endif // USE_CUDA_GRAPH

static bool k3_p2p_idx_ensure_init(
        ggml_backend_cuda_comm_context * comm_ctx,
        ggml_backend_cuda_context * ctx0,
        ggml_backend_cuda_context * ctx1) {
    if (comm_ctx->k3_p2p_idx_inited) {
        return comm_ctx->k3_p2p_idx_ok;
    }
    comm_ctx->k3_p2p_idx_inited = true;
    comm_ctx->k3_p2p_idx_ok     = false;
    const int d0 = ctx0->device;
    const int d1 = ctx1->device;
    if (d0 == d1) {
        return false;
    }
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, d0, d1) != cudaSuccess ||
            cudaDeviceCanAccessPeer(&can10, d1, d0) != cudaSuccess ||
            !can01 || !can10) {
        (void) cudaGetLastError();
        return false;
    }
    auto enable_p2p = [](int src, int dst) -> bool {
        ggml_cuda_set_device(src);
        const cudaError_t e = cudaDeviceEnablePeerAccess(dst, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            return true;
        }
        return e == cudaSuccess;
    };
    if (!enable_p2p(d0, d1) || !enable_p2p(d1, d0)) {
        return false;
    }
    const size_t nbytes = (size_t) ggml_backend_cuda_comm_context::K3_P2P_IDX_SLOTS * sizeof(uint32_t);
    int devs[2] = { d0, d1 };
    bool ok = true;
    for (int s = 0; s < 2; ++s) {
        ggml_cuda_set_device(devs[s]);
        comm_ctx->k3_p2p_idx_dev[s] = devs[s];
        if (cudaMalloc(&comm_ctx->k3_p2p_idx_gen[s], nbytes) != cudaSuccess ||
                cudaMalloc(&comm_ctx->k3_p2p_idx_flag[s], nbytes) != cudaSuccess ||
                cudaMemset(comm_ctx->k3_p2p_idx_gen[s], 0, nbytes) != cudaSuccess ||
                cudaMemset(comm_ctx->k3_p2p_idx_flag[s], 0, nbytes) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            break;
        }
    }
    if (!ok) {
        for (int s = 0; s < 2; ++s) {
            if (comm_ctx->k3_p2p_idx_dev[s] >= 0) {
                ggml_cuda_set_device(comm_ctx->k3_p2p_idx_dev[s]);
                if (comm_ctx->k3_p2p_idx_gen[s] != nullptr)  { (void) cudaFree(comm_ctx->k3_p2p_idx_gen[s]);  comm_ctx->k3_p2p_idx_gen[s]  = nullptr; }
                if (comm_ctx->k3_p2p_idx_flag[s] != nullptr) { (void) cudaFree(comm_ctx->k3_p2p_idx_flag[s]); comm_ctx->k3_p2p_idx_flag[s] = nullptr; }
                comm_ctx->k3_p2p_idx_dev[s] = -1;
            }
        }
        return false;
    }
    comm_ctx->k3_p2p_idx_ok = true;
    return true;
}

static bool k3_sg_eval_with_p2p_shard_indexer(
        ggml_backend_cuda_comm_context * comm_ctx,
        ggml_backend_cuda_context * ctx0,
        ggml_backend_cuda_context * ctx1,
        ggml_cgraph * cg0,
        ggml_cgraph * cg1,
        k3_sg_ar_overlap_state * ov0,
        k3_sg_ar_overlap_state * ov1,
        int & p2p_slot) {
    static const bool p2p_shard_enabled = getenv("GGML_CUDA_K3_SG_P2P_SHARD_INDEXER") == nullptr ||
                                          atoi(getenv("GGML_CUDA_K3_SG_P2P_SHARD_INDEXER")) != 0;
    static const bool topk_kv_clamp     = getenv("GGML_CUDA_TOPK_SM60_KV_CLAMP") == nullptr ||
                                          atoi(getenv("GGML_CUDA_TOPK_SM60_KV_CLAMP")) != 0;
    if (!p2p_shard_enabled || !comm_ctx->k3_p2p_idx_ok ||
            cg0->n_nodes != cg1->n_nodes || cg0->n_nodes < 2 ||
            p2p_slot >= ggml_backend_cuda_comm_context::K3_P2P_IDX_SLOTS) {
        return false;
    }
    const int n_nodes = cg0->n_nodes;
    int seg_start = 0;
    bool sharded_any = false;
    for (int k = 0; k + 1 < n_nodes; ++k) {
        if (p2p_slot >= ggml_backend_cuda_comm_context::K3_P2P_IDX_SLOTS) {
            break;
        }
        if (!k3_indexer_pair_shardable(ctx0, ctx1, cg0, cg1, k, /*min_rows=*/2)) {
            continue;
        }
        ggml_tensor * sc0  = cg0->nodes[k];
        ggml_tensor * idx0 = cg0->nodes[k + 1];
        ggml_tensor * sc1  = cg1->nodes[k];
        ggml_tensor * idx1 = cg1->nodes[k + 1];
        const int64_t n_rows  = sc0->ne[1];
        const int64_t row_len = idx0->ne[0];
        if (n_rows < 2 || n_rows > 8 || row_len < 1 || row_len > 2048 || sc0->ne[0] <= row_len) {
            continue;
        }
        sharded_any = true;
        if (k > seg_start) {
            ggml_cgraph pre0 = k3_graph_view(cg0, seg_start, k);
            ggml_cgraph pre1 = k3_graph_view(cg1, seg_start, k);
            ggml_cuda_set_device(ctx0->device);
            ggml_cuda_graph_evaluate_and_capture(ctx0, &pre0, false, false, nullptr, (ov0 && ov0->pending) ? ov0 : nullptr);
            ggml_cuda_set_device(ctx1->device);
            ggml_cuda_graph_evaluate_and_capture(ctx1, &pre1, false, false, nullptr, (ov1 && ov1->pending) ? ov1 : nullptr);
        }
        if (ov0) { k3_sg_ov_join(ctx0, ov0); }
        if (ov1) { k3_sg_ov_join(ctx1, ov1); }

        const int64_t n0 = n_rows / 2;
        const int64_t n1 = n_rows - n0;
        const int32_t skip_le = topk_kv_clamp ? (int32_t) row_len : 0;
        const int slot = p2p_slot++;

        ggml_cuda_set_device(ctx0->device);
        GGML_ASSERT(ggml_cuda_op_lightning_indexer_slice(*ctx0, sc0, 0, n0, skip_le));
        GGML_ASSERT(ggml_cuda_op_top_k_slice(*ctx0, idx0, 0, n0));
        ggml_cuda_k3_launch_p2p_swap_rows_i32(
            (int32_t *) idx1->data,
            (const int32_t *) idx0->data,
            n0 * row_len,
            &comm_ctx->k3_p2p_idx_gen[0][slot],
            &comm_ctx->k3_p2p_idx_flag[1][slot],
            &comm_ctx->k3_p2p_idx_flag[0][slot],
            ctx0->stream());

        ggml_cuda_set_device(ctx1->device);
        GGML_ASSERT(ggml_cuda_op_lightning_indexer_slice(*ctx1, sc1, n0, n1, skip_le));
        GGML_ASSERT(ggml_cuda_op_top_k_slice(*ctx1, idx1, n0, n1));
        ggml_cuda_k3_launch_p2p_swap_rows_i32(
            (int32_t *) idx0->data + n0 * row_len,
            (const int32_t *) idx1->data + n0 * row_len,
            n1 * row_len,
            &comm_ctx->k3_p2p_idx_gen[1][slot],
            &comm_ctx->k3_p2p_idx_flag[0][slot],
            &comm_ctx->k3_p2p_idx_flag[1][slot],
            ctx1->stream());

        seg_start = k + 2;
        ++k;
    }
    if (!sharded_any) {
        return false;
    }
    if (seg_start < n_nodes) {
        ggml_cgraph tail0 = k3_graph_view(cg0, seg_start, n_nodes);
        ggml_cgraph tail1 = k3_graph_view(cg1, seg_start, n_nodes);
        ggml_cuda_set_device(ctx0->device);
        ggml_cuda_graph_evaluate_and_capture(ctx0, &tail0, false, false, nullptr, nullptr);
        ggml_cuda_set_device(ctx1->device);
        ggml_cuda_graph_evaluate_and_capture(ctx1, &tail1, false, false, nullptr, nullptr);
    }
    return true;
}

static bool ggml_backend_cuda_comm_k3_sg_capture_launch(
        void * comm_ctx_v,
        ggml_cgraph ** cgraphs0,
        ggml_cgraph ** cgraphs1,
        size_t n_sg,
        ggml_tensor ** ar_t0,
        ggml_tensor ** ar_t1,
        void ** out_exec0,
        void ** out_exec1,
        uint32_t * out_n_ars,
        uint64_t * out_epoch0,
        uint64_t * out_epoch1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx || !comm_ctx->k3_ctx || !out_exec0 || !out_exec1 || !out_n_ars || !out_epoch0 || !out_epoch1) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);

    // Lazily create high-priority AR streams and events strictly BEFORE graph capture begins.
    const bool ov_ready = k3_sg_ov_ensure_init(comm_ctx, ctx0, ctx1);
    (void) k3_p2p_idx_ensure_init(comm_ctx, ctx0, ctx1);
    int p2p_idx_slot = 0;

    // Repack planar dense/PMX4 weights and pre-allocate activation slots strictly BEFORE graph capture begins.
    for (size_t i = 0; i < n_sg; ++i) {
        ggml_cuda_set_device(ctx0->device);
        ggml_cuda_prepare_planar_cgraph(ctx0, cgraphs0[i], true);
        ggml_cuda_expert_cache_prepare(*ctx0, cgraphs0[i]);
        ggml_cuda_set_device(ctx1->device);
        ggml_cuda_prepare_planar_cgraph(ctx1, cgraphs1[i], true);
        ggml_cuda_expert_cache_prepare(*ctx1, cgraphs1[i]);
    }
    ggml_cuda_set_device(ctx0->device);
    ggml_cuda_expert_cache_wait(*ctx0);
    ggml_cuda_set_device(ctx1->device);
    ggml_cuda_expert_cache_wait(*ctx1);

    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }

    ggml_cuda_set_device(ctx0->device);
    ctx0->sync_kv_valid_hint_async(ctx0->stream());
    CUDA_CHECK(cudaStreamBeginCapture(ctx0->stream(), cudaStreamCaptureModeRelaxed));
    ggml_cuda_set_device(ctx1->device);
    ctx1->sync_kv_valid_hint_async(ctx1->stream());
    CUDA_CHECK(cudaStreamBeginCapture(ctx1->stream(), cudaStreamCaptureModeRelaxed));

    bool ok = true;
    uint32_t n_ars = 0;
    uint32_t n_ov_ars = 0;
    k3_sg_ar_overlap_state ov0{};
    k3_sg_ar_overlap_state ov1{};
    ov0.ev_join   = ov_ready ? comm_ctx->k3_sg_ev_join[0]   : nullptr;
    ov0.ar_stream = ov_ready ? comm_ctx->k3_sg_ar_stream[0] : nullptr;
    ov1.ev_join   = ov_ready ? comm_ctx->k3_sg_ev_join[1]   : nullptr;
    ov1.ar_stream = ov_ready ? comm_ctx->k3_sg_ar_stream[1] : nullptr;

    for (size_t i = 0; i < n_sg; ++i) {
        ggml_cuda_set_device(ctx0->device);
        ctx0->a16_cache_clear();
        ggml_cuda_fn_act_clear(*ctx0);
        ctx0->f16_src1_cache_clear();
        ctx0->q8_cache_clear();
        ctx0->gdn_rep_gather_clear();
        ggml_cuda_set_device(ctx1->device);
        ctx1->a16_cache_clear();
        ggml_cuda_fn_act_clear(*ctx1);
        ctx1->f16_src1_cache_clear();
        ctx1->q8_cache_clear();
        ctx1->gdn_rep_gather_clear();

        if (!k3_sg_eval_with_p2p_shard_indexer(
                comm_ctx, ctx0, ctx1, cgraphs0[i], cgraphs1[i],
                ov0.pending ? &ov0 : nullptr, ov1.pending ? &ov1 : nullptr, p2p_idx_slot)) {
            ggml_cuda_set_device(ctx0->device);
            ggml_cuda_graph_evaluate_and_capture(ctx0, cgraphs0[i], false, false, nullptr, ov0.pending ? &ov0 : nullptr);
            k3_sg_ov_join(ctx0, &ov0);
            ggml_cuda_set_device(ctx1->device);
            ggml_cuda_graph_evaluate_and_capture(ctx1, cgraphs1[i], false, false, nullptr, ov1.pending ? &ov1 : nullptr);
            k3_sg_ov_join(ctx1, &ov1);
        }

        ggml_cuda_set_device(ctx0->device);
        ctx0->convert_scratch_clear();
        ctx0->a16_cache_clear();
        ggml_cuda_fn_act_clear(*ctx0);
        ctx0->f16_src1_cache_clear();
        ctx0->q8_cache_clear();
        ctx0->gdn_rep_gather_clear();

        ggml_cuda_set_device(ctx1->device);
        ctx1->convert_scratch_clear();
        ctx1->a16_cache_clear();
        ggml_cuda_fn_act_clear(*ctx1);
        ctx1->f16_src1_cache_clear();
        ctx1->q8_cache_clear();
        ctx1->gdn_rep_gather_clear();

        if (i + 1 < n_sg) {
            GGML_ASSERT(!ov0.pending && !ov1.pending);
            const int64_t ne = ggml_nelements(ar_t0[i]);
            bool use_ov0 = false;
            bool use_ov1 = false;
            if (ov_ready && ne > 0) {
                use_ov0 = k3_sg_count_indep_prefix(ctx0, cgraphs0[i + 1], ar_t0[i]) >= 1;
                use_ov1 = k3_sg_count_indep_prefix(ctx1, cgraphs1[i + 1], ar_t1[i]) >= 1;
            }
            const bool forked = use_ov0 || use_ov1;

            cudaStream_t s0 = ctx0->stream();
            cudaStream_t s1 = ctx1->stream();
            if (use_ov0) {
                ggml_cuda_set_device(ctx0->device);
                CUDA_CHECK(cudaEventRecord(comm_ctx->k3_sg_ev_fork[0], s0));
                CUDA_CHECK(cudaStreamWaitEvent(comm_ctx->k3_sg_ar_stream[0], comm_ctx->k3_sg_ev_fork[0], 0));
                s0 = comm_ctx->k3_sg_ar_stream[0];
            }
            if (use_ov1) {
                ggml_cuda_set_device(ctx1->device);
                CUDA_CHECK(cudaEventRecord(comm_ctx->k3_sg_ev_fork[1], s1));
                CUDA_CHECK(cudaStreamWaitEvent(comm_ctx->k3_sg_ar_stream[1], comm_ctx->k3_sg_ev_fork[1], 0));
                s1 = comm_ctx->k3_sg_ar_stream[1];
            }

            if (!ggml_backend_cuda_comm_try_allreduce_k3_on_streams(comm_ctx, ar_t0[i], ar_t1[i], s0, s1)) {
                // Close any forked AR streams before exiting capture on error.
                if (use_ov0) {
                    ggml_cuda_set_device(ctx0->device);
                    CUDA_CHECK(cudaEventRecord(comm_ctx->k3_sg_ev_join[0], comm_ctx->k3_sg_ar_stream[0]));
                    CUDA_CHECK(cudaStreamWaitEvent(ctx0->stream(), comm_ctx->k3_sg_ev_join[0], 0));
                }
                if (use_ov1) {
                    ggml_cuda_set_device(ctx1->device);
                    CUDA_CHECK(cudaEventRecord(comm_ctx->k3_sg_ev_join[1], comm_ctx->k3_sg_ar_stream[1]));
                    CUDA_CHECK(cudaStreamWaitEvent(ctx1->stream(), comm_ctx->k3_sg_ev_join[1], 0));
                }
                ok = false;
                break;
            }

            if (use_ov0) {
                ggml_cuda_set_device(ctx0->device);
                CUDA_CHECK(cudaEventRecord(comm_ctx->k3_sg_ev_join[0], comm_ctx->k3_sg_ar_stream[0]));
                ov0.pending = true;
                ov0.target  = ar_t0[i];
            }
            if (use_ov1) {
                ggml_cuda_set_device(ctx1->device);
                CUDA_CHECK(cudaEventRecord(comm_ctx->k3_sg_ev_join[1], comm_ctx->k3_sg_ar_stream[1]));
                ov1.pending = true;
                ov1.target  = ar_t1[i];
            }

            if (ne > 0) {
                n_ars++;
                if (forked) {
                    n_ov_ars++;
                }
            }
        }
    }

    // Guarantee both secondary AR streams are joined back before cudaStreamEndCapture.
    k3_sg_ov_join(ctx0, &ov0);
    k3_sg_ov_join(ctx1, &ov1);

    cudaGraph_t g0 = nullptr;
    cudaGraph_t g1 = nullptr;
    ggml_cuda_set_device(ctx0->device);
    const cudaError_t e0 = cudaStreamEndCapture(ctx0->stream(), &g0);
    ggml_cuda_set_device(ctx1->device);
    const cudaError_t e1 = cudaStreamEndCapture(ctx1->stream(), &g1);

    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }

    if (!ok || e0 != cudaSuccess || e1 != cudaSuccess || g0 == nullptr || g1 == nullptr) {
        if (e0 != cudaSuccess || e1 != cudaSuccess) {
            (void) cudaGetLastError();
        }
        if (g0) CUDA_CHECK(cudaGraphDestroy(g0));
        if (g1) CUDA_CHECK(cudaGraphDestroy(g1));
        return false;
    }

    cudaGraphExec_t exec0 = nullptr;
    cudaGraphExec_t exec1 = nullptr;
    if (k3_par_enabled()) {
        const cudaError_t err1 = k3_par_submit_and_run(
            comm_ctx, k3_par_singleton::GRAPH_INSTANTIATE, ctx1, g1, &exec1, nullptr, nullptr,
            [&]() {
                ggml_cuda_set_device(ctx0->device);
                CUDA_CHECK(cudaGraphInstantiate(&exec0, g0, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g0));
            });
        CUDA_CHECK(err1);
    } else {
        ggml_cuda_set_device(ctx0->device);
        CUDA_CHECK(cudaGraphInstantiate(&exec0, g0, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g0));
        ggml_cuda_set_device(ctx1->device);
        CUDA_CHECK(cudaGraphInstantiate(&exec1, g1, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g1));
    }

    ggml_cuda_set_device(ctx0->device);
    ctx0->sync_kv_valid_hint_async(ctx0->stream());
    ggml_cuda_set_device(ctx1->device);
    ctx1->sync_kv_valid_hint_async(ctx1->stream());
    ggml_cuda_k3_advance_small_seq(comm_ctx->k3_ctx, n_ars);
    k3_par_submit_graph_launch(comm_ctx, ctx0, ctx1, exec0, exec1);

    fprintf(stderr, "[K3_SG_OV] sg=%zu ars=%u ov_ars=%u\n", n_sg, n_ars, n_ov_ars);

    *out_exec0  = exec0;
    *out_exec1  = exec1;
    *out_n_ars  = n_ars;
    *out_epoch0 = ctx0->graph_epoch;
    *out_epoch1 = ctx1->graph_epoch;
    return true;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(cgraphs0); GGML_UNUSED(cgraphs1);
    GGML_UNUSED(n_sg); GGML_UNUSED(ar_t0); GGML_UNUSED(ar_t1);
    GGML_UNUSED(out_exec0); GGML_UNUSED(out_exec1); GGML_UNUSED(out_n_ars);
    GGML_UNUSED(out_epoch0); GGML_UNUSED(out_epoch1);
    return false;
#endif
}

static int ggml_backend_cuda_comm_k3_sg_replay(
        void * comm_ctx_v,
        void * exec0,
        void * exec1,
        uint32_t n_ars,
        uint64_t epoch0,
        uint64_t epoch1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx || !comm_ctx->k3_ctx || !exec0 || !exec1) {
        return -1;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    if (ctx0->graph_epoch != epoch0 || ctx1->graph_epoch != epoch1) {
        return 0;
    }
    static const bool w6e_prof = getenv("LLAMA_W6E_PROF") != nullptr && atoi(getenv("LLAMA_W6E_PROF")) != 0;
    const int64_t t_ec0 = (w6e_prof && n_ars >= 40) ? ggml_time_us() : 0;
    ggml_cuda_set_device(ctx0->device);
    ggml_cuda_expert_cache_wait(*ctx0);
    ctx0->sync_kv_valid_hint_async(ctx0->stream());
    ggml_cuda_set_device(ctx1->device);
    ggml_cuda_expert_cache_wait(*ctx1);
    ctx1->sync_kv_valid_hint_async(ctx1->stream());
    const int64_t t_ec1 = (w6e_prof && n_ars >= 40) ? ggml_time_us() : 0;
    ggml_cuda_k3_advance_small_seq(comm_ctx->k3_ctx, n_ars);
    k3_par_submit_graph_launch(comm_ctx, ctx0, ctx1, (cudaGraphExec_t) exec0, (cudaGraphExec_t) exec1);
    if (w6e_prof && n_ars >= 40) {
        static int n_rep_log = 0;
        if (n_rep_log++ < 10) {
            const int64_t t_ec2 = ggml_time_us();
            fprintf(stderr, "[W6E_K3_REPLAY] ec_wait=%.2fms launch=%.2fms ars=%u\n",
                    (t_ec1 - t_ec0) / 1000.0, (t_ec2 - t_ec1) / 1000.0, n_ars);
        }
    }
    if (n_ars >= 40) {
        ctx0->ec_pending = true;
        ctx1->ec_pending = true;
        ggml_cuda_moe_host_wait_stats_tick(ctx0->device);
        ggml_cuda_moe_host_wait_stats_tick(ctx1->device);
    }
    return 1;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(exec0); GGML_UNUSED(exec1);
    GGML_UNUSED(n_ars); GGML_UNUSED(epoch0); GGML_UNUSED(epoch1);
    return -1;
#endif
}

static void ggml_backend_cuda_comm_k3_sg_destroy(
        void * comm_ctx_v,
        void * exec0,
        void * exec1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx) {
        return;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    if (exec0 != nullptr) {
        ggml_cuda_set_device(ctx0->device);
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t) exec0));
    }
    if (exec1 != nullptr) {
        ggml_cuda_set_device(ctx1->device);
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t) exec1));
    }
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(exec0); GGML_UNUSED(exec1);
#endif
}

static cudaError_t tp2_par_submit_graph_launch(
        ggml_backend_cuda_comm_context * comm_ctx,
        ggml_backend_cuda_context * ctx0,
        ggml_backend_cuda_context * ctx1,
        cudaGraphExec_t exec0,
        cudaGraphExec_t exec1) {
#ifdef USE_CUDA_GRAPH
    static const bool tp2_par = getenv("GGML_CUDA_TP2_SG_PAR_LAUNCH") == nullptr ||
                                atoi(getenv("GGML_CUDA_TP2_SG_PAR_LAUNCH")) != 0;
    if (!tp2_par) {
        ggml_cuda_set_device(ctx0->device);
        cudaError_t e0 = cudaGraphLaunch(exec0, ctx0->stream());
        ggml_cuda_set_device(ctx1->device);
        cudaError_t e1 = cudaGraphLaunch(exec1, ctx1->stream());
        return e0 != cudaSuccess ? e0 : e1;
    }
    cudaError_t e0 = cudaSuccess;
    cudaGraphExec_t exec1_tmp = exec1;
    const cudaError_t err1 = k3_par_submit_and_run(
        comm_ctx, k3_par_singleton::GRAPH_LAUNCH, ctx1, nullptr, &exec1_tmp, ctx1->stream(), nullptr,
        [&]() {
            ggml_cuda_set_device(ctx0->device);
            e0 = cudaGraphLaunch(exec0, ctx0->stream());
        });
    return e0 != cudaSuccess ? e0 : err1;
#else
    GGML_UNUSED(comm_ctx); GGML_UNUSED(ctx0); GGML_UNUSED(ctx1); GGML_UNUSED(exec0); GGML_UNUSED(exec1);
    return cudaErrorNotSupported;
#endif
}

static bool ggml_backend_cuda_comm_tp2_sg_check(
        void * comm_ctx_v,
        ggml_cgraph ** cgraphs0,
        ggml_cgraph ** cgraphs1,
        size_t n_sg,
        ggml_tensor ** ar_t0,
        ggml_tensor ** ar_t1) {
#ifdef USE_CUDA_GRAPH
    if (comm_ctx_v == nullptr || cgraphs0 == nullptr || cgraphs1 == nullptr || n_sg <= 1) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->k3_ctx != nullptr ||
            comm_ctx->ar_pipeline == nullptr ||
            comm_ctx->backends.size() != 2 ||
            comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal ||
            ggml_cuda_op_profile_level() > 0) {
        return false;
    }
    const size_t cap_max = ggml_cuda_ar_capture_max_bytes(comm_ctx->ar_pipeline);
    if (cap_max == 0 || n_sg - 1 > (size_t) GGML_CUDA_AR_CAPTURE_SLOTS) {
        return false;
    }
    static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
    static const bool pre_volta = getenv("GGML_CUDA_GRAPHS_PRE_VOLTA") != nullptr && atoi(getenv("GGML_CUDA_GRAPHS_PRE_VOLTA")) != 0;
    if (disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled()) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    if ((ggml_cuda_info().devices[ctx0->device].cc < GGML_CUDA_CC_VOLTA ||
         ggml_cuda_info().devices[ctx1->device].cc < GGML_CUDA_CC_VOLTA) && !pre_volta) {
        return false;
    }
    static const bool sg_debug = getenv("GGML_META_TP2_SG_DEBUG") != nullptr && atoi(getenv("GGML_META_TP2_SG_DEBUG")) != 0;
    static int sg_debug_cnt = 0;
    const bool log_sg = sg_debug && sg_debug_cnt < 8;
    const bool fp16_wire = ggml_cuda_ar_capture_fp16_wire(comm_ctx->ar_pipeline);
    for (size_t i = 0; i + 1 < n_sg; ++i) {
        ggml_tensor * t0 = ar_t0 ? ar_t0[i] : nullptr;
        ggml_tensor * t1 = ar_t1 ? ar_t1[i] : nullptr;
        if (t0 == nullptr || t1 == nullptr) {
            if (log_sg) {
                fprintf(stderr, "[TP2_SG_DEBUG] n_sg=%zu fail sg=%zu null t0=%p t1=%p\n", n_sg, i, (void *) t0, (void *) t1);
                sg_debug_cnt++;
            }
            return false;
        }
        const int64_t ne = ggml_nelements(t0);
        if (ne == 0) {
            continue;
        }
        const ggml_type type = t0->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_F16) ||
                t1->type != type || ggml_nelements(t1) != ne ||
                !ggml_is_contiguously_allocated(t0) || !ggml_is_contiguously_allocated(t1) ||
                (((uintptr_t) t0->data & 0xF) != 0) || (((uintptr_t) t1->data & 0xF) != 0) ||
                ((ggml_nbytes(t0) & 0xF) != 0) || ((ggml_nbytes(t1) & 0xF) != 0)) {
            if (log_sg) {
                fprintf(stderr, "[TP2_SG_DEBUG] n_sg=%zu fail sg=%zu type=%d/%d ne=%lld/%lld contig=%d/%d name=%s\n",
                        n_sg, i, (int) type, (int) t1->type, (long long) ne, (long long) ggml_nelements(t1),
                        (int) ggml_is_contiguously_allocated(t0), (int) ggml_is_contiguously_allocated(t1), t0->name);
                sg_debug_cnt++;
            }
            return false;
        }
        const size_t elem_sz = (type == GGML_TYPE_F16 || fp16_wire) ? 2u : 4u;
        if ((size_t) ne * elem_sz > cap_max) {
            if (log_sg) {
                fprintf(stderr, "[TP2_SG_DEBUG] n_sg=%zu fail sg=%zu wire_bytes=%zu > cap_max=%zu name=%s\n",
                        n_sg, i, (size_t) ne * elem_sz, cap_max, t0->name);
                sg_debug_cnt++;
            }
            return false;
        }
    }
    ggml_cuda_set_device(ctx0->device);
    for (size_t i = 0; i < n_sg; ++i) {
        if (cgraphs0[i] == nullptr || !ggml_cuda_graph_check_compability(cgraphs0[i])) {
            if (log_sg) {
                fprintf(stderr, "[TP2_SG_DEBUG] n_sg=%zu fail d0 sg=%zu compat\n", n_sg, i);
                sg_debug_cnt++;
            }
            return false;
        }
    }
    ggml_cuda_set_device(ctx1->device);
    for (size_t i = 0; i < n_sg; ++i) {
        if (cgraphs1[i] == nullptr || !ggml_cuda_graph_check_compability(cgraphs1[i])) {
            if (log_sg) {
                fprintf(stderr, "[TP2_SG_DEBUG] n_sg=%zu fail d1 sg=%zu compat\n", n_sg, i);
                sg_debug_cnt++;
            }
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(cgraphs0); GGML_UNUSED(cgraphs1);
    GGML_UNUSED(n_sg); GGML_UNUSED(ar_t0); GGML_UNUSED(ar_t1);
    return false;
#endif
}

static bool ggml_backend_cuda_comm_tp2_sg_eval_eager(
        void * comm_ctx_v,
        ggml_cgraph ** cgraphs0,
        ggml_cgraph ** cgraphs1,
        size_t n_sg,
        ggml_tensor ** ar_t0,
        ggml_tensor ** ar_t1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx || comm_ctx->k3_ctx != nullptr || !comm_ctx->ar_pipeline || comm_ctx->backends.size() != 2) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    for (size_t i = 0; i < n_sg; ++i) {
        ggml_cuda_set_device(ctx0->device);
        ggml_cuda_prepare_planar_cgraph(ctx0, cgraphs0[i], true);
        ggml_cuda_expert_cache_prepare(*ctx0, cgraphs0[i]);
        ggml_cuda_set_device(ctx1->device);
        ggml_cuda_prepare_planar_cgraph(ctx1, cgraphs1[i], true);
        ggml_cuda_expert_cache_prepare(*ctx1, cgraphs1[i]);
    }
    ggml_cuda_set_device(ctx0->device);
    ggml_cuda_expert_cache_wait(*ctx0);
    ggml_cuda_set_device(ctx1->device);
    ggml_cuda_expert_cache_wait(*ctx1);
    const bool use_par_eager = k3_par_eager_enabled();
    for (size_t i = 0; i < n_sg; ++i) {
        if (use_par_eager) {
            k3_par_submit_and_run(
                comm_ctx, k3_par_singleton::EAGER_EVAL, ctx1, nullptr, nullptr, nullptr, cgraphs1[i],
                [&]() {
                    ggml_cuda_set_device(ctx0->device);
                    ctx0->a16_cache_clear();
                    ctx0->f16_src1_cache_clear();
                    ctx0->q8_cache_clear();
                    ctx0->gdn_rep_gather_clear();
                    ggml_cuda_graph_evaluate_and_capture(ctx0, cgraphs0[i], false, false, nullptr);
                    ctx0->convert_scratch_clear();
                    ctx0->a16_cache_clear();
                    ctx0->f16_src1_cache_clear();
                    ctx0->q8_cache_clear();
                    ctx0->gdn_rep_gather_clear();
                });
        } else {
            ggml_cuda_set_device(ctx0->device);
            ctx0->a16_cache_clear();
            ctx0->f16_src1_cache_clear();
            ctx0->q8_cache_clear();
            ctx0->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx0, cgraphs0[i], false, false, nullptr);
            ctx0->convert_scratch_clear();
            ctx0->a16_cache_clear();
            ctx0->f16_src1_cache_clear();
            ctx0->q8_cache_clear();
            ctx0->gdn_rep_gather_clear();

            ggml_cuda_set_device(ctx1->device);
            ctx1->a16_cache_clear();
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
            ggml_cuda_graph_evaluate_and_capture(ctx1, cgraphs1[i], false, false, nullptr);
            ctx1->convert_scratch_clear();
            ctx1->a16_cache_clear();
            ctx1->f16_src1_cache_clear();
            ctx1->q8_cache_clear();
            ctx1->gdn_rep_gather_clear();
        }

        if (i + 1 < n_sg) {
            // Use the disjoint eager pool so the capture ring epoch counters never drift.
            ggml_tensor * tmp_nodes[2] = { ar_t0[i], ar_t1[i] };
            if (!ggml_backend_cuda_comm_try_allreduce_internal(comm_ctx, tmp_nodes)) {
                return false;
            }
        }
    }
    return true;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(cgraphs0); GGML_UNUSED(cgraphs1);
    GGML_UNUSED(n_sg); GGML_UNUSED(ar_t0); GGML_UNUSED(ar_t1);
    return false;
#endif
}

static bool ggml_backend_cuda_comm_tp2_sg_capture_launch(
        void * comm_ctx_v,
        ggml_cgraph ** cgraphs0,
        ggml_cgraph ** cgraphs1,
        size_t n_sg,
        ggml_tensor ** ar_t0,
        ggml_tensor ** ar_t1,
        void ** out_exec0,
        void ** out_exec1,
        uint32_t * out_n_ars,
        uint64_t * out_epoch0,
        uint64_t * out_epoch1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx || comm_ctx->k3_ctx != nullptr || !comm_ctx->ar_pipeline || comm_ctx->backends.size() != 2 ||
            !out_exec0 || !out_exec1 || !out_n_ars || !out_epoch0 || !out_epoch1) {
        return false;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);

    for (size_t i = 0; i < n_sg; ++i) {
        ggml_cuda_set_device(ctx0->device);
        ggml_cuda_prepare_planar_cgraph(ctx0, cgraphs0[i], true);
        ggml_cuda_set_device(ctx1->device);
        ggml_cuda_prepare_planar_cgraph(ctx1, cgraphs1[i], true);
    }

    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }

    ggml_cuda_set_device(ctx0->device);
    ctx0->sync_kv_valid_hint_async(ctx0->stream());
    const cudaError_t b0 = cudaStreamBeginCapture(ctx0->stream(), cudaStreamCaptureModeRelaxed);
    cudaError_t b1 = cudaSuccess;
    if (b0 == cudaSuccess) {
        ggml_cuda_set_device(ctx1->device);
        ctx1->sync_kv_valid_hint_async(ctx1->stream());
        b1 = cudaStreamBeginCapture(ctx1->stream(), cudaStreamCaptureModeRelaxed);
    }

    bool ok = (b0 == cudaSuccess && b1 == cudaSuccess);
    uint32_t n_ars = 0;
    for (size_t i = 0; ok && i < n_sg; ++i) {
        ggml_cuda_set_device(ctx0->device);
        ctx0->a16_cache_clear();
        ctx0->f16_src1_cache_clear();
        ctx0->q8_cache_clear();
        ctx0->gdn_rep_gather_clear();
        ggml_cuda_graph_evaluate_and_capture(ctx0, cgraphs0[i], false, false, nullptr);
        ctx0->convert_scratch_clear();
        ctx0->a16_cache_clear();
        ctx0->f16_src1_cache_clear();
        ctx0->q8_cache_clear();
        ctx0->gdn_rep_gather_clear();

        ggml_cuda_set_device(ctx1->device);
        ctx1->a16_cache_clear();
        ctx1->f16_src1_cache_clear();
        ctx1->q8_cache_clear();
        ctx1->gdn_rep_gather_clear();
        ggml_cuda_graph_evaluate_and_capture(ctx1, cgraphs1[i], false, false, nullptr);
        ctx1->convert_scratch_clear();
        ctx1->a16_cache_clear();
        ctx1->f16_src1_cache_clear();
        ctx1->q8_cache_clear();
        ctx1->gdn_rep_gather_clear();

        if (i + 1 < n_sg) {
            if (ggml_nelements(ar_t0[i]) > 0) {
                ggml_tensor * tmp_nodes[2] = { ar_t0[i], ar_t1[i] };
                if (n_ars >= (uint32_t) GGML_CUDA_AR_CAPTURE_SLOTS ||
                        !ggml_cuda_ar_allreduce_capture(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tmp_nodes, (int) n_ars)) {
                    ok = false;
                    break;
                }
                n_ars++;
            }
        }
    }

    cudaGraph_t g0 = nullptr;
    cudaGraph_t g1 = nullptr;
    cudaError_t e0 = cudaSuccess;
    cudaError_t e1 = cudaSuccess;
    if (b0 == cudaSuccess) {
        ggml_cuda_set_device(ctx0->device);
        e0 = cudaStreamEndCapture(ctx0->stream(), &g0);
    }
    if (b1 == cudaSuccess) {
        ggml_cuda_set_device(ctx1->device);
        e1 = cudaStreamEndCapture(ctx1->stream(), &g1);
    }

    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }

    if (!ok || b0 != cudaSuccess || b1 != cudaSuccess || e0 != cudaSuccess || e1 != cudaSuccess ||
            g0 == nullptr || g1 == nullptr) {
        (void) cudaGetLastError();
        if (g0) { ggml_cuda_set_device(ctx0->device); cudaGraphDestroy(g0); }
        if (g1) { ggml_cuda_set_device(ctx1->device); cudaGraphDestroy(g1); }
        return false;
    }

    cudaGraphExec_t exec0 = nullptr;
    cudaGraphExec_t exec1 = nullptr;
    ggml_cuda_set_device(ctx0->device);
    const cudaError_t ie0 = cudaGraphInstantiate(&exec0, g0, nullptr, nullptr, 0);
    cudaGraphDestroy(g0);
    ggml_cuda_set_device(ctx1->device);
    const cudaError_t ie1 = cudaGraphInstantiate(&exec1, g1, nullptr, nullptr, 0);
    cudaGraphDestroy(g1);
    if (ie0 != cudaSuccess || ie1 != cudaSuccess || exec0 == nullptr || exec1 == nullptr) {
        (void) cudaGetLastError();
        if (exec0) { ggml_cuda_set_device(ctx0->device); cudaGraphExecDestroy(exec0); }
        if (exec1) { ggml_cuda_set_device(ctx1->device); cudaGraphExecDestroy(exec1); }
        return false;
    }

    const cudaError_t le = tp2_par_submit_graph_launch(comm_ctx, ctx0, ctx1, exec0, exec1);
    if (le != cudaSuccess) {
        GGML_LOG_WARN("%s: initial TP=2 single-graph launch failed: %s\n", __func__, cudaGetErrorString(le));
        (void) cudaGetLastError();
        ggml_cuda_set_device(ctx0->device); cudaGraphExecDestroy(exec0);
        ggml_cuda_set_device(ctx1->device); cudaGraphExecDestroy(exec1);
        return false;
    }

    *out_exec0  = exec0;
    *out_exec1  = exec1;
    *out_n_ars  = n_ars;
    *out_epoch0 = ctx0->graph_epoch;
    *out_epoch1 = ctx1->graph_epoch;
    return true;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(cgraphs0); GGML_UNUSED(cgraphs1);
    GGML_UNUSED(n_sg); GGML_UNUSED(ar_t0); GGML_UNUSED(ar_t1);
    GGML_UNUSED(out_exec0); GGML_UNUSED(out_exec1); GGML_UNUSED(out_n_ars);
    GGML_UNUSED(out_epoch0); GGML_UNUSED(out_epoch1);
    return false;
#endif
}

static int ggml_backend_cuda_comm_tp2_sg_replay(
        void * comm_ctx_v,
        void * exec0,
        void * exec1,
        uint32_t /*n_ars*/,
        uint64_t epoch0,
        uint64_t epoch1) {
#ifdef USE_CUDA_GRAPH
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm_ctx || comm_ctx->k3_ctx != nullptr || !comm_ctx->ar_pipeline || comm_ctx->backends.size() != 2 ||
            !exec0 || !exec1) {
        return -1;
    }
    auto * ctx0 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[0]->context);
    auto * ctx1 = static_cast<ggml_backend_cuda_context *>(comm_ctx->backends[1]->context);
    if (ctx0->graph_epoch != epoch0 || ctx1->graph_epoch != epoch1) {
        return 0;
    }
    ggml_cuda_set_device(ctx0->device);
    ctx0->sync_kv_valid_hint_async(ctx0->stream());
    ggml_cuda_set_device(ctx1->device);
    ctx1->sync_kv_valid_hint_async(ctx1->stream());
    const cudaError_t le = tp2_par_submit_graph_launch(comm_ctx, ctx0, ctx1, (cudaGraphExec_t) exec0, (cudaGraphExec_t) exec1);
    if (le != cudaSuccess) {
        GGML_LOG_WARN("%s: TP=2 single-graph replay failed: %s\n", __func__, cudaGetErrorString(le));
        (void) cudaGetLastError();
        return -1;
    }
    return 1;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(exec0); GGML_UNUSED(exec1);
    GGML_UNUSED(epoch0); GGML_UNUSED(epoch1);
    return -1;
#endif
}

extern "C" void ggml_cuda_release_q5_0_f16_cache_device(int device);

static void ggml_backend_cuda_set_causal_mask_hint(
        const void * host_ptr, size_t nbytes, int64_t n_kv, int64_t n_tps, int32_t pos0, int32_t n_kv_used) {
    if (host_ptr == nullptr) {
        ggml_cuda_clear_causal_mask_hint();
    } else {
        ggml_cuda_set_causal_mask_hint(host_ptr, nbytes, n_kv, n_tps, pos0, n_kv_used);
    }
}

static bool ggml_backend_cuda_memset_tensor_async(
        ggml_backend_t backend, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (!ggml_backend_is_cuda(backend) || tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    if (size == 0) {
        return true;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cuda_ctx->stream()));
    return true;
}

static void ggml_backend_cuda_meta_graph_optimize(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_moe_host_reorder(cgraph);
    if (!ggml_cuda_fusion_disabled()) {
        ggml_cuda_meta_graph_optimize(cgraph, params);
    }
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_dev_cold_host_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_device_cold_host_buffer_type;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_epilogue_match") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_epilogue_match;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_epilogue") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_epilogue;
    }
    if (strcmp(name, "ggml_backend_comm_window_supported") == 0) {
        return (void *)ggml_backend_cuda_comm_window_supported;
    }
    if (strcmp(name, "ggml_backend_comm_window_begin") == 0) {
        return (void *)ggml_backend_cuda_comm_window_begin;
    }
    if (strcmp(name, "ggml_backend_comm_window_end") == 0) {
        return (void *)ggml_backend_cuda_comm_window_end;
    }
    if (strcmp(name, "ggml_backend_comm_window_launch") == 0) {
        return (void *)ggml_backend_cuda_comm_window_launch;
    }
    if (strcmp(name, "ggml_backend_comm_window_free") == 0) {
        return (void *)ggml_backend_cuda_comm_window_free;
    }
    if (strcmp(name, "ggml_backend_flush") == 0) {
        return (void *)ggml_backend_cuda_flush;
    }
    if (strcmp(name, "ggml_backend_cuda_meta_graph_optimize") == 0) {
        return (void *)ggml_backend_cuda_meta_graph_optimize;
    }
    if (strcmp(name, "ggml_backend_cuda_release_q5_0_cache") == 0) {
        return (void *) ggml_cuda_release_q5_0_f16_cache_device;
    }
    if (strcmp(name, "ggml_backend_cuda_set_kv_valid_hint") == 0) {
        return (void *) ggml_cuda_set_kv_valid_hint;
    }
    if (strcmp(name, "ggml_backend_cuda_set_causal_mask_hint") == 0) {
        return (void *) ggml_backend_cuda_set_causal_mask_hint;
    }
    if (strcmp(name, "ggml_backend_cuda_memset_tensor_async") == 0) {
        return (void *) ggml_backend_cuda_memset_tensor_async;
    }
    if (strcmp(name, "ggml_backend_comm_tp2_sg_check") == 0) {
        return (void *)ggml_backend_cuda_comm_tp2_sg_check;
    }
    if (strcmp(name, "ggml_backend_comm_tp2_sg_eval_eager") == 0) {
        return (void *)ggml_backend_cuda_comm_tp2_sg_eval_eager;
    }
    if (strcmp(name, "ggml_backend_comm_tp2_sg_capture_launch") == 0) {
        return (void *)ggml_backend_cuda_comm_tp2_sg_capture_launch;
    }
    if (strcmp(name, "ggml_backend_comm_tp2_sg_replay") == 0) {
        return (void *)ggml_backend_cuda_comm_tp2_sg_replay;
    }
    if (strcmp(name, "ggml_backend_comm_tp2_sg_destroy") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_sg_destroy;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor_add_rms_norm_mul") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor_add_rms_norm_mul;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_add_rms_norm_mul_supported") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_add_rms_norm_mul_supported;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_topk_f32_launch") == 0) {
        return (void *)ggml_backend_cuda_topk_f32_launch;
    }
    if (strcmp(name, "ggml_backend_cuda_topk_f32_launch_pinned") == 0) {
        return (void *)ggml_backend_cuda_topk_f32_launch_pinned;
    }
    if (strcmp(name, "ggml_backend_cuda_topk_f32_read") == 0) {
        return (void *)ggml_backend_cuda_topk_f32_read;
    }
    if (strcmp(name, "ggml_backend_cuda_invalidate_graphs") == 0) {
        return (void *)ggml_backend_cuda_invalidate_graphs;
    }
    if (strcmp(name, "ggml_backend_comm_k3_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_rank;
    }
    if (strcmp(name, "ggml_backend_comm_k3_gather_topk") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_gather_topk;
    }
    if (strcmp(name, "ggml_backend_comm_k3_allgather_bytes") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_allgather_bytes;
    }
    if (strcmp(name, "ggml_backend_comm_k3_broadcast_bytes") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_broadcast_bytes;
    }
    if (strcmp(name, "ggml_backend_comm_k3_barrier") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_barrier;
    }
    if (strcmp(name, "ggml_cuda_k3_broadcast_global") == 0) {
        return (void *)ggml_cuda_k3_broadcast_global;
    }
    if (strcmp(name, "ggml_cuda_k3_barrier_global") == 0) {
        return (void *)ggml_cuda_k3_barrier_global;
    }
    if (strcmp(name, "ggml_cuda_k3_set_spin_active_global") == 0) {
        return (void *)ggml_cuda_k3_set_spin_active_global;
    }
    if (strcmp(name, "ggml_backend_comm_k3_sg_check") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_sg_check;
    }
    if (strcmp(name, "ggml_backend_comm_k3_sg_eval_eager") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_sg_eval_eager;
    }
    if (strcmp(name, "ggml_backend_comm_k3_sg_capture_launch") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_sg_capture_launch;
    }
    if (strcmp(name, "ggml_backend_comm_k3_sg_replay") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_sg_replay;
    }
    if (strcmp(name, "ggml_backend_comm_k3_sg_destroy") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_sg_destroy;
    }
    if (strcmp(name, "ggml_backend_comm_k3_small_max_bytes") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_small_max_bytes;
    }
    if (strcmp(name, "ggml_backend_comm_k3_eval_eager_pair") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_eval_eager_pair;
    }
    if (strcmp(name, "ggml_backend_comm_k3_eval_eager_pair_ex") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_eval_eager_pair_ex;
    }
    if (strcmp(name, "ggml_backend_comm_k3_large_submit") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_large_submit;
    }
    if (strcmp(name, "ggml_backend_comm_k3_large_wait") == 0) {
        return (void *)ggml_backend_cuda_comm_k3_large_wait;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
