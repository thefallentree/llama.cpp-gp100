#pragma once

#include "common.cuh"

#include <array>
#include <future>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cold-kq-ring.h"

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

// fills n bytes with value on the stream: a one-block kernel for n <= 64 KiB, cudaMemsetAsync above. A captured
// cudaMemsetAsync becomes a memset node that the executor serves next to the copy engine's queue: in the prompt graphs
// of the hot/cold MoE it waited 0.5-1 ms behind the cold-expert H2D pieces before every expert GEMM (PP1_PROGRESS.md)
void ggml_cuda_fill_async(void * ptr, uint8_t value, size_t n, cudaStream_t stream);

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct mh_mailbox;

// the gate/up/down MUL_MAT_IDs of a hot/cold MoE layer whose cold experts the host computes (moe-host.cuh)
struct ggml_cuda_moe_host_triple {
    const ggml_tensor * ids  = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * down = nullptr;
};

// prompt batches of a hot/cold MoE: the cold experts of the coming MUL_MAT_IDs are copied to VRAM on a second stream
// while the current ops compute, through a ring of slots that runs on across the graphs of a ubatch (mmid-f16-sm60.cu)
struct ggml_cuda_cold_prefetch {
    // a piece = the cold experts of one op: its host data and size identify it across ubatches
    struct piece {
        const char * host   = nullptr;
        size_t       bytes  = 0;
        size_t       nb02   = 0;
        int          n_cold = 0;
        int          part_h = 0;
        int          part_k = 0;
    };
    struct slot {
        piece   key        = {};
        bool    filled     = false;        // a copy of `key` is issued (in this graph or an earlier one) and not yet consumed
        int64_t issued_in  = -1;           // the graph (serial) whose capture issued the copy: its ready event is waited on
        int64_t freed_in   = -1;           // the graph whose GEMM consumed it last: its freed event gates a copy in the same graph
        cudaEvent_t ready  = nullptr;
        cudaEvent_t freed  = nullptr;
        char *  buf        = nullptr;
    };
    cudaStream_t copy     = nullptr;
    cudaEvent_t  fork     = nullptr;      // orders the copy stream after the graph start (and into a CUDA graph capture)
    cudaEvent_t  join     = nullptr;      // joins the copy stream back at the graph end
    std::vector<slot> slots;              // GGML_CUDA_COLD_PREFETCH_SLOTS of them (default 3)
    size_t       cap      = 0;            // bytes per slot
    int          head     = 0;            // the slot of the next piece to consume
    int          n_filled = 0;            // filled slots, from head on (FIFO in sequence order)
    // the ubatch's piece sequence, learned from the ops as they come (the order repeats every ubatch), and the
    // positions of the next piece to consume / to issue in it
    std::vector<piece> seq;
    int          seq_pos    = 0;
    int          seq_issued = 0;
    int64_t      ntok       = 0;          // tokens of the last prompt-sized cold op (the ubatch size of the sequence)
    int64_t      graph_no   = 0;          // serial of the graph being computed
    // this graph
    std::vector<const ggml_tensor *> ops; // its prompt-sized cold MUL_MAT_IDs, in order
    int          next     = 0;            // the next of them to compute
    int          budget   = 0;            // pieces of later graphs this graph may still issue
    bool         active   = false;        // the graph forks the copy stream (own ops or pieces to issue)
    bool         started  = false;        // the first copies are issued
    int *        check    = nullptr;      // GGML_CUDA_COLD_PREFETCH_CHECK=1: mismatch counter of the piece checks
    int64_t      n_checked = 0;
    // a graph with cold ops of its own ran since the last synchronize (ubatch end): only then may a graph without own
    // ops copy pieces ahead (a decode step must never fill the ring: its graphs have no cold op to consume them, and
    // the ring would be refilled every step)
    bool         in_ubatch = false;
    int          ub_start  = 0;           // where in the sequence the current ubatch started
    // statistics (printed at free)
    int64_t      n_own_graphs = 0, n_ahead_graphs = 0, n_resync = 0, n_relearn = 0, n_trunc = 0, n_oos = 0, n_pieces = 0;
};

// prompt batches of a Q2_K / Q3_K hot/cold layer: the cold experts an op touches are copied to a VRAM staging buffer on a
// second stream, in chunks of a ring (cold-kq.cu)
struct ggml_cuda_cold_kq {
    cudaStream_t copy   = nullptr;
    cudaEvent_t  fork   = nullptr;        // orders the copy stream after the work enqueued before the op
    std::vector<cudaEvent_t> ready;       // per buffer of the ring: the copies into it are done
    std::vector<cudaEvent_t> freed;       // ... the reads of it are enqueued
    char *       buf    = nullptr;        // the staging buffer
    size_t       cap    = 0;
    size_t       limit  = SIZE_MAX;       // a larger buffer did not fit: the most that does
    bool         failed = false;          // no VRAM for it: the cold experts are read in place
    const char * host   = nullptr;        // the op in hand: its cold tensor and the size of an expert
    size_t       nb02   = 0;
    cold_kq_ring ring;
    int64_t      n_ops = 0, n_experts = 0, n_bytes = 0;
};


// Lazy dequantized Q5_0 / small Q8_0 -> F16 weight cache for cuBLAS prefill GEMMs and multi-MM decode (mm.cu).
// Declared outside ggml_backend_cuda_context so live instances can be registered/released for on-demand vision.
// Entries with pinned=true (small Q8_0 <= 128 rows used by captured decode CUDA graphs) are allocated outside
// the releasable prefill slab and are only freed on context teardown (after cuda_graphs destruction).
struct ggml_cuda_q5_0_f16_cache_entry {
    char *                ptr       = nullptr;
    size_t                cap       = 0;
    ggml_backend_buffer_t buffer    = nullptr;
    const void *          data      = nullptr;
    int64_t               ne[4]     = { 0, 0, 0, 0 };
    cudaStream_t          stream    = nullptr;
    uint64_t              last_use  = 0;
    bool                  from_slab = false;
    bool                  pinned    = false;
};

struct ggml_cuda_q5_0_f16_cache_state;

void ggml_cuda_q5_0_cache_register(ggml_cuda_q5_0_f16_cache_state * state);
void ggml_cuda_q5_0_cache_unregister(ggml_cuda_q5_0_f16_cache_state * state);
void ggml_cuda_fill_async(void * ptr, uint8_t value, size_t n, cudaStream_t stream);
extern "C" void ggml_cuda_release_q5_0_f16_cache_device(int device);

struct ggml_cuda_q5_0_f16_cache_state {
    int                                           device     = -1;
    size_t                                        used_bytes = 0;
    uint64_t                                      clock      = 0;
    char *                                        slab_ptr   = nullptr;
    size_t                                        slab_cap   = 0;
    size_t                                        slab_off   = 0;
    bool                                          slab_tried = false;
    std::vector<ggml_cuda_q5_0_f16_cache_entry>   entries;

    ggml_cuda_q5_0_f16_cache_state() {
        ggml_cuda_q5_0_cache_register(this);
    }

    ggml_cuda_q5_0_f16_cache_state(const ggml_cuda_q5_0_f16_cache_state &) = delete;
    ggml_cuda_q5_0_f16_cache_state & operator=(const ggml_cuda_q5_0_f16_cache_state &) = delete;

    ~ggml_cuda_q5_0_f16_cache_state() {
        ggml_cuda_q5_0_cache_unregister(this);
        if (!entries.empty() || slab_ptr != nullptr) {
            if (device >= 0) {
                cudaSetDevice(device);
            }
            for (auto & e : entries) {
                if (e.ptr != nullptr && !e.from_slab) {
                    cudaFree(e.ptr);
                }
                e.ptr = nullptr;
            }
            entries.clear();
            used_bytes = 0;
            if (slab_ptr != nullptr) {
                cudaFree(slab_ptr);
                slab_ptr = nullptr;
            }
            slab_cap   = 0;
            slab_off   = 0;
            slab_tried = false;
            clock      = 0;
        }
    }
};

struct ggml_backend_cuda_context {
    bool mmid_no_mmq = false; // the Q2_K hot/cold path (glm5-next) keeps the generic mul_mat_id off MMQ
    int  mmid_skip_from = -1; // >= 0: the dequant fallback skips the pairs whose expert id is >= this (their rows are zeroed)
    int  mmid_part_h = 0, mmid_part_k = 0; // a shared prompt batch (moe-host.cuh): the sm_60 GEMM skips the host's cold experts (c % k < h)
    const char * mmid_cold_data = nullptr; // the dequant fallback also computes the cold experts [n_hot, n_hot + n_cold) from this host memory
    int  mmid_n_cold = 0;
    bool mmid_force_fallback = false; // the generic mul_mat_id takes the dequant fallback whatever the batch size
    bool mmid_cold_stage = false; // ... and copies the cold experts it reads to VRAM first (cold-kq.cuh)
    int device;
    std::string name;
    cudaEvent_t copy_event    = nullptr;
    cudaEvent_t copy_in_event = nullptr; // the position of this context's stream before a copy from another backend lands in its buffers

    ggml_cuda_cold_prefetch cold_pf;
    ggml_cuda_cold_kq       cold_kq;
    std::set<int64_t> prompt_graph_ntok; // ubatch sizes of the prompt graphs run so far, see ggml_backend_cuda_graph_compute

    // cold experts on the host: the open triple, the mapped mailbox and the request state on the device
    ggml_cuda_moe_host_triple moe_host;
    mh_mailbox *              moe_host_mb     = nullptr;
    uint32_t *                moe_host_dstate = nullptr;
    // the routing kernel's groups of the open triple's hot pairs by expert (moe-host.cu mh_route), for fn_moe_up_g;
    // null when the triple was not routed by it
    const uint32_t *          fn_moe_groups   = nullptr;

    // converted activations of the sm_60 Q2_0 MUL_MAT_ID mat-vec: gate and up read the same src1 back to back
    char *              mmid16_cache_mem  = nullptr;
    size_t              mmid16_cache_cap  = 0;
    const ggml_tensor * mmid16_cache_src1 = nullptr;
    const void *        mmid16_cache_data = nullptr;
    int64_t             mmid16_cache_key  = -1;
    // the same for the prompt GEMM (activations in the expert-sorted slot order, so the ids are part of the key):
    // gate and up convert the same src1 with the same ids, down has its own
    char *              mmid16_pcache_mem  = nullptr;
    size_t              mmid16_pcache_cap  = 0;
    const ggml_tensor * mmid16_pcache_src1 = nullptr;
    const void *        mmid16_pcache_data = nullptr;
    const void *        mmid16_pcache_ids  = nullptr;
    int64_t             mmid16_pcache_key  = -1;

    // sm_60 fused engine (fn-engine.cuh): the fp16 activations of the vectors that mat-vecs read, by tensor. The keys
    // are tensor pointers, so they are cleared at the top of every graph compute (of every window when the graph is
    // computed in parts, see window_active); the buffers are kept.
    struct fn_act_slot {
        const ggml_tensor * key      = nullptr;
        int                 n        = 0;
        int                 nt       = 0;
        bool                full     = false; // the activations are (or will be, in stream order) written, not only the scales
        uint64_t            last_use = 0;
        char *              mem      = nullptr;
        size_t              cap      = 0;
    };
    fn_act_slot fn_act[4];
    uint64_t    fn_act_clock = 0;

    void fn_act_clear() {
        for (auto & s : fn_act) {
            s.key = nullptr;
        }
    }
    void fn_act_free() {
        for (auto & s : fn_act) {
            if (s.mem != nullptr) {
                cudaFree(s.mem);
                s.mem = nullptr;
            }
            s.cap = 0;
        }
        fn_act_clear();
    }

    // part of a tensor-split window: graph_compute runs the nodes on the stream without a CUDA graph of its own
    bool window_active = false;
    // a part of the window being captured reads the hot expert slices: its launches wait for a pending exchange
    bool window_needs_ec = false;

    // fn-engine MoE experts: the pairs, the SwiGLU outputs and their activations between the up and the down kernels
    char *  fn_moe_mem = nullptr;
    size_t  fn_moe_cap = 0;
    int     fn_moe_n_ff = 0;
    int     fn_moe_n_pairs = 0;
    // the SSM_CONV of a recurrent layer whose input side the fused engine computes there, and the kernel's arguments
    const ggml_tensor * fn_gdn_pre_conv = nullptr;
    char                fn_gdn_pre_args[256];
    float *             fn_gdn_pre_mem = nullptr; // the staged inputs of fn_gdn_pre (fn_gdn_pre_stage)
    size_t              fn_gdn_pre_cap = 0;       // floats
    int32_t *           fn_qsa_cells = nullptr; // staged cells of fn_qsa_attn
    float *             fn_qsa_part  = nullptr; // partial softmax states of its chunks
    float *             fn_router_mem  = nullptr; // the output of a router's second copy: [FN_MAX_T][fn_router_rows]
    int64_t             fn_router_rows = 0;
    const ggml_tensor * fn_router_node = nullptr; // the MUL_MAT node it belongs to
    float *             fn_hc_inj_buf  = nullptr; // mirrored precomputed HC inject gates: [FN_MAX_T][4]
    const void *        fn_hc_inj_src  = nullptr; // scale->data written by the most recent fn_hc_inject_p8

    // Pre-zeroed 2048 B device counter block for CUDA-Graph-safe retirement and AR barriers
    char *               w3_sync_mem        = nullptr;
    unsigned int *       w3_hc_retire()     const { return (unsigned int *) (w3_sync_mem + 0); }
    unsigned int *       w3_topk_retire()   const { return (unsigned int *) (w3_sync_mem + 32); }
    unsigned long long * w3_ar_bar(int nt)  const { return ((unsigned long long *) (w3_sync_mem + 64)) + nt; }

    // Deferred moe_weighted_reduction (+ optional trailing PARTIAL ADD) folded into fn_ar_hc (W3-K2B)
    ggml_tensor *        fn_ar_wred_dst       = nullptr;
    ggml_tensor *        fn_ar_wred_moe_dst   = nullptr;
    const ggml_tensor *  fn_ar_wred_experts   = nullptr;
    const ggml_tensor *  fn_ar_wred_weights   = nullptr;
    ggml_tensor *        fn_ar_wred_add_node  = nullptr;
    const ggml_tensor *  fn_ar_wred_add_other = nullptr;
    void fn_ar_wred_clear() {
        fn_ar_wred_dst       = nullptr;
        fn_ar_wred_moe_dst   = nullptr;
        fn_ar_wred_experts   = nullptr;
        fn_ar_wred_weights   = nullptr;
        fn_ar_wred_add_node  = nullptr;
        fn_ar_wred_add_other = nullptr;
    }

    const ggml_tensor * fn_moe_down = nullptr;
    ggml_tensor *       fn_moe_dst  = nullptr;
    int                 fn_moe_skip = 0;

    // expert cache (expert-cache.cuh): the ids tensor whose ids were last made positions in this graph, and whether
    // graphs ran since the last update
    const ggml_tensor * ec_last_ids = nullptr;
    bool                ec_pending  = false;
    cudaEvent_t         ec_event    = nullptr; // the end of the last exchange, on its own stream
    bool                ec_wait     = false;   // the next graph has to wait for it
    bool                ec_pend     = false;   // an exchange was started since the slots it frees were taken back
    std::future<void>   ec_future;             // an update running on a thread (ggml_cuda_expert_cache_update_async)

    // temporary (GGML_CUDA_FN_WAITS=1): device counters of the waits inside kernels, in clock64() ticks:
    // [0] host-tier collect wait, [1] collects, [2] AllReduce wait, [3] AllReduces
    unsigned long long * fn_dbg = nullptr;
    unsigned int *       fn_probe = nullptr; // mapped host memory that a window's first and last kernel write (temporary)
    unsigned long long * fn_dbg_get();
    void                 fn_dbg_report();

    // uids of the graphs whose weights were looked at for the planar repack; true the first time a uid is seen
    std::unordered_set<uint64_t> fn_planes_uids;
    bool fn_planes_seen(const uint64_t uid) {
        if (fn_planes_uids.size() > 4096) {
            fn_planes_uids.clear();
        }
        return fn_planes_uids.insert(uid).second;
    }

    // Small inputs of a graph (set_tensor_async of up to GGML_CUDA_IN_SMALL bytes) wait here for one copy to the
    // device and one kernel that distributes them.
    char * in_host = nullptr; // pinned
    char * in_dev  = nullptr;
    int    in_n    = 0;
    size_t in_used = 0;       // bytes of data
    bool   in_busy = false;   // a copy of the blob may still be on the stream
    bool   in_direct = false; // since the last synchronize an input was copied from the caller's memory, not staged
    unsigned int * in_flag_dev  = nullptr;
    unsigned int * in_flag_host = nullptr; // pinned ring of the values the flag is set to: the fire copies one (DMA)
    unsigned int * in_seen_dev  = nullptr;
    unsigned int   in_fired     = 0;
    cudaEvent_t    in_copy_event = nullptr;
    unsigned int * in_seen_host     = nullptr; // pinned, mapped: the flag the last gate consumed
    unsigned int * in_seen_host_dev = nullptr; // its device pointer
    cudaEvent_t    in_scatter_event = nullptr;
    bool           in_last_fire     = false;   // the blob in in_dev came from a fire (else from a flush)
    bool           in_gate_pending = false; // a launched window waits for fire()
    bool           in_fire_armed   = false; // fire() came before the launch: the launch fires itself
    bool           in_gated_capture = false; // a gated window is being captured: the staged inputs are the gate's, nothing flushes them

    // cache buffers replaced by larger ones: a captured CUDA graph may still use them, freed with the context
    std::vector<void *> retired_mem;

    void retire_mem(char *& mem, size_t & cap) {
        if (mem != nullptr) {
            retired_mem.push_back(mem);
            mem = nullptr;
        }
        cap = 0;
    }

    void mmid16_cache_clear() {
        mmid16_cache_src1  = nullptr;
        mmid16_cache_data  = nullptr;
        mmid16_cache_key   = -1;
        mmid16_pcache_src1 = nullptr;
        mmid16_pcache_data = nullptr;
        mmid16_pcache_ids  = nullptr;
        mmid16_pcache_key  = -1;
    }
    void mmid16_cache_free() {
        if (mmid16_cache_mem != nullptr) {
            cudaFree(mmid16_cache_mem);
            mmid16_cache_mem = nullptr;
        }
        mmid16_cache_cap = 0;
        if (mmid16_pcache_mem != nullptr) {
            cudaFree(mmid16_pcache_mem);
            mmid16_pcache_mem = nullptr;
        }
        mmid16_pcache_cap = 0;
        mmid16_cache_clear();
    }

    // A GET_ROWS whose execution was deferred so it can be folded into its consumer
    // (GATED_DELTA_NET or CONCAT).  Cleared at the top of every graph computation
    // because it holds tensor pointers.
    const ggml_tensor * gdn_gather_node  = nullptr;  // the deferred GET_ROWS node
    const ggml_tensor * gdn_gather_owner = nullptr;  // the node consuming it

    int32_t *           gdn_rows_scratch   = nullptr;
    size_t              gdn_rows_scratch_n = 0;
    const ggml_tensor * gdn_rows_src       = nullptr;

    // Pending W5-K2 split DFlash2 conv (side = 1: Part A skipped before Attn/FFN, executed at Part B MUL)
    const ggml_tensor * fn_dflash2_conv_w0          = nullptr;
    const ggml_tensor * fn_dflash2_conv_weight_all  = nullptr;
    const ggml_tensor * fn_dflash2_conv_coeffs_side = nullptr;
    const ggml_tensor * fn_dflash2_conv_base_view   = nullptr;
    int                 fn_dflash2_conv_j_mul       = -1;
    int                 fn_dflash2_conv_n_b         = 0;
    void fn_dflash2_conv_clear() {
        fn_dflash2_conv_w0          = nullptr;
        fn_dflash2_conv_weight_all  = nullptr;
        fn_dflash2_conv_coeffs_side = nullptr;
        fn_dflash2_conv_base_view   = nullptr;
        fn_dflash2_conv_j_mul       = -1;
        fn_dflash2_conv_n_b         = 0;
    }

    // Called on every consumption; does not forget gdn_rows_src
    void gdn_gather_clear() {
        gdn_gather_node  = nullptr;
        gdn_gather_owner = nullptr;
    }
    void gdn_gather_reset_graph() {
        gdn_gather_clear();
        gdn_rep_gather_clear();
        gdn_rows_src = nullptr;
    }
    void gdn_gather_free() {
        if (gdn_rows_scratch != nullptr) {
            cudaFree(gdn_rows_scratch);
            gdn_rows_scratch = nullptr;
        }
        gdn_rows_scratch_n = 0;
        gdn_gather_reset_graph();
    }

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

    // Replaced persistent cache buffers kept alive until context teardown whenever a captured
    // CUDA graph instance may still reference their device pointers.
    std::vector<void *> cache_retired_mem;

    void retire_cache_mem(char *& mem, size_t & cap) {
        if (mem != nullptr) {
            cache_retired_mem.push_back(mem);
            mem = nullptr;
        }
        cap = 0;
    }

    void free_retired_cache_mem() {
        for (void * mem : cache_retired_mem) {
            cudaFree(mem);
        }
        cache_retired_mem.clear();
    }

    // Quantized-activation cache for the sm_60 Q8_0 mat-vec (mmvq-f16-sm60.cu).
    // Plain device allocation (NOT ctx.pool(), which is LIFO) reused across sibling projections
    // sharing src1, cleared at start/end of every graph_compute and invalidated on dst overlap.
    char *              a16_cache_mem        = nullptr;
    size_t              a16_cache_cap        = 0;
    const ggml_tensor * a16_cache_src1       = nullptr;
    const void *        a16_cache_data       = nullptr;
    size_t              a16_cache_src1_bytes = 0;
    cudaStream_t        a16_cache_stream     = nullptr;
    size_t              a16_cache_aq_size    = 0;
    size_t              a16_cache_ads_size   = 0;
    int64_t             a16_cache_s[5]       = { 0, 0, 0, 0, 0 };

    void a16_cache_clear() {
        a16_cache_src1       = nullptr;
        a16_cache_data       = nullptr;
        a16_cache_src1_bytes = 0;
        a16_cache_stream     = nullptr;
        a16_cache_aq_size    = 0;
        a16_cache_ads_size   = 0;
        a16_cache_s[0] = a16_cache_s[1] = a16_cache_s[2] = a16_cache_s[3] = a16_cache_s[4] = 0;
    }

    void a16_cache_invalidate_overlap(const void * dst_data, const size_t dst_bytes) {
        if (a16_cache_src1 == nullptr || dst_data == nullptr || dst_bytes == 0 ||
                a16_cache_data == nullptr || a16_cache_src1_bytes == 0) {
            return;
        }
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst_data);
        const uintptr_t d1 = d0 + dst_bytes;
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(a16_cache_data);
        const uintptr_t s1 = s0 + a16_cache_src1_bytes;
        if (d0 < s1 && s0 < d1) {
            a16_cache_clear();
        }
    }

    void a16_cache_free() {
        if (a16_cache_mem != nullptr) {
            cudaFree(a16_cache_mem);
            a16_cache_mem = nullptr;
        }
        a16_cache_cap = 0;
        a16_cache_clear();
    }

    // Converted F32->F16 src1 cache for cuBLAS prefill GEMMs (mm.cu).
    // Plain device allocation reused across projections sharing src1, cleared at start/end of
    // every graph_compute and invalidated on dst overlap.
    char *              f16_src1_cache_mem        = nullptr;
    size_t              f16_src1_cache_cap        = 0;
    const ggml_tensor * f16_src1_cache_src1       = nullptr;
    const void *        f16_src1_cache_data       = nullptr;
    size_t              f16_src1_cache_src1_bytes = 0;
    int64_t             f16_src1_cache_nelem      = 0;
    cudaStream_t        f16_src1_cache_stream     = nullptr;

    void f16_src1_cache_clear() {
        f16_src1_cache_src1       = nullptr;
        f16_src1_cache_data       = nullptr;
        f16_src1_cache_src1_bytes = 0;
        f16_src1_cache_nelem      = 0;
        f16_src1_cache_stream     = nullptr;
    }

    void f16_src1_cache_invalidate_overlap(const void * dst_data, const size_t dst_bytes) {
        if (f16_src1_cache_src1 == nullptr || dst_data == nullptr || dst_bytes == 0 ||
                f16_src1_cache_data == nullptr || f16_src1_cache_src1_bytes == 0) {
            return;
        }
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst_data);
        const uintptr_t d1 = d0 + dst_bytes;
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(f16_src1_cache_data);
        const uintptr_t s1 = s0 + f16_src1_cache_src1_bytes;
        if (d0 < s1 && s0 < d1) {
            f16_src1_cache_clear();
        }
    }

    void f16_src1_cache_free() {
        if (f16_src1_cache_mem != nullptr) {
            cudaFree(f16_src1_cache_mem);
            f16_src1_cache_mem = nullptr;
        }
        f16_src1_cache_cap = 0;
        f16_src1_cache_clear();
    }

    // Per-stream Q8_1 quantized-activation cache for MMVQ (mmvq.cu).
    // Fixed-size device buffer so the pointer stays constant across CUDA graph captures/replays.
    void *       q8_cache_buf       = nullptr;
    size_t       q8_cache_bytes     = 0;
    bool         q8_cache_valid     = false;
    const void * q8_cache_src_ptr   = nullptr;
    size_t       q8_cache_src_bytes = 0;
    int64_t      q8_cache_ne0       = 0;
    int64_t      q8_cache_nrows     = 0;

    void q8_cache_clear() {
        q8_cache_valid     = false;
        q8_cache_src_ptr   = nullptr;
        q8_cache_src_bytes = 0;
        q8_cache_ne0       = 0;
        q8_cache_nrows     = 0;
    }

    void q8_cache_invalidate_overlap(const void * dst_data, const size_t dst_bytes) {
        if (!q8_cache_valid || dst_data == nullptr || dst_bytes == 0 ||
                q8_cache_src_ptr == nullptr || q8_cache_src_bytes == 0) {
            return;
        }
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst_data);
        const uintptr_t d1 = d0 + dst_bytes;
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(q8_cache_src_ptr);
        const uintptr_t s1 = s0 + q8_cache_src_bytes;
        if (d0 < s1 && s0 < d1) {
            q8_cache_clear();
        }
    }

    void q8_cache_free() {
        if (q8_cache_buf != nullptr) {
            cudaFree(q8_cache_buf);
            q8_cache_buf = nullptr;
        }
        q8_cache_bytes = 0;
        q8_cache_clear();
    }

    // Deferred rs_replay pending-input GET_ROWS (spk, spv, spgb) piggybacked onto ssm_conv_state.
    ggml_tensor * gdn_rep_gather[3] = { nullptr, nullptr, nullptr };
    int           gdn_rep_gather_n  = 0;

    void gdn_rep_gather_clear() {
        gdn_rep_gather[0] = gdn_rep_gather[1] = gdn_rep_gather[2] = nullptr;
        gdn_rep_gather_n  = 0;
    }

    // Per-context device hint + pinned ring buffer for live valid KV length (__ldcg in captured graphs).
    int32_t * d_kv_valid_hint    = nullptr;
    int32_t * h_kv_valid_hint    = nullptr;
    uint32_t  kv_valid_hint_idx  = 0;
    int32_t   last_kv_valid_hint = -1;

    int32_t * get_d_kv_valid_hint();
    void      sync_kv_valid_hint_async(cudaStream_t s);
    void      kv_valid_hint_free();

    // Native Planar Dense Engine activation cache (fn-nemochonk.cuh).
    // Pre-allocated once in ggml_cuda_fn_planes_optimize() before CUDA graph capture so
    // graph_compute / capture never calls cudaMalloc.
    struct fn_act_slot {
        const ggml_tensor * key       = nullptr;
        const void *        data      = nullptr;
        size_t              src_bytes = 0;
        int64_t             stride_t  = 0;
        int                 n         = 0;
        int                 nt        = 0;
        bool                full      = false;
        uint64_t            last_use  = 0;
        char *              mem       = nullptr;
        size_t              cap       = 0;
    };
    fn_act_slot fn_act[8];
    uint64_t    fn_act_clock      = 0;
    int         fn_act_prealloc_n = 0;

    std::unordered_set<uint64_t> fn_planes_uids;
    bool fn_planes_seen(const uint64_t uid) {
        if (fn_planes_uids.size() > 4096) {
            fn_planes_uids.clear();
        }
        return fn_planes_uids.insert(uid).second;
    }

    void fn_act_clear() {
        for (auto & s : fn_act) {
            s.key       = nullptr;
            s.data      = nullptr;
            s.src_bytes = 0;
            s.stride_t  = 0;
            s.full      = false;
        }
    }

    void fn_act_invalidate_overlap(const void * dst_data, const size_t dst_bytes) {
        if (dst_data == nullptr || dst_bytes == 0) {
            return;
        }
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst_data);
        const uintptr_t d1 = d0 + dst_bytes;
        for (auto & s : fn_act) {
            if (s.key == nullptr || s.data == nullptr || s.src_bytes == 0) {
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

    void fn_act_free() {
        for (auto & s : fn_act) {
            if (s.mem != nullptr) {
                cudaFree(s.mem);
                s.mem = nullptr;
            }
            s.cap = 0;
        }
        fn_act_prealloc_n = 0;
        fn_act_clear();
    }

    // Declared before cuda_graphs so CUDA graph instances are destroyed before fn_act buffers are freed.
    struct fn_act_raii_cleanup {
        ggml_backend_cuda_context * owner = nullptr;
        explicit fn_act_raii_cleanup(ggml_backend_cuda_context * o) : owner(o) {}
        fn_act_raii_cleanup(const fn_act_raii_cleanup &) = delete;
        fn_act_raii_cleanup & operator=(const fn_act_raii_cleanup &) = delete;
        ~fn_act_raii_cleanup() {
            if (owner != nullptr) {
                if (owner->device >= 0) {
                    cudaSetDevice(owner->device);
                }
                owner->fn_act_free();
            }
        }
    };
    fn_act_raii_cleanup fn_act_cleanup { this };

    // Lazy prefill-only dequantized Q5_0 -> F16 weight cache for cuBLAS GEMMs (mm.cu).
    // Declared before cuda_graphs so CUDA graph instances are destroyed before cached allocations.
    using q5_0_f16_cache_entry = ggml_cuda_q5_0_f16_cache_entry;
    using q5_0_f16_cache_state = ggml_cuda_q5_0_f16_cache_state;

    q5_0_f16_cache_state q5_0_f16_cache;

    // Hot/cold MoE expert cache, host tier (moe-host.cuh), and sm_60 IQ/Q2_0 cold-expert prefetch (mmid-f16-sm60.cu)
    bool mmid_no_mmq         = false;
    int  mmid_skip_from      = -1;
    int  mmid_part_h         = 0;
    int  mmid_part_k         = 0;
    const char * mmid_cold_data = nullptr;
    int  mmid_n_cold         = 0;
    bool mmid_force_fallback = false;
    bool mmid_cold_stage     = false;

    ggml_cuda_cold_prefetch   cold_pf;
    ggml_cuda_moe_host_triple moe_host;
    mh_mailbox *              moe_host_mb     = nullptr;
    uint32_t *                moe_host_dstate = nullptr;

    // converted activations of the sm_60 MUL_MAT_ID mat-vec and prompt GEMM (mmid-f16-sm60.cu)
    char *              mmid16_cache_mem   = nullptr;
    size_t              mmid16_cache_cap   = 0;
    const ggml_tensor * mmid16_cache_src1  = nullptr;
    const void *        mmid16_cache_data  = nullptr;
    int64_t             mmid16_cache_key   = -1;
    char *              mmid16_pcache_mem  = nullptr;
    size_t              mmid16_pcache_cap  = 0;
    const ggml_tensor * mmid16_pcache_src1 = nullptr;
    const void *        mmid16_pcache_data = nullptr;
    const void *        mmid16_pcache_ids  = nullptr;
    int64_t             mmid16_pcache_key  = -1;

    // cached grouping buffer for mmid_iq_vec_grp (reused across gate/up/down sharing the same ids)
    const ggml_tensor * mmid_iq_grp_ids      = nullptr;
    const void *        mmid_iq_grp_ids_data = nullptr;
    int                 mmid_iq_grp_nhot     = 0;
    int                 mmid_iq_grp_n_all    = 0;

    // expert cache (expert-cache.cuh)
    const ggml_tensor * ec_last_ids = nullptr;
    bool                ec_pending  = false;
    cudaEvent_t         ec_event    = nullptr;
    bool                ec_wait     = false;
    bool                ec_pend     = false;
    std::future<void>   ec_future;

    // retired device buffers freed on context teardown (graphs may still reference earlier pointers)
    std::vector<void *> retired_mem;

    void retire_mem(char *& mem, size_t & cap) {
        if (mem != nullptr) {
            retired_mem.push_back(mem);
            mem = nullptr;
        }
        cap = 0;
    }

    void mmid16_cache_clear() {
        mmid16_cache_src1  = nullptr;
        mmid16_cache_data  = nullptr;
        mmid16_cache_key   = -1;
        mmid16_pcache_src1 = nullptr;
        mmid16_pcache_data = nullptr;
        mmid16_pcache_ids  = nullptr;
        mmid16_pcache_key  = -1;
        mmid_iq_grp_ids      = nullptr;
        mmid_iq_grp_ids_data = nullptr;
        mmid_iq_grp_nhot     = 0;
        mmid_iq_grp_n_all    = 0;
    }

    void mmid16_cache_free() {
        if (mmid16_cache_mem != nullptr) {
            cudaFree(mmid16_cache_mem);
            mmid16_cache_mem = nullptr;
        }
        mmid16_cache_cap = 0;
        if (mmid16_pcache_mem != nullptr) {
            cudaFree(mmid16_pcache_mem);
            mmid16_pcache_mem = nullptr;
        }
        mmid16_pcache_cap = 0;
        mmid16_cache_clear();
    }

    unsigned long long * fn_dbg_get() { return nullptr; }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;
    uint64_t graph_epoch = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            // GGML_CUDA_CUBLAS_WORKSPACE_MB=n sets the workspace (measurement: 0 = none, so cuBLAS cannot split K; its
            // split-K GEMMs zero a per-tile semaphore array with a memset node that waits on the copy engine behind
            // the cold-expert H2D pieces of a prompt graph: ~1 ms per split-K GEMM on a P100, see PP1_PROGRESS.md)
            static const long ws_env = getenv("GGML_CUDA_CUBLAS_WORKSPACE_MB") != nullptr ? atol(getenv("GGML_CUDA_CUBLAS_WORKSPACE_MB")) : -1;
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = ws_env >= 0 ? (size_t) ws_env * 1024 * 1024 : (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            if (cublas_workspace_sizes[device] > 0) {
                CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            }
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
