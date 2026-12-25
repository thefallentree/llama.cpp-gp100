#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);
    // the nextn output slots that llama_set_embeddings_nextn_slot can switch between (1 = no double buffer)
    int32_t get_embeddings_nextn_slots() const;
    uint32_t nextn_row_width() const;

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_source(int32_t source);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);

    // pipelined prefill (llama_set_layer_range, llama_set_hc_input)
    void set_layer_range(int32_t il_begin, int32_t il_end);
    void set_hc_input(const float * data, llama_pos pos0, int64_t n_rows);
    int32_t set_prompt_end(llama_seq_id seq_id, llama_pos pos_end);
    void set_embeddings_nextn_slot(int32_t slot);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // Launch-ahead: decode_prepare runs a decode whose token ids (some of them) are placeholders: the graph is
    // launched and waits on the device for its token-dependent inputs. decode_commit gives the ids, sets those
    // inputs and releases the graph, then extracts the outputs as decode does. Between the two the context is not
    // synchronized (no accessor is called), other contexts may run. One ubatch per prepared decode.
    int decode_prepare(const llama_batch_ext & batch_inp);
    int decode_commit(const llama_token * tokens, size_t n_tokens);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    void set_tp_gpu_topk(int32_t k, float min_p_floor);
    bool tp_topk_active() const;
    int32_t tp_topk_k_effective() const;

private:
    llm_graph_result * get_gf_res_prev();

    // DeepSeek-V4.1 exact long-prompt layer skip: whether a ubatch lies wholly before the rows the layers after the last
    // stream source need their own work for (llama_set_prompt_end)
    bool prompt_skip_for(const llama_ubatch & ubatch, uint32_t n_outputs, llm_graph_type gtype) const;

    // the end of the prompt being read, per sequence
    std::map<llama_seq_id, llama_pos> prompt_end;
    uint32_t prompt_tail = 0; // the rows before the end that run in full, as of the last llama_set_prompt_end

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                    ggml_backend_sched_t   sched) const;

    llm_graph_params & graph_params_reuse(
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype);

    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;
        std::map<llama_seq_id, std::string>     sampler_keys; // llama_sampler_graph_key of each
        // the schedulers were reserved with every sequence's sampler small (a graph key: a bare greedy, the
        // pre-selection) or absent: another such sampler needs no new reservation (a server's request after
        // request: ~175 ms each, with the kept graphs rebuilt)
        bool reserved_small = false;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    struct tp_topk_info {
        bool    configured  = false;
        int32_t req_k       = 0;
        float   min_p_floor = 0.0f;
        int32_t k_cap       = 0;

        std::vector<llama_token> ids;
        std::vector<float>       vals;
        std::vector<uint32_t>    counts; // 0 = fell back to full logits
    };

    tp_topk_info tp_topk;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers
    uint32_t             output_ids_dirty_end = 0; // high-water mark of written entries in output_ids

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    using cpu_set_threadpool_fn_t   = void (*)(ggml_backend_t, ggml_threadpool_t);
    using cpu_threadpool_pause_fn_t = void (*)(ggml_threadpool_t);
    cpu_set_threadpool_fn_t   cpu_set_threadpool_fn   = nullptr;
    cpu_threadpool_pause_fn_t cpu_threadpool_pause_fn = nullptr;
    int32_t                   last_graph_n_threads    = -1;
    ggml_threadpool_t         last_graph_tp           = nullptr;
    bool                      last_graph_tp_set       = false;

    using cuda_topk_launch_pinned_fn_t = bool (*)(ggml_backend_t, const ggml_tensor *, int, int, int);
    using cuda_topk_read_fn_t          = bool (*)(ggml_backend_t, int, int, int32_t *, float *, int32_t *);
    ggml_backend_reg_t           cuda_topk_reg             = nullptr;
    cuda_topk_launch_pinned_fn_t cuda_topk_launch_pinned   = nullptr;
    cuda_topk_read_fn_t          cuda_topk_read            = nullptr;
    bool                         ctx_needs_host_input_sync = false;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // extra graphs kept for reuse (cparams.n_graph_slots > 1), each with its own scheduler so that its
    // allocation survives while other graphs are built. used for ubatches of up to
    // LLAMA_GRAPH_SLOT_N_TOKENS_MAX tokens; anything larger goes through the main scheduler.
    struct graph_slot {
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;
        bool                   valid     = false;
        uint64_t               last_use  = 0;
        uint32_t               n_compute = 0; // computes of the graph since it was built
    };

    std::vector<graph_slot> gf_slots;

    static constexpr int LLAMA_GRAPH_SLOT_N_TOKENS_MAX = 16;

    int      gf_slot_cur   = -1; // slot holding the most recently computed graph (-1 = main scheduler)
    uint64_t gf_slot_clock = 0;

    llm_graph_params gf_params_scratch;
    bool             gf_params_scratch_dirty = true;
    bool             ctx_has_recr_layers     = false;
    bool             has_layer_inp_enabled   = false;

    // Optional per-step microsecond breakdown for MTP draft context (LLAMA_MTP_STEP_TRACE=1, default 0).
    struct mtp_step_trace_state {
        uint64_t calls             = 0;
        uint64_t hits              = 0;
        uint64_t misses            = 0;
        uint64_t tok1_calls        = 0;
        uint64_t sum_splits        = 0;
        int64_t  sum_balloc_us     = 0;
        int64_t  sum_pre_us        = 0;
        int64_t  sum_mem_init_us   = 0;
        int64_t  sum_gfind_us      = 0;
        int64_t  sum_gbuild_us     = 0;
        int64_t  sum_sched_alloc_us = 0;
        int64_t  sum_set_inp_us    = 0;
        int64_t  sum_compute_us    = 0;
        int64_t  sum_out_us        = 0;
        int64_t  sum_post_us       = 0;
        int64_t  sum_tot_us        = 0;
        int64_t  sum_tok1_tot_us   = 0;
        int64_t  sum_tok1_comp_us  = 0;
        int64_t  sum_tok1_post_us  = 0;

        // Per-decode scratch populated by process_ubatch() / decode().
        int64_t  cur_mctx_apply_us  = 0;
        int64_t  cur_gfind_us       = 0;
        int64_t  cur_gbuild_us      = 0;
        int64_t  cur_sched_alloc_us = 0;
        int64_t  cur_set_inp_us     = 0;
        int64_t  cur_compute_us     = 0;
        int64_t  cur_out_us         = 0;
        int32_t  cur_splits         = 0;
        bool     cur_hit            = false;
        bool     cur_active         = false;
        int64_t  cur_t_dec0         = 0;
        int64_t  cur_t_ba0          = 0;
        int64_t  cur_t_ba1          = 0;
        int64_t  cur_t_mi0          = 0;
        int64_t  cur_t_mi1          = 0;
        uint32_t cur_n_tokens_all   = 0;
    };
    mtp_step_trace_state mtp_trace;
    ggml_backend_sched_t sched_active() const;

    void gf_slots_invalidate();

    // drop cached decode graphs and recreate their schedulers so leftover compute
    // buffers (e.g. a previous 64k spec-decode) do not sit on the GPU through a
    // later long prefill. force=true also recreates empty slots (OOM retry).
    void gf_slots_release_compute(bool force = false);

    // compute buffer bytes of the valid graph slots, all backends
    size_t gf_slots_compute_size() const;

    void gf_slots_recreate_one(graph_slot & slot);

    // recreate the main scheduler so a prior large (prefill) compute buffer
    // does not stay resident into decode. Q4_1 110k regrow still OOMd a
    // 435 MiB CUDA1 alloc while that buffer was held.
    void gf_main_sched_recreate();

    bool main_sched_held_large = false;

    // the graph slots stayed while the main scheduler ran a large ubatch
    bool gf_slots_kept = false;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // residual rows of ubatches starting past layer 0 (llama_set_hc_input) and double-buffered nextn slots
    llama_hc_input hc_in;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // work put on the backends since the last synchronize(): the accessors synchronize at every call (a round of
    // speculative decoding makes a dozen), which is a stream synchronization per device and a look at the expert
    // cache each time; without pending work synchronize() returns at once
    bool sync_pending = true;

    // a decode launched by decode_prepare, waiting for its tokens (decode_commit)
    struct decode_pending {
        bool                     active = false;
        llama_memory_context_ptr mctx;
        llm_graph_result *       res = nullptr;
        ggml_backend_sched_t     sch = nullptr;
        uint32_t                 n_outputs_all = 0;
        int64_t                  n_outputs_prev = 0;
        int64_t                  n_tokens_prev  = 0;
        int64_t                  t_d0 = 0;
    } pending;

    // the draft chain (llama_set_draft_chain): persistent tensors a ubatch's graph writes for the next one
    struct draft_chain_t {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * tok[2]      = {};      // I32 [1]: ping-pong argmax of the draft logits of the output row
        ggml_tensor * h[2]        = {};      // F32 [n_embd_out]: ping-pong h_nextn row
        ggml_tensor * tok_embd    = nullptr; // [n_embd, n_vocab_draft]: the token embeddings of the draft vocabulary (null: model.tok_embd)
        // a draft head sharded over the vocabulary: the shards' best rows meet through an AllReduce of a one-hot
        // placement (see llama_model_qwen4exp::graph_mtp); eye [n_dev, n_dev] is the identity split by rows, off
        // [n_dev] the first row of every shard, each device holding its own row of them
        ggml_tensor * eye         = nullptr;
        ggml_tensor * off         = nullptr;
        int32_t       n           = 0;       // the chain rows of the next decode
        bool          cur_in      = false;   // the ubatch being built reads the chain tensors
        bool          cur_out     = false;   // ... writes them
        int           cur_in_idx  = 0;       // ping-pong slot read when cur_in
        int           cur_out_idx = 0;       // ping-pong slot written when cur_out
    } draft_chain;

    // DFlash2 distributed top-k gather constants on vocab-sharded Meta output.weight
    struct dflash2_gather_t {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * eye = nullptr; // F32 [top_k*n_shards, top_k*n_shards], SPLIT_AXIS_0
        ggml_tensor * off = nullptr; // F32 [top_k*n_shards], SPLIT_AXIS_0
    } dflash2_gather;

    void draft_chain_init();
    void dflash2_gather_init();

public:
    bool draft_chain_available() const { return draft_chain.tok[0] != nullptr; }
    void set_draft_chain(int32_t n_chain) { draft_chain.n = draft_chain.tok[0] != nullptr ? std::max(0, n_chain) : 0; }
    void set_disallow_graph_alloc(bool value) { disallow_graph_alloc = value; }
    bool has_warm_draft_slot(llama_seq_id seq_id, llama_pos pos_next) const;

private:
    bool prepare_cur          = false;
    bool disallow_graph_alloc = false;
    bool declined_no_window   = false;

    int  decode_impl(const llama_batch_ext & batch_inp, bool prepare);
    // the outputs of a computed ubatch (the copies to the host, asynchronous)
    void decode_extract(const llm_graph_result * res, const llama_ubatch & ubatch, uint32_t n_outputs_all, int64_t & n_outputs_prev, int64_t & n_tokens_prev, int64_t t_d0, int64_t t_d4);
    // the end of a decode: the output mappings
    void decode_finish(uint32_t n_outputs_all, int64_t t_d0);
    // the target context whose layer input device buffer the decode being finished reads (DFlash device copies, #31506)
    llama_context * inject_src_cur     = nullptr;
    ggml_backend_t  inject_backend_cur = nullptr;
    // the h_nextn device buffer written by the decode being finished and the state source it reads (#31927)
    bool            write_h_nextn_cur = false;
    llama_context * state_src_cur     = nullptr;
    ggml_backend_t  state_backend_cur = nullptr;

    // true when all backend work submitted through this context has been synchronized
    bool is_synced = true;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
