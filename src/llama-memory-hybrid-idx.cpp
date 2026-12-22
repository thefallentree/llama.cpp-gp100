#include "llama-memory-hybrid-idx.h"

#include <cstring>

#include "fn-prof.h"
FN_PROF_DECL("mem");

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <type_traits>

namespace {
uint32_t kpool_pad(uint32_t n_pool);
}

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, attn_mmap_dir, filter_attn_mmap),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows (glm5-next: key | gate, qwen4exp: key) by cell; the pooled
        // keys live in the table of mem_pool, by pool slot
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row - 1 : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        // the indexer keys are f16 whatever the attention cache's type (the glm5-next kernels read f16 rows);
        // LLAMA_IDX_CACHE_TYPE=q8_0 halves them for a k-pool indexer whose raw rows are only ever pooled
        // (qwen4exp: 768 MiB per card at a 262144 context, mirrored on every device; the pooled table stays f16)
        static const ggml_type type_idx = [] {
            const char * e = getenv("LLAMA_IDX_CACHE_TYPE");
            return e != nullptr && strcmp(e, "q8_0") == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        }();
        GGML_ASSERT(type_idx == GGML_TYPE_F16 || (model.hparams.indexer_kpool > 0 && hparams_idx.n_embd_head_k_full % 32 == 0));
        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_idx, type_idx, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()),
    hparams_pool(hparams_idx),
    mem_pool(filter_idx == nullptr || model.hparams.indexer_kpool == 0 ? nullptr : [&] {
        const uint32_t kpool   = model.hparams.indexer_kpool;
        const uint32_t n_seq_u = unified ? n_seq_max : 1; // sequences sharing a stream's table
        kpool_cap = (kv_size/kpool + n_seq_u - 1)/n_seq_u;
        // the indexer reads the slots in use padded like the pool count (kpool_pad), so the table holds that many
        const uint32_t n_slot  = kpool_pad(kpool_cap*n_seq_u + KPOOL_PAD_SLOTS);

        hparams_pool.n_embd_head_k_full = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer pool table, size = %u slots (%u per sequence)\n", __func__, n_slot, kpool_cap);

        return new llama_kv_cache(
            model, no_alloc, hparams_pool, GGML_TYPE_F16, GGML_TYPE_F16, v_trans, offload, unified,
            n_slot, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_pool_");
    }()),
    hparams_cells(hparams_pool),
    mem_cells(mem_pool == nullptr ? nullptr : [&] {
        // one tensor, that of the first indexer layer: the members of a pool are the same in every layer
        const uint32_t n_layer = model.hparams.n_layer() + model.hparams.n_layer_nextn;
        for (uint32_t il = 0; il < n_layer && il_cells < 0; ++il) {
            if (filter_idx((int32_t) il)) {
                il_cells = (int32_t) il;
            }
        }
        GGML_ASSERT(il_cells >= 0);
        const int32_t il_first = il_cells;
        layer_filter_cb filter_first = [il_first](int32_t il) { return il == il_first; };

        hparams_cells.n_embd_head_k_full = model.hparams.indexer_kpool;

        return new llama_kv_cache(
            model, no_alloc, hparams_cells, GGML_TYPE_F32, GGML_TYPE_F32, v_trans, offload, unified,
            mem_pool->get_size(), n_seq_max, n_swa, swa_type,
            nullptr, filter_first, nullptr, nullptr, "idx_cells_");
    }()) {}

uint32_t llama_memory_hybrid_idx::kpool_slot(llama_seq_id seq_id, uint32_t k) const {
    GGML_ASSERT(mem_pool != nullptr);
    const bool     unified = mem_idx->get_n_stream() == 1;
    const uint32_t strm    = unified ? 0 : mem_idx->get_stream(seq_id);
    return strm*mem_pool->get_size() + (unified ? (uint32_t) seq_id*kpool_cap : 0) + k;
}

uint32_t llama_memory_hybrid_idx::kpool_slot_pad(uint32_t i) const {
    GGML_ASSERT(mem_pool != nullptr);
    return mem_pool->get_size()*mem_pool->get_n_stream() - 1 - i % KPOOL_PAD_SLOTS;
}

uint32_t llama_memory_hybrid_idx::kpool_slot_top() const {
    GGML_ASSERT(mem_pool != nullptr);
    const uint32_t n_stream = mem_pool->get_n_stream();
    return (n_stream - 1)*mem_pool->get_size() + kpool_cap*(n_stream == 1 ? mem_pool->get_n_seq_max() : 1);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
    if (mem_pool) {
        mem_pool->clear(data);
    }
    if (mem_cells) {
        mem_cells->clear(data);
    }
}

void llama_memory_hybrid_idx::set_kv_pad_hint(uint32_t hint) {
    llama_memory_hybrid::set_kv_pad_hint(hint);

    if (mem_idx) {
        mem_idx->set_kv_pad_hint(hint);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }
        for (auto & p : kpool_restored_to) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
    kpool_restored_to[seq_id] = std::min(kpool_restored_to[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    if (mem_pool) {
        for (const auto & buft_size : mem_pool->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    if (mem_cells) {
        for (const auto & buft_size : mem_cells->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }

    if (pool_rows_in_state(flags)) {
        pool_rows_write(io, seq_id);
    }
}

bool llama_memory_hybrid_idx::pool_rows_in_state(llama_state_seq_flags flags) const {
    static const bool off = getenv("LLAMA_KPOOL_STATE") != nullptr && atoi(getenv("LLAMA_KPOOL_STATE")) == 0;
    return mem_pool != nullptr && !off && !g_state_layer_filter.active &&
           !(flags & (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        const bool with_rows = pool_rows_in_state(flags);
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty() && !(with_rows && seq_id >= 0)) {
                mem_idx_stale_set(seq_id, 0);
            }
            // with the rows section below the stale position stays what it is: 0 after the sequence was removed (the
            // layout is rebuilt once, by the first segment), the end of the restored pools after an earlier segment
            // (the layout update then appends the new cells instead of rebuilding from the sequence's first cell)
        }

        // the pooled rows that came with the state: the sequence re-pools only from where they stop
        if (with_rows) {
            llama_pos clean_to = 0;
            if (!pool_rows_read(io, seq_id, clean_to)) {
                throw std::runtime_error("failed to restore the indexer pool rows");
            }
            if (seq_id >= 0 && !sinfos_attn.empty()) {
                kpool_restored_to[seq_id] = clean_to;
                mem_idx_stale[seq_id]     = clean_to;
                LLAMA_LOG_DEBUG("%s: seq %d pools restored up to position %d\n", __func__, seq_id, clean_to);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_pool() const {
    return mem_pool.get();
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_cells() const {
    return mem_cells.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
    uint32_t n_slot_used = 0; // one past the last pooled-table slot of any sequence
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<std::pair<llama_seq_id, uint32_t>> new_pools; // (sequence, pool index) of the pools marked new
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_slot_used = 0;
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    // temporary switch, see llama_kv_cache::get_n_kv
    static const uint32_t geom = getenv("LLAMA_KV_PAD_GEOM") != nullptr ? (uint32_t) std::max(0, atoi(getenv("LLAMA_KV_PAD_GEOM"))) : 0;
    if (geom) {
        // doubling up to 16384 pools (a 64K context of 4-cell pools), then steps of 4096: every pool the indexer
        // scores and the top-k sifts costs the same at every window, a doubling past 16384 wastes up to half of them
        // for a graph rebuild saved every 16K generated tokens
        uint32_t g = 64*geom;
        while (g < n_pool + 1 && g < 16384) {
            g *= 2;
        }
        if (g < n_pool + 1) {
            g = GGML_PAD(n_pool + 1, 4096);
        }
        return g;
    }
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;
    lay.n_slot_used = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
        if (!sq.pools.empty()) {
            if (sq.pools.size() > kpool_cap) {
                GGML_ABORT("%s: sequence %d has %zu pools, the pooled table holds %u per sequence (the context divided by "
                           "the sequences of a unified cache)\n", __func__, s, sq.pools.size(), kpool_cap);
            }
            lay.n_slot_used = std::max(lay.n_slot_used, kpool_slot(s, (uint32_t) sq.pools.size()));
        }
    }

    return lay;
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (kpool_shared ? mem_idx->get_n_seq_max() : mem_idx->get_n_stream()));
}

bool llama_memory_hybrid_idx::kpool_shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const uint32_t n_slot_top = mem->kpool_slot_top();
        st.n_pool_real = std::max(st.n_pool_real, n_slot_top);
        st.n_slot_used = std::max(st.n_slot_used, n_slot_top);
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

void llama_memory_hybrid_idx_context::reapply_tokens() {
    llama_memory_hybrid_context::reapply_tokens();
    if (ctx_idx) {
        ctx_idx->reapply_tokens();
    }
}

bool llama_memory_hybrid_idx_context::apply() {
    FN_PROF_T(t_a0);
    bool res = llama_memory_hybrid_context::apply();
    FN_PROF_ADD("apply.hybrid", t_a0);

    if (ctx_idx) {
        FN_PROF_T(t_a1);
        res = res & ctx_idx->apply();
        FN_PROF_ADD("apply.idx", t_a1);
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        FN_PROF_T(t_a2);
        mem->kpool_layout_update();
        FN_PROF_ADD("apply.kpool_layout", t_a2);
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        FN_PROF_T(t_a3);
        kpool_build_state(get_ubatch());
        FN_PROF_ADD("apply.kpool_state", t_a3);
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_mem_pool() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, ggml_tensor * p, ggml_tensor * c, int64_t n_embd) : ctx(ctx) {
    // rows of k are the per-token part (glm5-next: key | gate, qwen4exp: key), rows of p the pooled keys by slot,
    // rows of c the member cells by slot
    const int64_t n_tok = k->ne[0];
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0 && p->ne[0] == n_embd);

    const int64_t n_cells = k->ne[1]*k->ne[2];
    const int64_t n_slots = p->ne[1]*p->ne[2];
    GGML_ASSERT(c->ne[1]*c->ne[2] == n_slots);

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,    n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, p, n_embd,   n_slots, p->nb[1], 0);
    members  = ggml_view_2d(ctx, c, c->ne[0], n_slots, c->nb[1], 0);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::pooled_rows(int64_t n_pool) const {
    GGML_ASSERT(n_pool <= pooled->ne[1]);
    return ggml_view_2d(ctx, pooled, pooled->ne[0], n_pool, pooled->nb[1], 0);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_members(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, members, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::member_rows(int64_t n_pool) const {
    GGML_ASSERT(n_pool <= members->ne[1]);
    return ggml_view_2d(ctx, members, members->ne[0], n_pool, members->nb[1], 0);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_mem_pool() != nullptr && mem->get_mem_cells() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), mem->get_mem_pool()->get_k_storage(il),
                        mem->get_mem_cells()->get_k_storage(mem->kpool_cells_layer()), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;
    st.n_slot_used = lay.n_slot_used;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pool's slot of the pooled table.
// 4. The indexer reads the table in place (pooled_rows) or gathers it by slot (pool_cells): fresh pools just written,
//    older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting their slots.
// Orphaned slots are never cleared: a slot is only ever read while a pool owns it, and the mask hides the rest.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   pool    = mem->get_mem_pool();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_slot_used = lay.n_slot_used;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // every sequence owns its slots: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // pool the same members into slots of their own
    st.new_pools.clear();
    auto mark = [&](llama_seq_id s, size_t k) {
        if (st.is_new[pool_start[s] + k] != st.generation) {
            st.is_new[pool_start[s] + k] = st.generation;
            st.new_pools.emplace_back(s, (uint32_t) k);
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every slot the table can hold, so never pad past n_slot_max
    const uint32_t n_slot_max = pool->get_size()*pool->get_n_stream();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_slot_used) - 1, n_slot_max})});

    // LLAMA_GRAPH_SLOTS_DEBUG=2: the pools re-pooled by this ubatch (a count above the bound changes the graph shape: M2)
    static const int slots_debug = getenv("LLAMA_GRAPH_SLOTS_DEBUG") != nullptr ? atoi(getenv("LLAMA_GRAPH_SLOTS_DEBUG")) : 0;
    if (slots_debug > 1 && st.n_new > bound) {
        std::string pools_s;
        for (size_t i = 0; i < st.new_pools.size() && i < 8; ++i) {
            const auto & sq = lay.seqs[st.new_pools[i].first];
            const uint32_t j = sq.pools[st.new_pools[i].second];
            pools_s += " " + std::to_string(st.new_pools[i].second) + "@" + std::to_string(sq.cells[j].first);
        }
        LLAMA_LOG_WARN("%s: ubatch %u tokens at pos %d: n_new %u (bound %u) stale_from %d, pools%s%s\n", __func__, ubatch.n_tokens,
                ubatch.n_tokens > 0 ? ubatch.pos[0] : -1, st.n_new, bound, (int) mem_idx_stale_batch[ubatch.seq_id[0][0]], pools_s.c_str(),
                st.new_pools.size() > 8 ? " ..." : "");
    }

    // temporary (LLAMA_KPOOL_DEBUG=1): when the sizes of the graph change
    static const bool debug = getenv("LLAMA_KPOOL_DEBUG") != nullptr;
    if (debug) {
        static uint32_t last_kv[2] = {}, last_pad[2] = {};
        static const void * who[2] = {};
        const int w = who[0] == mem || who[0] == nullptr ? 0 : 1;
        who[w] = mem;
        const uint32_t n_kv = get_idx()->get_n_kv(), pad = kpool_pad(st.n_pool_real);
        if (n_kv != last_kv[w] || pad != last_pad[w]) {
            fprintf(stderr, "\nkpool-sizes: mem %d n_tokens %u n_kv %u -> %u, n_pool_real %u pad %u -> %u, n_new %u\n", w, ubatch.n_tokens,
                    last_kv[w], n_kv, st.n_pool_real, last_pad[w], pad, st.n_new);
            last_kv[w]  = n_kv;
            last_pad[w] = pad;
        }
    }
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_slot_used);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

bool llama_memory_hybrid_idx_context::graph_is_large() const {
    // a decode ubatch re-pools at most n_tokens/kpool + 1 pools; after a restore (cache-ram, state load) the first
    // ubatch re-pools every pool: 255K cells gather 125 MiB of f32 rows, 160 MiB of compute buffer in all
    static const uint32_t n_max = getenv("LLAMA_KPOOL_NEW_SLOT_MAX") != nullptr ? (uint32_t) atoi(getenv("LLAMA_KPOOL_NEW_SLOT_MAX")) : 64;
    return kpool_st != nullptr && i_kpool == i_cur && kpool_st->n_new_g > n_max;
}

int32_t llama_memory_hybrid_idx_context::kpool_cells_layer() const {
    GGML_ASSERT(mem != nullptr);
    return mem->kpool_cells_layer();
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * new_pool_cells) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_mem_pool() != nullptr);
    GGML_ASSERT(pool_cells == nullptr || ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(pool_idxs == nullptr || ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    // the mask as {lo, hi} slot ranges per token (I32 [2, n_tokens]) carries no pool count: the graph scores
    // kpool_pad(n_slot_used) slots, as get_n_kpool() told it
    const bool     mask_range = pool_mask->type == GGML_TYPE_I32;
    const uint32_t n_pool   = mask_range ? kpool_pad(st.n_slot_used) : (uint32_t) pool_mask->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_slot_used));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_cells == nullptr || pool_cells->ne[0] == (int64_t) n_pool);
    GGML_ASSERT(pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(!mask_range || (pool_mask->ne[0] == 2 && sel_mask == nullptr));
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs == nullptr || (pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool));
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g); // [kpool, n_new] (qwen4exp) or flat (glm5-next)
    // the graph always scatters the fresh pooled keys back into the table, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }
    if (new_pool_cells != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_cells->buffer) && new_pool_cells->type == GGML_TYPE_F32);
        GGML_ASSERT(new_pool_cells->ne[0] == (int64_t) kpool && new_pool_cells->ne[1] == (int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded entries read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    int32_t * pcell = pool_cells != nullptr ? (int32_t *) pool_cells->data : nullptr;
    int32_t * pidx  = pool_idxs != nullptr ? (int32_t *) pool_idxs->data : nullptr;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;
    float *   ncel  = new_pool_cells != nullptr ? (float *) new_pool_cells->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the slots of every sequence's pools, in pool order (pool k of sequence s at kpool_slot(s, k))
    std::array<uint32_t, LLAMA_MAX_SEQ> seq_slot0{};
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        if (!sq.pools.empty()) {
            seq_slot0[s] = mem->kpool_slot(s, 0);
            GGML_ASSERT(seq_slot0[s] + sq.pools.size() <= n_pool);
        }
    }

    // the members of every slot, when the graph takes them as an input: every slot not owned by a live pool gets
    // the sentinel members, so a selected padded slot is dead (the device table leaves the mask to hide them)
    if (pidx != nullptr || pcell != nullptr) {
        if (pidx != nullptr) {
            std::fill(pidx, pidx + (size_t) n_pool*kpool, sentinel);
        }
        if (pcell != nullptr) {
            std::fill(pcell, pcell + n_pool, 0);
        }
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            const bool inert = n_stream_kv > 1 && !seq_in_ub[s];
            for (size_t pi = 0; pi < sq.pools.size(); ++pi) {
                const uint32_t j    = sq.pools[pi];
                const uint32_t slot = seq_slot0[s] + (uint32_t) pi;
                if (pcell != nullptr) {
                    pcell[slot] = (int32_t) slot;
                }
                if (pidx != nullptr) {
                    for (uint32_t k = 0; k < kpool; ++k) {
                        pidx[(size_t) slot*kpool + k] = inert ? sentinel : (int32_t) sq.cells[j + k].second;
                    }
                }
            }
        }
    }

    // the pools to re-pool: their members for the gather of the raw keys and for the device table, their slot
    GGML_ASSERT(st.new_pools.size() == n_new);
    for (uint32_t i_new = 0; i_new < n_new; ++i_new) {
        const llama_seq_id s    = st.new_pools[i_new].first;
        const auto &       sq   = lay.seqs[s];
        const uint32_t     pi   = st.new_pools[i_new].second;
        const uint32_t     j    = sq.pools[pi];
        const uint32_t     slot = seq_slot0[s] + pi;
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
            if (ncel != nullptr) {
                ncel[(size_t) i_new*kpool + k] = (float) sq.cells[j + k].second;
            }
        }
        nrep[i_new] = slot;
        if (npos != nullptr) {
            // a pooled key is rotated to the M-RoPE position of its first member
            const uint32_t c = sq.cells[j].second;
            const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
            npos[0*n_new_g + i_new] = sq.cells[j].first;
            npos[1*n_new_g + i_new] = e.y;
            npos[2*n_new_g + i_new] = e.x;
            npos[3*n_new_g + i_new] = sq.cells[j].first;
        }
    }

    // Padded entries re-pool the dummy cell into the spare slots at the top of the table, which no pool owns.
    for (uint32_t i = n_new; i < n_new_g; ++i) {
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i*kpool + k] = (int32_t) dummy_cell;
            if (ncel != nullptr) {
                ncel[(size_t) i*kpool + k] = (float) (dummy_cell % kv_size);
            }
        }
        nrep[i] = mem->kpool_slot_pad(i - n_new);
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s  = ubatch->seq_id[i][0];
            const llama_pos    p  = ubatch->pos[i];
            const auto &       sq = lay.seqs[s];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_slot0[s];
            const uint32_t np = (uint32_t) sq.pools.size();
            // the pools end at increasing positions
            const uint32_t nv = by_order ? std::min(np, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j + kpool - 1].first; }) - sq.pools.begin());
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (mask_range) {
        int32_t * r = (int32_t *) pool_mask->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s  = ubatch->seq_id[i][0];
            const llama_pos    p  = ubatch->pos[i];
            const auto &       sq = lay.seqs[s];
            const uint32_t p0 = seq_slot0[s];
            const uint32_t np = (uint32_t) sq.pools.size();
            const uint32_t nv = by_order ? std::min(np, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j + kpool - 1].first; }) - sq.pools.begin());
            GGML_ASSERT(p0 + nv <= n_pool);
            r[2*i + 0] = (int32_t) p0;
            r[2*i + 1] = (int32_t) (p0 + nv);
        }
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

// M2: the pools of the sequence whose last position lies in the saved range and whose rows are valid (not staled): their index
// range [k0, k0 + n) and the rows of the pooled table; a whole-context state (seq_id < 0) carries none
void llama_memory_hybrid_idx::pool_rows_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    uint32_t k0 = 0;
    uint32_t n  = 0;
    uint32_t strm = 0;

    if (seq_id >= 0) {
        // the layout as of the cells now (state_write is const: the layout is a cache of the cells)
        const auto & lay = const_cast<llama_memory_hybrid_idx *>(this)->kpool_layout_update();
        const auto & sq  = lay.seqs[seq_id];
        const uint32_t kpool = get_kpool();
        const llama_pos stale = mem_idx_stale[seq_id];
        const auto & f = g_state_layer_filter;

        strm = sq.strm;
        // a pool goes with the range holding its last position (its earlier members are restored before it, the
        // segments of a conversation come back in order), and only while its row is valid (not staled)
        uint32_t k1 = 0;
        for (uint32_t k = 0; k < sq.pools.size(); ++k) {
            const llama_pos p_hi = sq.cells[sq.pools[k] + kpool - 1].first;
            const bool inside = f.in_range(p_hi) && p_hi < stale;
            if (!inside) {
                if (n == 0) {
                    k0 = k + 1;
                    continue;
                }
                break;
            }
            k1 = k + 1;
            n  = k1 - k0;
        }
        if (n == 0) {
            k0 = 0;
        }
    }

    io.write(&k0, sizeof(k0));
    io.write(&n,  sizeof(n));
    const uint32_t row0 = n > 0 ? kpool_slot(seq_id, k0) - strm*mem_pool->get_size() : 0;
    mem_pool->state_write_rows(io, strm, row0, n);
}

// clean_to: the position up to which the sequence's pools are restored from its start (0 = none)
bool llama_memory_hybrid_idx::pool_rows_read(llama_io_read_i & io, llama_seq_id seq_id, llama_pos & clean_to) {
    uint32_t k0, n;
    io.read(&k0, sizeof(k0));
    io.read(&n,  sizeof(n));

    clean_to = seq_id >= 0 ? kpool_restored_to[seq_id] : 0;

    if (seq_id < 0) {
        if (n != 0) {
            LLAMA_LOG_ERROR("%s: a whole-context state carries no pool rows\n", __func__);
            return false;
        }
        return mem_pool->state_read_rows(io, 0, 0, 0);
    }

    const auto & lay = kpool_layout_update();
    const auto & sq  = lay.seqs[seq_id];
    const uint32_t kpool = get_kpool();

    if ((size_t) k0 + n > sq.pools.size()) {
        // M3: the restored cells do not group into the saved pools (a hole in the sequence): the rows are skipped and
        // the sequence re-pools from its restored clean prefix on, instead of failing the whole restore
        LLAMA_LOG_WARN("%s: pools [%u, %u) saved, the sequence has %zu: rows skipped, re-pooled from %d\n", __func__, k0, k0 + n,
                sq.pools.size(), clean_to);
        if (!mem_pool->state_skip_rows(io)) {
            return false;
        }
        mem_idx_stale_set(seq_id, clean_to);
        return true;
    }

    const uint32_t row0 = n > 0 ? kpool_slot(seq_id, k0) - sq.strm*mem_pool->get_size() : 0;
    if (!mem_pool->state_read_rows(io, sq.strm, row0, n)) {
        return false;
    }

    if (n > 0) {
        // the members of the restored pools: the cells the tokens were placed in now
        if (mem_cells) {
            std::vector<float> members((size_t) n*kpool);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t j = sq.pools[k0 + i];
                for (uint32_t k = 0; k < kpool; ++k) {
                    members[(size_t) i*kpool + k] = (float) sq.cells[j + k].second;
                }
            }
            mem_cells->set_rows_host(sq.strm, 0, row0, n, members.data());
        }

        const llama_pos p_start = sq.cells[sq.pools[k0]].first;
        const llama_pos p_end   = sq.cells[sq.pools[k0 + n - 1] + kpool - 1].first + 1;
        if (k0 == 0 || clean_to >= p_start) {
            clean_to = std::max(clean_to, p_end);
        }
    }

    return true;
}

