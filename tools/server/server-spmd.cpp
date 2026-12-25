#include "server-spmd.h"
#include "server-pp.h"

#include "common.h"
#include "ggml-backend.h"
#include "../../src/llama-ext.h"
#include "log.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint32_t SPMD_MAGIC = 0x53504D44u; // "SPMD"

enum spmd_op : uint32_t {
    SPMD_OP_SHUTDOWN       = 0,
    SPMD_OP_PROCESS        = 1,
    SPMD_OP_MEM_CLEAR      = 2,
    SPMD_OP_MEM_SEQ_RM     = 3,
    SPMD_OP_MEM_SEQ_CP     = 4,
    SPMD_OP_MEM_SEQ_ADD    = 5,
    SPMD_OP_CKPT_SAVE      = 6,
    SPMD_OP_CKPT_LOAD      = 7,
    SPMD_OP_CKPT_ERASE     = 8,
    SPMD_OP_DFT_CONFIG     = 9,
    SPMD_OP_DFT_STEP1      = 10,
    SPMD_OP_DFT_PROCESS    = 11,
    SPMD_OP_DFT_MEM_SEQ_RM = 12,
    SPMD_OP_DFT_MEM_CLEAR  = 13,
    SPMD_OP_IDLE           = 14,
    SPMD_OP_DSPARK_CONFIG  = 15,
    SPMD_OP_DSPARK_INJECT  = 16,
    SPMD_OP_DSPARK_DRAFT   = 17,
};

struct spmd_dspark_inject_rec {
    int32_t   row;
    llama_pos pos;
};
static_assert(sizeof(spmd_dspark_inject_rec) == 8, "spmd_dspark_inject_rec must be 8 bytes");

struct spmd_dspark_draft_rec {
    int32_t   id;
    llama_pos pos[4];
    int32_t   seq_id;
    uint8_t   output;
    uint8_t   pad[3];
};
static_assert(sizeof(spmd_dspark_draft_rec) == 28, "spmd_dspark_draft_rec must be 28 bytes");

enum spmd_dft_embd_mode : uint8_t {
    SPMD_DFT_EMBD_TOKEN_ID   = 0,
    SPMD_DFT_EMBD_INLINE     = 1,
    SPMD_DFT_EMBD_HOST_CACHE = 2,
};

enum spmd_dft_state_mode : uint8_t {
    SPMD_DFT_STATE_NONE    = 0,
    SPMD_DFT_STATE_ZERO    = 1,
    SPMD_DFT_STATE_DEV_ROW = 2,
    SPMD_DFT_STATE_TGT_TAG = 3,
    SPMD_DFT_STATE_INLINE  = 4,
};

struct spmd_dft_tok_rec {
    int32_t   id;
    llama_pos pos[4];
    int32_t   seq_id;
    int32_t   state_row;
    uint64_t  tgt_gen;
    uint16_t  n_extra_seqs;
    uint8_t   output;
    uint8_t   embd_mode;
    uint8_t   state_mode;
    uint8_t   pad[3];
};
static_assert(sizeof(spmd_dft_tok_rec) == 48, "spmd_dft_tok_rec must be 48 bytes");

// Lockstep h_nextn ring sizing shared identically by leader metadata and worker float storage.
static constexpr size_t   SPMD_H_RING_BATCHES = 32;
static constexpr uint32_t SPMD_H_SMALL_MAX    = 32;
static constexpr size_t   SPMD_H_LAST_RING    = 64;
static constexpr size_t   SPMD_HOST_EMBD_CACHE_SIZE = 64;

struct spmd_msg_hdr {
    uint32_t magic;
    uint32_t op;
    int32_t  i0;
    int32_t  i1;
    int32_t  i2;
    int32_t  i3;
    uint32_t u0;
    uint32_t u1;
    uint64_t u64_0;
    float    f0;
    uint32_t payload_bytes;
    uint32_t n_embd;
    uint32_t n_embd_rows;
    uint32_t n_extra_seqs;
    uint32_t causal_and_type; // bit 0: causal_attn, bits 8..15: process_type
};
static_assert(sizeof(spmd_msg_hdr) == 64, "spmd_msg_hdr must be exactly 64 bytes");

struct spmd_tok_rec {
    int32_t   id;
    llama_pos pos[4];
    int32_t   seq_id;
    uint16_t  n_extra_seqs;
    uint8_t   output;
    uint8_t   has_embd;
    int32_t   attn_scope;
};

using k3_bcast_global_t = bool (*)(void * buf, size_t n_bytes, int root);

static k3_bcast_global_t resolve_bcast_fn() {
    static k3_bcast_global_t fn = []() -> k3_bcast_global_t {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        if (!reg) {
            LOG_ERR("server-spmd: CUDA backend registry not found\n");
            return nullptr;
        }
        auto p = (k3_bcast_global_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_k3_broadcast_global");
        if (!p) {
            LOG_ERR("server-spmd: ggml_cuda_k3_broadcast_global proc not found\n");
        }
        return p;
    }();
    return fn;
}

static bool bcast_bytes(void * buf, size_t n_bytes) {
    auto fn = resolve_bcast_fn();
    return fn != nullptr && fn(buf, n_bytes, 0);
}

using set_kv_valid_hint_t = void (*)(int32_t);

static void reset_kv_valid_hint() {
    static set_kv_valid_hint_t fn = []() -> set_kv_valid_hint_t {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        if (!reg) {
            return nullptr;
        }
        return (set_kv_valid_hint_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_kv_valid_hint");
    }();
    if (fn != nullptr) {
        fn(0);
    }
}

using k3_set_spin_active_global_t = void (*)(bool active);

static void set_k3_spin_active(bool active) {
    static k3_set_spin_active_global_t fn = []() -> k3_set_spin_active_global_t {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        if (!reg) {
            return nullptr;
        }
        return (k3_set_spin_active_global_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_k3_set_spin_active_global");
    }();
    if (fn != nullptr) {
        fn(active);
    }
}

static std::atomic<bool> g_leader_active{false};
static std::atomic<bool> g_leader_spinning{true};
static std::mutex        g_leader_mu;
static int32_t           g_tp_topk_k     = 0;
static float             g_tp_topk_min_p = 0.0f;
static uint64_t          g_next_ckpt_id  = 1;
static std::unordered_map<const void *, uint64_t> g_ckpt_ids;
static std::vector<uint8_t> g_leader_payload;

// Lockstep metadata mirror of workers' h_nextn ring (active once spmd_leader_dft_configure succeeds).
struct spmd_h_meta_small {
    uint64_t gen   = 0;
    uint32_t n_tok = 0;
};

struct spmd_h_meta_last {
    uint64_t gen      = 0;
    int32_t  last_row = -1;
};

static bool                                           g_dft_configured = false;
static int32_t                                        g_dft_n_embd     = 0;
static bool                                           g_dft_3tap       = false;
static int32_t                                        g_dft_tap0       = -1;
static int32_t                                        g_dft_tap1       = -1;
static std::atomic<uint64_t>                          g_tgt_gen_atomic{0};
static uint64_t                                       g_last_tgt_gen   = 0;
static uint32_t                                       g_last_tgt_n_tok = 0;
static std::array<spmd_h_meta_small, SPMD_H_RING_BATCHES> g_small_ring{};
static size_t                                         g_small_head     = 0;
static std::array<spmd_h_meta_last, SPMD_H_LAST_RING>     g_lastrow_ring{};
static size_t                                         g_lastrow_head   = 0;

static void leader_record_tgt_gen_locked(uint32_t n_tok) {
    if (!g_dft_configured) {
        return;
    }
    const uint64_t gen = g_last_tgt_gen + 1;
    g_last_tgt_gen   = gen;
    g_last_tgt_n_tok = n_tok;
    g_tgt_gen_atomic.store(gen, std::memory_order_release);
    if (n_tok > 0) {
        if (n_tok <= SPMD_H_SMALL_MAX) {
            g_small_ring[g_small_head++ % SPMD_H_RING_BATCHES] = { gen, n_tok };
        }
        g_lastrow_ring[g_lastrow_head++ % SPMD_H_LAST_RING] = { gen, (int32_t) (n_tok - 1) };
    }
}

static bool leader_tgt_row_cached_locked(uint64_t gen, int32_t row) {
    if (!g_dft_configured || gen == 0 || row < 0) {
        return false;
    }
    if (gen == g_last_tgt_gen && (uint32_t) row < g_last_tgt_n_tok) {
        return true;
    }
    for (const auto & e : g_small_ring) {
        if (e.gen == gen && (uint32_t) row < e.n_tok) {
            return true;
        }
    }
    for (const auto & e : g_lastrow_ring) {
        if (e.gen == gen && row == e.last_row) {
            return true;
        }
    }
    return false;
}

static bool send_hdr_locked(const spmd_msg_hdr & hdr) {
    spmd_msg_hdr tmp = hdr;
    return bcast_bytes(&tmp, sizeof(tmp));
}

static spmd_msg_hdr make_hdr(spmd_op op) {
    spmd_msg_hdr hdr{};
    hdr.magic = SPMD_MAGIC;
    hdr.op    = (uint32_t) op;
    return hdr;
}

} // namespace

int spmd_rank_from_env() {
    if (pp_stage_from_env() >= 0) {
        return -1;
    }
    const char * s = getenv("GGML_CUDA_K3_RANK");
    if (!s || s[0] == '\0') {
        return -1;
    }
    const int r = atoi(s);
    return (r >= 0 && r < 3) ? r : -1;
}

bool spmd_is_leader_env() {
    return spmd_rank_from_env() == 0;
}

bool spmd_is_worker_env() {
    const int r = spmd_rank_from_env();
    return r == 1 || r == 2;
}

bool spmd_mtp_tp6_env() {
    if (spmd_rank_from_env() < 0) {
        return false;
    }
    static const bool enabled = []() {
        const char * s = getenv("LLAMA_MTP_TP6");
        return s != nullptr && atoi(s) != 0;
    }();
    return enabled;
}

void spmd_leader_set_active(bool active) {
    if (!spmd_is_leader_env()) {
        return;
    }
    g_leader_active.store(active, std::memory_order_release);
    if (active) {
        LOG_INF("server-spmd: leader broadcast active (rank 0 -> ranks 1,2)\n");
    }
}

void spmd_leader_set_spinning(bool active) {
    if (!spmd_is_leader_env() || !g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    if (active) {
        if (g_leader_spinning.load(std::memory_order_acquire)) {
            return;
        }
        g_leader_spinning.store(true, std::memory_order_release);
        set_k3_spin_active(true);
        return;
    }
    if (!g_leader_spinning.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_leader_mu);
        spmd_msg_hdr hdr = make_hdr(SPMD_OP_IDLE);
        send_hdr_locked(hdr);
    }
    set_k3_spin_active(false);
}

void spmd_leader_shutdown() {
    if (!spmd_is_leader_env()) {
        return;
    }
    if (!g_leader_active.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_SHUTDOWN);
    send_hdr_locked(hdr);
    g_ckpt_ids.clear();
}

void spmd_leader_set_tp_gpu_topk(int32_t k, float min_p) {
    if (!spmd_is_leader_env()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    g_tp_topk_k     = k;
    g_tp_topk_min_p = min_p;
}

bool spmd_leader_process(llama_context * ctx_tgt, const common_batch & view, enum llama_process_type ptype, uint32_t kv_hint) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);

    const uint32_t n_tok = (uint32_t) view.tokens.size();
    uint32_t n_extra = 0;
    uint32_t n_embd_rows = 0;
    uint32_t n_embd = 0;
    for (const auto & t : view.tokens) {
        n_extra += (uint32_t) t.seq_ids_extra.size();
        if (t.embd.data != nullptr) {
            GGML_ASSERT(t.embd.n_rows == 1);
            if (n_embd == 0) {
                n_embd = (uint32_t) t.embd.n_embd;
            } else {
                GGML_ASSERT(n_embd == (uint32_t) t.embd.n_embd);
            }
            n_embd_rows++;
        }
    }

    const size_t rec_bytes   = (size_t) n_tok * sizeof(spmd_tok_rec);
    const size_t extra_bytes = (size_t) n_extra * sizeof(int32_t);
    const size_t embd_bytes  = (size_t) n_embd_rows * (size_t) n_embd * sizeof(float);
    const size_t total_bytes = rec_bytes + extra_bytes + embd_bytes;

    constexpr size_t hdr_bytes = sizeof(spmd_msg_hdr);
    const size_t pkt_bytes     = hdr_bytes + total_bytes;

    if (total_bytes > 0) {
        // Serialize directly after the 64-byte header slot so [hdr | payload] is sent in one
        // bcast_bytes() call (single write_all/ctrl_mu/TCP segment per worker when pkt_bytes <= 65536).
        // The control socket is a raw TCP byte stream, so workers reading hdr then payload remain compatible.
        g_leader_payload.resize(pkt_bytes);
        auto * payload_base = g_leader_payload.data() + hdr_bytes;
        auto * recs   = reinterpret_cast<spmd_tok_rec *>(payload_base);
        auto * extras = reinterpret_cast<int32_t *>(payload_base + rec_bytes);
        auto * embds  = reinterpret_cast<float *>(payload_base + rec_bytes + extra_bytes);

        size_t eo = 0;
        size_t mo = 0;
        for (uint32_t i = 0; i < n_tok; ++i) {
            const auto & t = view.tokens[i];
            spmd_tok_rec r{};
            r.id           = (int32_t) t.id;
            r.pos[0]       = t.pos[0];
            r.pos[1]       = t.pos[1];
            r.pos[2]       = t.pos[2];
            r.pos[3]       = t.pos[3];
            r.seq_id       = (int32_t) t.seq_id;
            r.n_extra_seqs = (uint16_t) t.seq_ids_extra.size();
            r.output       = t.output ? 1u : 0u;
            r.has_embd     = t.embd.data != nullptr ? 1u : 0u;
            r.attn_scope   = t.attn_scope;
            recs[i] = r;

            for (llama_seq_id sid : t.seq_ids_extra) {
                extras[eo++] = (int32_t) sid;
            }
            if (t.embd.data != nullptr) {
                memcpy(embds + mo, t.embd.data, (size_t) n_embd * sizeof(float));
                mo += (size_t) n_embd;
            }
        }
    }

    spmd_msg_hdr hdr = make_hdr(SPMD_OP_PROCESS);
    hdr.i0              = (int32_t) n_tok;
    hdr.i1              = g_tp_topk_k;
    hdr.i2              = view.n_pos;
    hdr.u1              = kv_hint;
    hdr.f0              = g_tp_topk_min_p;
    hdr.payload_bytes   = (uint32_t) total_bytes;
    hdr.n_embd          = n_embd;
    hdr.n_embd_rows     = n_embd_rows;
    hdr.n_extra_seqs    = n_extra;
    hdr.causal_and_type = (llama_get_causal_attn(ctx_tgt) ? 1u : 0u) | (((uint32_t) ptype & 0xFFu) << 8);

    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast PROCESS header\n");
        return false;
    }
    if (total_bytes > 0 && !bcast_bytes(g_leader_payload.data() + hdr_bytes, total_bytes)) {
        LOG_ERR("server-spmd: failed to broadcast PROCESS payload (%zu B)\n", total_bytes);
        return false;
    }
    leader_record_tgt_gen_locked(n_tok);
    return true;
}

void spmd_leader_mem_clear(bool data) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_MEM_CLEAR);
    hdr.i0 = data ? 1 : 0;
    send_hdr_locked(hdr);
}

void spmd_leader_mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_MEM_SEQ_RM);
    hdr.i0 = (int32_t) seq_id;
    hdr.i1 = (int32_t) p0;
    hdr.i2 = (int32_t) p1;
    send_hdr_locked(hdr);
}

void spmd_leader_mem_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_MEM_SEQ_CP);
    hdr.i0 = (int32_t) seq_id_src;
    hdr.i1 = (int32_t) seq_id_dst;
    hdr.i2 = (int32_t) p0;
    hdr.i3 = (int32_t) p1;
    send_hdr_locked(hdr);
}

void spmd_leader_mem_seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_MEM_SEQ_ADD);
    hdr.i0 = (int32_t) seq_id;
    hdr.i1 = (int32_t) p0;
    hdr.i2 = (int32_t) p1;
    hdr.i3 = (int32_t) delta;
    send_hdr_locked(hdr);
}

void spmd_leader_ckpt_save(const void * key, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (!g_leader_active.load(std::memory_order_acquire) || !key) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    uint64_t id = 0;
    auto it = g_ckpt_ids.find(key);
    if (it != g_ckpt_ids.end()) {
        id = it->second;
    } else {
        id = g_next_ckpt_id++;
        g_ckpt_ids.emplace(key, id);
    }
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_CKPT_SAVE);
    hdr.i0    = (int32_t) seq_id;
    hdr.u0    = (uint32_t) flags;
    hdr.u64_0 = id;
    send_hdr_locked(hdr);
}

void spmd_leader_ckpt_load(const void * key, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (!g_leader_active.load(std::memory_order_acquire) || !key) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    auto it = g_ckpt_ids.find(key);
    if (it == g_ckpt_ids.end()) {
        return;
    }
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_CKPT_LOAD);
    hdr.i0    = (int32_t) seq_id;
    hdr.u0    = (uint32_t) flags;
    hdr.u64_0 = it->second;
    send_hdr_locked(hdr);
}

void spmd_leader_ckpt_erase(const void * key) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_CKPT_ERASE);
    if (key == nullptr) {
        g_ckpt_ids.clear();
        hdr.u64_0 = UINT64_MAX;
        send_hdr_locked(hdr);
        return;
    }
    auto it = g_ckpt_ids.find(key);
    if (it == g_ckpt_ids.end()) {
        return;
    }
    hdr.u64_0 = it->second;
    g_ckpt_ids.erase(it);
    send_hdr_locked(hdr);
}

bool spmd_leader_dft_configure(bool dev_h_chain, int32_t top_k, bool host_embd, int32_t n_embd,
                               bool mtp_3tap, int32_t tap0, int32_t tap1) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DFT_CONFIG);
    hdr.i0     = dev_h_chain ? 1 : 0;
    hdr.i1     = top_k;
    hdr.i2     = host_embd ? 1 : 0;
    hdr.i3     = n_embd;
    hdr.u0     = mtp_3tap ? 1u : 0u;
    hdr.u1     = (uint32_t) (tap0 >= 0 ? tap0 : 0);
    hdr.n_embd = (uint32_t) (tap1 >= 0 ? tap1 : 0);
    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast DFT_CONFIG header\n");
        return false;
    }
    g_dft_configured = true;
    g_dft_n_embd     = n_embd;
    g_dft_3tap       = mtp_3tap && tap0 >= 0 && tap1 >= 0;
    g_dft_tap0       = tap0;
    g_dft_tap1       = tap1;
    g_last_tgt_gen   = 0;
    g_last_tgt_n_tok = 0;
    g_tgt_gen_atomic.store(0, std::memory_order_release);
    g_small_ring.fill({});
    g_small_head = 0;
    g_lastrow_ring.fill({});
    g_lastrow_head = 0;
    LOG_INF("server-spmd: TP=6 MTP draft broadcast configured (dev_h_chain=%d top_k=%d host_embd=%d n_embd=%d mtp_3tap=%d taps={%d,%d})\n",
            (int) dev_h_chain, (int) top_k, (int) host_embd, (int) n_embd, (int) g_dft_3tap, tap0, tap1);
    return true;
}

bool spmd_leader_dft_step1(
        llama_token tok, llama_pos pos, llama_seq_id seq_id,
        int32_t state_row, int32_t top_k, bool use_host_embd) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DFT_STEP1);
    hdr.i0 = (int32_t) tok;
    hdr.i1 = (int32_t) pos;
    hdr.i2 = (int32_t) seq_id;
    hdr.i3 = state_row;
    hdr.u0 = (uint32_t) (top_k > 0 ? top_k : 0);
    hdr.u1 = use_host_embd ? 1u : 0u;
    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast DFT_STEP1 header\n");
        return false;
    }
    return true;
}

bool spmd_leader_dft_process(
        llama_context * ctx_dft, const common_batch & view,
        const llama_token * tok_ids_for_host_embd,
        const common_speculative_spmd_h_tag * h_tags,
        int32_t top_k, uint32_t kv_hint,
        const float * taps3_rows) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);

    const uint32_t n_tok = (uint32_t) view.tokens.size();
    uint32_t n_extra = 0;
    uint32_t n_inline_embd_rows = 0;
    uint32_t n_embd = 0;
    uint32_t n_inline_state_rows = 0;
    const bool inline_3tap = g_dft_3tap && taps3_rows != nullptr && g_dft_n_embd > 0;
    uint32_t n_state_embd = (uint32_t) (g_dft_n_embd > 0 ? (inline_3tap ? 3 * g_dft_n_embd : g_dft_n_embd) : 0);

    std::vector<uint8_t> embd_modes(n_tok, SPMD_DFT_EMBD_TOKEN_ID);
    std::vector<uint8_t> state_modes(n_tok, SPMD_DFT_STATE_NONE);

    for (uint32_t i = 0; i < n_tok; ++i) {
        const auto & t = view.tokens[i];
        n_extra += (uint32_t) t.seq_ids_extra.size();

        if (tok_ids_for_host_embd != nullptr && tok_ids_for_host_embd[i] != LLAMA_TOKEN_NULL) {
            embd_modes[i] = SPMD_DFT_EMBD_HOST_CACHE;
            if (n_embd == 0 && t.embd.data != nullptr) {
                n_embd = (uint32_t) t.embd.n_embd;
            }
        } else if (t.embd.data != nullptr) {
            GGML_ASSERT(t.embd.n_rows == 1);
            embd_modes[i] = SPMD_DFT_EMBD_INLINE;
            if (n_embd == 0) {
                n_embd = (uint32_t) t.embd.n_embd;
            } else {
                GGML_ASSERT(n_embd == (uint32_t) t.embd.n_embd);
            }
            n_inline_embd_rows++;
        } else {
            embd_modes[i] = SPMD_DFT_EMBD_TOKEN_ID;
        }

        if (t.state_row >= 0) {
            state_modes[i] = SPMD_DFT_STATE_DEV_ROW;
        } else if (h_tags != nullptr && h_tags[i].is_zero != 0) {
            state_modes[i] = SPMD_DFT_STATE_ZERO;
            if (n_state_embd == 0 && t.state.data != nullptr) {
                n_state_embd = (uint32_t) t.state.n_embd;
            }
        } else if (h_tags != nullptr && h_tags[i].tgt_gen > 0 &&
                   leader_tgt_row_cached_locked(h_tags[i].tgt_gen, h_tags[i].tgt_row)) {
            state_modes[i] = SPMD_DFT_STATE_TGT_TAG;
            if (n_state_embd == 0 && t.state.data != nullptr) {
                n_state_embd = (uint32_t) t.state.n_embd;
            }
        } else if (t.state.data != nullptr) {
            GGML_ASSERT(t.state.n_rows == 1);
            state_modes[i] = SPMD_DFT_STATE_INLINE;
            if (n_state_embd == 0) {
                n_state_embd = (uint32_t) t.state.n_embd;
            } else {
                GGML_ASSERT(n_state_embd == (uint32_t) (inline_3tap ? 3 * t.state.n_embd : t.state.n_embd));
            }
            n_inline_state_rows++;
        } else {
            state_modes[i] = SPMD_DFT_STATE_NONE;
        }
    }

    const size_t rec_bytes   = (size_t) n_tok * sizeof(spmd_dft_tok_rec);
    const size_t extra_bytes = (size_t) n_extra * sizeof(int32_t);
    const size_t embd_bytes  = (size_t) n_inline_embd_rows * (size_t) n_embd * sizeof(float);
    const size_t state_bytes = (size_t) n_inline_state_rows * (size_t) n_state_embd * sizeof(float);
    const size_t total_bytes = rec_bytes + extra_bytes + embd_bytes + state_bytes;

    constexpr size_t hdr_bytes = sizeof(spmd_msg_hdr);
    const size_t pkt_bytes     = hdr_bytes + total_bytes;

    if (total_bytes > 0) {
        g_leader_payload.resize(pkt_bytes);
        auto * payload_base = g_leader_payload.data() + hdr_bytes;
        auto * recs   = reinterpret_cast<spmd_dft_tok_rec *>(payload_base);
        auto * extras = reinterpret_cast<int32_t *>(payload_base + rec_bytes);
        auto * embds  = reinterpret_cast<float *>(payload_base + rec_bytes + extra_bytes);
        auto * states = reinterpret_cast<float *>(payload_base + rec_bytes + extra_bytes + embd_bytes);

        size_t eo = 0;
        size_t mo = 0;
        size_t so = 0;
        for (uint32_t i = 0; i < n_tok; ++i) {
            const auto & t = view.tokens[i];
            spmd_dft_tok_rec r{};
            r.id           = (embd_modes[i] == SPMD_DFT_EMBD_HOST_CACHE)
                ? (int32_t) tok_ids_for_host_embd[i]
                : (int32_t) t.id;
            r.pos[0]       = t.pos[0];
            r.pos[1]       = t.pos[1];
            r.pos[2]       = t.pos[2];
            r.pos[3]       = t.pos[3];
            r.seq_id       = (int32_t) t.seq_id;
            r.n_extra_seqs = (uint16_t) t.seq_ids_extra.size();
            r.output       = t.output ? 1u : 0u;
            r.embd_mode    = embd_modes[i];
            r.state_mode   = state_modes[i];
            if (state_modes[i] == SPMD_DFT_STATE_DEV_ROW) {
                r.state_row = t.state_row;
            } else if (state_modes[i] == SPMD_DFT_STATE_TGT_TAG) {
                r.tgt_gen   = h_tags[i].tgt_gen;
                r.state_row = h_tags[i].tgt_row;
            } else {
                r.state_row = -1;
            }
            recs[i] = r;

            for (llama_seq_id sid : t.seq_ids_extra) {
                extras[eo++] = (int32_t) sid;
            }
            if (embd_modes[i] == SPMD_DFT_EMBD_INLINE) {
                memcpy(embds + mo, t.embd.data, (size_t) n_embd * sizeof(float));
                mo += (size_t) n_embd;
            }
            if (state_modes[i] == SPMD_DFT_STATE_INLINE) {
                if (inline_3tap) {
                    memcpy(states + so, taps3_rows + (size_t) i * (size_t) n_state_embd, (size_t) n_state_embd * sizeof(float));
                } else {
                    memcpy(states + so, t.state.data, (size_t) n_state_embd * sizeof(float));
                }
                so += (size_t) n_state_embd;
            }
        }
    }

    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DFT_PROCESS);
    hdr.i0              = (int32_t) n_tok;
    hdr.i1              = top_k > 0 ? top_k : 0;
    hdr.i2              = view.n_pos;
    hdr.i3              = (int32_t) n_inline_state_rows;
    hdr.u0              = n_state_embd;
    hdr.u1              = kv_hint;
    hdr.payload_bytes   = (uint32_t) total_bytes;
    hdr.n_embd          = n_embd;
    hdr.n_embd_rows     = n_inline_embd_rows;
    hdr.n_extra_seqs    = n_extra;
    hdr.causal_and_type = (llama_get_causal_attn(ctx_dft) ? 1u : 0u) |
                          (((uint32_t) LLAMA_PROCESS_TYPE_DECODE & 0xFFu) << 8);

    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast DFT_PROCESS header\n");
        return false;
    }
    if (total_bytes > 0 && !bcast_bytes(g_leader_payload.data() + hdr_bytes, total_bytes)) {
        LOG_ERR("server-spmd: failed to broadcast DFT_PROCESS payload (%zu B)\n", total_bytes);
        return false;
    }
    return true;
}

void spmd_leader_dft_mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DFT_MEM_SEQ_RM);
    hdr.i0 = (int32_t) seq_id;
    hdr.i1 = (int32_t) p0;
    hdr.i2 = (int32_t) p1;
    send_hdr_locked(hdr);
}

void spmd_leader_dft_mem_clear(bool data) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_leader_mu);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DFT_MEM_CLEAR);
    hdr.i0 = data ? 1 : 0;
    send_hdr_locked(hdr);
}

bool spmd_leader_dspark_configure(
        const std::vector<int32_t> & target_layers,
        bool use_dev_features, bool causal_attn, bool nextn_masked) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);
    const size_t pbytes = target_layers.size() * sizeof(int32_t);
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DSPARK_CONFIG);
    hdr.i0 = (int32_t) target_layers.size();
    hdr.i1 = use_dev_features ? 1 : 0;
    hdr.i2 = causal_attn ? 1 : 0;
    hdr.i3 = nextn_masked ? 1 : 0;
    hdr.payload_bytes = (uint32_t) pbytes;
    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast DSPARK_CONFIG header\n");
        return false;
    }
    if (pbytes > 0) {
        std::vector<int32_t> copy = target_layers;
        if (!bcast_bytes(copy.data(), pbytes)) {
            LOG_ERR("server-spmd: failed to broadcast DSPARK_CONFIG layers\n");
            return false;
        }
    }
    LOG_INF("server-spmd: TP=6 DSpark broadcast configured (n_layers=%zu dev=%d causal=%d nextn_masked=%d)\n",
            target_layers.size(), (int) use_dev_features, (int) causal_attn, (int) nextn_masked);
    return true;
}

bool spmd_leader_dspark_inject(
        llama_seq_id seq_id, const int32_t * rows, const llama_pos * poses,
        int32_t n_rows, bool use_dev_features) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    if (n_rows <= 0) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);
    const size_t pbytes = (size_t) n_rows * sizeof(spmd_dspark_inject_rec);
    g_leader_payload.resize(pbytes);
    auto * recs = reinterpret_cast<spmd_dspark_inject_rec *>(g_leader_payload.data());
    for (int32_t i = 0; i < n_rows; ++i) {
        recs[i].row = rows[i];
        recs[i].pos = poses[i];
    }
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DSPARK_INJECT);
    hdr.i0 = (int32_t) seq_id;
    hdr.i1 = n_rows;
    hdr.i2 = use_dev_features ? 1 : 0;
    hdr.payload_bytes = (uint32_t) pbytes;
    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast DSPARK_INJECT header\n");
        return false;
    }
    if (!bcast_bytes(g_leader_payload.data(), pbytes)) {
        LOG_ERR("server-spmd: failed to broadcast DSPARK_INJECT payload (%zu B)\n", pbytes);
        return false;
    }
    return true;
}

bool spmd_leader_dspark_draft(const common_batch & batch) {
    if (!g_leader_active.load(std::memory_order_acquire)) {
        return true;
    }
    const uint32_t n_tok = (uint32_t) batch.tokens.size();
    if (n_tok == 0) {
        return true;
    }
    spmd_leader_set_spinning(true);
    std::lock_guard<std::mutex> lock(g_leader_mu);
    const size_t pbytes = (size_t) n_tok * sizeof(spmd_dspark_draft_rec);
    g_leader_payload.resize(pbytes);
    auto * recs = reinterpret_cast<spmd_dspark_draft_rec *>(g_leader_payload.data());
    for (uint32_t i = 0; i < n_tok; ++i) {
        const auto & t = batch.tokens[i];
        recs[i].id     = (int32_t) t.id;
        recs[i].pos[0] = t.pos[0];
        recs[i].pos[1] = t.pos[1];
        recs[i].pos[2] = t.pos[2];
        recs[i].pos[3] = t.pos[3];
        recs[i].seq_id = (int32_t) t.seq_id;
        recs[i].output = t.output ? 1u : 0u;
        recs[i].pad[0] = recs[i].pad[1] = recs[i].pad[2] = 0u;
    }
    spmd_msg_hdr hdr = make_hdr(SPMD_OP_DSPARK_DRAFT);
    hdr.i0 = (int32_t) n_tok;
    hdr.payload_bytes = (uint32_t) pbytes;
    if (!send_hdr_locked(hdr)) {
        LOG_ERR("server-spmd: failed to broadcast DSPARK_DRAFT header\n");
        return false;
    }
    if (!bcast_bytes(g_leader_payload.data(), pbytes)) {
        LOG_ERR("server-spmd: failed to broadcast DSPARK_DRAFT payload (%zu B)\n", pbytes);
        return false;
    }
    return true;
}

uint64_t spmd_leader_get_tgt_gen() {
    return g_tgt_gen_atomic.load(std::memory_order_acquire);
}

void spmd_serve(llama_context * ctx_tgt, const std::atomic<bool> * stop, llama_context * ctx_dft) {
    const int rank = spmd_rank_from_env();
    LOG_INF("server-spmd: worker rank %d entering lockstep serve loop (ctx_dft=%s)\n",
            rank, ctx_dft ? "TP=6" : "none");

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx_tgt));
    llama_batch_ext_ptr batch_dft(ctx_dft ? llama_batch_ext_init(ctx_dft) : nullptr);
    const llama_model * model_dft = ctx_dft ? llama_get_model(ctx_dft) : nullptr;
    const int32_t n_vocab_dft = model_dft ? llama_vocab_n_tokens(llama_model_get_vocab(model_dft)) : 0;

    std::vector<uint8_t> payload;
    std::unordered_map<uint64_t, std::vector<uint8_t>> ckpts;
    std::unordered_map<uint64_t, std::vector<uint8_t>> ckpts_dft;

    // Worker-side TP=6 MTP draft state (configured via SPMD_OP_DFT_CONFIG).
    bool    w_dft_configured = false;
    int32_t w_dft_n_embd     = 0;
    bool    w_dft_3tap       = false;
    int32_t w_dft_tap0       = -1;
    int32_t w_dft_tap1       = -1;
    std::vector<float> w_zero_state;
    std::vector<float> w_taps3_buf;
    std::vector<int32_t> w_dspark_layers;
    std::vector<float>   w_dspark_feat_buf;

    // Worker-side 64-entry host token-embedding row cache (mirrors leader's cache).
    std::array<llama_token, SPMD_HOST_EMBD_CACHE_SIZE> w_host_embd_cache_ids;
    w_host_embd_cache_ids.fill(LLAMA_TOKEN_NULL);
    std::vector<float> w_host_embd_cache_vals;
    std::vector<float> w_host_embd_buf;

    auto w_lookup_host_embd = [&](llama_token tok, float * dst) -> bool {
        if (model_dft == nullptr || w_dft_n_embd <= 0 || tok < 0 || tok >= n_vocab_dft) {
            return false;
        }
        const size_t slot = ((uint32_t) tok * 2654435761u) & (SPMD_HOST_EMBD_CACHE_SIZE - 1);
        float * cached = w_host_embd_cache_vals.data() + slot * (size_t) w_dft_n_embd;
        if (w_host_embd_cache_ids[slot] == tok) {
            memcpy(dst, cached, (size_t) w_dft_n_embd * sizeof(float));
            return true;
        }
        if (!llama_model_get_tok_embd_host_row(model_dft, tok, cached, w_dft_n_embd)) {
            return false;
        }
        w_host_embd_cache_ids[slot] = tok;
        memcpy(dst, cached, (size_t) w_dft_n_embd * sizeof(float));
        return true;
    };

    // Worker-side lockstep h_nextn ring (eliminates h_tgt network transfers on step0 & prefill catch-up).
    struct w_small_entry {
        uint64_t           gen   = 0;
        uint32_t           n_tok = 0;
        std::vector<float> rows;
        std::vector<float> taps3; // [n_tok * 3 * n_embd] when w_dft_3tap
    };
    struct w_last_entry {
        uint64_t           gen      = 0;
        int32_t            last_row = -1;
        std::vector<float> row;
        std::vector<float> tap3;  // [3 * n_embd] when w_dft_3tap
    };
    uint64_t w_last_tgt_gen   = 0;
    uint32_t w_last_tgt_n_tok = 0;
    std::array<w_small_entry, SPMD_H_RING_BATCHES> w_small_ring{};
    size_t w_small_head = 0;
    std::array<w_last_entry, SPMD_H_LAST_RING> w_lastrow_ring{};
    size_t w_lastrow_head = 0;

    auto w_pack_3tap = [&](float * dst, const float * t0, const float * t1, const float * h2) {
        const size_t rb = (size_t) w_dft_n_embd * sizeof(float);
        memcpy(dst,                        t0, rb);
        memcpy(dst + w_dft_n_embd,         t1, rb);
        memcpy(dst + 2 * w_dft_n_embd,     h2, rb);
    };

    auto w_resolve_tgt_taps3 = [&](uint64_t gen, int32_t row, float * dst) -> bool {
        if (!w_dft_3tap || gen == 0 || row < 0 || w_dft_n_embd <= 0) {
            return false;
        }
        const size_t t3_elems = (size_t) 3 * (size_t) w_dft_n_embd;
        const size_t t3_bytes = t3_elems * sizeof(float);
        if (gen == w_last_tgt_gen && (uint32_t) row < w_last_tgt_n_tok) {
            const float * t0 = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dft_tap0);
            const float * t1 = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dft_tap1);
            const float * h2 = llama_get_embeddings_nextn_ith(ctx_tgt, row);
            if (t0 && t1 && h2) {
                w_pack_3tap(dst, t0 + (size_t) row * (size_t) w_dft_n_embd,
                                 t1 + (size_t) row * (size_t) w_dft_n_embd, h2);
                return true;
            }
        }
        for (const auto & e : w_small_ring) {
            if (e.gen == gen && (uint32_t) row < e.n_tok && e.taps3.size() >= (size_t) e.n_tok * t3_elems) {
                memcpy(dst, e.taps3.data() + (size_t) row * t3_elems, t3_bytes);
                return true;
            }
        }
        for (const auto & e : w_lastrow_ring) {
            if (e.gen == gen && row == e.last_row && e.tap3.size() >= t3_elems) {
                memcpy(dst, e.tap3.data(), t3_bytes);
                return true;
            }
        }
        return false;
    };

    auto w_resolve_tgt_h = [&](uint64_t gen, int32_t row) -> const float * {
        if (gen == 0 || row < 0 || w_dft_n_embd <= 0) {
            return nullptr;
        }
        if (gen == w_last_tgt_gen && (uint32_t) row < w_last_tgt_n_tok) {
            return llama_get_embeddings_nextn_ith(ctx_tgt, row);
        }
        for (const auto & e : w_small_ring) {
            if (e.gen == gen && (uint32_t) row < e.n_tok) {
                return e.rows.data() + (size_t) row * (size_t) w_dft_n_embd;
            }
        }
        for (const auto & e : w_lastrow_ring) {
            if (e.gen == gen && row == e.last_row) {
                return e.row.data();
            }
        }
        return nullptr;
    };

    bool w_spinning = true;

    while (!(stop && stop->load(std::memory_order_relaxed))) {
        spmd_msg_hdr hdr{};
        if (!bcast_bytes(&hdr, sizeof(hdr))) {
            if (stop && stop->load(std::memory_order_relaxed)) {
                break;
            }
            LOG_ERR("server-spmd: worker rank %d broadcast recv failed, exiting\n", rank);
            fflush(nullptr);
            std::_Exit(1);
        }
        if (hdr.magic != SPMD_MAGIC) {
            LOG_ERR("server-spmd: worker rank %d bad magic 0x%08x\n", rank, hdr.magic);
            fflush(nullptr);
            std::_Exit(1);
        }

        switch ((spmd_op) hdr.op) {
            case SPMD_OP_IDLE:
                if (w_spinning) {
                    w_spinning = false;
                    set_k3_spin_active(false);
                }
                break;

            case SPMD_OP_SHUTDOWN:
                LOG_INF("server-spmd: worker rank %d received SHUTDOWN\n", rank);
                return;

            case SPMD_OP_PROCESS: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                const uint32_t n_tok = (uint32_t) hdr.i0;
                const size_t rec_bytes   = (size_t) n_tok * sizeof(spmd_tok_rec);
                const size_t extra_bytes = (size_t) hdr.n_extra_seqs * sizeof(int32_t);
                const size_t embd_bytes  = (size_t) hdr.n_embd_rows * (size_t) hdr.n_embd * sizeof(float);
                if (hdr.payload_bytes != rec_bytes + extra_bytes + embd_bytes) {
                    LOG_ERR("server-spmd: worker rank %d payload size mismatch (%u vs %zu)\n",
                            rank, hdr.payload_bytes, rec_bytes + extra_bytes + embd_bytes);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                if (hdr.payload_bytes > 0) {
                    payload.resize(hdr.payload_bytes);
                    if (!bcast_bytes(payload.data(), hdr.payload_bytes)) {
                        LOG_ERR("server-spmd: worker rank %d payload recv failed\n", rank);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                }

                const auto * recs   = reinterpret_cast<const spmd_tok_rec *>(payload.data());
                const auto * extras = reinterpret_cast<const int32_t *>(payload.data() + rec_bytes);
                const auto * embds  = reinterpret_cast<const float *>(payload.data() + rec_bytes + extra_bytes);

                llama_batch_ext_clear(batch.get());
                size_t eo = 0;
                size_t mo = 0;
                for (uint32_t i = 0; i < n_tok; ++i) {
                    const auto & r = recs[i];
                    int32_t idx = -1;
                    if (r.has_embd && r.id == LLAMA_TOKEN_NULL) {
                        llama_embd em{ embds + mo, 1, (size_t) hdr.n_embd };
                        idx = llama_batch_ext_add_embd(batch.get(), (llama_seq_id) r.seq_id, em);
                        mo += (size_t) hdr.n_embd;
                    } else {
                        idx = llama_batch_ext_add_token(batch.get(), (llama_seq_id) r.seq_id, (llama_token) r.id);
                    }
                    if (idx < 0) {
                        LOG_ERR("server-spmd: worker rank %d batch add failed (%d)\n", rank, idx);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                    for (uint16_t k = 0; k < r.n_extra_seqs; ++k) {
                        llama_batch_ext_add_seq(batch.get(), idx, (llama_seq_id) extras[eo++]);
                    }
                    if (r.has_embd && r.id != LLAMA_TOKEN_NULL) {
                        llama_embd em{ embds + mo, 1, (size_t) hdr.n_embd };
                        llama_batch_ext_set_embd_token(batch.get(), idx, em);
                        mo += (size_t) hdr.n_embd;
                    }
                    llama_batch_ext_set_pos(batch.get(), idx, r.pos);
                    llama_batch_ext_set_output_logits(batch.get(), idx, r.output != 0);
                    if (r.attn_scope != 0) {
                        llama_batch_ext_set_attn_scope(batch.get(), idx, r.attn_scope);
                    }
                }

                const bool causal = (hdr.causal_and_type & 1u) != 0;
                const auto ptype  = (enum llama_process_type) ((hdr.causal_and_type >> 8) & 0xFFu);
                llama_set_tp_gpu_topk(ctx_tgt, hdr.i1, hdr.f0);
                llama_set_causal_attn(ctx_tgt, causal);
                llama_set_kv_pad_hint(ctx_tgt, hdr.u1);

                const int32_t ret = llama_process(ctx_tgt, ptype, batch.get());
                if (ret != 0) {
                    LOG_ERR("server-spmd: worker rank %d llama_process returned %d (n_tok=%u)\n", rank, ret, n_tok);
                    fflush(nullptr);
                    std::_Exit(1);
                }

                if (w_dft_configured && ctx_dft != nullptr && w_dft_n_embd > 0) {
                    const uint64_t gen = w_last_tgt_gen + 1;
                    w_last_tgt_gen   = gen;
                    w_last_tgt_n_tok = n_tok;
                    if (n_tok > 0) {
                        const float * h0 = llama_get_embeddings_nextn_ith(ctx_tgt, 0);
                        const float * t0_all = w_dft_3tap ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dft_tap0) : nullptr;
                        const float * t1_all = w_dft_3tap ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dft_tap1) : nullptr;
                        if (h0 != nullptr) {
                            const size_t row_bytes = (size_t) w_dft_n_embd * sizeof(float);
                            if (n_tok <= SPMD_H_SMALL_MAX) {
                                auto & slot = w_small_ring[w_small_head++ % SPMD_H_RING_BATCHES];
                                slot.gen   = gen;
                                slot.n_tok = n_tok;
                                slot.rows.resize((size_t) n_tok * (size_t) w_dft_n_embd);
                                memcpy(slot.rows.data(), h0, (size_t) n_tok * row_bytes);
                                if (w_dft_3tap && t0_all && t1_all) {
                                    slot.taps3.resize((size_t) n_tok * 3 * (size_t) w_dft_n_embd);
                                    for (uint32_t r = 0; r < n_tok; ++r) {
                                        w_pack_3tap(
                                            slot.taps3.data() + (size_t) r * 3 * (size_t) w_dft_n_embd,
                                            t0_all + (size_t) r * (size_t) w_dft_n_embd,
                                            t1_all + (size_t) r * (size_t) w_dft_n_embd,
                                            h0     + (size_t) r * (size_t) w_dft_n_embd);
                                    }
                                }
                            }
                            const float * hlast = (n_tok == 1)
                                ? h0
                                : llama_get_embeddings_nextn_ith(ctx_tgt, (int32_t) (n_tok - 1));
                            if (hlast != nullptr) {
                                auto & lslot = w_lastrow_ring[w_lastrow_head++ % SPMD_H_LAST_RING];
                                lslot.gen      = gen;
                                lslot.last_row = (int32_t) (n_tok - 1);
                                lslot.row.resize((size_t) w_dft_n_embd);
                                memcpy(lslot.row.data(), hlast, row_bytes);
                                if (w_dft_3tap && t0_all && t1_all) {
                                    lslot.tap3.resize(3 * (size_t) w_dft_n_embd);
                                    w_pack_3tap(
                                        lslot.tap3.data(),
                                        t0_all + (size_t) (n_tok - 1) * (size_t) w_dft_n_embd,
                                        t1_all + (size_t) (n_tok - 1) * (size_t) w_dft_n_embd,
                                        hlast);
                                }
                            }
                        }
                    }
                }
            } break;

            case SPMD_OP_MEM_CLEAR:
                llama_memory_clear(llama_get_memory(ctx_tgt), hdr.i0 != 0);
                if (ctx_dft != nullptr) {
                    llama_memory_clear(llama_get_memory(ctx_dft), hdr.i0 != 0);
                }
                reset_kv_valid_hint();
                break;

            case SPMD_OP_MEM_SEQ_RM:
                if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2)) {
                    LOG_ERR("server-spmd: worker rank %d seq_rm(%d,%d,%d) failed\n", rank, hdr.i0, hdr.i1, hdr.i2);
                }
                if (ctx_dft != nullptr) {
                    if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2)) {
                        LOG_ERR("server-spmd: worker rank %d dft seq_rm(%d,%d,%d) failed\n", rank, hdr.i0, hdr.i1, hdr.i2);
                    }
                }
                if (hdr.i1 < 0 && hdr.i2 < 0) {
                    reset_kv_valid_hint();
                }
                break;

            case SPMD_OP_MEM_SEQ_CP:
                llama_memory_seq_cp(llama_get_memory(ctx_tgt), (llama_seq_id) hdr.i0, (llama_seq_id) hdr.i1, (llama_pos) hdr.i2, (llama_pos) hdr.i3);
                if (ctx_dft != nullptr) {
                    llama_memory_seq_cp(llama_get_memory(ctx_dft), (llama_seq_id) hdr.i0, (llama_seq_id) hdr.i1, (llama_pos) hdr.i2, (llama_pos) hdr.i3);
                }
                break;

            case SPMD_OP_MEM_SEQ_ADD:
                llama_memory_seq_add(llama_get_memory(ctx_tgt), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2, (llama_pos) hdr.i3);
                if (ctx_dft != nullptr) {
                    llama_memory_seq_add(llama_get_memory(ctx_dft), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2, (llama_pos) hdr.i3);
                }
                break;

            case SPMD_OP_CKPT_SAVE: {
                const llama_seq_id sid = (llama_seq_id) hdr.i0;
                const auto flags = (llama_state_seq_flags) hdr.u0;
                const size_t sz = llama_state_seq_get_size_ext(ctx_tgt, sid, flags);
                auto & buf = ckpts[hdr.u64_0];
                buf.resize(sz);
                const size_t n = llama_state_seq_get_data_ext(ctx_tgt, buf.data(), sz, sid, flags);
                if (n != sz) {
                    LOG_ERR("server-spmd: worker rank %d ckpt save mismatch id=%llu (%zu != %zu)\n",
                            rank, (unsigned long long) hdr.u64_0, n, sz);
                }
                if (ctx_dft != nullptr) {
                    const size_t sz_dft = llama_state_seq_get_size_ext(ctx_dft, sid, flags);
                    if (sz_dft > 0) {
                        auto & buf_dft = ckpts_dft[hdr.u64_0];
                        buf_dft.resize(sz_dft);
                        const size_t n_dft = llama_state_seq_get_data_ext(ctx_dft, buf_dft.data(), sz_dft, sid, flags);
                        if (n_dft != sz_dft) {
                            LOG_ERR("server-spmd: worker rank %d dft ckpt save mismatch id=%llu (%zu != %zu)\n",
                                    rank, (unsigned long long) hdr.u64_0, n_dft, sz_dft);
                        }
                    } else {
                        ckpts_dft.erase(hdr.u64_0);
                    }
                }
            } break;

            case SPMD_OP_CKPT_LOAD: {
                auto it = ckpts.find(hdr.u64_0);
                if (it == ckpts.end()) {
                    LOG_ERR("server-spmd: worker rank %d ckpt load missing id=%llu\n", rank, (unsigned long long) hdr.u64_0);
                } else {
                    const size_t n = llama_state_seq_set_data_ext(
                        ctx_tgt, it->second.data(), it->second.size(), (llama_seq_id) hdr.i0, (llama_state_seq_flags) hdr.u0);
                    if (n != it->second.size()) {
                        LOG_ERR("server-spmd: worker rank %d ckpt load mismatch id=%llu (%zu != %zu)\n",
                                rank, (unsigned long long) hdr.u64_0, n, it->second.size());
                    }
                }
                if (ctx_dft != nullptr) {
                    auto it_dft = ckpts_dft.find(hdr.u64_0);
                    if (it_dft != ckpts_dft.end() && !it_dft->second.empty()) {
                        const size_t n_dft = llama_state_seq_set_data_ext(
                            ctx_dft, it_dft->second.data(), it_dft->second.size(), (llama_seq_id) hdr.i0, (llama_state_seq_flags) hdr.u0);
                        if (n_dft != it_dft->second.size()) {
                            LOG_ERR("server-spmd: worker rank %d dft ckpt load mismatch id=%llu (%zu != %zu)\n",
                                    rank, (unsigned long long) hdr.u64_0, n_dft, it_dft->second.size());
                        }
                    }
                }
            } break;

            case SPMD_OP_CKPT_ERASE:
                if (hdr.u64_0 == UINT64_MAX) {
                    ckpts.clear();
                    ckpts_dft.clear();
                } else {
                    ckpts.erase(hdr.u64_0);
                    ckpts_dft.erase(hdr.u64_0);
                }
                break;

            case SPMD_OP_DFT_CONFIG: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                if (ctx_dft == nullptr || batch_dft == nullptr) {
                    LOG_ERR("server-spmd: worker rank %d received DFT_CONFIG but ctx_dft is null (pass -md <mtp.gguf> --spec-type draft-mtp with LLAMA_MTP_TP6=1)\n",
                            rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const bool    dev_h_chain = hdr.i0 != 0;
                const int32_t top_k       = hdr.i1;
                const bool    host_embd   = hdr.i2 != 0;
                const int32_t n_embd_cfg  = hdr.i3;

                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
                if (top_k > 0) {
                    llama_set_tp_gpu_topk(ctx_dft, top_k, 0.0f);
                } else {
                    llama_set_tp_gpu_topk(ctx_dft, 0, 0.0f);
                }
                if (dev_h_chain) {
                    llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ false);
                    const bool ok = llama_set_embeddings_nextn_dev(ctx_dft, true) &&
                                    llama_set_ctx_state_src(ctx_dft, ctx_dft);
                    if (!ok) {
                        LOG_ERR("server-spmd: worker rank %d failed to enable dft_dev_h_chain on ctx_dft\n", rank);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                } else {
                    llama_set_ctx_state_src(ctx_dft, nullptr);
                    llama_set_embeddings_nextn_dev(ctx_dft, false);
                    llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
                }

                w_dft_n_embd = n_embd_cfg > 0 ? n_embd_cfg : llama_model_n_embd_nextn(model_dft);
                w_dft_3tap   = hdr.u0 != 0;
                w_dft_tap0   = (int32_t) hdr.u1;
                w_dft_tap1   = (int32_t) hdr.n_embd;
                if (w_dft_3tap && w_dft_tap0 >= 0 && w_dft_tap1 >= 0) {
                    llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dft_tap0, true);
                    llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dft_tap1, true);
                } else {
                    w_dft_3tap = false;
                }
                w_zero_state.assign((size_t) w_dft_n_embd, 0.0f);
                if (host_embd) {
                    w_host_embd_cache_ids.fill(LLAMA_TOKEN_NULL);
                    w_host_embd_cache_vals.resize(SPMD_HOST_EMBD_CACHE_SIZE * (size_t) w_dft_n_embd);
                    w_host_embd_buf.resize(64 * (size_t) w_dft_n_embd);
                }
                w_last_tgt_gen   = 0;
                w_last_tgt_n_tok = 0;
                for (auto & e : w_small_ring) {
                    e.gen = 0;
                    e.n_tok = 0;
                }
                w_small_head = 0;
                for (auto & e : w_lastrow_ring) {
                    e.gen = 0;
                    e.last_row = -1;
                }
                w_lastrow_head = 0;
                w_dft_configured = true;
                LOG_INF("server-spmd: worker rank %d configured TP=6 MTP draft (dev_h_chain=%d top_k=%d host_embd=%d n_embd=%d mtp_3tap=%d taps={%d,%d})\n",
                        rank, (int) dev_h_chain, (int) top_k, (int) host_embd, (int) w_dft_n_embd, (int) w_dft_3tap, w_dft_tap0, w_dft_tap1);
            } break;

            case SPMD_OP_DFT_STEP1: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                if (ctx_dft == nullptr || batch_dft == nullptr) {
                    LOG_ERR("server-spmd: worker rank %d received DFT_STEP1 with null ctx_dft\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const llama_token  tok           = (llama_token) hdr.i0;
                const llama_pos    pos           = (llama_pos) hdr.i1;
                const llama_seq_id seq_id        = (llama_seq_id) hdr.i2;
                const int32_t      state_row     = hdr.i3;
                const int32_t      top_k         = (int32_t) hdr.u0;
                const bool         use_host_embd = hdr.u1 != 0;

                llama_batch_ext_clear(batch_dft.get());
                int32_t idx = -1;
                if (use_host_embd) {
                    if (w_host_embd_buf.size() < (size_t) w_dft_n_embd) {
                        w_host_embd_buf.resize((size_t) w_dft_n_embd);
                    }
                    if (!w_lookup_host_embd(tok, w_host_embd_buf.data())) {
                        LOG_ERR("server-spmd: worker rank %d DFT_STEP1 host_embd lookup failed for tok=%d\n", rank, (int) tok);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                    llama_embd em{ w_host_embd_buf.data(), 1, (size_t) w_dft_n_embd };
                    idx = llama_batch_ext_add_embd(batch_dft.get(), seq_id, em);
                } else {
                    idx = llama_batch_ext_add_token(batch_dft.get(), seq_id, tok);
                }
                if (idx < 0) {
                    LOG_ERR("server-spmd: worker rank %d DFT_STEP1 batch add failed (%d)\n", rank, idx);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                llama_pos pos_arr[4] = { pos, pos, pos, 0 };
                llama_batch_ext_set_pos(batch_dft.get(), idx, pos_arr);
                llama_batch_ext_set_output_logits(batch_dft.get(), idx, true);
                llama_batch_ext_set_embd_state_row(batch_dft.get(), idx, state_row);

                llama_set_tp_gpu_topk(ctx_dft, top_k, 0.0f);
                llama_set_causal_attn(ctx_dft, true);
                llama_set_kv_pad_hint(ctx_dft, 0);

                const int32_t ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get());
                if (ret != 0) {
                    LOG_ERR("server-spmd: worker rank %d DFT_STEP1 llama_process returned %d (tok=%d pos=%d)\n",
                            rank, ret, (int) tok, (int) pos);
                    fflush(nullptr);
                    std::_Exit(1);
                }
            } break;

            case SPMD_OP_DFT_PROCESS: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                if (ctx_dft == nullptr || batch_dft == nullptr) {
                    LOG_ERR("server-spmd: worker rank %d received DFT_PROCESS with null ctx_dft\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const uint32_t n_tok             = (uint32_t) hdr.i0;
                const int32_t  top_k             = hdr.i1;
                const uint32_t n_inline_states   = (uint32_t) hdr.i3;
                const uint32_t n_state_embd      = hdr.u0;
                const size_t   rec_bytes         = (size_t) n_tok * sizeof(spmd_dft_tok_rec);
                const size_t   extra_bytes       = (size_t) hdr.n_extra_seqs * sizeof(int32_t);
                const size_t   embd_bytes        = (size_t) hdr.n_embd_rows * (size_t) hdr.n_embd * sizeof(float);
                const size_t   state_bytes       = (size_t) n_inline_states * (size_t) n_state_embd * sizeof(float);
                const size_t   expected_bytes    = rec_bytes + extra_bytes + embd_bytes + state_bytes;
                if (hdr.payload_bytes != expected_bytes) {
                    LOG_ERR("server-spmd: worker rank %d DFT_PROCESS payload mismatch (%u vs %zu)\n",
                            rank, hdr.payload_bytes, expected_bytes);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                if (hdr.payload_bytes > 0) {
                    payload.resize(hdr.payload_bytes);
                    if (!bcast_bytes(payload.data(), hdr.payload_bytes)) {
                        LOG_ERR("server-spmd: worker rank %d DFT_PROCESS payload recv failed\n", rank);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                }

                const auto * recs   = reinterpret_cast<const spmd_dft_tok_rec *>(payload.data());
                const auto * extras = reinterpret_cast<const int32_t *>(payload.data() + rec_bytes);
                const auto * embds  = reinterpret_cast<const float *>(payload.data() + rec_bytes + extra_bytes);
                const auto * states = reinterpret_cast<const float *>(payload.data() + rec_bytes + extra_bytes + embd_bytes);

                // Pre-size host_embd_buf before adding pointers into batch_dft so realloc never invalidates them.
                size_t n_host_embd_need = 0;
                for (uint32_t i = 0; i < n_tok; ++i) {
                    if (recs[i].embd_mode == SPMD_DFT_EMBD_HOST_CACHE) {
                        n_host_embd_need++;
                    }
                }
                if (n_host_embd_need > 0 && w_host_embd_buf.size() < n_host_embd_need * (size_t) w_dft_n_embd) {
                    w_host_embd_buf.resize(n_host_embd_need * (size_t) w_dft_n_embd);
                }

                bool use_taps3_call = false;
                if (w_dft_3tap && n_tok > 0) {
                    for (uint32_t i = 0; i < n_tok; ++i) {
                        const auto sm = (spmd_dft_state_mode) recs[i].state_mode;
                        if (sm == SPMD_DFT_STATE_ZERO || sm == SPMD_DFT_STATE_TGT_TAG || sm == SPMD_DFT_STATE_INLINE) {
                            use_taps3_call = true;
                            break;
                        }
                    }
                    if (use_taps3_call) {
                        w_taps3_buf.assign((size_t) n_tok * 3 * (size_t) w_dft_n_embd, 0.0f);
                    }
                }

                llama_batch_ext_clear(batch_dft.get());
                size_t eo = 0;
                size_t mo = 0;
                size_t so = 0;
                size_t ho = 0;
                for (uint32_t i = 0; i < n_tok; ++i) {
                    const auto & r = recs[i];
                    int32_t idx = -1;
                    if (r.embd_mode == SPMD_DFT_EMBD_HOST_CACHE) {
                        float * dst_em = w_host_embd_buf.data() + ho * (size_t) w_dft_n_embd;
                        if (!w_lookup_host_embd((llama_token) r.id, dst_em)) {
                            LOG_ERR("server-spmd: worker rank %d DFT_PROCESS host_embd lookup failed for tok=%d\n", rank, r.id);
                            fflush(nullptr);
                            std::_Exit(1);
                        }
                        llama_embd em{ dst_em, 1, (size_t) w_dft_n_embd };
                        idx = llama_batch_ext_add_embd(batch_dft.get(), (llama_seq_id) r.seq_id, em);
                        ho++;
                    } else if (r.embd_mode == SPMD_DFT_EMBD_INLINE) {
                        llama_embd em{ embds + mo, 1, (size_t) hdr.n_embd };
                        idx = llama_batch_ext_add_embd(batch_dft.get(), (llama_seq_id) r.seq_id, em);
                        mo += (size_t) hdr.n_embd;
                    } else {
                        idx = llama_batch_ext_add_token(batch_dft.get(), (llama_seq_id) r.seq_id, (llama_token) r.id);
                    }
                    if (idx < 0) {
                        LOG_ERR("server-spmd: worker rank %d DFT_PROCESS batch add failed (%d)\n", rank, idx);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                    for (uint16_t k = 0; k < r.n_extra_seqs; ++k) {
                        llama_batch_ext_add_seq(batch_dft.get(), idx, (llama_seq_id) extras[eo++]);
                    }
                    llama_batch_ext_set_pos(batch_dft.get(), idx, r.pos);
                    llama_batch_ext_set_output_logits(batch_dft.get(), idx, r.output != 0);

                    switch ((spmd_dft_state_mode) r.state_mode) {
                        case SPMD_DFT_STATE_NONE:
                            break;
                        case SPMD_DFT_STATE_ZERO: {
                            llama_embd st{ w_zero_state.data(), 1, (size_t) w_dft_n_embd };
                            llama_batch_ext_set_embd_state(batch_dft.get(), idx, st);
                        } break;
                        case SPMD_DFT_STATE_DEV_ROW:
                            llama_batch_ext_set_embd_state_row(batch_dft.get(), idx, r.state_row);
                            break;
                        case SPMD_DFT_STATE_TGT_TAG: {
                            const float * h_ptr = w_resolve_tgt_h(r.tgt_gen, r.state_row);
                            if (h_ptr == nullptr) {
                                LOG_ERR("server-spmd: worker rank %d DFT_PROCESS missing h_tgt tag (gen=%llu row=%d, w_last=%llu/%u)\n",
                                        rank, (unsigned long long) r.tgt_gen, r.state_row,
                                        (unsigned long long) w_last_tgt_gen, w_last_tgt_n_tok);
                                fflush(nullptr);
                                std::_Exit(1);
                            }
                            if (use_taps3_call) {
                                float * dst_t3 = w_taps3_buf.data() + (size_t) i * 3 * (size_t) w_dft_n_embd;
                                if (!w_resolve_tgt_taps3(r.tgt_gen, r.state_row, dst_t3)) {
                                    LOG_ERR("server-spmd: worker rank %d DFT_PROCESS missing taps3 tag (gen=%llu row=%d)\n",
                                            rank, (unsigned long long) r.tgt_gen, r.state_row);
                                    fflush(nullptr);
                                    std::_Exit(1);
                                }
                            }
                            llama_embd st{ h_ptr, 1, (size_t) w_dft_n_embd };
                            llama_batch_ext_set_embd_state(batch_dft.get(), idx, st);
                        } break;
                        case SPMD_DFT_STATE_INLINE: {
                            if (use_taps3_call && n_state_embd == (uint32_t) (3 * w_dft_n_embd)) {
                                float * dst_t3 = w_taps3_buf.data() + (size_t) i * 3 * (size_t) w_dft_n_embd;
                                memcpy(dst_t3, states + so, (size_t) n_state_embd * sizeof(float));
                                llama_embd st{ states + so + 2 * (size_t) w_dft_n_embd, 1, (size_t) w_dft_n_embd };
                                llama_batch_ext_set_embd_state(batch_dft.get(), idx, st);
                            } else {
                                llama_embd st{ states + so, 1, (size_t) n_state_embd };
                                llama_batch_ext_set_embd_state(batch_dft.get(), idx, st);
                            }
                            so += (size_t) n_state_embd;
                        } break;
                    }
                }

                const bool causal = (hdr.causal_and_type & 1u) != 0;
                const auto ptype  = (enum llama_process_type) ((hdr.causal_and_type >> 8) & 0xFFu);
                llama_set_tp_gpu_topk(ctx_dft, top_k, 0.0f);
                llama_set_causal_attn(ctx_dft, causal);
                llama_set_kv_pad_hint(ctx_dft, hdr.u1);

                if (use_taps3_call) {
                    llama_set_hc_input(ctx_dft, w_taps3_buf.data(), 0, n_tok);
                }
                const int32_t ret = llama_process(ctx_dft, ptype, batch_dft.get());
                if (use_taps3_call) {
                    llama_set_hc_input(ctx_dft, nullptr, 0, 0);
                }
                if (ret != 0) {
                    LOG_ERR("server-spmd: worker rank %d DFT_PROCESS llama_process returned %d (n_tok=%u)\n",
                            rank, ret, n_tok);
                    fflush(nullptr);
                    std::_Exit(1);
                }
            } break;

            case SPMD_OP_DFT_MEM_SEQ_RM:
                if (ctx_dft != nullptr) {
                    if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2)) {
                        LOG_ERR("server-spmd: worker rank %d DFT_MEM_SEQ_RM(%d,%d,%d) failed\n", rank, hdr.i0, hdr.i1, hdr.i2);
                    }
                    if (hdr.i1 < 0 && hdr.i2 < 0) {
                        reset_kv_valid_hint();
                    }
                }
                break;

            case SPMD_OP_DFT_MEM_CLEAR:
                if (ctx_dft != nullptr) {
                    llama_memory_clear(llama_get_memory(ctx_dft), hdr.i0 != 0);
                    reset_kv_valid_hint();
                }
                break;

            case SPMD_OP_DSPARK_CONFIG: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                if (ctx_dft == nullptr || batch_dft == nullptr) {
                    LOG_ERR("server-spmd: worker rank %d received DSPARK_CONFIG but ctx_dft is null\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const int32_t n_layers     = hdr.i0;
                const bool    use_dev      = hdr.i1 != 0;
                const bool    causal_attn  = hdr.i2 != 0;
                const bool    nextn_masked = hdr.i3 != 0;
                w_dspark_layers.resize((size_t) std::max(0, n_layers));
                if (hdr.payload_bytes != (uint32_t) (w_dspark_layers.size() * sizeof(int32_t))) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_CONFIG payload mismatch\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                if (hdr.payload_bytes > 0 && !bcast_bytes(w_dspark_layers.data(), hdr.payload_bytes)) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_CONFIG recv failed\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                for (int32_t lid : w_dspark_layers) {
                    llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) lid, true);
                }
                llama_set_embeddings_layer_inp_dev(ctx_tgt, use_dev);
                llama_set_embeddings_nextn(ctx_dft, true, nextn_masked);
                llama_set_causal_attn(ctx_dft, causal_attn);
                LOG_INF("server-spmd: worker rank %d configured TP=6 DSpark (n_layers=%d dev=%d causal=%d nextn_masked=%d)\n",
                        rank, n_layers, (int) use_dev, (int) causal_attn, (int) nextn_masked);
            } break;

            case SPMD_OP_DSPARK_INJECT: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                if (ctx_dft == nullptr || batch_dft == nullptr) {
                    LOG_ERR("server-spmd: worker rank %d received DSPARK_INJECT with null ctx_dft\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const llama_seq_id seq_id  = (llama_seq_id) hdr.i0;
                const int32_t      n_rows  = hdr.i1;
                const bool         use_dev = hdr.i2 != 0;
                const size_t       pbytes  = (size_t) n_rows * sizeof(spmd_dspark_inject_rec);
                if (hdr.payload_bytes != pbytes) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_INJECT payload mismatch\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                payload.resize(pbytes);
                if (pbytes > 0 && !bcast_bytes(payload.data(), pbytes)) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_INJECT recv failed\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const auto * recs = reinterpret_cast<const spmd_dspark_inject_rec *>(payload.data());
                llama_batch_ext_clear(batch_dft.get());
                if (use_dev) {
                    for (int32_t i = 0; i < n_rows; ++i) {
                        const int32_t idx = llama_batch_ext_add_embd_row(batch_dft.get(), seq_id, recs[i].row);
                        if (idx < 0) {
                            LOG_ERR("server-spmd: worker rank %d DSPARK_INJECT add_embd_row failed (%d)\n", rank, idx);
                            fflush(nullptr);
                            std::_Exit(1);
                        }
                        llama_pos pa[4] = { recs[i].pos, recs[i].pos, recs[i].pos, 0 };
                        llama_batch_ext_set_pos(batch_dft.get(), idx, pa);
                        llama_batch_ext_set_output_logits(batch_dft.get(), idx, false);
                    }
                } else {
                    const int32_t n_embd_tgt = llama_model_n_embd(llama_get_model(ctx_tgt));
                    const size_t  n_enc = w_dspark_layers.size() * (size_t) n_embd_tgt;
                    w_dspark_feat_buf.resize((size_t) n_rows * n_enc);
                    for (size_t k = 0; k < w_dspark_layers.size(); ++k) {
                        const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) w_dspark_layers[k]);
                        if (layer == nullptr) {
                            LOG_ERR("server-spmd: worker rank %d DSPARK_INJECT layer %d not extracted\n", rank, w_dspark_layers[k]);
                            fflush(nullptr);
                            std::_Exit(1);
                        }
                        for (int32_t i = 0; i < n_rows; ++i) {
                            memcpy(w_dspark_feat_buf.data() + (size_t) i * n_enc + k * (size_t) n_embd_tgt,
                                   layer + (size_t) recs[i].row * (size_t) n_embd_tgt,
                                   (size_t) n_embd_tgt * sizeof(float));
                        }
                    }
                    for (int32_t i = 0; i < n_rows; ++i) {
                        llama_embd em{ w_dspark_feat_buf.data() + (size_t) i * n_enc, 1, n_enc };
                        const int32_t idx = llama_batch_ext_add_embd(batch_dft.get(), seq_id, em);
                        if (idx < 0) {
                            LOG_ERR("server-spmd: worker rank %d DSPARK_INJECT add_embd failed (%d)\n", rank, idx);
                            fflush(nullptr);
                            std::_Exit(1);
                        }
                        llama_pos pa[4] = { recs[i].pos, recs[i].pos, recs[i].pos, 0 };
                        llama_batch_ext_set_pos(batch_dft.get(), idx, pa);
                        llama_batch_ext_set_output_logits(batch_dft.get(), idx, false);
                    }
                }
                const int32_t ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get());
                if (ret != 0) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_INJECT llama_process returned %d (n_rows=%d)\n",
                            rank, ret, n_rows);
                    fflush(nullptr);
                    std::_Exit(1);
                }
            } break;

            case SPMD_OP_DSPARK_DRAFT: {
                if (!w_spinning) {
                    w_spinning = true;
                    set_k3_spin_active(true);
                }
                if (ctx_dft == nullptr || batch_dft == nullptr) {
                    LOG_ERR("server-spmd: worker rank %d received DSPARK_DRAFT with null ctx_dft\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const uint32_t n_tok  = (uint32_t) hdr.i0;
                const size_t   pbytes = (size_t) n_tok * sizeof(spmd_dspark_draft_rec);
                if (hdr.payload_bytes != pbytes) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_DRAFT payload mismatch\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                payload.resize(pbytes);
                if (pbytes > 0 && !bcast_bytes(payload.data(), pbytes)) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_DRAFT recv failed\n", rank);
                    fflush(nullptr);
                    std::_Exit(1);
                }
                const auto * recs = reinterpret_cast<const spmd_dspark_draft_rec *>(payload.data());
                llama_batch_ext_clear(batch_dft.get());
                for (uint32_t i = 0; i < n_tok; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(batch_dft.get(), (llama_seq_id) recs[i].seq_id, (llama_token) recs[i].id);
                    if (idx < 0) {
                        LOG_ERR("server-spmd: worker rank %d DSPARK_DRAFT add_token failed (%d)\n", rank, idx);
                        fflush(nullptr);
                        std::_Exit(1);
                    }
                    llama_batch_ext_set_pos(batch_dft.get(), idx, recs[i].pos);
                    llama_batch_ext_set_output_logits(batch_dft.get(), idx, recs[i].output != 0);
                }
                const int32_t ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get());
                if (ret != 0) {
                    LOG_ERR("server-spmd: worker rank %d DSPARK_DRAFT llama_process returned %d (n_tok=%u)\n",
                            rank, ret, n_tok);
                    fflush(nullptr);
                    std::_Exit(1);
                }
            } break;

            default:
                LOG_ERR("server-spmd: worker rank %d unknown op %u\n", rank, hdr.op);
                fflush(nullptr);
                std::_Exit(1);
        }
    }
}
