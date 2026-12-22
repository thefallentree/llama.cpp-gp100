#include "server-spmd.h"
#include "server-pp.h"

#include "common.h"
#include "ggml-backend.h"
#include "../../src/llama-ext.h"
#include "log.h"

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
    SPMD_OP_SHUTDOWN   = 0,
    SPMD_OP_PROCESS    = 1,
    SPMD_OP_MEM_CLEAR  = 2,
    SPMD_OP_MEM_SEQ_RM = 3,
    SPMD_OP_MEM_SEQ_CP = 4,
    SPMD_OP_MEM_SEQ_ADD = 5,
    SPMD_OP_CKPT_SAVE  = 6,
    SPMD_OP_CKPT_LOAD  = 7,
    SPMD_OP_CKPT_ERASE = 8,
};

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

static std::atomic<bool> g_leader_active{false};
static std::mutex        g_leader_mu;
static int32_t           g_tp_topk_k     = 0;
static float             g_tp_topk_min_p = 0.0f;
static uint64_t          g_next_ckpt_id  = 1;
static std::unordered_map<const void *, uint64_t> g_ckpt_ids;
static std::vector<uint8_t> g_leader_payload;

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

void spmd_leader_set_active(bool active) {
    if (!spmd_is_leader_env()) {
        return;
    }
    g_leader_active.store(active, std::memory_order_release);
    if (active) {
        LOG_INF("server-spmd: leader broadcast active (rank 0 -> ranks 1,2)\n");
    }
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

    if (total_bytes == 0) {
        if (!send_hdr_locked(hdr)) {
            LOG_ERR("server-spmd: failed to broadcast PROCESS header\n");
            return false;
        }
        return true;
    }

    memcpy(g_leader_payload.data(), &hdr, hdr_bytes);
    if (!bcast_bytes(g_leader_payload.data(), pkt_bytes)) {
        LOG_ERR("server-spmd: failed to broadcast PROCESS packet (%zu B)\n", pkt_bytes);
        return false;
    }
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

void spmd_serve(llama_context * ctx_tgt, const std::atomic<bool> * stop) {
    const int rank = spmd_rank_from_env();
    LOG_INF("server-spmd: worker rank %d entering lockstep serve loop\n", rank);

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx_tgt));
    std::vector<uint8_t> payload;
    std::unordered_map<uint64_t, std::vector<uint8_t>> ckpts;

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
            case SPMD_OP_SHUTDOWN:
                LOG_INF("server-spmd: worker rank %d received SHUTDOWN\n", rank);
                return;

            case SPMD_OP_PROCESS: {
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
            } break;

            case SPMD_OP_MEM_CLEAR:
                llama_memory_clear(llama_get_memory(ctx_tgt), hdr.i0 != 0);
                reset_kv_valid_hint();
                break;

            case SPMD_OP_MEM_SEQ_RM:
                if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2)) {
                    LOG_ERR("server-spmd: worker rank %d seq_rm(%d,%d,%d) failed\n", rank, hdr.i0, hdr.i1, hdr.i2);
                }
                if (hdr.i1 < 0 && hdr.i2 < 0) {
                    reset_kv_valid_hint();
                }
                break;

            case SPMD_OP_MEM_SEQ_CP:
                llama_memory_seq_cp(llama_get_memory(ctx_tgt), (llama_seq_id) hdr.i0, (llama_seq_id) hdr.i1, (llama_pos) hdr.i2, (llama_pos) hdr.i3);
                break;

            case SPMD_OP_MEM_SEQ_ADD:
                llama_memory_seq_add(llama_get_memory(ctx_tgt), (llama_seq_id) hdr.i0, (llama_pos) hdr.i1, (llama_pos) hdr.i2, (llama_pos) hdr.i3);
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
            } break;

            case SPMD_OP_CKPT_ERASE:
                if (hdr.u64_0 == UINT64_MAX) {
                    ckpts.clear();
                } else {
                    ckpts.erase(hdr.u64_0);
                }
                break;

            default:
                LOG_ERR("server-spmd: worker rank %d unknown op %u\n", rank, hdr.op);
                fflush(nullptr);
                std::_Exit(1);
        }
    }
}
