#include "k3-ibverbs.cuh"

#include <infiniband/verbs.h>
#include <immintrin.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void ggml_cuda_k3_gpu_launch_gpu1_wait(
    void * d0_peer_ready_dev, const void * d1_done_dev, void * d1_seq, cudaStream_t cs1);
void ggml_cuda_k3_gpu_launch_small_p2p_push_gpu1(
    const void * in, void * out, void * d_slots, void * d0_p2p_buf, void * d0_p2p_ready, void * d_seq,
    uint32_t n_elem, int mode, int threads, cudaStream_t stream);
void ggml_cuda_k3_gpu_launch_small_p2p_push_gpu0(
    const void * in, void * out, void * d_slots, const void * d0_p2p_buf, const void * d0_p2p_ready, void * d_seq,
    uint32_t n_elem, uint32_t wire_bytes, int mode, int threads, cudaStream_t stream);
void ggml_cuda_k3_gpu_launch_small_direct2(
    const void * in, void * out, void * d_slots, void * d_tx_slots, void * d_seq,
    uint32_t n_elem, uint32_t wire_bytes, int mode, int threads, int is_gpu0, cudaStream_t stream);
void ggml_cuda_k3_gpu_launch_small_direct2_mblk(
    const void * in, void * out, void * d_slots, void * d_seq, void * d_arr_cnt,
    uint32_t n_elem, uint32_t wire_bytes, int mode, int nblk, int is_gpu0, cudaStream_t stream);
void ggml_cuda_k3_gpu_launch_small_1blk(
    const void * d0_in, const void * d1_in, void * d0_out, void * d1_out,
    void * d_slots, const void * d0_peer_ready_dev, void * d1_done_dev, void * d0_seq,
    uint32_t n_elem, uint32_t wire_bytes, int mode, int threads, cudaStream_t cs0);
void ggml_cuda_k3_gpu_launch_small_mblk(
    const void * d0_in, const void * d1_in, void * d0_out, void * d1_out,
    void * d_slots, const void * d0_peer_ready_dev, void * d1_done_dev, void * d0_seq, void * d0_bd,
    uint32_t n_elem, uint32_t wire_bytes, int mode, int nblk, cudaStream_t cs0);
void ggml_cuda_k3_gpu_f32_to_f16(const void * src, void * dst, size_t n_elem, cudaStream_t stream);
void ggml_cuda_k3_gpu_f16_to_f32(const void * src, void * dst, size_t n_elem, cudaStream_t stream);
void ggml_cuda_k3_gpu_f32_to_q8_0(const void * src, void * dst, size_t n_blocks, cudaStream_t stream);
void ggml_cuda_k3_gpu_q8_0_to_f32(const void * src, void * dst, size_t n_blocks, cudaStream_t stream);
void ggml_cuda_k3_gpu_p2p_sum_to_f16(
    const void * d0_in, const void * d1_in, void * dst_f16, size_t n_elem, bool is_f32, cudaStream_t stream);
void ggml_cuda_k3_gpu_i32_to_u16(const void * src, void * dst, size_t n_elem, cudaStream_t stream);
void ggml_cuda_k3_gpu_u16_to_i32(const void * src, void * dst, size_t n_elem, cudaStream_t stream);
}

namespace {

static constexpr size_t K3_SMALL_SLOTS          = 8;
static constexpr size_t K3_SMALL_SLOT_MAX_BYTES = 131072;
static constexpr size_t K3_SMALL_RX_RING        = 4;
static constexpr size_t K3_SMALL_RX_BYTES       = K3_SMALL_RX_RING * K3_SMALL_SLOT_MAX_BYTES;

static constexpr size_t K3_LARGE_MAX_BYTES  = 32ULL * 1024ULL * 1024ULL;
static constexpr size_t K3_LARGE_CHUNK_MAX  = 11ULL * 1024ULL * 1024ULL; // >= ceil(32 MiB / 3) + 64
static constexpr size_t K3_LARGE_TX_BYTES   = 3ULL * K3_LARGE_CHUNK_MAX;
static constexpr size_t K3_LARGE_RX_BYTES   = 4ULL * K3_LARGE_CHUNK_MAX; // (RS + AG) * 2 parity slots
static constexpr int    K3_MAX_SUB          = 64;
static_assert(K3_MAX_SUB <= 255, "subchunk index must fit in 8-bit imm_data");
static constexpr int    K3_PENDING_IMM_CAP  = 256;
static constexpr size_t K3_Q8_BLOCK_ELEMS   = 32;
static constexpr size_t K3_Q8_BLOCK_BYTES   = 34;
static constexpr size_t K3_Q8_MIN_ELEMS     = 65536;
static constexpr double K3_RX_TIMEOUT_US    = 30000000.0; // 30s
static constexpr int    K3_CTRL_TIMEOUT_S   = 120;
static constexpr int    K3_CONNECT_TIMEOUT_S = 180;

static int k3_connect_timeout_s() {
    static const int val = []() {
        const char * e = getenv("GGML_CUDA_K3_CONNECT_TIMEOUT_S");
        if (e != nullptr && e[0] != '\0') {
            return std::max(30, atoi(e));
        }
        return K3_CONNECT_TIMEOUT_S;
    }();
    return val;
}
static constexpr size_t K3_CTRL_BCAST_SLOTS      = 128;
static constexpr size_t K3_CTRL_BCAST_SLOT_BYTES = 4096;
static constexpr size_t K3_CTRL_BCAST_RX_BYTES   = K3_CTRL_BCAST_SLOTS * K3_CTRL_BCAST_SLOT_BYTES;
static constexpr size_t K3_CTRL_TOPK_SLOTS       = 8;
static constexpr size_t K3_CTRL_TOPK_SLOT_BYTES  = 4096;
static constexpr size_t K3_CTRL_TOPK_RX_BYTES    = K3_CTRL_TOPK_SLOTS * K3_CTRL_TOPK_SLOT_BYTES;
static constexpr size_t K3_CTRL_RX_TOTAL_BYTES   = K3_CTRL_BCAST_RX_BYTES + K3_CTRL_TOPK_RX_BYTES;
static constexpr size_t K3_CTRL_TX_BCAST_SLOTS   = 8;
static constexpr size_t K3_CTRL_TX_TOPK_SLOTS    = 4;
static constexpr size_t K3_CTRL_TX_BCAST_BYTES   = K3_CTRL_TX_BCAST_SLOTS * K3_CTRL_BCAST_SLOT_BYTES;
static constexpr size_t K3_CTRL_TX_TOTAL_BYTES   = K3_CTRL_TX_BCAST_BYTES + K3_CTRL_TX_TOPK_SLOTS * K3_CTRL_TOPK_SLOT_BYTES;
static constexpr uint32_t K3_CTRL_IMM_BCAST_TAG  = 0xB0000000u;
static constexpr uint32_t K3_CTRL_IMM_TOPK_TAG   = 0xA0000000u;
static constexpr uint32_t K3_CTRL_IMM_MASK       = 0x0FFFFFFFu;

struct k3_ctrl_qp_info {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t pad;
    uint64_t rx_addr;
    union ibv_gid gid;
};

enum k3_wire_mode : int {
    K3_MODE_F16        = 0,
    K3_MODE_F32_TO_F16 = 1,
    K3_MODE_F32        = 2,
};

enum k3_small_mode : int {
    K3_SMALL_AUTO     = 0,
    K3_SMALL_1BLK     = 1,
    K3_SMALL_MBLK     = 2,
    K3_SMALL_DIRECT2  = 3,
    K3_SMALL_P2P_PUSH = 4,
};

struct alignas(64) k3_small_slot {
    // Cache line 0: GPU0 -> CPU
    volatile uint32_t gf0;
    uint32_t wire_bytes;
    uint32_t is_f16;
    uint32_t n_elem;
    uint32_t pad0[12];
    // Cache line 1: GPU1 -> CPU
    volatile uint32_t gf1;
    uint32_t pad1[15];
    // Cache line 2: CPU -> GPU0/GPU1
    volatile uint32_t cf;
    uint32_t pad2[15];
    // Data buffers
    alignas(64) uint8_t tx[K3_SMALL_SLOT_MAX_BYTES];
    alignas(64) uint8_t tx1[K3_SMALL_SLOT_MAX_BYTES];
    alignas(64) uint8_t sum[K3_SMALL_SLOT_MAX_BYTES];
};

static_assert(offsetof(k3_small_slot, gf0)        == 0,   "gf0 offset mismatch");
static_assert(offsetof(k3_small_slot, wire_bytes) == 4,   "wire_bytes offset mismatch");
static_assert(offsetof(k3_small_slot, is_f16)     == 8,   "is_f16 offset mismatch");
static_assert(offsetof(k3_small_slot, n_elem)     == 12,  "n_elem offset mismatch");
static_assert(offsetof(k3_small_slot, gf1)        == 64,  "gf1 offset mismatch");
static_assert(offsetof(k3_small_slot, cf)         == 128, "cf offset mismatch");
static_assert(offsetof(k3_small_slot, tx)         == 192, "tx offset mismatch");
static_assert(offsetof(k3_small_slot, tx1)        == 192 + K3_SMALL_SLOT_MAX_BYTES, "tx1 offset mismatch");
static_assert(offsetof(k3_small_slot, sum)        == 192 + 2 * K3_SMALL_SLOT_MAX_BYTES, "sum offset mismatch");
static_assert(sizeof(k3_small_slot)               == 192 + 3 * K3_SMALL_SLOT_MAX_BYTES, "slot stride mismatch");

struct alignas(64) k3_r2_meta {
    volatile uint32_t r2_done;
    uint32_t wire_bytes;
    uint32_t is_f16;
    uint32_t n_elem;
    double   t_s0;
    double   t_skew;
    double   t_r2_done;
};
static_assert(sizeof(k3_r2_meta) == 64, "k3_r2_meta must fit in one 64B cache line");

struct k3_qp_info {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey_s;
    uint32_t rkey_l;
    uint64_t addr_s;
    uint64_t addr_l;
    union ibv_gid gid;
};

struct k3_hca {
    const char *  name        = nullptr;
    ibv_context * ctx         = nullptr;
    ibv_pd *      pd          = nullptr;
    ibv_cq *      scq         = nullptr;
    ibv_cq *      rcq         = nullptr;
    ibv_qp *      qp          = nullptr;
    ibv_mr *      mr_slots    = nullptr;
    ibv_mr *      mr_rx_s     = nullptr;
    ibv_mr *      mr_tx_l     = nullptr;
    ibv_mr *      mr_rx_l     = nullptr;
    ibv_mr *      mr_sum_l    = nullptr;
    uint32_t      max_inline  = 0;
    uint32_t      tx_posted   = 0;
    uint32_t      tx_done     = 0;
    int           gid_idx     = 3;
    int           peer_rank   = -1;
    int           rx_posted   = 0;
    int           tx_inflight = 0;
    int           tx_since_sig = 0;
    k3_qp_info    local{};
    k3_qp_info    remote{};
    // Tiny ring buffer for any early/out-of-order immediate completions
    uint32_t      pending_imm[K3_PENDING_IMM_CAP]{};
    int           pending_head = 0;
    int           pending_tail = 0;
    int           pending_cnt  = 0;
};

struct k3_large_desc {
    const void * d0_in;
    const void * d1_in;
    void *       d0_out;
    void *       d1_out;
    size_t       n_units;    // elements (FP16/FP32) or 32-elem blocks (Q8_0)
    size_t       unit_bytes; // 2 (FP16), 4 (FP32), or 34 (Q8_0 block)
    size_t       chunk_units;
    size_t       chunk_bytes;
    size_t       sub_units;
    size_t       sub_bytes;
    size_t       n_sub;
    uint32_t     is_f16;
    uint32_t     is_q8;
    uint32_t     p2p_reduced;
    uint32_t     is_allgather;
    uint32_t     ag_use_u16;
    size_t       ag_self_bytes;
    size_t       ag_dev0_bytes;
    size_t       ag_dev1_bytes;
    size_t       ag_peer_off_b[2];
    size_t       ag_peer_bytes[2];
    size_t       ag_peer_tmp_off[2];
    uint32_t     wait_small_seq;
    uint32_t     req_seq;
};

struct k3_env_cfg {
    int                      rank             = -1;
    std::vector<std::string> peers;
    int                      base_port        = 9690;
    int                      cpu_core         = 54;
    bool                     fp16_wire        = true;
    bool                     q8_wire          = false;
    bool                     large_p2p_reduce = false;
    bool                     dual_dma         = false;
    size_t                   small_max_bytes        = 65536;
    size_t                   sub_bytes              = 262144;
    int                      small_mode             = K3_SMALL_AUTO;
    int                      mblk_blocks            = 6;
    bool                     small_direct_reduce    = true;
    bool                     small_r3_nt            = true;
    bool                     direct2_mblk           = false;
    int                      direct2_mblk_blocks    = 4;
    size_t                   direct2_mblk_min_bytes = 16384;
    bool                     small_dual_numa        = false;
    bool                     dual_numa_mblk         = true;
    bool                     ctrl_rdma              = true;
    int                      r2_cpu                 = 53;
    bool                     dual_numa_r2_nt        = true;
    bool                     auto_idle              = true;
};

static double now_us() {
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void pin_cpu(int core) {
    if (core < 0) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        fprintf(stderr, "[k3] warn: sched_setaffinity(cpu=%d) failed: %s\n", core, strerror(errno));
    }
}

static k3_env_cfg read_env_cfg() {
    k3_env_cfg cfg;
    const char * s_rank = getenv("GGML_CUDA_K3_RANK");
    if (s_rank && s_rank[0] != '\0') {
        cfg.rank = atoi(s_rank);
    }

    const char * s_peers = getenv("GGML_CUDA_K3_PEERS");
    std::string peers_str = (s_peers && s_peers[0] != '\0')
        ? std::string(s_peers)
        : std::string("");
    size_t pos = 0;
    while (pos <= peers_str.size()) {
        const size_t comma = peers_str.find(',', pos);
        std::string tok = (comma == std::string::npos)
            ? peers_str.substr(pos)
            : peers_str.substr(pos, comma - pos);
        const size_t b = tok.find_first_not_of(" \t\r\n");
        const size_t e = tok.find_last_not_of(" \t\r\n");
        if (b != std::string::npos) {
            cfg.peers.push_back(tok.substr(b, e - b + 1));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }

    if (const char * s = getenv("GGML_CUDA_K3_PORT"); s && s[0] != '\0') {
        cfg.base_port = atoi(s);
    }
    if (const char * s = getenv("GGML_CUDA_K3_CPU"); s && s[0] != '\0') {
        cfg.cpu_core = atoi(s);
    }
    if (const char * s = getenv("GGML_CUDA_K3_FP16_WIRE"); s && s[0] != '\0') {
        cfg.fp16_wire = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_LARGE_Q8_WIRE"); s && s[0] != '\0') {
        cfg.q8_wire = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_LARGE_P2P_REDUCE"); s && s[0] != '\0') {
        cfg.large_p2p_reduce = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_DUAL_DMA"); s && s[0] != '\0') {
        cfg.dual_dma = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_SMALL_MAX_BYTES"); s && s[0] != '\0') {
        const long long v = atoll(s);
        if (v > 0) {
            cfg.small_max_bytes = std::min<size_t>((size_t)v, K3_SMALL_SLOT_MAX_BYTES);
        }
    }
    if (const char * s = getenv("GGML_CUDA_K3_SUB_BYTES"); s && s[0] != '\0') {
        const long long v = atoll(s);
        if (v >= 4096) {
            cfg.sub_bytes = (size_t)(v & ~63LL);
        }
    }
    if (const char * s = getenv("GGML_CUDA_K3_SMALL_MODE"); s && s[0] != '\0') {
        if (strcmp(s, "1blk") == 0) {
            cfg.small_mode = K3_SMALL_1BLK;
        } else if (strcmp(s, "mblk") == 0) {
            cfg.small_mode = K3_SMALL_MBLK;
        } else if (strcmp(s, "direct2") == 0) {
            cfg.small_mode = K3_SMALL_DIRECT2;
        } else if (strcmp(s, "p2p_push") == 0) {
            cfg.small_mode = K3_SMALL_P2P_PUSH;
        } else {
            cfg.small_mode = K3_SMALL_AUTO;
        }
    }
    if (const char * s = getenv("GGML_CUDA_K3_MBLK_BLOCKS"); s && s[0] != '\0') {
        cfg.mblk_blocks = std::max(1, std::min(16, atoi(s)));
    }
    if (const char * s = getenv("GGML_CUDA_K3_SMALL_DIRECT_REDUCE"); s && s[0] != '\0') {
        cfg.small_direct_reduce = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_SMALL_R3_NT"); s && s[0] != '\0') {
        cfg.small_r3_nt = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_DIRECT2_MBLK"); s && s[0] != '\0') {
        cfg.direct2_mblk = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_DIRECT2_MBLK_BLOCKS"); s && s[0] != '\0') {
        cfg.direct2_mblk_blocks = std::max(2, std::min(8, atoi(s)));
    }
    if (const char * s = getenv("GGML_CUDA_K3_DIRECT2_MBLK_MIN_BYTES"); s && s[0] != '\0') {
        const long long v = atoll(s);
        if (v >= 0) {
            cfg.direct2_mblk_min_bytes = (size_t)v;
        }
    }
    if (const char * s = getenv("GGML_CUDA_K3_SMALL_DUAL_NUMA"); s && s[0] != '\0') {
        cfg.small_dual_numa = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_DUAL_NUMA_MBLK"); s && s[0] != '\0') {
        cfg.dual_numa_mblk = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_CTRL_RDMA")) {
        cfg.ctrl_rdma = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_R2_CPU"); s && s[0] != '\0') {
        cfg.r2_cpu = atoi(s);
    }
    if (const char * s = getenv("GGML_CUDA_K3_DUAL_NUMA_R2_NT"); s && s[0] != '\0') {
        cfg.dual_numa_r2_nt = (atoi(s) != 0);
    }
    if (const char * s = getenv("GGML_CUDA_K3_AUTO_IDLE"); s && s[0] != '\0') {
        cfg.auto_idle = (atoi(s) != 0);
    }
    return cfg;
}

static const char * k3_hca_name(int self_r, int peer_r) {
    if (self_r == 0) return peer_r == 1 ? "bnxt_re0" : "bnxt_re1";
    if (self_r == 1) return peer_r == 0 ? "bnxt_re0" : "bnxt_re1";
    return peer_r == 0 ? "bnxt_re1" : "bnxt_re0";
}

// ---------- TCP helpers ----------

static void set_tcp_opts(int fd, int timeout_s, bool idle_keepalive = false) {
    int yes = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    if (idle_keepalive) {
        // Long-lived SPMD control sockets wait indefinitely between requests;
        // use TCP keepalive (~30s dead-peer detection) instead of SO_RCVTIMEO.
        struct timeval tv_zero{};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_zero, sizeof(tv_zero));
        if (timeout_s > 0) {
            struct timeval tv{};
            tv.tv_sec = timeout_s;
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        }
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
#ifdef TCP_KEEPIDLE
        int keepidle = 15, keepintvl = 5, keepcnt = 3;
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE,  &keepidle,  sizeof(keepidle));
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &keepintvl, sizeof(keepintvl));
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT,   &keepcnt,   sizeof(keepcnt));
#endif
    } else if (timeout_s > 0) {
        struct timeval tv{};
        tv.tv_sec = timeout_s;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
}

static int write_all(int fd, const void * buf, size_t n) {
    const uint8_t * p = (const uint8_t *)buf;
    while (n > 0) {
        const ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) {
                continue;
            }
            return -1;
        }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static int read_all(int fd, void * buf, size_t n) {
    uint8_t * p = (uint8_t *)buf;
    while (n > 0) {
        const ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int tcp_listen_port(int port) {
    const int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) {
        return -1;
    }
    int yes = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(s, (sockaddr *)&addr, sizeof(addr)) != 0 || listen(s, 8) != 0) {
        fprintf(stderr, "[k3] tcp_listen_port(%d) failed: %s\n", port, strerror(errno));
        close(s);
        return -1;
    }
    return s;
}

static int tcp_connect_peer(const char * ip, int port, int connect_timeout_s, int io_timeout_s, bool idle_keepalive = false) {
    const int max_attempts = std::max(600, connect_timeout_s * 20);
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) {
            return -1;
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, ip, &addr.sin_addr) != 1) {
            fprintf(stderr, "[k3] invalid peer IP: %s\n", ip);
            close(s);
            return -1;
        }
        if (connect(s, (sockaddr *)&addr, sizeof(addr)) == 0) {
            set_tcp_opts(s, io_timeout_s, idle_keepalive);
            return s;
        }
        close(s);
        usleep(50000);
    }
    fprintf(stderr, "[k3] tcp_connect_peer(%s:%d) timed out after %ds\n", ip, port, max_attempts / 20);
    return -1;
}

static bool tcp_connect_mesh(int rank, const std::vector<std::string> & ips, int base_port, const int peers[2], int out_fd[2], bool idle_keepalive = false) {
    out_fd[0] = out_fd[1] = -1;
    const int lfd = (rank < 2) ? tcp_listen_port(base_port + rank) : -1;
    if (rank < 2 && lfd < 0) {
        return false;
    }
    if (lfd >= 0) {
        struct timeval tv{};
        tv.tv_sec = k3_connect_timeout_s();
        setsockopt(lfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    bool ok = true;
    for (int k = 0; k < 2 && ok; ++k) {
        if (peers[k] < rank) {
            out_fd[k] = tcp_connect_peer(ips[peers[k]].c_str(), base_port + peers[k], k3_connect_timeout_s(), K3_CTRL_TIMEOUT_S, idle_keepalive);
            if (out_fd[k] < 0 || write_all(out_fd[k], &rank, 4) != 0) {
                ok = false;
            }
        }
    }
    for (int k = 0; k < 2 && ok; ++k) {
        if (peers[k] > rank) {
            int c = -1;
            do {
                c = accept(lfd, nullptr, nullptr);
            } while (c < 0 && errno == EINTR);
            if (c < 0) {
                ok = false;
                break;
            }
            set_tcp_opts(c, K3_CTRL_TIMEOUT_S, false);
            int rem = -1;
            if (read_all(c, &rem, 4) != 0) {
                close(c);
                ok = false;
                break;
            }
            if (idle_keepalive) {
                set_tcp_opts(c, K3_CTRL_TIMEOUT_S, true);
            }
            bool matched = false;
            for (int j = 0; j < 2; ++j) {
                if (peers[j] == rem) {
                    out_fd[j] = c;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                close(c);
                ok = false;
            }
        }
    }
    if (lfd >= 0) {
        close(lfd);
    }
    if (!ok) {
        for (int k = 0; k < 2; ++k) {
            if (out_fd[k] >= 0) {
                close(out_fd[k]);
                out_fd[k] = -1;
            }
        }
    }
    return ok;
}

// Deadlock-free full-duplex send/recv over 2 TCP sockets using poll() + MSG_DONTWAIT.
static bool tcp_duplex_two(
        int fd0, const uint8_t * tx0, size_t tx0_n, uint8_t * rx0, size_t rx0_n,
        int fd1, const uint8_t * tx1, size_t tx1_n, uint8_t * rx1, size_t rx1_n) {
    size_t tx0_o = 0, rx0_o = 0, tx1_o = 0, rx1_o = 0;
    const double deadline = now_us() + (double)K3_CTRL_TIMEOUT_S * 1.0e6;
    while (tx0_o < tx0_n || rx0_o < rx0_n || tx1_o < tx1_n || rx1_o < rx1_n) {
        struct pollfd pfd[2]{};
        pfd[0].fd = fd0;
        pfd[0].events = (short)((tx0_o < tx0_n ? POLLOUT : 0) | (rx0_o < rx0_n ? POLLIN : 0));
        pfd[1].fd = fd1;
        pfd[1].events = (short)((tx1_o < tx1_n ? POLLOUT : 0) | (rx1_o < rx1_n ? POLLIN : 0));
        const int pr = poll(pfd, 2, 1000);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (pr == 0) {
            if (now_us() > deadline) {
                return false;
            }
            continue;
        }
        auto step_fd = [](int fd, const uint8_t * tx, size_t & tx_o, size_t tx_n,
                          uint8_t * rx, size_t & rx_o, size_t rx_n, short revents) -> bool {
            if (revents & (POLLERR | POLLNVAL)) {
                return false;
            }
            if (tx_o < tx_n && (revents & POLLOUT)) {
                while (tx_o < tx_n) {
                    const ssize_t w = send(fd, tx + tx_o, tx_n - tx_o, MSG_DONTWAIT | MSG_NOSIGNAL);
                    if (w > 0) {
                        tx_o += (size_t)w;
                    } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        break;
                    } else if (w < 0 && errno == EINTR) {
                        continue;
                    } else {
                        return false;
                    }
                }
            }
            if (rx_o < rx_n && (revents & (POLLIN | POLLHUP))) {
                while (rx_o < rx_n) {
                    const ssize_t r = recv(fd, rx + rx_o, rx_n - rx_o, MSG_DONTWAIT);
                    if (r > 0) {
                        rx_o += (size_t)r;
                    } else if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        break;
                    } else if (r < 0 && errno == EINTR) {
                        continue;
                    } else {
                        return false;
                    }
                }
            } else if (tx_o < tx_n && (revents & POLLHUP)) {
                return false;
            }
            return true;
        };
        if (!step_fd(fd0, tx0, tx0_o, tx0_n, rx0, rx0_o, rx0_n, pfd[0].revents)) {
            return false;
        }
        if (!step_fd(fd1, tx1, tx1_o, tx1_n, rx1, rx1_o, rx1_n, pfd[1].revents)) {
            return false;
        }
    }
    return true;
}

// ---------- AVX-512 reductions (with scalar tails for arbitrary lengths) ----------

static inline float f16_to_f32_scalar(uint16_t u) {
    return _cvtsh_ss(u);
}
static inline uint16_t f32_to_f16_scalar(float f) {
    return _cvtss_sh(f, 0);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static inline bool k3_has_avx512bw() {
    static const bool ok =
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("f16c");
    return ok;
}
#endif

static inline void reduce2_fp16_avx512(uint16_t * a, const uint16_t * b, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        const size_t pf_lim = (n > 256u) ? (n - 256u) : 0u;
        for (; i + 32 <= n; i += 32) {
            if (i < pf_lim) {
                _mm_prefetch((const char *)(a + i + 256), _MM_HINT_T0);
                _mm_prefetch((const char *)(b + i + 256), _MM_HINT_T0);
            }
            const __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
            const __m512 vb0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            const __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i + 16)));
            const __m512 vb1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i + 16)));
            _mm256_storeu_si256((__m256i *)(a + i),      _mm512_cvtps_ph(_mm512_add_ps(va0, vb0), 0));
            _mm256_storeu_si256((__m256i *)(a + i + 16), _mm512_cvtps_ph(_mm512_add_ps(va1, vb1), 0));
        }
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
            const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            _mm256_storeu_si256((__m256i *)(a + i), _mm512_cvtps_ph(_mm512_add_ps(va, vb), 0));
        }
    }
#endif
    for (; i < n; ++i) {
        a[i] = f32_to_f16_scalar(f16_to_f32_scalar(a[i]) + f16_to_f32_scalar(b[i]));
    }
}

static inline void reduce2_fp16_avx512_out(
        uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n, bool allow_nt) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        const size_t pf_lim = (n > 256u) ? (n - 256u) : 0u;
        const bool   use_nt = allow_nt && (((uintptr_t)dst & 31u) == 0u) && (n >= 1024u);
        if (use_nt) {
            for (; i + 32 <= n; i += 32) {
                if (i < pf_lim) {
                    _mm_prefetch((const char *)(a + i + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(b + i + 256), _MM_HINT_T0);
                }
                const __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                const __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i + 16)));
                const __m512 vb1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i + 16)));
                _mm256_stream_si256((__m256i *)(dst + i),      _mm512_cvtps_ph(_mm512_add_ps(va0, vb0), 0));
                _mm256_stream_si256((__m256i *)(dst + i + 16), _mm512_cvtps_ph(_mm512_add_ps(va1, vb1), 0));
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                _mm256_stream_si256((__m256i *)(dst + i), _mm512_cvtps_ph(_mm512_add_ps(va, vb), 0));
            }
            _mm_sfence();
        } else {
            for (; i + 32 <= n; i += 32) {
                if (i < pf_lim) {
                    _mm_prefetch((const char *)(a + i + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(b + i + 256), _MM_HINT_T0);
                }
                const __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                const __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i + 16)));
                const __m512 vb1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i + 16)));
                _mm256_storeu_si256((__m256i *)(dst + i),      _mm512_cvtps_ph(_mm512_add_ps(va0, vb0), 0));
                _mm256_storeu_si256((__m256i *)(dst + i + 16), _mm512_cvtps_ph(_mm512_add_ps(va1, vb1), 0));
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                _mm256_storeu_si256((__m256i *)(dst + i), _mm512_cvtps_ph(_mm512_add_ps(va, vb), 0));
            }
        }
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_f16_scalar(f16_to_f32_scalar(a[i]) + f16_to_f32_scalar(b[i]));
    }
}

static inline void reduce2_out_fp16_avx512(const uint16_t * a, const uint16_t * b, uint16_t * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
            const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(va, vb), 0));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f32_to_f16_scalar(f16_to_f32_scalar(a[i]) + f16_to_f32_scalar(b[i]));
    }
}

static inline void reduce3_fp16_avx512(
        const uint16_t * a, const uint16_t * b, const uint16_t * c,
        uint16_t * out, size_t n, bool allow_nt = false) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        const size_t pf_lim = (n > 256u) ? (n - 256u) : 0u;
        const bool   use_nt = allow_nt && (((uintptr_t)out & 31u) == 0u) && (n >= 2048u);
        if (use_nt) {
            for (; i + 32 <= n; i += 32) {
                if (i < pf_lim) {
                    _mm_prefetch((const char *)(a + i + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(b + i + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(c + i + 256), _MM_HINT_T0);
                }
                const __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                const __m512 vc0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i)));
                const __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i + 16)));
                const __m512 vb1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i + 16)));
                const __m512 vc1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i + 16)));
                _mm256_stream_si256((__m256i *)(out + i),      _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va0, vb0), vc0), 0));
                _mm256_stream_si256((__m256i *)(out + i + 16), _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va1, vb1), vc1), 0));
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                const __m512 vc = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i)));
                _mm256_stream_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va, vb), vc), 0));
            }
            _mm_sfence();
        } else {
            for (; i + 32 <= n; i += 32) {
                if (i < pf_lim) {
                    _mm_prefetch((const char *)(a + i + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(b + i + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(c + i + 256), _MM_HINT_T0);
                }
                const __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                const __m512 vc0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i)));
                const __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i + 16)));
                const __m512 vb1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i + 16)));
                const __m512 vc1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i + 16)));
                _mm256_storeu_si256((__m256i *)(out + i),      _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va0, vb0), vc0), 0));
                _mm256_storeu_si256((__m256i *)(out + i + 16), _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va1, vb1), vc1), 0));
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
                const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
                const __m512 vc = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i)));
                _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va, vb), vc), 0));
            }
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f32_to_f16_scalar(f16_to_f32_scalar(a[i]) + f16_to_f32_scalar(b[i]) + f16_to_f32_scalar(c[i]));
    }
}

static inline void reduce2_out_fp16_to_fp32_avx512(const uint16_t * a, const uint16_t * b, float * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
            const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f16_to_f32_scalar(a[i]) + f16_to_f32_scalar(b[i]);
    }
}

static inline void cvt_fp16_to_fp32_avx512(const uint16_t * src, float * dst, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src + i))));
        }
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f16_to_f32_scalar(src[i]);
    }
}

static inline void reduce2_fp32_add_fp16_to_fp32_avx512(const float * a, const uint16_t * b, float * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] + f16_to_f32_scalar(b[i]);
    }
}

static inline void reduce2_fp16_add_fp32_to_fp32_avx512(const uint16_t * a, const float * b, float * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
            const __m512 vb = _mm512_loadu_ps(b + i);
            _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f16_to_f32_scalar(a[i]) + b[i];
    }
}

static inline void reduce2_fp32_add_fp16_to_fp16_avx512(const float * a, const uint16_t * b, uint16_t * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(va, vb), 0));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f32_to_f16_scalar(a[i] + f16_to_f32_scalar(b[i]));
    }
}

static inline void reduce3_f32_f16_f32_to_f16_avx512(const float * a, const uint16_t * b, const float * c, uint16_t * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i)));
            const __m512 vc = _mm512_loadu_ps(c + i);
            _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va, vb), vc), 0));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f32_to_f16_scalar((a[i] + f16_to_f32_scalar(b[i])) + c[i]);
    }
}

static inline void reduce3_f16_f32_f32_to_f16_avx512(const uint16_t * a, const float * b, const float * c, uint16_t * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i)));
            const __m512 vb = _mm512_loadu_ps(b + i);
            const __m512 vc = _mm512_loadu_ps(c + i);
            _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(_mm512_add_ps(va, vb), vc), 0));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = f32_to_f16_scalar((f16_to_f32_scalar(a[i]) + b[i]) + c[i]);
    }
}

static inline void reduce4_fp16_avx512(const uint16_t * a, const uint16_t * b, const uint16_t * c, const uint16_t * d, uint16_t * out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 s0 = _mm512_add_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a + i))),
            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i))));
        const __m512 s1 = _mm512_add_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(c + i))),
            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(d + i))));
        _mm256_storeu_si256((__m256i *)(out + i), _mm512_cvtps_ph(_mm512_add_ps(s0, s1), 0));
    }
    for (; i < n; ++i) {
        const float s0 = f16_to_f32_scalar(a[i]) + f16_to_f32_scalar(b[i]);
        const float s1 = f16_to_f32_scalar(c[i]) + f16_to_f32_scalar(d[i]);
        out[i] = f32_to_f16_scalar(s0 + s1);
    }
}

static inline void reduce2_fp32_avx512(float * a, const float * b, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_loadu_ps(b + i);
            _mm512_storeu_ps(a + i, _mm512_add_ps(va, vb));
        }
    }
#endif
    for (; i < n; ++i) {
        a[i] += b[i];
    }
}

static inline void reduce2_fp32_avx512_out(
        float * dst, const float * a, const float * b, size_t n, bool allow_nt) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        const size_t pf_lim = (n > 128u) ? (n - 128u) : 0u;
        const bool   use_nt = allow_nt && (((uintptr_t)dst & 63u) == 0u) && (n >= 1024u);
        if (use_nt) {
            for (; i + 32 <= n; i += 32) {
                if (i < pf_lim) {
                    _mm_prefetch((const char *)(a + i + 128), _MM_HINT_T0);
                    _mm_prefetch((const char *)(b + i + 128), _MM_HINT_T0);
                }
                const __m512 va0 = _mm512_loadu_ps(a + i);
                const __m512 vb0 = _mm512_loadu_ps(b + i);
                const __m512 va1 = _mm512_loadu_ps(a + i + 16);
                const __m512 vb1 = _mm512_loadu_ps(b + i + 16);
                _mm512_stream_ps(dst + i,      _mm512_add_ps(va0, vb0));
                _mm512_stream_ps(dst + i + 16, _mm512_add_ps(va1, vb1));
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 va = _mm512_loadu_ps(a + i);
                const __m512 vb = _mm512_loadu_ps(b + i);
                _mm512_stream_ps(dst + i, _mm512_add_ps(va, vb));
            }
            _mm_sfence();
        } else {
            for (; i + 32 <= n; i += 32) {
                if (i < pf_lim) {
                    _mm_prefetch((const char *)(a + i + 128), _MM_HINT_T0);
                    _mm_prefetch((const char *)(b + i + 128), _MM_HINT_T0);
                }
                const __m512 va0 = _mm512_loadu_ps(a + i);
                const __m512 vb0 = _mm512_loadu_ps(b + i);
                const __m512 va1 = _mm512_loadu_ps(a + i + 16);
                const __m512 vb1 = _mm512_loadu_ps(b + i + 16);
                _mm512_storeu_ps(dst + i,      _mm512_add_ps(va0, vb0));
                _mm512_storeu_ps(dst + i + 16, _mm512_add_ps(va1, vb1));
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 va = _mm512_loadu_ps(a + i);
                const __m512 vb = _mm512_loadu_ps(b + i);
                _mm512_storeu_ps(dst + i, _mm512_add_ps(va, vb));
            }
        }
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

static inline void reduce2_out_fp32_avx512(const float * a, const float * b, float * out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        for (; i + 16 <= n; i += 16) {
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_loadu_ps(b + i);
            _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
        }
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

static inline void reduce3_fp32_avx512(const float * a, const float * b, const float * c, float * out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 va = _mm512_loadu_ps(a + i);
        const __m512 vb = _mm512_loadu_ps(b + i);
        const __m512 vc = _mm512_loadu_ps(c + i);
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_add_ps(va, vb), vc));
    }
    for (; i < n; ++i) {
        out[i] = (a[i] + b[i]) + c[i];
    }
}

static inline void reduce4_fp32_avx512(const float * a, const float * b, const float * c, const float * d, float * out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(c + i), _mm512_loadu_ps(d + i));
        _mm512_storeu_ps(out + i, _mm512_add_ps(s0, s1));
    }
    for (; i < n; ++i) {
        out[i] = (a[i] + b[i]) + (c[i] + d[i]);
    }
}

static inline float q8_0_load_scale(const uint8_t * blk) {
    uint16_t u;
    memcpy(&u, blk, sizeof(u));
    return f16_to_f32_scalar(u);
}

static inline void q8_0_store_scale(uint8_t * blk, float d) {
    const uint16_t u = f32_to_f16_scalar(d);
    memcpy(blk, &u, sizeof(u));
}

static void reduce2_q8_0_scalar(uint8_t * dst_a, const uint8_t * b, size_t n_blocks) {
    float buf[K3_Q8_BLOCK_ELEMS];
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        uint8_t * pa = dst_a + blk * K3_Q8_BLOCK_BYTES;
        const uint8_t * pb = b + blk * K3_Q8_BLOCK_BYTES;
        const float da = q8_0_load_scale(pa);
        const float db = q8_0_load_scale(pb);
        float amax = 0.0f;
        for (size_t j = 0; j < K3_Q8_BLOCK_ELEMS; ++j) {
            const float s = da * (float)(int8_t)pa[2 + j] + db * (float)(int8_t)pb[2 + j];
            buf[j] = s;
            const float av = fabsf(s);
            if (av > amax) {
                amax = av;
            }
        }
        const float d     = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q8_0_store_scale(pa, d);
        for (size_t j = 0; j < K3_Q8_BLOCK_ELEMS; ++j) {
            int qi = (int)std::lrintf(buf[j] * inv_d);
            qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
            pa[2 + j] = (uint8_t)(int8_t)qi;
        }
    }
}

static void reduce4_q8_0_scalar(
        const uint8_t * a0, const uint8_t * a1,
        const uint8_t * r0, const uint8_t * r1,
        uint8_t * out, size_t n_blocks) {
    float buf[K3_Q8_BLOCK_ELEMS];
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const size_t off = blk * K3_Q8_BLOCK_BYTES;
        const uint8_t * pa0 = a0 + off;
        const uint8_t * pa1 = a1 + off;
        const uint8_t * pr0 = r0 + off;
        const uint8_t * pr1 = r1 + off;
        uint8_t * po = out + off;
        const float da0 = q8_0_load_scale(pa0);
        const float da1 = q8_0_load_scale(pa1);
        const float dr0 = q8_0_load_scale(pr0);
        const float dr1 = q8_0_load_scale(pr1);
        float amax = 0.0f;
        for (size_t j = 0; j < K3_Q8_BLOCK_ELEMS; ++j) {
            const float s0 = da0 * (float)(int8_t)pa0[2 + j] + da1 * (float)(int8_t)pa1[2 + j];
            const float s1 = dr0 * (float)(int8_t)pr0[2 + j] + dr1 * (float)(int8_t)pr1[2 + j];
            const float s = s0 + s1;
            buf[j] = s;
            const float av = fabsf(s);
            if (av > amax) {
                amax = av;
            }
        }
        const float d     = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q8_0_store_scale(po, d);
        for (size_t j = 0; j < K3_Q8_BLOCK_ELEMS; ++j) {
            int qi = (int)std::lrintf(buf[j] * inv_d);
            qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
            po[2 + j] = (uint8_t)(int8_t)qi;
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw,avx2,f16c")))
static void reduce2_q8_0_avx512(uint8_t * dst_a, const uint8_t * b, size_t n_blocks) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i q_lo     = _mm512_set1_epi32(-127);
    const __m512i q_hi     = _mm512_set1_epi32(127);
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        uint8_t * pa = dst_a + blk * K3_Q8_BLOCK_BYTES;
        const uint8_t * pb = b + blk * K3_Q8_BLOCK_BYTES;
        uint16_t ua, ub;
        memcpy(&ua, pa, sizeof(ua));
        memcpy(&ub, pb, sizeof(ub));
        const __m512 da = _mm512_set1_ps(_cvtsh_ss(ua));
        const __m512 db = _mm512_set1_ps(_cvtsh_ss(ub));

        const __m256i qa = _mm256_loadu_si256((const __m256i *)(pa + 2));
        const __m256i qb = _mm256_loadu_si256((const __m256i *)(pb + 2));
        const __m512 fa0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qa)));
        const __m512 fa1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qa, 1)));
        const __m512 fb0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qb)));
        const __m512 fb1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qb, 1)));

        const __m512 s0 = _mm512_add_ps(_mm512_mul_ps(fa0, da), _mm512_mul_ps(fb0, db));
        const __m512 s1 = _mm512_add_ps(_mm512_mul_ps(fa1, da), _mm512_mul_ps(fb1, db));
        const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(s0), abs_mask));
        const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(s1), abs_mask));
        const float amax  = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        const float d     = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const __m512 vinv = _mm512_set1_ps(inv_d);

        const __m512i i0 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvt_roundps_epi32(_mm512_mul_ps(s0, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), q_lo),
            q_hi);
        const __m512i i1 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvt_roundps_epi32(_mm512_mul_ps(s1, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), q_lo),
            q_hi);
        const uint16_t hd = _cvtss_sh(d, 0);
        memcpy(pa, &hd, sizeof(hd));
        _mm_storeu_si128((__m128i *)(pa + 2),  _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i *)(pa + 18), _mm512_cvtsepi32_epi8(i1));
    }
}

__attribute__((target("avx512f,avx512bw,avx2,f16c")))
static void reduce4_q8_0_avx512(
        const uint8_t * a0, const uint8_t * a1,
        const uint8_t * r0, const uint8_t * r1,
        uint8_t * out, size_t n_blocks) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i q_lo     = _mm512_set1_epi32(-127);
    const __m512i q_hi     = _mm512_set1_epi32(127);
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const size_t off = blk * K3_Q8_BLOCK_BYTES;
        const uint8_t * pa0 = a0 + off;
        const uint8_t * pa1 = a1 + off;
        const uint8_t * pr0 = r0 + off;
        const uint8_t * pr1 = r1 + off;
        uint8_t * po = out + off;

        uint16_t ua0, ua1, ur0, ur1;
        memcpy(&ua0, pa0, sizeof(ua0));
        memcpy(&ua1, pa1, sizeof(ua1));
        memcpy(&ur0, pr0, sizeof(ur0));
        memcpy(&ur1, pr1, sizeof(ur1));
        const __m512 da0 = _mm512_set1_ps(_cvtsh_ss(ua0));
        const __m512 da1 = _mm512_set1_ps(_cvtsh_ss(ua1));
        const __m512 dr0 = _mm512_set1_ps(_cvtsh_ss(ur0));
        const __m512 dr1 = _mm512_set1_ps(_cvtsh_ss(ur1));

        const __m256i qa0 = _mm256_loadu_si256((const __m256i *)(pa0 + 2));
        const __m256i qa1 = _mm256_loadu_si256((const __m256i *)(pa1 + 2));
        const __m256i qr0 = _mm256_loadu_si256((const __m256i *)(pr0 + 2));
        const __m256i qr1 = _mm256_loadu_si256((const __m256i *)(pr1 + 2));

        const __m512 p0_lo = _mm512_add_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qa0))), da0),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qa1))), da1));
        const __m512 p0_hi = _mm512_add_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qa0, 1))), da0),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qa1, 1))), da1));
        const __m512 p1_lo = _mm512_add_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qr0))), dr0),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qr1))), dr1));
        const __m512 p1_hi = _mm512_add_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qr0, 1))), dr0),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qr1, 1))), dr1));

        const __m512 s0 = _mm512_add_ps(p0_lo, p1_lo);
        const __m512 s1 = _mm512_add_ps(p0_hi, p1_hi);
        const __m512 m0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(s0), abs_mask));
        const __m512 m1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(s1), abs_mask));
        const float amax  = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        const float d     = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const __m512 vinv = _mm512_set1_ps(inv_d);

        const __m512i i0 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvt_roundps_epi32(_mm512_mul_ps(s0, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), q_lo),
            q_hi);
        const __m512i i1 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvt_roundps_epi32(_mm512_mul_ps(s1, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), q_lo),
            q_hi);
        const uint16_t hd = _cvtss_sh(d, 0);
        memcpy(po, &hd, sizeof(hd));
        _mm_storeu_si128((__m128i *)(po + 2),  _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i *)(po + 18), _mm512_cvtsepi32_epi8(i1));
    }
}
#endif

static inline void reduce2_q8_0(uint8_t * dst_a, const uint8_t * b, size_t n_blocks) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        reduce2_q8_0_avx512(dst_a, b, n_blocks);
        return;
    }
#endif
    reduce2_q8_0_scalar(dst_a, b, n_blocks);
}

static inline void reduce4_q8_0(
        const uint8_t * a0, const uint8_t * a1,
        const uint8_t * r0, const uint8_t * r1,
        uint8_t * out, size_t n_blocks) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (k3_has_avx512bw()) {
        reduce4_q8_0_avx512(a0, a1, r0, r1, out, n_blocks);
        return;
    }
#endif
    reduce4_q8_0_scalar(a0, a1, r0, r1, out, n_blocks);
}

// ---------- ibverbs helpers ----------

static void destroy_hca(k3_hca & h) {
    if (h.qp)       { ibv_destroy_qp(h.qp);       h.qp = nullptr; }
    if (h.mr_slots) { ibv_dereg_mr(h.mr_slots);   h.mr_slots = nullptr; }
    if (h.mr_rx_s)  { ibv_dereg_mr(h.mr_rx_s);    h.mr_rx_s = nullptr; }
    if (h.mr_tx_l)  { ibv_dereg_mr(h.mr_tx_l);    h.mr_tx_l = nullptr; }
    if (h.mr_rx_l)  { ibv_dereg_mr(h.mr_rx_l);    h.mr_rx_l = nullptr; }
    if (h.mr_sum_l) { ibv_dereg_mr(h.mr_sum_l);   h.mr_sum_l = nullptr; }
    if (h.scq)      { ibv_destroy_cq(h.scq);      h.scq = nullptr; }
    if (h.rcq)      { ibv_destroy_cq(h.rcq);      h.rcq = nullptr; }
    if (h.pd)       { ibv_dealloc_pd(h.pd);       h.pd = nullptr; }
    if (h.ctx)      { ibv_close_device(h.ctx);    h.ctx = nullptr; }
}

static bool post_recvs(k3_hca & h, int cnt) {
    for (int i = 0; i < cnt; ++i) {
        ibv_recv_wr wr{};
        wr.wr_id = (uint64_t)i;
        ibv_recv_wr * bad = nullptr;
        if (ibv_post_recv(h.qp, &wr, &bad) != 0) {
            fprintf(stderr, "[k3] ibv_post_recv(%s) failed: %s\n", h.name, strerror(errno));
            return false;
        }
        h.rx_posted++;
    }
    return true;
}

static bool init_hca(k3_hca & h, ibv_device ** list, int n_dev, const char * dev_name, int peer_rank,
                     void * slots, size_t slots_sz,
                     void * rx_s, size_t rx_s_sz,
                     void * tx_l, size_t tx_l_sz,
                     void * rx_l, size_t rx_l_sz,
                     void * sum_l, size_t sum_l_sz) {
    h.name = dev_name;
    h.peer_rank = peer_rank;
    ibv_device * dev = nullptr;
    for (int i = 0; i < n_dev; ++i) {
        if (strcmp(ibv_get_device_name(list[i]), dev_name) == 0) {
            dev = list[i];
            break;
        }
    }
    if (!dev) {
        fprintf(stderr, "[k3] HCA device '%s' not found\n", dev_name);
        return false;
    }
    h.ctx = ibv_open_device(dev);
    if (!h.ctx) {
        fprintf(stderr, "[k3] ibv_open_device(%s) failed\n", dev_name);
        return false;
    }
    h.pd = ibv_alloc_pd(h.ctx);
    h.scq = ibv_create_cq(h.ctx, 512, nullptr, nullptr, 0);
    h.rcq = ibv_create_cq(h.ctx, 512, nullptr, nullptr, 0);
    if (!h.pd || !h.scq || !h.rcq) {
        fprintf(stderr, "[k3] ibv_alloc_pd/create_cq(%s) failed\n", dev_name);
        destroy_hca(h);
        return false;
    }
    const int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    h.mr_slots = ibv_reg_mr(h.pd, slots, slots_sz, acc);
    h.mr_rx_s  = ibv_reg_mr(h.pd, rx_s,  rx_s_sz,  acc);
    h.mr_tx_l  = ibv_reg_mr(h.pd, tx_l,  tx_l_sz,  acc);
    h.mr_rx_l  = ibv_reg_mr(h.pd, rx_l,  rx_l_sz,  acc);
    h.mr_sum_l = ibv_reg_mr(h.pd, sum_l, sum_l_sz, acc);
    if (!h.mr_slots || !h.mr_rx_s || !h.mr_tx_l || !h.mr_rx_l || !h.mr_sum_l) {
        fprintf(stderr, "[k3] ibv_reg_mr(%s) failed\n", dev_name);
        destroy_hca(h);
        return false;
    }
    ibv_qp_init_attr init{};
    init.send_cq = h.scq;
    init.recv_cq = h.rcq;
    init.qp_type = IBV_QPT_RC;
    init.cap.max_send_wr = 256;
    init.cap.max_recv_wr = 256;
    init.cap.max_send_sge = 1;
    init.cap.max_recv_sge = 1;
    init.cap.max_inline_data = 96;
    h.qp = ibv_create_qp(h.pd, &init);
    if (!h.qp) {
        fprintf(stderr, "[k3] ibv_create_qp(%s) failed\n", dev_name);
        destroy_hca(h);
        return false;
    }
    h.max_inline = init.cap.max_inline_data;

    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.pkey_index = 0;
    attr.qp_access_flags = acc;
    if (ibv_modify_qp(h.qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        fprintf(stderr, "[k3] ibv_modify_qp INIT(%s) failed: %s\n", dev_name, strerror(errno));
        destroy_hca(h);
        return false;
    }
    if (ibv_query_gid(h.ctx, 1, h.gid_idx, &h.local.gid) != 0) {
        fprintf(stderr, "[k3] ibv_query_gid(%s, idx=%d) failed\n", dev_name, h.gid_idx);
        destroy_hca(h);
        return false;
    }
    h.local.qpn    = h.qp->qp_num;
    h.local.psn    = 3000u + 17u * (uint32_t)peer_rank;
    h.local.rkey_s = h.mr_rx_s->rkey;
    h.local.addr_s = (uint64_t)rx_s;
    h.local.rkey_l = h.mr_rx_l->rkey;
    h.local.addr_l = (uint64_t)rx_l;
    return true;
}

static bool connect_hca(k3_hca & h) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = IBV_MTU_4096;
    a.dest_qp_num = h.remote.qpn;
    a.rq_psn = h.remote.psn;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    a.ah_attr.port_num = 1;
    a.ah_attr.grh.dgid = h.remote.gid;
    a.ah_attr.grh.sgid_index = h.gid_idx;
    a.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(h.qp, &a,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        fprintf(stderr, "[k3] ibv_modify_qp RTR(%s) failed: %s\n", h.name, strerror(errno));
        return false;
    }
    if (!post_recvs(h, 192)) {
        return false;
    }
    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTS;
    a.sq_psn = h.local.psn;
    a.timeout = 14;
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.max_rd_atomic = 1;
    if (ibv_modify_qp(h.qp, &a,
            IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
            IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        fprintf(stderr, "[k3] ibv_modify_qp RTS(%s) failed: %s\n", h.name, strerror(errno));
        return false;
    }
    return true;
}

static inline bool drain_scq(k3_hca & h, bool wait_free) {
    ibv_wc wc[16];
    const double t0 = now_us();
    do {
        const int n = ibv_poll_cq(h.scq, 16, wc);
        if (n < 0) {
            fprintf(stderr, "[k3] ibv_poll_cq(scq %s) failed\n", h.name);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[k3] SCQ error on %s: status=%d (%s) imm=%u\n",
                        h.name, (int)wc[i].status, ibv_wc_status_str(wc[i].status),
                        (uint32_t)(wc[i].wr_id & 0xFFFFFFFFu));
                return false;
            }
            h.tx_inflight--;
            const uint32_t d = (uint32_t)(wc[i].wr_id >> 32);
            if ((int32_t)(d - h.tx_done) > 0) {
                h.tx_done = d;
            }
        }
        if (wait_free && (int32_t)(h.tx_posted - h.tx_done) >= 128 && now_us() - t0 > K3_RX_TIMEOUT_US) {
            fprintf(stderr, "[k3] SCQ TIMEOUT on %s\n", h.name);
            return false;
        }
    } while (wait_free && (int32_t)(h.tx_posted - h.tx_done) >= 128);
    return true;
}

static inline bool post_wimm(k3_hca & h, void * la, uint32_t lk, uint64_t ra, uint32_t rk, uint32_t bytes, uint32_t imm, bool force_sig) {
    if ((int32_t)(h.tx_posted - h.tx_done) >= 128) {
        if (!drain_scq(h, true)) {
            return false;
        }
    } else if (h.tx_inflight >= 8) {
        if (!drain_scq(h, false)) {
            return false;
        }
    }
    h.tx_posted++;
    h.tx_since_sig++;
    const bool sig = force_sig || h.tx_since_sig >= 16;
    ibv_sge sge{ (uint64_t)la, bytes, lk };
    ibv_send_wr wr{};
    wr.wr_id = ((uint64_t)h.tx_posted << 32) | imm;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data = imm;
    wr.wr.rdma.remote_addr = ra;
    wr.wr.rdma.rkey = rk;
    if (sig) {
        wr.send_flags = IBV_SEND_SIGNALED;
        h.tx_inflight++;
        h.tx_since_sig = 0;
    }
    if (bytes <= h.max_inline) {
        wr.send_flags |= IBV_SEND_INLINE;
    }
    ibv_send_wr * bad = nullptr;
    if (ibv_post_send(h.qp, &wr, &bad) != 0) {
        fprintf(stderr, "[k3] ibv_post_send(%s) failed: %s\n", h.name, strerror(errno));
        return false;
    }
    return true;
}

static inline bool post_wimm_small(k3_hca & h, void * la, uint32_t lk, uint64_t ra, uint32_t rk, uint32_t bytes, uint32_t imm) {
    if ((int32_t)(h.tx_posted - h.tx_done) >= 120) {
        if (!drain_scq(h, true)) {
            return false;
        }
    }
    h.tx_posted++;
    h.tx_since_sig++;
    const bool sig = (h.tx_since_sig >= 16);
    ibv_sge sge{ (uint64_t)la, bytes, lk };
    ibv_send_wr wr{};
    wr.wr_id = ((uint64_t)h.tx_posted << 32) | imm;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data = imm;
    wr.wr.rdma.remote_addr = ra;
    wr.wr.rdma.rkey = rk;
    if (sig) {
        wr.send_flags = IBV_SEND_SIGNALED;
        h.tx_inflight++;
        h.tx_since_sig = 0;
    }
    if (bytes <= h.max_inline) {
        wr.send_flags |= IBV_SEND_INLINE;
    }
    ibv_send_wr * bad = nullptr;
    if (ibv_post_send(h.qp, &wr, &bad) != 0) {
        fprintf(stderr, "[k3] ibv_post_send(%s) failed: %s\n", h.name, strerror(errno));
        return false;
    }
    return true;
}

static inline bool consume_pending_imm(k3_hca & h, uint32_t target) {
    if (h.pending_cnt == 0) {
        return false;
    }
    for (int i = 0; i < h.pending_cnt; ++i) {
        const int idx = (h.pending_head + i) & (K3_PENDING_IMM_CAP - 1);
        if (h.pending_imm[idx] == target) {
            if (i == 0) {
                h.pending_head = (h.pending_head + 1) & (K3_PENDING_IMM_CAP - 1);
            } else {
                const int tail_last = (h.pending_tail - 1 + K3_PENDING_IMM_CAP) & (K3_PENDING_IMM_CAP - 1);
                h.pending_imm[idx] = h.pending_imm[tail_last];
                h.pending_tail = tail_last;
            }
            h.pending_cnt--;
            return true;
        }
    }
    return false;
}

static inline bool wait_both_rx_pref(k3_hca & h0, k3_hca & h1, uint32_t imm, const uint8_t * pref_buf, size_t pref_bytes) {
    bool g0 = consume_pending_imm(h0, imm);
    bool g1 = consume_pending_imm(h1, imm);
    ibv_wc wc{};
    size_t po = 0;
    const double t0 = now_us();
    while (!g0 || !g1) {
        if (po < pref_bytes) {
            _mm_prefetch((const char *)(pref_buf + po), _MM_HINT_T0);
            po += 64;
        }
        if (!g0) {
            const int n = ibv_poll_cq(h0.rcq, 1, &wc);
            if (n < 0) {
                fprintf(stderr, "[k3] ibv_poll_cq(rcq %s) failed\n", h0.name);
                return false;
            }
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[k3] RCQ error on %s: status=%d (%s)\n",
                            h0.name, (int)wc.status, ibv_wc_status_str(wc.status));
                    return false;
                }
                if (--h0.rx_posted < 96) {
                    if (!post_recvs(h0, 96)) {
                        return false;
                    }
                }
                if (wc.imm_data == imm) {
                    g0 = true;
                } else {
                    if (h0.pending_cnt >= K3_PENDING_IMM_CAP) {
                        fprintf(stderr, "[k3] pending_imm overflow on %s (got %u want %u)\n", h0.name, wc.imm_data, imm);
                        return false;
                    }
                    h0.pending_imm[h0.pending_tail] = wc.imm_data;
                    h0.pending_tail = (h0.pending_tail + 1) & (K3_PENDING_IMM_CAP - 1);
                    h0.pending_cnt++;
                }
            }
        }
        if (!g1) {
            const int n = ibv_poll_cq(h1.rcq, 1, &wc);
            if (n < 0) {
                fprintf(stderr, "[k3] ibv_poll_cq(rcq %s) failed\n", h1.name);
                return false;
            }
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[k3] RCQ error on %s: status=%d (%s)\n",
                            h1.name, (int)wc.status, ibv_wc_status_str(wc.status));
                    return false;
                }
                if (--h1.rx_posted < 96) {
                    if (!post_recvs(h1, 96)) {
                        return false;
                    }
                }
                if (wc.imm_data == imm) {
                    g1 = true;
                } else {
                    if (h1.pending_cnt >= K3_PENDING_IMM_CAP) {
                        fprintf(stderr, "[k3] pending_imm overflow on %s (got %u want %u)\n", h1.name, wc.imm_data, imm);
                        return false;
                    }
                    h1.pending_imm[h1.pending_tail] = wc.imm_data;
                    h1.pending_tail = (h1.pending_tail + 1) & (K3_PENDING_IMM_CAP - 1);
                    h1.pending_cnt++;
                }
            }
        }
        if (now_us() - t0 > K3_RX_TIMEOUT_US) {
            fprintf(stderr, "[k3] RX TIMEOUT imm=0x%08x (g0=%d g1=%d)\n", imm, (int)g0, (int)g1);
            return false;
        }
    }
    return true;
}

// Small-AR hot-path wait: prefetches rx0/rx1 while spinning, reduces in canonical rank order
// ((rank0 + rank1) + rank2) in FP32 so r0 == r1 == r2 is bit-identical regardless of arrival order
// or FP16_WIRE rounding. Overlaps FP16->FP32 staging and/or (rank0 + rank1) across all 3 ranks.
// Defers post_recvs on matching completions until after cf is released.
static inline bool wait_both_rx_and_reduce_small(
        k3_hca & h0, k3_hca & h1, int self_rank, uint32_t imm,
        const uint8_t * tx, const uint8_t * rx0, const uint8_t * rx1,
        uint8_t * sum, uint32_t ne, uint32_t f16, size_t wb, bool direct_reduce, bool r3_nt,
        double * t_rx_done_out = nullptr) {
    bool g0 = consume_pending_imm(h0, imm);
    bool g1 = consume_pending_imm(h1, imm);

    const uint8_t * p[3] = { nullptr, nullptr, nullptr };
    p[self_rank]    = tx;
    p[h0.peer_rank] = rx0;
    p[h1.peer_rank] = rx1;

    // Single 256 KB staging buffer for direct_reduce (rank0 + rank1 overlap only);
    // stage_f32_b10 is never touched when direct_reduce is enabled (avoids 512 KB / 768 KB total L1/L2 thrash).
    alignas(64) static thread_local float stage_f32_0[K3_SMALL_SLOT_MAX_BYTES / 2];
    alignas(64) static thread_local float stage_f32_b10[2][K3_SMALL_SLOT_MAX_BYTES / 2];
    auto stage_ptr = [&](int r) -> float * {
        return r == 0 ? stage_f32_0 : stage_f32_b10[r - 1];
    };
    const bool can_stage_f32 = (!f16) || ((size_t)ne <= K3_SMALL_SLOT_MAX_BYTES / 2);
    bool staged[3] = { false, false, false };
    bool reduced_01 = false;

    auto reduce_01 = [&]() {
        if (!can_stage_f32) {
            return;
        }
        if (f16) {
            if (staged[0]) {
                reduce2_fp32_add_fp16_to_fp32_avx512(stage_f32_0, (const uint16_t *)p[1], stage_f32_0, (size_t)ne);
            } else if (staged[1]) {
                reduce2_fp16_add_fp32_to_fp32_avx512((const uint16_t *)p[0], stage_ptr(1), stage_f32_0, (size_t)ne);
            } else {
                reduce2_out_fp16_to_fp32_avx512((const uint16_t *)p[0], (const uint16_t *)p[1], stage_f32_0, (size_t)ne);
            }
        } else {
            reduce2_out_fp32_avx512((const float *)p[0], (const float *)p[1], (float *)sum, (size_t)ne);
        }
        reduced_01 = true;
    };
    auto on_first_peer = [&](int first_rank) {
        if (!can_stage_f32) {
            return;
        }
        if (first_rank != 2 && self_rank != 2) {
            reduce_01();
        } else if (!direct_reduce && f16) {
            if (!staged[first_rank]) {
                cvt_fp16_to_fp32_avx512((const uint16_t *)p[first_rank], stage_ptr(first_rank), (size_t)ne);
                staged[first_rank] = true;
            }
            if (!staged[self_rank]) {
                cvt_fp16_to_fp32_avx512((const uint16_t *)p[self_rank], stage_ptr(self_rank), (size_t)ne);
                staged[self_rank] = true;
            }
        }
    };
    auto finish_all = [&]() {
        if (reduced_01) {
            if (f16) {
                reduce2_fp32_add_fp16_to_fp16_avx512(stage_f32_0, (const uint16_t *)p[2], (uint16_t *)sum, (size_t)ne);
            } else {
                reduce2_fp32_avx512((float *)sum, (const float *)p[2], (size_t)ne);
            }
        } else if (f16) {
            if (staged[0] && staged[2]) {
                reduce3_f32_f16_f32_to_f16_avx512(stage_f32_0, (const uint16_t *)p[1], stage_ptr(2), (uint16_t *)sum, (size_t)ne);
            } else if (staged[1] && staged[2]) {
                reduce3_f16_f32_f32_to_f16_avx512((const uint16_t *)p[0], stage_ptr(1), stage_ptr(2), (uint16_t *)sum, (size_t)ne);
            } else {
                reduce3_fp16_avx512((const uint16_t *)p[0], (const uint16_t *)p[1], (const uint16_t *)p[2], (uint16_t *)sum, (size_t)ne, r3_nt);
            }
        } else {
            reduce3_fp32_avx512((const float *)p[0], (const float *)p[1], (const float *)p[2], (float *)sum, (size_t)ne);
        }
    };

    if (g0 && g1) {
        if (t_rx_done_out != nullptr) {
            *t_rx_done_out = now_us();
        }
        finish_all();
        return true;
    }
    if (g0) {
        on_first_peer(h0.peer_rank);
    } else if (g1) {
        on_first_peer(h1.peer_rank);
    } else if (!direct_reduce && f16 && can_stage_f32) {
        // Legacy B10: pre-convert local tx while both RDMA writes are in flight.
        cvt_fp16_to_fp32_avx512((const uint16_t *)p[self_rank], stage_ptr(self_rank), (size_t)ne);
        staged[self_rank] = true;
    }

    const size_t pref_wb = std::min<size_t>(wb, K3_SMALL_SLOT_MAX_BYTES);
    ibv_wc wc{};
    size_t po = 0;
    uint32_t spin_iters = 0;
    const double t0 = now_us();
    while (!g0 || !g1) {
        if (po < pref_wb) {
            if (!g0) {
                _mm_prefetch((const char *)(rx0 + po), _MM_HINT_T0);
            }
            if (!g1) {
                _mm_prefetch((const char *)(rx1 + po), _MM_HINT_T0);
            }
            po += 64;
        }
        if (!g0) {
            const int n = ibv_poll_cq(h0.rcq, 1, &wc);
            if (n < 0) {
                fprintf(stderr, "[k3] ibv_poll_cq(rcq %s) failed\n", h0.name);
                return false;
            }
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[k3] RCQ error on %s: status=%d (%s)\n",
                            h0.name, (int)wc.status, ibv_wc_status_str(wc.status));
                    return false;
                }
                h0.rx_posted--;
                if (wc.imm_data == imm) {
                    g0 = true;
                    if (g1) {
                        if (t_rx_done_out != nullptr) {
                            *t_rx_done_out = now_us();
                        }
                        finish_all();
                        return true;
                    }
                    on_first_peer(h0.peer_rank);
                } else {
                    if (h0.rx_posted < 96 && !post_recvs(h0, 96)) {
                        return false;
                    }
                    if (h0.pending_cnt >= K3_PENDING_IMM_CAP) {
                        fprintf(stderr, "[k3] pending_imm overflow on %s (got %u want %u)\n", h0.name, wc.imm_data, imm);
                        return false;
                    }
                    h0.pending_imm[h0.pending_tail] = wc.imm_data;
                    h0.pending_tail = (h0.pending_tail + 1) & (K3_PENDING_IMM_CAP - 1);
                    h0.pending_cnt++;
                }
            }
        }
        if (!g1) {
            const int n = ibv_poll_cq(h1.rcq, 1, &wc);
            if (n < 0) {
                fprintf(stderr, "[k3] ibv_poll_cq(rcq %s) failed\n", h1.name);
                return false;
            }
            if (n == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[k3] RCQ error on %s: status=%d (%s)\n",
                            h1.name, (int)wc.status, ibv_wc_status_str(wc.status));
                    return false;
                }
                h1.rx_posted--;
                if (wc.imm_data == imm) {
                    g1 = true;
                    if (g0) {
                        if (t_rx_done_out != nullptr) {
                            *t_rx_done_out = now_us();
                        }
                        finish_all();
                        return true;
                    }
                    on_first_peer(h1.peer_rank);
                } else {
                    if (h1.rx_posted < 96 && !post_recvs(h1, 96)) {
                        return false;
                    }
                    if (h1.pending_cnt >= K3_PENDING_IMM_CAP) {
                        fprintf(stderr, "[k3] pending_imm overflow on %s (got %u want %u)\n", h1.name, wc.imm_data, imm);
                        return false;
                    }
                    h1.pending_imm[h1.pending_tail] = wc.imm_data;
                    h1.pending_tail = (h1.pending_tail + 1) & (K3_PENDING_IMM_CAP - 1);
                    h1.pending_cnt++;
                }
            }
        }
        if ((++spin_iters & 63u) == 0u && now_us() - t0 > K3_RX_TIMEOUT_US) {
            fprintf(stderr, "[k3] RX TIMEOUT imm=0x%08x (g0=%d g1=%d)\n", imm, (int)g0, (int)g1);
            return false;
        }
    }
    return true;
}

static bool tcp_barrier_pair(int fd0, int fd1, uint32_t tag) {
    uint32_t r0 = 0, r1 = 0;
    if (write_all(fd0, &tag, 4) != 0 || write_all(fd1, &tag, 4) != 0) {
        return false;
    }
    if (read_all(fd0, &r0, 4) != 0 || read_all(fd1, &r1, 4) != 0) {
        return false;
    }
    return r0 == tag && r1 == tag;
}

static int find_peer_idx(const int peers[2], int target_rank) {
    if (peers[0] == target_rank) return 0;
    if (peers[1] == target_rank) return 1;
    return -1;
}

} // namespace

struct ggml_cuda_k3_ctx {
    k3_env_cfg cfg;
    int dev0 = 0;
    int dev1 = 1;
    int peers[2]{ -1, -1 };

    // Dedicated CUDA non-blocking streams & events for large-path zero-SM DMA
    cudaStream_t comm0 = nullptr;
    cudaStream_t comm1 = nullptr;
    cudaStream_t h2d0  = nullptr;
    cudaStream_t h2d1  = nullptr;
    cudaEvent_t  ev_c0 = nullptr;
    cudaEvent_t  ev_c1 = nullptr;
    cudaEvent_t  ev_h2d0 = nullptr;
    cudaEvent_t  ev_h2d1 = nullptr;
    cudaEvent_t  ev0[K3_MAX_SUB * 2]{};
    cudaEvent_t  ev1[K3_MAX_SUB * 2]{};
    cudaEvent_t  evs0_sub[K3_MAX_SUB]{};
    cudaEvent_t  evs1_sub[K3_MAX_SUB]{};
    cudaEvent_t  evs0 = nullptr;
    cudaEvent_t  evs1 = nullptr;

    // Host-mapped small ring (8 slots) + RDMA recv rings
    k3_small_slot * h_slots     = nullptr;
    void *          d_slots0    = nullptr;
    void *          d_slots1    = nullptr;
    k3_small_slot * h_d2_slots  = nullptr; // NUMA 1 mapped TX/flag ring (dual_numa=1)
    void *          d_d2_slots0 = nullptr;
    void *          d_d2_slots1 = nullptr;
    k3_r2_meta *    h_r2_meta   = nullptr; // NUMA 0 r2->spin metadata (dual_numa=1)
    uint8_t *       h_rx_s[2]{ nullptr, nullptr };

    // Host-mapped large DMA / RDMA buffers
    uint8_t * h_tx0_l = nullptr;
    uint8_t * h_tx1_l = nullptr;
    uint8_t * h_sum_l = nullptr;
    uint8_t * h_rx_l[2]{ nullptr, nullptr };

    // Optional lazy GPU scratch for F32->F16 conversion on large path
    void * d0_f16_tmp = nullptr;
    void * d1_f16_tmp = nullptr;
    size_t f16_tmp_bytes = 0;

    // Device-side sequence counters and local peer-ready / done flags
    uint32_t * d0_seq            = nullptr; // GPU0 VRAM
    uint32_t * d0_bd             = nullptr; // GPU0 VRAM (2 uint32 counters)
    uint32_t * d0_arr_cnt        = nullptr; // GPU0 VRAM (2 uint32 direct2_mblk arrival counters; slot 0 = tx, slot 1 reserved)
    uint32_t * d0_peer_ready_dev = nullptr; // GPU0 VRAM (written by GPU1 over P2P, polled locally by GPU0)
    uint8_t *  d0_p2p_buf        = nullptr; // GPU0 VRAM (K3_SMALL_SLOTS * K3_SMALL_SLOT_MAX_BYTES, p2p_push mode)
    uint32_t * d0_p2p_ready      = nullptr; // GPU0 VRAM (K3_SMALL_SLOTS uint32 seq flags, p2p_push mode)
    uint32_t * d1_seq            = nullptr; // GPU1 VRAM
    uint32_t * d1_arr_cnt        = nullptr; // GPU1 VRAM (2 uint32 direct2_mblk arrival counters; slot 0 = tx, slot 1 reserved)
    uint32_t * d1_done_dev       = nullptr; // GPU1 VRAM (written by GPU0 over P2P, polled locally by GPU1)

    // RDMA HCAs (owned solely by spin_thread after init)
    k3_hca hca[2];

    // Dedicated TCP_NODELAY control mesh (separate port: base_port + 10)
    int        ctrl_fd[2]{ -1, -1 };
    uint32_t   ctrl_tag = 1;
    std::mutex ctrl_mu;

    // Dedicated RoCEv2 control/topk RDMA QPs (separate from spin_thread's hca[k].qp/cq)
    bool            ctrl_rdma_ok = false;
    ibv_comp_channel * ctrl_rch[2]{ nullptr, nullptr };
    ibv_cq *        ctrl_scq[2]{ nullptr, nullptr };
    ibv_cq *        ctrl_rcq[2]{ nullptr, nullptr };
    ibv_qp *        ctrl_qp[2]{ nullptr, nullptr };
    ibv_mr *        ctrl_mr_tx[2]{ nullptr, nullptr };
    ibv_mr *        ctrl_mr_rx[2]{ nullptr, nullptr };
    uint8_t *       ctrl_tx_buf = nullptr;
    uint8_t *       ctrl_rx_buf[2]{ nullptr, nullptr };
    k3_ctrl_qp_info ctrl_local[2]{};
    k3_ctrl_qp_info ctrl_remote[2]{};
    uint32_t        ctrl_max_inline[2]{ 0, 0 };
    uint32_t        ctrl_tx_posted[2]{ 0, 0 };
    uint32_t        ctrl_tx_done[2]{ 0, 0 };
    uint32_t        ctrl_tx_inflight[2]{ 0, 0 };
    uint32_t        ctrl_tx_since_sig[2]{ 0, 0 };
    int             ctrl_rx_posted[2]{ 0, 0 };
    uint32_t        ctrl_bcast_seq = 0;
    uint32_t        ctrl_topk_seq  = 0;

    // Host <-> spin_thread coordination (single producer host, single consumer spin_thread)
    std::atomic<bool>       stop{ false };
    std::atomic<bool>       failed{ false };
    std::atomic<bool>       spin_want_active{ true };
    std::atomic<bool>       spin_parked{ false };
    std::atomic<bool>       r2_parked{ false };
    std::mutex              spin_mu;
    std::condition_variable spin_cv;
    std::atomic<uint32_t>   large_req_seq{ 0 };
    std::atomic<uint32_t>   large_done_seq{ 0 };
    k3_large_desc           large_desc{};
    std::atomic<uint32_t>   host_small_seq{ 0 };
    uint32_t                host_large_seq = 0;
    bool                    large_active   = false;
    std::thread             spin_thread;
    std::thread             r2_thread;
};

static inline void k3_wake_threads(ggml_cuda_k3_ctx * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->spin_want_active.load(std::memory_order_relaxed) &&
        !ctx->spin_parked.load(std::memory_order_acquire) &&
        !ctx->r2_parked.load(std::memory_order_acquire)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(ctx->spin_mu);
        ctx->spin_want_active.store(true, std::memory_order_release);
    }
    ctx->spin_cv.notify_all();
}

static std::mutex          g_k3_singleton_mu;
static ggml_cuda_k3_ctx *  g_k3_singleton = nullptr;

static void restore_device(int prev_dev) {
    if (prev_dev >= 0) {
        cudaSetDevice(prev_dev);
    }
}

static bool ensure_f16_tmp(ggml_cuda_k3_ctx * ctx, size_t need_bytes) {
    if (ctx->f16_tmp_bytes >= need_bytes) {
        return true;
    }
    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (ctx->d0_f16_tmp) {
        cudaSetDevice(ctx->dev0);
        cudaFree(ctx->d0_f16_tmp);
        ctx->d0_f16_tmp = nullptr;
    }
    if (ctx->d1_f16_tmp) {
        cudaSetDevice(ctx->dev1);
        cudaFree(ctx->d1_f16_tmp);
        ctx->d1_f16_tmp = nullptr;
    }
    ctx->f16_tmp_bytes = 0;

    cudaSetDevice(ctx->dev0);
    if (cudaMalloc(&ctx->d0_f16_tmp, need_bytes) != cudaSuccess) {
        restore_device(prev_dev);
        return false;
    }
    cudaSetDevice(ctx->dev1);
    if (cudaMalloc(&ctx->d1_f16_tmp, need_bytes) != cudaSuccess) {
        cudaSetDevice(ctx->dev0);
        cudaFree(ctx->d0_f16_tmp);
        ctx->d0_f16_tmp = nullptr;
        restore_device(prev_dev);
        return false;
    }
    ctx->f16_tmp_bytes = need_bytes;
    restore_device(prev_dev);
    return true;
}

static bool k3_stats_enabled() {
    static const bool enabled = getenv("GGML_CUDA_K3_STATS") != nullptr && atoi(getenv("GGML_CUDA_K3_STATS")) != 0;
    return enabled;
}

static bool run_large_on_cpu(ggml_cuda_k3_ctx * ctx) {
    const bool do_stats = k3_stats_enabled() && ctx->cfg.rank == 0;
    const double t_large_0 = do_stats ? now_us() : 0.0;
    double t_first_rs = 0.0;
    const k3_large_desc & d = ctx->large_desc;
    const size_t ro = (size_t)(d.req_seq & 1u) * (2ULL * K3_LARGE_CHUNK_MAX);
    const uint32_t imm_base_rs = 0x40000000u | ((d.req_seq & 0xFFFFu) << 8);
    const uint32_t imm_base_ag = 0x80000000u | ((d.req_seq & 0xFFFFu) << 8);
    const int rank = ctx->cfg.rank;
    const size_t ub = d.unit_bytes;

    int cur_dev = ctx->dev0;
    auto set_dev = [&](int dev) -> bool {
        if (cur_dev == dev) {
            return true;
        }
        if (cudaSetDevice(dev) != cudaSuccess) {
            return false;
        }
        cur_dev = dev;
        return true;
    };

    auto chunk_len_units = [&](int r) -> size_t {
        const size_t s = std::min((size_t)r * d.chunk_units, d.n_units);
        const size_t e = std::min((size_t)(r + 1) * d.chunk_units, d.n_units);
        return e - s;
    };
    const size_t self_chunk_len = chunk_len_units(rank);
    const size_t pr_len_u[2] = {
        chunk_len_units(ctx->hca[0].peer_rank),
        chunk_len_units(ctx->hca[1].peer_rank),
    };

    bool peer_need[2][K3_MAX_SUB]{};
    bool self_need[K3_MAX_SUB]{};
    bool peer_d2h0_done[2][K3_MAX_SUB]{};
    bool peer_d2h1_done[2][K3_MAX_SUB]{};
    bool rs_sent[2][K3_MAX_SUB]{};
    bool rs_rx[2][K3_MAX_SUB]{};
    bool self_d2h0_done[K3_MAX_SUB]{};
    bool self_d2h1_done[K3_MAX_SUB]{};
    bool ag_sent[K3_MAX_SUB]{};
    bool ag_rx[2][K3_MAX_SUB]{};
    bool peer_h2d_done[2][K3_MAX_SUB]{};

    int rs_tx_rem = 0;
    int ag_tx_rem = 0;
    int peer_h2d_rem = 0;
    int rs_rx_rem[2] = { 0, 0 };
    int ag_rx_rem[2] = { 0, 0 };

    for (size_t si = 0; si < d.n_sub; ++si) {
        const size_t sub_off_u = si * d.sub_units;
        if (sub_off_u < self_chunk_len) {
            self_need[si] = true;
            ag_tx_rem++;
            rs_rx_rem[0]++;
            rs_rx_rem[1]++;
        }
        for (int k = 0; k < 2; ++k) {
            if (sub_off_u < pr_len_u[k]) {
                peer_need[k][si] = true;
                rs_tx_rem++;
                peer_h2d_rem++;
                ag_rx_rem[k]++;
            }
        }
    }

    auto classify_imm = [&](int k, uint32_t imm) -> int {
        const uint32_t tag = imm & 0xFFFFFF00u;
        const uint32_t si  = imm & 0xFFu;
        if (tag == imm_base_rs) {
            if (si >= d.n_sub || !self_need[si] || rs_rx[k][si]) {
                fprintf(stderr, "[k3] unexpected RS imm=0x%08x on %s (n_sub=%zu req=%u)\n",
                        imm, ctx->hca[k].name, d.n_sub, d.req_seq);
                return -1;
            }
            rs_rx[k][si] = true;
            rs_rx_rem[k]--;
            return 1;
        }
        if (tag == imm_base_ag) {
            if (si >= d.n_sub || !peer_need[k][si] || ag_rx[k][si]) {
                fprintf(stderr, "[k3] unexpected AG imm=0x%08x on %s (n_sub=%zu req=%u)\n",
                        imm, ctx->hca[k].name, d.n_sub, d.req_seq);
                return -1;
            }
            ag_rx[k][si] = true;
            ag_rx_rem[k]--;
            return 1;
        }
        return 0;
    };

    // Absorb any RS/AG completions for req_seq that arrived early into pending_imm.
    for (int k = 0; k < 2; ++k) {
        k3_hca & h = ctx->hca[k];
        if (h.pending_cnt == 0) {
            continue;
        }
        uint32_t tmp[K3_PENDING_IMM_CAP];
        int kept = 0;
        const int orig = h.pending_cnt;
        for (int i = 0; i < orig; ++i) {
            const int idx = (h.pending_head + i) & (K3_PENDING_IMM_CAP - 1);
            const uint32_t imm = h.pending_imm[idx];
            const int r = classify_imm(k, imm);
            if (r < 0) {
                return false;
            }
            if (r == 0) {
                tmp[kept++] = imm;
            }
        }
        h.pending_head = 0;
        h.pending_tail = kept & (K3_PENDING_IMM_CAP - 1);
        h.pending_cnt  = kept;
        for (int i = 0; i < kept; ++i) {
            h.pending_imm[i] = tmp[i];
        }
    }

    const double t_loop_0 = now_us();
    ibv_wc wcs[8];
    cudaStream_t h2d_s0 = ctx->cfg.dual_dma ? ctx->h2d0 : ctx->comm0;
    cudaStream_t h2d_s1 = ctx->cfg.dual_dma ? ctx->h2d1 : ctx->comm1;

    // D2H events on comm0 (and comm1 when !p2p_reduced) complete in strict FIFO submission order.
    // Intermediate subchunks coalesce (k=0, k=1, self) into 1 event (evs*_sub[si], kind=3);
    // the final subchunk splits (k=0, k=1 -> ev*[si*2], kind=4) from self (evs*_sub[si], kind=2)
    // so final RS TX hits the wire immediately without waiting for self D2H.
    struct d2h_ev_slot {
        uint8_t si;
        uint8_t kind; // 0 = peer k=0, 1 = peer k=1, 2 = self, 3 = all(si), 4 = peers(si)
    };
    d2h_ev_slot d2h_order[K3_MAX_SUB * 3];
    size_t n_d2h = 0;
    for (size_t si = 0; si < d.n_sub; ++si) {
        const bool p0 = peer_need[0][si];
        const bool p1 = peer_need[1][si];
        const bool sf = self_need[si];
        if (si + 1u < d.n_sub) {
            if (p0 || p1 || sf) {
                d2h_order[n_d2h++] = { (uint8_t)si, 3u };
            }
        } else {
            if (p0 || p1) {
                d2h_order[n_d2h++] = { (uint8_t)si, 4u };
            }
            if (sf) {
                d2h_order[n_d2h++] = { (uint8_t)si, 2u };
            }
        }
    }
    size_t cur0 = 0;
    size_t cur1 = d.p2p_reduced ? n_d2h : 0;

    // Unified non-blocking state-machine loop overlapping D2H, RS TX/RX, AG TX/RX, and H2D.
    while (rs_tx_rem > 0 || ag_tx_rem > 0 || peer_h2d_rem > 0) {
        bool progress = false;

        // 0) Advance FIFO D2H cursors for dev0 (comm0) and dev1 (comm1): 1 query per incomplete stream head.
        while (cur0 < n_d2h) {
            const d2h_ev_slot it = d2h_order[cur0];
            const cudaEvent_t ev = (it.kind == 4u)
                ? ctx->ev0[(size_t)it.si * 2u]
                : (it.kind < 2u ? ctx->ev0[(size_t)it.si * 2u + it.kind] : ctx->evs0_sub[it.si]);
            const cudaError_t q0 = cudaEventQuery(ev);
            if (q0 == cudaSuccess) {
                if (it.kind == 3u) {
                    if (peer_need[0][it.si]) peer_d2h0_done[0][it.si] = true;
                    if (peer_need[1][it.si]) peer_d2h0_done[1][it.si] = true;
                    if (self_need[it.si])    self_d2h0_done[it.si]    = true;
                } else if (it.kind == 4u) {
                    if (peer_need[0][it.si]) peer_d2h0_done[0][it.si] = true;
                    if (peer_need[1][it.si]) peer_d2h0_done[1][it.si] = true;
                } else if (it.kind < 2u) {
                    peer_d2h0_done[it.kind][it.si] = true;
                } else {
                    self_d2h0_done[it.si] = true;
                }
                cur0++;
                progress = true;
            } else if (q0 == cudaErrorNotReady) {
                break;
            } else {
                fprintf(stderr, "[k3] large D2H ev0 error si=%u kind=%u: %s\n",
                        (unsigned)it.si, (unsigned)it.kind, cudaGetErrorString(q0));
                set_dev(ctx->dev0);
                return false;
            }
        }
        while (cur1 < n_d2h) {
            const d2h_ev_slot it = d2h_order[cur1];
            const cudaEvent_t ev = (it.kind == 4u)
                ? ctx->ev1[(size_t)it.si * 2u]
                : (it.kind < 2u ? ctx->ev1[(size_t)it.si * 2u + it.kind] : ctx->evs1_sub[it.si]);
            const cudaError_t q1 = cudaEventQuery(ev);
            if (q1 == cudaSuccess) {
                if (it.kind == 3u) {
                    if (peer_need[0][it.si]) peer_d2h1_done[0][it.si] = true;
                    if (peer_need[1][it.si]) peer_d2h1_done[1][it.si] = true;
                    if (self_need[it.si])    self_d2h1_done[it.si]    = true;
                } else if (it.kind == 4u) {
                    if (peer_need[0][it.si]) peer_d2h1_done[0][it.si] = true;
                    if (peer_need[1][it.si]) peer_d2h1_done[1][it.si] = true;
                } else if (it.kind < 2u) {
                    peer_d2h1_done[it.kind][it.si] = true;
                } else {
                    self_d2h1_done[it.si] = true;
                }
                cur1++;
                progress = true;
            } else if (q1 == cudaErrorNotReady) {
                break;
            } else {
                fprintf(stderr, "[k3] large D2H ev1 error si=%u kind=%u: %s\n",
                        (unsigned)it.si, (unsigned)it.kind, cudaGetErrorString(q1));
                set_dev(ctx->dev0);
                return false;
            }
        }

        // 1) RS TX: as each peer subchunk D2H completes, reduce2 (if needed) and post WIMM(RS).
        if (rs_tx_rem > 0) {
            for (size_t si = 0; si < d.n_sub; ++si) {
                const size_t sub_off_u = si * d.sub_units;
                const size_t off_b = sub_off_u * ub;
                for (int k = 0; k < 2; ++k) {
                    if (!peer_need[k][si] || rs_sent[k][si]) {
                        continue;
                    }
                    if (!peer_d2h0_done[k][si] || (!d.p2p_reduced && !peer_d2h1_done[k][si])) {
                        continue;
                    }

                    const int pr = ctx->hca[k].peer_rank;
                    const size_t len_u = std::min(d.sub_units, pr_len_u[k] - sub_off_u);
                    const size_t len_b = len_u * ub;
                    const size_t buf_off = (size_t)pr * d.chunk_bytes + off_b;
                    if (!d.p2p_reduced) {
                        if (d.is_q8) {
                            reduce2_q8_0(ctx->h_tx0_l + buf_off, ctx->h_tx1_l + buf_off, len_u);
                        } else if (d.is_f16) {
                            reduce2_fp16_avx512(
                                (uint16_t *)(ctx->h_tx0_l + buf_off),
                                (const uint16_t *)(ctx->h_tx1_l + buf_off),
                                len_u);
                        } else {
                            reduce2_fp32_avx512(
                                (float *)(ctx->h_tx0_l + buf_off),
                                (const float *)(ctx->h_tx1_l + buf_off),
                                len_u);
                        }
                    }
                    if (!post_wimm(ctx->hca[k],
                                   ctx->h_tx0_l + buf_off, ctx->hca[k].mr_tx_l->lkey,
                                   ctx->hca[k].remote.addr_l + ro + off_b, ctx->hca[k].remote.rkey_l,
                                   (uint32_t)len_b, imm_base_rs + (uint32_t)si, true)) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (do_stats && t_first_rs == 0.0) {
                        t_first_rs = now_us();
                    }
                    rs_sent[k][si] = true;
                    rs_tx_rem--;
                    progress = true;
                }
            }
        }

        // 2) Non-blocking RCQ polling on both HCAs (reposting recvs whenever rx_posted < 96).
        for (int k = 0; k < 2; ++k) {
            if (rs_rx_rem[k] == 0 && ag_rx_rem[k] == 0) {
                continue;
            }
            k3_hca & h = ctx->hca[k];
            const int n = ibv_poll_cq(h.rcq, 8, wcs);
            if (n < 0) {
                fprintf(stderr, "[k3] ibv_poll_cq(rcq %s) failed\n", h.name);
                set_dev(ctx->dev0);
                return false;
            }
            if (n > 0) {
                for (int i = 0; i < n; ++i) {
                    if (wcs[i].status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "[k3] RCQ error on %s: status=%d (%s)\n",
                                h.name, (int)wcs[i].status, ibv_wc_status_str(wcs[i].status));
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (--h.rx_posted < 96 && !post_recvs(h, 96)) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    const int r = classify_imm(k, wcs[i].imm_data);
                    if (r < 0) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (r > 0) {
                        progress = true;
                    } else {
                        if (h.pending_cnt >= K3_PENDING_IMM_CAP) {
                            fprintf(stderr, "[k3] pending_imm overflow on %s (got 0x%08x req=%u)\n",
                                    h.name, wcs[i].imm_data, d.req_seq);
                            set_dev(ctx->dev0);
                            return false;
                        }
                        h.pending_imm[h.pending_tail] = wcs[i].imm_data;
                        h.pending_tail = (h.pending_tail + 1) & (K3_PENDING_IMM_CAP - 1);
                        h.pending_cnt++;
                    }
                }
            }
        }

        // 3) AG TX + self H2D: for each self subchunk with self D2H and both RS RX ready.
        if (ag_tx_rem > 0) {
            for (size_t si = 0; si < d.n_sub; ++si) {
                if (!self_need[si] || ag_sent[si]) {
                    continue;
                }
                if (!self_d2h0_done[si] || (!d.p2p_reduced && !self_d2h1_done[si]) ||
                    !rs_rx[0][si] || !rs_rx[1][si]) {
                    continue;
                }

                const size_t sub_off_u = si * d.sub_units;
                const size_t len_u = std::min(d.sub_units, self_chunk_len - sub_off_u);
                const size_t len_b = len_u * ub;
                const size_t off_b = sub_off_u * ub;
                const size_t self_off = (size_t)rank * d.chunk_bytes + off_b;
                if (d.is_q8) {
                    reduce4_q8_0(
                        ctx->h_tx0_l + self_off,
                        ctx->h_tx1_l + self_off,
                        ctx->h_rx_l[0] + ro + off_b,
                        ctx->h_rx_l[1] + ro + off_b,
                        ctx->h_sum_l + off_b,
                        len_u);
                } else if (d.is_f16) {
                    if (d.p2p_reduced) {
                        reduce3_fp16_avx512(
                            (const uint16_t *)(ctx->h_tx0_l + self_off),
                            (const uint16_t *)(ctx->h_rx_l[0] + ro + off_b),
                            (const uint16_t *)(ctx->h_rx_l[1] + ro + off_b),
                            (uint16_t *)(ctx->h_sum_l + off_b),
                            len_u);
                    } else {
                        reduce4_fp16_avx512(
                            (const uint16_t *)(ctx->h_tx0_l + self_off),
                            (const uint16_t *)(ctx->h_tx1_l + self_off),
                            (const uint16_t *)(ctx->h_rx_l[0] + ro + off_b),
                            (const uint16_t *)(ctx->h_rx_l[1] + ro + off_b),
                            (uint16_t *)(ctx->h_sum_l + off_b),
                            len_u);
                    }
                } else {
                    reduce4_fp32_avx512(
                        (const float *)(ctx->h_tx0_l + self_off),
                        (const float *)(ctx->h_tx1_l + self_off),
                        (const float *)(ctx->h_rx_l[0] + ro + off_b),
                        (const float *)(ctx->h_rx_l[1] + ro + off_b),
                        (float *)(ctx->h_sum_l + off_b),
                        len_u);
                }
                for (int k = 0; k < 2; ++k) {
                    if (!post_wimm(ctx->hca[k],
                                   ctx->h_sum_l + off_b, ctx->hca[k].mr_sum_l->lkey,
                                   ctx->hca[k].remote.addr_l + ro + K3_LARGE_CHUNK_MAX + off_b, ctx->hca[k].remote.rkey_l,
                                   (uint32_t)len_b, imm_base_ag + (uint32_t)si, true)) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                }
                if (!set_dev(ctx->dev0) ||
                    cudaMemcpyAsync((uint8_t *)d.d0_out + self_off, ctx->h_sum_l + off_b, len_b,
                                    cudaMemcpyHostToDevice, h2d_s0) != cudaSuccess) {
                    set_dev(ctx->dev0);
                    return false;
                }
                if (!set_dev(ctx->dev1) ||
                    cudaMemcpyAsync((uint8_t *)d.d1_out + self_off, ctx->h_sum_l + off_b, len_b,
                                    cudaMemcpyHostToDevice, h2d_s1) != cudaSuccess) {
                    set_dev(ctx->dev0);
                    return false;
                }
                ag_sent[si] = true;
                ag_tx_rem--;
                progress = true;
            }
        }

        // 4) Peer H2D: as soon as AG subchunk (si, k) arrives, enqueue H2D on both GPUs immediately.
        if (peer_h2d_rem > 0) {
            for (size_t si = 0; si < d.n_sub; ++si) {
                const size_t sub_off_u = si * d.sub_units;
                const size_t off_b = sub_off_u * ub;
                for (int k = 0; k < 2; ++k) {
                    if (!peer_need[k][si] || peer_h2d_done[k][si] || !ag_rx[k][si]) {
                        continue;
                    }
                    const int pr = ctx->hca[k].peer_rank;
                    const size_t len_b = std::min(d.sub_units, pr_len_u[k] - sub_off_u) * ub;
                    const size_t dst_off = (size_t)pr * d.chunk_bytes + off_b;
                    const uint8_t * src = ctx->h_rx_l[k] + ro + K3_LARGE_CHUNK_MAX + off_b;
                    if (!set_dev(ctx->dev0) ||
                        cudaMemcpyAsync((uint8_t *)d.d0_out + dst_off, src, len_b,
                                        cudaMemcpyHostToDevice, h2d_s0) != cudaSuccess) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (!set_dev(ctx->dev1) ||
                        cudaMemcpyAsync((uint8_t *)d.d1_out + dst_off, src, len_b,
                                        cudaMemcpyHostToDevice, h2d_s1) != cudaSuccess) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    peer_h2d_done[k][si] = true;
                    peer_h2d_rem--;
                    progress = true;
                }
            }
        }

        if (!progress) {
            if (ctx->stop.load(std::memory_order_relaxed)) {
                set_dev(ctx->dev0);
                return false;
            }
            if (now_us() - t_loop_0 > K3_RX_TIMEOUT_US) {
                fprintf(stderr,
                        "[k3] large pipeline TIMEOUT req=%u rs_tx=%d ag_tx=%d peer_h2d=%d rs_rx=(%d,%d) ag_rx=(%d,%d)\n",
                        d.req_seq, rs_tx_rem, ag_tx_rem, peer_h2d_rem,
                        rs_rx_rem[0], rs_rx_rem[1], ag_rx_rem[0], ag_rx_rem[1]);
                set_dev(ctx->dev0);
                return false;
            }
            _mm_pause();
        }
    }

    // Record completion events on H2D streams (h2d0/h2d1 when dual_dma, else comm0/comm1)
    // so wait() uses cudaStreamWaitEvent (zero device sync).
    if (!set_dev(ctx->dev0) || cudaEventRecord(ctx->ev_h2d0, h2d_s0) != cudaSuccess) {
        set_dev(ctx->dev0);
        return false;
    }
    if (!set_dev(ctx->dev1) || cudaEventRecord(ctx->ev_h2d1, h2d_s1) != cudaSuccess) {
        set_dev(ctx->dev0);
        return false;
    }
    set_dev(ctx->dev0);

    if (!drain_scq(ctx->hca[0], false) || !drain_scq(ctx->hca[1], false)) {
        return false;
    }
    if (do_stats) {
        const double t_end = now_us();
        static uint64_t n_large = 0;
        static double sum_tot_us = 0.0;
        static double sum_d2h_us = 0.0;
        static double sum_rdma_us = 0.0;
        const double d2h_us = (t_first_rs > 0.0) ? (t_first_rs - t_large_0) : 0.0;
        const double rdma_us = (t_first_rs > 0.0) ? (t_end - t_first_rs) : (t_end - t_large_0);
        n_large++;
        sum_tot_us  += (t_end - t_large_0);
        sum_d2h_us  += d2h_us;
        sum_rdma_us += rdma_us;
        if ((n_large % 72) == 0) {
            fprintf(stderr, "[K3_STATS] large n=%llu avg_tot=%.2f ms (d2h_wait=%.2f rdma+h2d=%.2f)\n",
                    (unsigned long long) n_large,
                    (sum_tot_us / 72.0) / 1000.0,
                    (sum_d2h_us / 72.0) / 1000.0,
                    (sum_rdma_us / 72.0) / 1000.0);
            sum_tot_us = 0.0;
            sum_d2h_us = 0.0;
            sum_rdma_us = 0.0;
        }
    }
    return true;
}

static bool run_allgather_on_cpu(ggml_cuda_k3_ctx * ctx) {
    const k3_large_desc & d = ctx->large_desc;
    const size_t ro = (size_t)(d.req_seq & 1u) * (2ULL * K3_LARGE_CHUNK_MAX);
    const uint32_t imm_base_ag_idx = 0xC0000000u | ((d.req_seq & 0xFFFFu) << 8);

    int cur_dev = ctx->dev0;
    auto set_dev = [&](int dev) -> bool {
        if (cur_dev == dev) {
            return true;
        }
        if (cudaSetDevice(dev) != cudaSuccess) {
            return false;
        }
        cur_dev = dev;
        return true;
    };

    bool self_need[K3_MAX_SUB]{};
    bool d2h0_done[K3_MAX_SUB]{};
    bool d2h1_done[K3_MAX_SUB]{};
    bool tx_sent[K3_MAX_SUB]{};
    bool peer_need[2][K3_MAX_SUB]{};
    bool ag_rx[2][K3_MAX_SUB]{};
    bool peer_h2d_done[2][K3_MAX_SUB]{};

    int tx_rem = 0;
    int rx_rem[2] = { 0, 0 };
    int h2d_rem = 0;

    for (size_t si = 0; si < d.n_sub; ++si) {
        const size_t sub_off = si * d.sub_bytes;
        if (sub_off < d.ag_self_bytes) {
            self_need[si] = true;
            tx_rem++;
            const size_t sub_end = std::min(sub_off + d.sub_bytes, d.ag_self_bytes);
            if (d.ag_dev0_bytes == 0 || sub_off >= d.ag_dev0_bytes) {
                d2h0_done[si] = true;
            }
            if (d.ag_dev1_bytes == 0 || sub_end <= d.ag_dev0_bytes) {
                d2h1_done[si] = true;
            }
        }
        for (int k = 0; k < 2; ++k) {
            if (sub_off < d.ag_peer_bytes[k]) {
                peer_need[k][si] = true;
                rx_rem[k]++;
                h2d_rem++;
            }
        }
    }

    auto classify_imm = [&](int k, uint32_t imm) -> int {
        const uint32_t tag = imm & 0xFFFFFF00u;
        const uint32_t si  = imm & 0xFFu;
        if (tag == imm_base_ag_idx) {
            if (si >= d.n_sub || !peer_need[k][si] || ag_rx[k][si]) {
                fprintf(stderr, "[k3] unexpected IDX-AG imm=0x%08x on %s (n_sub=%zu req=%u)\n",
                        imm, ctx->hca[k].name, d.n_sub, d.req_seq);
                return -1;
            }
            ag_rx[k][si] = true;
            rx_rem[k]--;
            return 1;
        }
        return 0;
    };

    // Absorb any IDX-AG completions for req_seq that arrived early into pending_imm.
    for (int k = 0; k < 2; ++k) {
        k3_hca & h = ctx->hca[k];
        if (h.pending_cnt == 0) {
            continue;
        }
        uint32_t tmp[K3_PENDING_IMM_CAP];
        int kept = 0;
        const int orig = h.pending_cnt;
        for (int i = 0; i < orig; ++i) {
            const int idx = (h.pending_head + i) & (K3_PENDING_IMM_CAP - 1);
            const uint32_t imm = h.pending_imm[idx];
            const int r = classify_imm(k, imm);
            if (r < 0) {
                return false;
            }
            if (r == 0) {
                tmp[kept++] = imm;
            }
        }
        h.pending_head = 0;
        h.pending_tail = kept & (K3_PENDING_IMM_CAP - 1);
        h.pending_cnt  = kept;
        for (int i = 0; i < kept; ++i) {
            h.pending_imm[i] = tmp[i];
        }
    }

    const double t_loop_0 = now_us();
    ibv_wc wcs[8];
    cudaStream_t h2d_s0 = ctx->cfg.dual_dma ? ctx->h2d0 : ctx->comm0;
    cudaStream_t h2d_s1 = ctx->cfg.dual_dma ? ctx->h2d1 : ctx->comm1;
    size_t cur0 = 0;
    size_t cur1 = 0;

    while (tx_rem > 0 || h2d_rem > 0) {
        bool progress = false;

        // 0) Advance FIFO D2H cursors for dev0 (comm0) and dev1 (comm1): 1 query per incomplete stream head.
        while (cur0 < d.n_sub) {
            if (!self_need[cur0] || d2h0_done[cur0]) {
                cur0++;
                continue;
            }
            const cudaError_t q0 = cudaEventQuery(ctx->ev0[cur0]);
            if (q0 == cudaSuccess) {
                d2h0_done[cur0] = true;
                cur0++;
                progress = true;
            } else if (q0 == cudaErrorNotReady) {
                break;
            } else {
                fprintf(stderr, "[k3] IDX-AG D2H ev0 error si=%zu: %s\n", cur0, cudaGetErrorString(q0));
                set_dev(ctx->dev0);
                return false;
            }
        }
        while (cur1 < d.n_sub) {
            if (!self_need[cur1] || d2h1_done[cur1]) {
                cur1++;
                continue;
            }
            const cudaError_t q1 = cudaEventQuery(ctx->ev1[cur1]);
            if (q1 == cudaSuccess) {
                d2h1_done[cur1] = true;
                cur1++;
                progress = true;
            } else if (q1 == cudaErrorNotReady) {
                break;
            } else {
                fprintf(stderr, "[k3] IDX-AG D2H ev1 error si=%zu: %s\n", cur1, cudaGetErrorString(q1));
                set_dev(ctx->dev0);
                return false;
            }
        }

        // 1) AG TX: as each local subchunk D2H completes on dev0/dev1, post WIMM to both peers.
        if (tx_rem > 0) {
            for (size_t si = 0; si < d.n_sub; ++si) {
                if (!self_need[si] || tx_sent[si]) {
                    continue;
                }
                if (!d2h0_done[si] || !d2h1_done[si]) {
                    continue;
                }
                const size_t sub_off = si * d.sub_bytes;
                const size_t len_b = std::min(d.sub_bytes, d.ag_self_bytes - sub_off);
                for (int k = 0; k < 2; ++k) {
                    if (!post_wimm(ctx->hca[k],
                                   ctx->h_tx0_l + sub_off, ctx->hca[k].mr_tx_l->lkey,
                                   ctx->hca[k].remote.addr_l + ro + sub_off, ctx->hca[k].remote.rkey_l,
                                   (uint32_t)len_b, imm_base_ag_idx + (uint32_t)si, true)) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                }
                tx_sent[si] = true;
                tx_rem--;
                progress = true;
            }
        }

        // 2) Non-blocking RCQ polling on both HCAs (reposting recvs whenever rx_posted < 96).
        for (int k = 0; k < 2; ++k) {
            if (rx_rem[k] == 0) {
                continue;
            }
            k3_hca & h = ctx->hca[k];
            const int n = ibv_poll_cq(h.rcq, 8, wcs);
            if (n < 0) {
                fprintf(stderr, "[k3] ibv_poll_cq(rcq %s) failed\n", h.name);
                set_dev(ctx->dev0);
                return false;
            }
            if (n > 0) {
                for (int i = 0; i < n; ++i) {
                    if (wcs[i].status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "[k3] RCQ error on %s: status=%d (%s)\n",
                                h.name, (int)wcs[i].status, ibv_wc_status_str(wcs[i].status));
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (--h.rx_posted < 96 && !post_recvs(h, 96)) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    const int r = classify_imm(k, wcs[i].imm_data);
                    if (r < 0) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (r > 0) {
                        progress = true;
                    } else {
                        if (h.pending_cnt >= K3_PENDING_IMM_CAP) {
                            fprintf(stderr, "[k3] pending_imm overflow on %s (got 0x%08x req=%u)\n",
                                    h.name, wcs[i].imm_data, d.req_seq);
                            set_dev(ctx->dev0);
                            return false;
                        }
                        h.pending_imm[h.pending_tail] = wcs[i].imm_data;
                        h.pending_tail = (h.pending_tail + 1) & (K3_PENDING_IMM_CAP - 1);
                        h.pending_cnt++;
                    }
                }
            }
        }

        // 3) Peer H2D: enqueue immediately onto h2d_s0/h2d_s1 as each peer subchunk arrives.
        if (h2d_rem > 0) {
            for (size_t si = 0; si < d.n_sub; ++si) {
                const size_t sub_off = si * d.sub_bytes;
                for (int k = 0; k < 2; ++k) {
                    if (!peer_need[k][si] || peer_h2d_done[k][si] || !ag_rx[k][si]) {
                        continue;
                    }
                    const size_t len_b = std::min(d.sub_bytes, d.ag_peer_bytes[k] - sub_off);
                    const uint8_t * src = ctx->h_rx_l[k] + ro + sub_off;
                    const size_t dst_off = d.ag_use_u16 ? (d.ag_peer_tmp_off[k] + sub_off) : (d.ag_peer_off_b[k] + sub_off);
                    uint8_t * dst0 = d.ag_use_u16 ? (uint8_t *)ctx->d0_f16_tmp : (uint8_t *)d.d0_out;
                    uint8_t * dst1 = d.ag_use_u16 ? (uint8_t *)ctx->d1_f16_tmp : (uint8_t *)d.d1_out;
                    if (!set_dev(ctx->dev0) ||
                        cudaMemcpyAsync(dst0 + dst_off, src, len_b, cudaMemcpyHostToDevice, h2d_s0) != cudaSuccess) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    if (!set_dev(ctx->dev1) ||
                        cudaMemcpyAsync(dst1 + dst_off, src, len_b, cudaMemcpyHostToDevice, h2d_s1) != cudaSuccess) {
                        set_dev(ctx->dev0);
                        return false;
                    }
                    peer_h2d_done[k][si] = true;
                    h2d_rem--;
                    progress = true;
                }
            }
        }

        if (!progress) {
            if (ctx->stop.load(std::memory_order_relaxed)) {
                set_dev(ctx->dev0);
                return false;
            }
            if (now_us() - t_loop_0 > K3_RX_TIMEOUT_US) {
                fprintf(stderr,
                        "[k3] IDX-AG pipeline TIMEOUT req=%u tx_rem=%d h2d_rem=%d rx_rem=(%d,%d)\n",
                        d.req_seq, tx_rem, h2d_rem, rx_rem[0], rx_rem[1]);
                set_dev(ctx->dev0);
                return false;
            }
            _mm_pause();
        }
    }

    if (!set_dev(ctx->dev0) || cudaEventRecord(ctx->ev_h2d0, h2d_s0) != cudaSuccess) {
        set_dev(ctx->dev0);
        return false;
    }
    if (!set_dev(ctx->dev1) || cudaEventRecord(ctx->ev_h2d1, h2d_s1) != cudaSuccess) {
        set_dev(ctx->dev0);
        return false;
    }
    set_dev(ctx->dev0);

    if (!drain_scq(ctx->hca[0], false) || !drain_scq(ctx->hca[1], false)) {
        return false;
    }
    return true;
}

static void k3_r2_main(ggml_cuda_k3_ctx * ctx) {
    pin_cpu(ctx->cfg.r2_cpu);

    uint32_t r2_seq = 1;
    uint32_t last_wb = 4096;
    const bool r2_nt = ctx->cfg.dual_numa_r2_nt;
    const bool is_rank0 = (ctx->cfg.rank == 0);

    while (!ctx->stop.load(std::memory_order_relaxed)) {
        const size_t slot_idx = (size_t)((r2_seq - 1u) & (K3_SMALL_SLOTS - 1u));
        k3_small_slot & d2_slot = ctx->h_d2_slots[slot_idx];
        k3_small_slot & tx_slot = ctx->h_slots[slot_idx];
        k3_r2_meta &    meta    = ctx->h_r2_meta[slot_idx];

        uint32_t gf0 = __atomic_load_n((const uint32_t *)&d2_slot.gf0, __ATOMIC_ACQUIRE);
        uint32_t gf1 = __atomic_load_n((const uint32_t *)&d2_slot.gf1, __ATOMIC_ACQUIRE);
        if (gf0 != r2_seq && gf1 != r2_seq) {
            if (ctx->cfg.auto_idle &&
                !ctx->spin_want_active.load(std::memory_order_acquire) &&
                ctx->host_small_seq.load(std::memory_order_acquire) == (r2_seq - 1u)) {
                std::unique_lock<std::mutex> lock(ctx->spin_mu);
                ctx->r2_parked.store(true, std::memory_order_release);
                ctx->spin_cv.wait(lock, [&]() {
                    return ctx->stop.load(std::memory_order_acquire) ||
                           ctx->spin_want_active.load(std::memory_order_acquire) ||
                           ctx->host_small_seq.load(std::memory_order_acquire) != (r2_seq - 1u);
                });
                ctx->r2_parked.store(false, std::memory_order_release);
                continue;
            }
            _mm_pause();
            continue;
        }

        const bool do_stats = k3_stats_enabled() && is_rank0;
        const double t_s0 = do_stats ? now_us() : 0.0;
        size_t pref_o = 0;
        const size_t pref_lim = std::min<size_t>((size_t)last_wb, K3_SMALL_SLOT_MAX_BYTES);

        if (gf0 != r2_seq) {
            while ((gf0 = __atomic_load_n((const uint32_t *)&d2_slot.gf0, __ATOMIC_ACQUIRE)) != r2_seq) {
                if (pref_o < pref_lim) {
                    _mm_prefetch((const char *)(d2_slot.tx1 + pref_o), _MM_HINT_T0);
                    pref_o += 64;
                }
                if (ctx->stop.load(std::memory_order_relaxed)) {
                    return;
                }
                _mm_pause();
            }
        }
        const uint32_t wb    = d2_slot.wire_bytes;
        const uint32_t flags = d2_slot.is_f16;
        const uint32_t f16   = flags & 1u;
        const bool     is_d2 = (flags & 2u) != 0u;
        const uint32_t ne    = d2_slot.n_elem;
        if (wb > 0) {
            last_wb = wb;
        }

        double t_skew = 0.0;
        if (is_d2) {
            if (gf1 != r2_seq) {
                const size_t wb_lim = std::min<size_t>((size_t)wb, K3_SMALL_SLOT_MAX_BYTES);
                while ((gf1 = __atomic_load_n((const uint32_t *)&d2_slot.gf1, __ATOMIC_ACQUIRE)) != r2_seq) {
                    if (pref_o < wb_lim) {
                        _mm_prefetch((const char *)(d2_slot.tx + pref_o), _MM_HINT_T0);
                        pref_o += 64;
                    }
                    if (ctx->stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    _mm_pause();
                }
            }
            if (do_stats) {
                t_skew = now_us();
            }
            if (!ctx->failed.load(std::memory_order_relaxed)) {
                if (f16) {
                    reduce2_fp16_avx512_out(
                        (uint16_t *)tx_slot.tx,
                        (const uint16_t *)d2_slot.tx,
                        (const uint16_t *)d2_slot.tx1,
                        (size_t)ne,
                        r2_nt);
                } else {
                    reduce2_fp32_avx512_out(
                        (float *)tx_slot.tx,
                        (const float *)d2_slot.tx,
                        (const float *)d2_slot.tx1,
                        (size_t)ne,
                        r2_nt);
                }
            }
        } else {
            if (do_stats) {
                t_skew = now_us();
            }
            if (!ctx->failed.load(std::memory_order_relaxed)) {
                const size_t cp_bytes = std::min<size_t>((size_t)wb, K3_SMALL_SLOT_MAX_BYTES);
                memcpy(tx_slot.tx, d2_slot.tx, cp_bytes);
            }
        }
        const double t_r2_done = do_stats ? now_us() : 0.0;

        meta.wire_bytes = wb;
        meta.is_f16     = flags;
        meta.n_elem     = ne;
        if (do_stats) {
            meta.t_s0      = t_s0;
            meta.t_skew    = t_skew;
            meta.t_r2_done = t_r2_done;
        }
        _mm_sfence();
        __atomic_store_n((uint32_t *)&meta.r2_done, r2_seq, __ATOMIC_RELEASE);
        r2_seq++;
    }
}

static void k3_spin_main(ggml_cuda_k3_ctx * ctx) {
    pin_cpu(ctx->cfg.cpu_core);
    cudaSetDevice(ctx->dev0);

    uint32_t cpu_seq = 1;
    uint32_t large_done = 0;
    uint32_t last_wb = 4096;
    const bool dual_numa = ctx->cfg.small_dual_numa;
    const bool use_gf1   = !dual_numa && (ctx->cfg.small_mode == K3_SMALL_AUTO || ctx->cfg.small_mode == K3_SMALL_DIRECT2);

    while (!ctx->stop.load(std::memory_order_relaxed)) {
        // 1) Check small ring slot = (cpu_seq - 1) & 7 (r2_done when dual_numa=1, else gf0/gf1).
        const size_t slot_idx = (size_t)((cpu_seq - 1u) & (K3_SMALL_SLOTS - 1u));
        k3_small_slot & slot = ctx->h_slots[slot_idx];
        uint32_t gf0 = 0u;
        uint32_t gf1 = 0u;
        bool small_ready = false;
        if (dual_numa) {
            small_ready = (__atomic_load_n((const uint32_t *)&ctx->h_r2_meta[slot_idx].r2_done, __ATOMIC_ACQUIRE) == cpu_seq);
        } else {
            gf0 = __atomic_load_n((const uint32_t *)&slot.gf0, __ATOMIC_ACQUIRE);
            gf1 = use_gf1 ? __atomic_load_n((const uint32_t *)&slot.gf1, __ATOMIC_ACQUIRE) : 0u;
            small_ready = (gf0 == cpu_seq) || (use_gf1 && gf1 == cpu_seq);
        }
        if (small_ready) {
            const bool do_stats = k3_stats_enabled() && ctx->cfg.rank == 0;
            double t_s0 = 0.0;
            double t_skew = 0.0;
            double t_r2_done = 0.0;
            double t_rdma0 = 0.0;
            double t_rx_done = 0.0;
            uint32_t wb = 0u;
            uint32_t flags = 0u;
            uint32_t f16 = 0u;
            uint32_t ne = 0u;

            if (dual_numa) {
                const k3_r2_meta & meta = ctx->h_r2_meta[slot_idx];
                wb    = meta.wire_bytes;
                flags = meta.is_f16;
                f16   = flags & 1u;
                ne    = meta.n_elem;
                if (wb > 0) {
                    last_wb = wb;
                }
                if (do_stats) {
                    t_s0      = meta.t_s0;
                    t_skew    = meta.t_skew;
                    t_r2_done = meta.t_r2_done;
                }
            } else {
                t_s0 = do_stats ? now_us() : 0.0;
                size_t pref_o = 0;
                const size_t pref_lim = std::min<size_t>((size_t)last_wb, K3_SMALL_SLOT_MAX_BYTES);
                // Only GPU0 writes wire_bytes / is_f16 / n_elem before setting gf0.
                if (gf0 != cpu_seq) {
                    while ((gf0 = __atomic_load_n((const uint32_t *)&slot.gf0, __ATOMIC_ACQUIRE)) != cpu_seq) {
                        if (pref_o < pref_lim) {
                            _mm_prefetch((const char *)(slot.tx1 + pref_o), _MM_HINT_T0);
                            pref_o += 64;
                        }
                        if (ctx->stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        _mm_pause();
                    }
                }
                wb    = slot.wire_bytes;
                flags = slot.is_f16;
                f16   = flags & 1u;
                const bool is_d2 = (flags & 2u) != 0u;
                ne    = slot.n_elem;
                if (wb > 0) {
                    last_wb = wb;
                }

                if (is_d2) {
                    if (gf1 != cpu_seq) {
                        const size_t wb_lim = std::min<size_t>((size_t)wb, K3_SMALL_SLOT_MAX_BYTES);
                        while ((gf1 = __atomic_load_n((const uint32_t *)&slot.gf1, __ATOMIC_ACQUIRE)) != cpu_seq) {
                            if (pref_o < wb_lim) {
                                _mm_prefetch((const char *)(slot.tx + pref_o), _MM_HINT_T0);
                                pref_o += 64;
                            }
                            if (ctx->stop.load(std::memory_order_relaxed)) {
                                return;
                            }
                            _mm_pause();
                        }
                    }
                    if (do_stats) {
                        t_skew = now_us();
                    }
                    if (!ctx->failed.load(std::memory_order_relaxed)) {
                        if (f16) {
                            reduce2_fp16_avx512((uint16_t *)slot.tx, (const uint16_t *)slot.tx1, (size_t)ne);
                        } else {
                            reduce2_fp32_avx512((float *)slot.tx, (const float *)slot.tx1, (size_t)ne);
                        }
                    }
                    if (do_stats) {
                        t_r2_done = now_us();
                    }
                } else if (do_stats) {
                    t_skew = now_us();
                    t_r2_done = t_skew;
                }
            }

            const size_t   ro  = (size_t)(cpu_seq & (K3_SMALL_RX_RING - 1u)) * K3_SMALL_SLOT_MAX_BYTES;
            const uint32_t imm = cpu_seq & 0x3FFFFFFFu; // bits 30/31 reserved for large RS/AG/IDX-AG

            const bool rx_to_d2 = dual_numa &&
                                  ctx->cfg.dual_numa_mblk &&
                                  (size_t) wb >= ctx->cfg.direct2_mblk_min_bytes;
            k3_small_slot & rx_slot = rx_to_d2 ? ctx->h_d2_slots[slot_idx] : slot;

            bool ok = true;
            if (!ctx->failed.load(std::memory_order_relaxed)) {
                if (do_stats) {
                    t_rdma0 = now_us();
                }
                ok = post_wimm_small(ctx->hca[0], slot.tx, ctx->hca[0].mr_slots->lkey,
                                     ctx->hca[0].remote.addr_s + ro, ctx->hca[0].remote.rkey_s,
                                     wb, imm) &&
                     post_wimm_small(ctx->hca[1], slot.tx, ctx->hca[1].mr_slots->lkey,
                                     ctx->hca[1].remote.addr_s + ro, ctx->hca[1].remote.rkey_s,
                                     wb, imm);
                if (ok) {
                    ok = wait_both_rx_and_reduce_small(
                        ctx->hca[0], ctx->hca[1], ctx->cfg.rank, imm,
                        slot.tx, ctx->h_rx_s[0] + ro, ctx->h_rx_s[1] + ro,
                        rx_slot.sum, ne, f16, (size_t)wb, ctx->cfg.small_direct_reduce, ctx->cfg.small_r3_nt,
                        do_stats ? &t_rx_done : nullptr);
                }
                if (!ok) {
                    ctx->failed.store(true, std::memory_order_release);
                }
            }
            // Always release cf so GPU0/GPU1 do not stall for 10s on error paths.
            _mm_sfence();
            __atomic_store_n((uint32_t *)&rx_slot.cf, cpu_seq, __ATOMIC_RELEASE);
            const double t_cf = do_stats ? now_us() : 0.0;
            // Defer RQ refill and SCQ reaping off the critical path.
            if (!ctx->failed.load(std::memory_order_relaxed)) {
                for (int k = 0; k < 2; ++k) {
                    k3_hca & h = ctx->hca[k];
                    if (h.rx_posted < 96 && !post_recvs(h, 96)) {
                        ctx->failed.store(true, std::memory_order_release);
                    }
                    if (h.tx_inflight >= 8 && !drain_scq(h, false)) {
                        ctx->failed.store(true, std::memory_order_release);
                    }
                }
            }
            if (do_stats) {
                static uint64_t n_small = 0;
                static double sum_small_us = 0.0;
                static double sum_skew_us  = 0.0;
                static double sum_r2_us    = 0.0;
                static double sum_rdma_us  = 0.0;
                static double sum_r3_us    = 0.0;
                if (t_rdma0 == 0.0) {
                    t_rdma0 = t_r2_done;
                }
                if (t_rx_done == 0.0) {
                    t_rx_done = t_cf;
                }
                n_small++;
                sum_small_us += (t_cf - t_s0);
                sum_skew_us  += (t_skew - t_s0);
                sum_r2_us    += (t_r2_done - t_skew);
                sum_rdma_us  += (t_rx_done - t_rdma0);
                sum_r3_us    += (t_cf - t_rx_done);
                if ((n_small % 500) == 0) {
                    fprintf(stderr,
                            "[K3_STATS] small n=%llu avg_cpu=%.1f us (skew=%.1f r2=%.1f rdma=%.1f r3=%.1f)\n",
                            (unsigned long long) n_small,
                            sum_small_us / 500.0,
                            sum_skew_us  / 500.0,
                            sum_r2_us    / 500.0,
                            sum_rdma_us  / 500.0,
                            sum_r3_us    / 500.0);
                    sum_small_us = 0.0;
                    sum_skew_us  = 0.0;
                    sum_r2_us    = 0.0;
                    sum_rdma_us  = 0.0;
                    sum_r3_us    = 0.0;
                }
            }
            cpu_seq++;
            continue;
        }

        // 2) Check pending large request ONLY after all prior small ARs (<= wait_small_seq) completed.
        const uint32_t lreq = ctx->large_req_seq.load(std::memory_order_acquire);
        if (lreq != large_done && (int32_t)((cpu_seq - 1u) - ctx->large_desc.wait_small_seq) >= 0) {
            if (!ctx->failed.load(std::memory_order_relaxed)) {
                const bool ok = ctx->large_desc.is_allgather
                    ? run_allgather_on_cpu(ctx)
                    : run_large_on_cpu(ctx);
                if (!ok) {
                    ctx->failed.store(true, std::memory_order_release);
                }
            }
            large_done = lreq;
            ctx->large_done_seq.store(large_done, std::memory_order_release);
            continue;
        }

        if (ctx->cfg.auto_idle &&
            !ctx->spin_want_active.load(std::memory_order_acquire) &&
            ctx->host_small_seq.load(std::memory_order_acquire) == (cpu_seq - 1u) &&
            ctx->large_req_seq.load(std::memory_order_acquire) == large_done) {
            std::unique_lock<std::mutex> lock(ctx->spin_mu);
            ctx->spin_parked.store(true, std::memory_order_release);
            ctx->spin_cv.wait(lock, [&]() {
                return ctx->stop.load(std::memory_order_acquire) ||
                       ctx->spin_want_active.load(std::memory_order_acquire) ||
                       ctx->host_small_seq.load(std::memory_order_acquire) != (cpu_seq - 1u) ||
                       ctx->large_req_seq.load(std::memory_order_acquire) != large_done;
            });
            ctx->spin_parked.store(false, std::memory_order_release);
            continue;
        }

        _mm_pause();
    }
}

extern "C" {

bool ggml_cuda_k3_enabled(void) {
    const char * s = getenv("GGML_CUDA_K3_RANK");
    if (!s || s[0] == '\0') {
        return false;
    }
    const int r = atoi(s);
    return r >= 0 && r < 3;
}

int ggml_cuda_k3_rank(void) {
    const char * s = getenv("GGML_CUDA_K3_RANK");
    if (!s || s[0] == '\0') {
        return -1;
    }
    const int r = atoi(s);
    return (r >= 0 && r < 3) ? r : -1;
}

static void ctrl_rdma_destroy(ggml_cuda_k3_ctx * ctx) {
    if (!ctx) {
        return;
    }
    for (int k = 0; k < 2; ++k) {
        if (ctx->ctrl_qp[k])    { ibv_destroy_qp(ctx->ctrl_qp[k]);    ctx->ctrl_qp[k] = nullptr; }
        if (ctx->ctrl_mr_tx[k]) { ibv_dereg_mr(ctx->ctrl_mr_tx[k]);   ctx->ctrl_mr_tx[k] = nullptr; }
        if (ctx->ctrl_mr_rx[k]) { ibv_dereg_mr(ctx->ctrl_mr_rx[k]);   ctx->ctrl_mr_rx[k] = nullptr; }
        if (ctx->ctrl_scq[k])   { ibv_destroy_cq(ctx->ctrl_scq[k]);   ctx->ctrl_scq[k] = nullptr; }
        if (ctx->ctrl_rch[k]) {
            ibv_cq * ev_cq = nullptr;
            void *   ev_ctx = nullptr;
            while (ibv_get_cq_event(ctx->ctrl_rch[k], &ev_cq, &ev_ctx) == 0) {
                ibv_ack_cq_events(ev_cq, 1);
            }
        }
        if (ctx->ctrl_rcq[k])   { ibv_destroy_cq(ctx->ctrl_rcq[k]);   ctx->ctrl_rcq[k] = nullptr; }
        if (ctx->ctrl_rch[k])   { ibv_destroy_comp_channel(ctx->ctrl_rch[k]); ctx->ctrl_rch[k] = nullptr; }
        if (ctx->ctrl_rx_buf[k]) { free(ctx->ctrl_rx_buf[k]);         ctx->ctrl_rx_buf[k] = nullptr; }
        ctx->ctrl_rx_posted[k] = 0;
        ctx->ctrl_tx_posted[k] = 0;
        ctx->ctrl_tx_done[k] = 0;
        ctx->ctrl_tx_inflight[k] = 0;
        ctx->ctrl_tx_since_sig[k] = 0;
    }
    if (ctx->ctrl_tx_buf) {
        free(ctx->ctrl_tx_buf);
        ctx->ctrl_tx_buf = nullptr;
    }
    ctx->ctrl_rdma_ok = false;
}

static bool ctrl_rdma_post_recvs(ggml_cuda_k3_ctx * ctx, int k, int cnt) {
    for (int i = 0; i < cnt; ++i) {
        ibv_recv_wr wr{};
        wr.wr_id = (uint64_t)i;
        ibv_recv_wr * bad = nullptr;
        if (ibv_post_recv(ctx->ctrl_qp[k], &wr, &bad) != 0) {
            fprintf(stderr, "[k3] ctrl ibv_post_recv(%s) failed: %s\n", ctx->hca[k].name, strerror(errno));
            return false;
        }
        ctx->ctrl_rx_posted[k]++;
    }
    return true;
}

static bool ctrl_rdma_drain_scq(ggml_cuda_k3_ctx * ctx, int k, int max_pending) {
    ibv_wc wc[16];
    const double t0 = now_us();
    do {
        const int n = ibv_poll_cq(ctx->ctrl_scq[k], 16, wc);
        if (n < 0) {
            fprintf(stderr, "[k3] ctrl ibv_poll_cq(scq %s) failed\n", ctx->hca[k].name);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[k3] ctrl SCQ error on %s: status=%d (%s)\n",
                        ctx->hca[k].name, (int)wc[i].status, ibv_wc_status_str(wc[i].status));
                return false;
            }
            if (ctx->ctrl_tx_inflight[k] > 0) {
                ctx->ctrl_tx_inflight[k]--;
            }
            const uint32_t d = (uint32_t)(wc[i].wr_id >> 32);
            if ((int32_t)(d - ctx->ctrl_tx_done[k]) > 0) {
                ctx->ctrl_tx_done[k] = d;
            }
        }
        if (n > 0 && (int32_t)(ctx->ctrl_tx_posted[k] - ctx->ctrl_tx_done[k]) >= max_pending) {
            continue;
        }
        if ((int32_t)(ctx->ctrl_tx_posted[k] - ctx->ctrl_tx_done[k]) < max_pending) {
            return true;
        }
        if (now_us() - t0 > K3_RX_TIMEOUT_US) {
            fprintf(stderr, "[k3] ctrl SCQ drain timeout on %s\n", ctx->hca[k].name);
            return false;
        }
        _mm_pause();
    } while (true);
}

static bool ctrl_rdma_post_wimm(ggml_cuda_k3_ctx * ctx, int k, void * la, uint64_t ra, uint32_t bytes, uint32_t imm) {
    const int max_pending = (bytes > ctx->ctrl_max_inline[k]) ? 4 : 48;
    if ((int32_t)(ctx->ctrl_tx_posted[k] - ctx->ctrl_tx_done[k]) >= max_pending) {
        if (!ctrl_rdma_drain_scq(ctx, k, max_pending)) {
            return false;
        }
    } else if (ctx->ctrl_tx_inflight[k] >= 4) {
        if (!ctrl_rdma_drain_scq(ctx, k, 64)) {
            return false;
        }
    }
    ctx->ctrl_tx_posted[k]++;
    ibv_sge sge{ (uint64_t)la, bytes, ctx->ctrl_mr_tx[k]->lkey };
    ibv_send_wr wr{};
    wr.wr_id = ((uint64_t)ctx->ctrl_tx_posted[k] << 32) | imm;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data = imm;
    wr.wr.rdma.remote_addr = ra;
    wr.wr.rdma.rkey = ctx->ctrl_remote[k].rkey;
    wr.send_flags = IBV_SEND_SIGNALED;
    ctx->ctrl_tx_inflight[k]++;
    if (bytes <= ctx->ctrl_max_inline[k]) {
        wr.send_flags |= IBV_SEND_INLINE;
    }
    ibv_send_wr * bad = nullptr;
    if (ibv_post_send(ctx->ctrl_qp[k], &wr, &bad) != 0) {
        fprintf(stderr, "[k3] ctrl ibv_post_send(%s) failed: %s\n", ctx->hca[k].name, strerror(errno));
        return false;
    }
    return true;
}

static bool ctrl_rdma_wait_imm(ggml_cuda_k3_ctx * ctx, int k, uint32_t want_imm, int sleep_us, bool allow_idle_wait) {
    ibv_wc wc{};
    uint64_t spins = 0;
    const double t0 = now_us();
    int cur_sleep_us = sleep_us;

    auto handle_wc = [&]() -> bool {
        if (wc.status != IBV_WC_SUCCESS) {
            fprintf(stderr, "[k3] ctrl RCQ error on %s: status=%d (%s)\n",
                    ctx->hca[k].name, (int)wc.status, ibv_wc_status_str(wc.status));
            return false;
        }
        if (--ctx->ctrl_rx_posted[k] < 96) {
            if (!ctrl_rdma_post_recvs(ctx, k, 96)) {
                return false;
            }
        }
        if (wc.imm_data != want_imm) {
            fprintf(stderr, "[k3] ctrl RCQ imm mismatch on %s: got=0x%08x want=0x%08x\n",
                    ctx->hca[k].name, wc.imm_data, want_imm);
            return false;
        }
        return true;
    };

    while (true) {
        const int n = ibv_poll_cq(ctx->ctrl_rcq[k], 1, &wc);
        if (n < 0) {
            fprintf(stderr, "[k3] ctrl ibv_poll_cq(rcq %s) failed\n", ctx->hca[k].name);
            return false;
        }
        if (n == 1) {
            return handle_wc();
        }
        if (allow_idle_wait && ctx->stop.load(std::memory_order_relaxed)) {
            return false;
        }
        const uint64_t spin_limit = (allow_idle_wait && ctx->cfg.auto_idle && !ctx->spin_want_active.load(std::memory_order_acquire))
            ? 2000ULL
            : 200000ULL;
        if (++spins < spin_limit) {
            _mm_pause();
        } else if (allow_idle_wait) {
            if (ctx->ctrl_rch[k] != nullptr && ctx->cfg.auto_idle) {
                if (ibv_req_notify_cq(ctx->ctrl_rcq[k], 0) == 0) {
                    const int n2 = ibv_poll_cq(ctx->ctrl_rcq[k], 1, &wc);
                    if (n2 < 0) {
                        fprintf(stderr, "[k3] ctrl ibv_poll_cq(rcq %s) failed\n", ctx->hca[k].name);
                        return false;
                    }
                    if (n2 == 1) {
                        return handle_wc();
                    }
                    struct pollfd pfd{};
                    pfd.fd = ctx->ctrl_rch[k]->fd;
                    pfd.events = POLLIN;
                    const int pr = poll(&pfd, 1, 200);
                    if (pr > 0) {
                        ibv_cq * ev_cq = nullptr;
                        void *   ev_ctx = nullptr;
                        while (ibv_get_cq_event(ctx->ctrl_rch[k], &ev_cq, &ev_ctx) == 0) {
                            ibv_ack_cq_events(ev_cq, 1);
                        }
                        spins = 0;
                        continue;
                    }
                    if (pr == 0 || errno == EINTR) {
                        if (ctx->stop.load(std::memory_order_relaxed)) {
                            return false;
                        }
                        continue;
                    }
                }
                usleep(2000);
            } else {
                usleep((useconds_t)cur_sleep_us);
                if (ctx->cfg.auto_idle && cur_sleep_us < 2000) {
                    cur_sleep_us = std::min(2000, cur_sleep_us * 2);
                }
            }
        } else {
            if (now_us() - t0 > (double)K3_CTRL_TIMEOUT_S * 1.0e6) {
                fprintf(stderr, "[k3] ctrl RCQ wait timeout on %s (want=0x%08x)\n", ctx->hca[k].name, want_imm);
                return false;
            }
            usleep((useconds_t)sleep_us);
        }
    }
}

static bool ctrl_rdma_init(ggml_cuda_k3_ctx * ctx) {
    if (!ctx->cfg.ctrl_rdma) {
        return false;
    }
    const int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    if (posix_memalign((void **)&ctx->ctrl_tx_buf, 4096, K3_CTRL_TX_TOTAL_BYTES) != 0 || !ctx->ctrl_tx_buf) {
        ctrl_rdma_destroy(ctx);
        return false;
    }
    memset(ctx->ctrl_tx_buf, 0, K3_CTRL_TX_TOTAL_BYTES);
    for (int k = 0; k < 2; ++k) {
        if (posix_memalign((void **)&ctx->ctrl_rx_buf[k], 4096, K3_CTRL_RX_TOTAL_BYTES) != 0 || !ctx->ctrl_rx_buf[k]) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
        memset(ctx->ctrl_rx_buf[k], 0, K3_CTRL_RX_TOTAL_BYTES);
        k3_hca & h = ctx->hca[k];
        ctx->ctrl_rch[k] = ibv_create_comp_channel(h.ctx);
        if (ctx->ctrl_rch[k]) {
            const int fl = fcntl(ctx->ctrl_rch[k]->fd, F_GETFL);
            if (fl >= 0 && fcntl(ctx->ctrl_rch[k]->fd, F_SETFL, fl | O_NONBLOCK) != 0) {
                fprintf(stderr, "[k3] warn: ctrl comp_channel fcntl O_NONBLOCK(%s) failed: %s\n", h.name, strerror(errno));
                ibv_destroy_comp_channel(ctx->ctrl_rch[k]);
                ctx->ctrl_rch[k] = nullptr;
            }
        } else {
            fprintf(stderr, "[k3] warn: ctrl ibv_create_comp_channel(%s) failed: %s\n", h.name, strerror(errno));
        }
        ctx->ctrl_scq[k] = ibv_create_cq(h.ctx, 128, nullptr, nullptr, 0);
        ctx->ctrl_rcq[k] = ibv_create_cq(h.ctx, 256, nullptr, ctx->ctrl_rch[k], 0);
        if (!ctx->ctrl_scq[k] || !ctx->ctrl_rcq[k]) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
        ctx->ctrl_mr_tx[k] = ibv_reg_mr(h.pd, ctx->ctrl_tx_buf, K3_CTRL_TX_TOTAL_BYTES, acc);
        ctx->ctrl_mr_rx[k] = ibv_reg_mr(h.pd, ctx->ctrl_rx_buf[k], K3_CTRL_RX_TOTAL_BYTES, acc);
        if (!ctx->ctrl_mr_tx[k] || !ctx->ctrl_mr_rx[k]) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
        ibv_qp_init_attr init{};
        init.send_cq = ctx->ctrl_scq[k];
        init.recv_cq = ctx->ctrl_rcq[k];
        init.qp_type = IBV_QPT_RC;
        init.cap.max_send_wr = 64;
        init.cap.max_recv_wr = 256;
        init.cap.max_send_sge = 1;
        init.cap.max_recv_sge = 1;
        init.cap.max_inline_data = 96;
        ctx->ctrl_qp[k] = ibv_create_qp(h.pd, &init);
        if (!ctx->ctrl_qp[k]) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
        ctx->ctrl_max_inline[k] = init.cap.max_inline_data;

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        attr.pkey_index = 0;
        attr.qp_access_flags = acc;
        if (ibv_modify_qp(ctx->ctrl_qp[k], &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            fprintf(stderr, "[k3] ctrl ibv_modify_qp INIT(%s) failed: %s\n", h.name, strerror(errno));
            ctrl_rdma_destroy(ctx);
            return false;
        }
        ctx->ctrl_local[k].qpn     = ctx->ctrl_qp[k]->qp_num;
        ctx->ctrl_local[k].psn     = 7000u + 29u * (uint32_t)h.peer_rank;
        ctx->ctrl_local[k].rkey    = ctx->ctrl_mr_rx[k]->rkey;
        ctx->ctrl_local[k].rx_addr = (uint64_t)ctx->ctrl_rx_buf[k];
        ctx->ctrl_local[k].gid     = h.local.gid;
    }

    for (int k = 0; k < 2; ++k) {
        if (write_all(ctx->ctrl_fd[k], &ctx->ctrl_local[k], sizeof(k3_ctrl_qp_info)) != 0) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
    }
    for (int k = 0; k < 2; ++k) {
        if (read_all(ctx->ctrl_fd[k], &ctx->ctrl_remote[k], sizeof(k3_ctrl_qp_info)) != 0) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
        k3_hca & h = ctx->hca[k];
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = IBV_MTU_4096;
        a.dest_qp_num = ctx->ctrl_remote[k].qpn;
        a.rq_psn = ctx->ctrl_remote[k].psn;
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer = 12;
        a.ah_attr.is_global = 1;
        a.ah_attr.port_num = 1;
        a.ah_attr.grh.dgid = ctx->ctrl_remote[k].gid;
        a.ah_attr.grh.sgid_index = h.gid_idx;
        a.ah_attr.grh.hop_limit = 64;
        if (ibv_modify_qp(ctx->ctrl_qp[k], &a,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            fprintf(stderr, "[k3] ctrl ibv_modify_qp RTR(%s) failed: %s\n", h.name, strerror(errno));
            ctrl_rdma_destroy(ctx);
            return false;
        }
        if (!ctrl_rdma_post_recvs(ctx, k, 192)) {
            ctrl_rdma_destroy(ctx);
            return false;
        }
        memset(&a, 0, sizeof(a));
        a.qp_state = IBV_QPS_RTS;
        a.sq_psn = ctx->ctrl_local[k].psn;
        a.timeout = 14;
        a.retry_cnt = 7;
        a.rnr_retry = 7;
        a.max_rd_atomic = 1;
        if (ibv_modify_qp(ctx->ctrl_qp[k], &a,
                IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            fprintf(stderr, "[k3] ctrl ibv_modify_qp RTS(%s) failed: %s\n", h.name, strerror(errno));
            ctrl_rdma_destroy(ctx);
            return false;
        }
    }
    if (!tcp_barrier_pair(ctx->ctrl_fd[0], ctx->ctrl_fd[1], 0x4B330003u)) {
        ctrl_rdma_destroy(ctx);
        return false;
    }
    ctx->ctrl_rdma_ok = true;
    return true;
}

ggml_cuda_k3_ctx * ggml_cuda_k3_init(int dev0, int dev1) {
    const k3_env_cfg cfg = read_env_cfg();
    if (cfg.rank < 0 || cfg.rank >= 3) {
        return nullptr;
    }
    if (cfg.peers.size() < 3) {
        fprintf(stderr, "[k3] GGML_CUDA_K3_PEERS must contain 3 comma-separated IPs\n");
        return nullptr;
    }
    if (dev0 == dev1) {
        fprintf(stderr, "[k3] dev0 and dev1 must be distinct (got %d)\n", dev0);
        return nullptr;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);

    // Enable mapped host + spin schedule on both GPUs (tolerate active process flag error).
    for (int d : { dev0, dev1 }) {
        if (cudaSetDevice(d) != cudaSuccess) {
            fprintf(stderr, "[k3] cudaSetDevice(%d) failed\n", d);
            restore_device(prev_dev);
            return nullptr;
        }
        const cudaError_t fe = cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleSpin);
        if (fe != cudaSuccess && fe != cudaErrorSetOnActiveProcess) {
            fprintf(stderr, "[k3] cudaSetDeviceFlags(%d) failed: %s\n", d, cudaGetErrorString(fe));
            restore_device(prev_dev);
            return nullptr;
        }
        if (fe == cudaErrorSetOnActiveProcess) {
            cudaGetLastError();
        }
    }

    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, dev0, dev1);
    cudaDeviceCanAccessPeer(&can10, dev1, dev0);
    if (!can01 || !can10) {
        fprintf(stderr, "[k3] bidirectional P2P not supported between dev %d and %d (%d/%d)\n", dev0, dev1, can01, can10);
        restore_device(prev_dev);
        return nullptr;
    }
    auto enable_p2p = [](int src, int dst) -> bool {
        if (cudaSetDevice(src) != cudaSuccess) return false;
        const cudaError_t e = cudaDeviceEnablePeerAccess(dst, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            return true;
        }
        if (e != cudaSuccess) {
            fprintf(stderr, "[k3] cudaDeviceEnablePeerAccess(%d->%d) failed: %s\n", src, dst, cudaGetErrorString(e));
            return false;
        }
        return true;
    };
    if (!enable_p2p(dev0, dev1) || !enable_p2p(dev1, dev0)) {
        restore_device(prev_dev);
        return nullptr;
    }

    ggml_cuda_k3_ctx * ctx = new ggml_cuda_k3_ctx();
    ctx->cfg = cfg;
    ctx->dev0 = dev0;
    ctx->dev1 = dev1;
    int pi = 0;
    for (int r = 0; r < 3; ++r) {
        if (r != cfg.rank) {
            ctx->peers[pi++] = r;
        }
    }

    auto fail_init = [&](const char * msg) -> ggml_cuda_k3_ctx * {
        if (msg) {
            fprintf(stderr, "[k3] init failed: %s\n", msg);
        }
        ggml_cuda_k3_free(ctx);
        restore_device(prev_dev);
        return nullptr;
    };

    // Dedicated non-blocking DMA streams and events
    if (cudaSetDevice(dev0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx->comm0, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx->h2d0, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_c0, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_h2d0, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->evs0, cudaEventDisableTiming) != cudaSuccess) {
        return fail_init("dev0 stream/event creation");
    }
    for (int i = 0; i < K3_MAX_SUB * 2; ++i) {
        if (cudaEventCreateWithFlags(&ctx->ev0[i], cudaEventDisableTiming) != cudaSuccess) {
            return fail_init("dev0 sub event creation");
        }
    }
    for (int i = 0; i < K3_MAX_SUB; ++i) {
        if (cudaEventCreateWithFlags(&ctx->evs0_sub[i], cudaEventDisableTiming) != cudaSuccess) {
            return fail_init("dev0 self sub event creation");
        }
    }
    if (cudaSetDevice(dev1) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx->comm1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx->h2d1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_c1, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_h2d1, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->evs1, cudaEventDisableTiming) != cudaSuccess) {
        return fail_init("dev1 stream/event creation");
    }
    for (int i = 0; i < K3_MAX_SUB * 2; ++i) {
        if (cudaEventCreateWithFlags(&ctx->ev1[i], cudaEventDisableTiming) != cudaSuccess) {
            return fail_init("dev1 sub event creation");
        }
    }
    for (int i = 0; i < K3_MAX_SUB; ++i) {
        if (cudaEventCreateWithFlags(&ctx->evs1_sub[i], cudaEventDisableTiming) != cudaSuccess) {
            return fail_init("dev1 self sub event creation");
        }
    }

    // Host-mapped pinned buffers — pin temporarily to NUMA 0 (cfg.cpu_core) and fault all pages there.
    cudaSetDevice(dev0);
    cpu_set_t orig_set;
    const bool have_orig_aff = (sched_getaffinity(0, sizeof(orig_set), &orig_set) == 0);
    if (have_orig_aff && cfg.cpu_core >= 0) {
        pin_cpu(cfg.cpu_core);
    }
    const size_t slots_sz = K3_SMALL_SLOTS * sizeof(k3_small_slot);
    const bool alloc_ok =
        cudaHostAlloc(&ctx->h_slots,   slots_sz,           cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_rx_s[0], K3_SMALL_RX_BYTES,  cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_rx_s[1], K3_SMALL_RX_BYTES,  cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_tx0_l,   K3_LARGE_TX_BYTES,  cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_tx1_l,   K3_LARGE_TX_BYTES,  cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_sum_l,   K3_LARGE_CHUNK_MAX, cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_rx_l[0], K3_LARGE_RX_BYTES,  cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&ctx->h_rx_l[1], K3_LARGE_RX_BYTES,  cudaHostAllocMapped) == cudaSuccess;
    if (alloc_ok) {
        memset(ctx->h_slots,   0, slots_sz);
        memset(ctx->h_rx_s[0], 0, K3_SMALL_RX_BYTES);
        memset(ctx->h_rx_s[1], 0, K3_SMALL_RX_BYTES);
        memset(ctx->h_tx0_l,   0, K3_LARGE_TX_BYTES);
        memset(ctx->h_tx1_l,   0, K3_LARGE_TX_BYTES);
        memset(ctx->h_sum_l,   0, K3_LARGE_CHUNK_MAX);
        memset(ctx->h_rx_l[0], 0, K3_LARGE_RX_BYTES);
        memset(ctx->h_rx_l[1], 0, K3_LARGE_RX_BYTES);
    }
    if (have_orig_aff && cfg.cpu_core >= 0) {
        sched_setaffinity(0, sizeof(orig_set), &orig_set);
    }
    if (!alloc_ok) {
        return fail_init("cudaHostAlloc mapped buffers");
    }
    if (cudaHostGetDevicePointer(&ctx->d_slots0, ctx->h_slots, 0) != cudaSuccess) {
        return fail_init("cudaHostGetDevicePointer(slots0)");
    }

    // Device-side sequence counters and local polling flags
    if (cudaSetDevice(dev0) != cudaSuccess ||
        cudaMalloc(&ctx->d0_seq, 64) != cudaSuccess ||
        cudaMalloc(&ctx->d0_bd, 64) != cudaSuccess ||
        cudaMalloc(&ctx->d0_arr_cnt, 64) != cudaSuccess ||
        cudaMalloc(&ctx->d0_peer_ready_dev, 64) != cudaSuccess ||
        cudaMemset(ctx->d0_seq, 0, 64) != cudaSuccess ||
        cudaMemset(ctx->d0_bd, 0, 64) != cudaSuccess ||
        cudaMemset(ctx->d0_arr_cnt, 0, 64) != cudaSuccess ||
        cudaMemset(ctx->d0_peer_ready_dev, 0, 64) != cudaSuccess) {
        return fail_init("dev0 device flags alloc");
    }
    if (ctx->cfg.small_mode == K3_SMALL_P2P_PUSH) {
        int p2p_can10 = 0;
        cudaDeviceCanAccessPeer(&p2p_can10, dev1, dev0);
        const bool p2p_en_ok = p2p_can10 && enable_p2p(dev1, dev0);
        const size_t p2p_buf_sz = K3_SMALL_SLOTS * K3_SMALL_SLOT_MAX_BYTES;
        bool p2p_ok = p2p_en_ok && cudaSetDevice(dev0) == cudaSuccess;
        if (p2p_ok) {
            p2p_ok =
                cudaMalloc(&ctx->d0_p2p_buf, p2p_buf_sz) == cudaSuccess &&
                cudaMalloc(&ctx->d0_p2p_ready, 64) == cudaSuccess &&
                cudaMemset(ctx->d0_p2p_buf, 0, p2p_buf_sz) == cudaSuccess &&
                cudaMemset(ctx->d0_p2p_ready, 0, 64) == cudaSuccess;
        }
        if (!p2p_ok) {
            const cudaError_t err = cudaGetLastError();
            fprintf(stderr, "[k3] warn: small_mode=p2p_push unavailable (can10=%d err=%s), falling back to direct2\n",
                    p2p_can10, cudaGetErrorString(err));
            cudaSetDevice(dev0);
            if (ctx->d0_p2p_buf) {
                cudaFree(ctx->d0_p2p_buf);
                ctx->d0_p2p_buf = nullptr;
            }
            if (ctx->d0_p2p_ready) {
                cudaFree(ctx->d0_p2p_ready);
                ctx->d0_p2p_ready = nullptr;
            }
            ctx->cfg.small_mode = K3_SMALL_DIRECT2;
        }
    }
    if (cudaSetDevice(dev1) != cudaSuccess ||
        cudaHostGetDevicePointer(&ctx->d_slots1, ctx->h_slots, 0) != cudaSuccess ||
        cudaMalloc(&ctx->d1_seq, 64) != cudaSuccess ||
        cudaMalloc(&ctx->d1_arr_cnt, 64) != cudaSuccess ||
        cudaMalloc(&ctx->d1_done_dev, 64) != cudaSuccess ||
        cudaMemset(ctx->d1_seq, 0, 64) != cudaSuccess ||
        cudaMemset(ctx->d1_arr_cnt, 0, 64) != cudaSuccess ||
        cudaMemset(ctx->d1_done_dev, 0, 64) != cudaSuccess) {
        return fail_init("dev1 device flags alloc");
    }

    const bool want_dual_numa =
        ctx->cfg.small_dual_numa &&
        (ctx->cfg.small_mode == K3_SMALL_AUTO || ctx->cfg.small_mode == K3_SMALL_DIRECT2);
    if (!want_dual_numa) {
        ctx->cfg.small_dual_numa = false;
    } else {
        cudaError_t d2_err = cudaSuccess;
        if (have_orig_aff && cfg.r2_cpu >= 0) {
            pin_cpu(cfg.r2_cpu);
        }
        cudaSetDevice(dev0);
        d2_err = cudaHostAlloc(&ctx->h_d2_slots, slots_sz, cudaHostAllocMapped | cudaHostAllocPortable);
        const bool d2_host_ok = (d2_err == cudaSuccess && ctx->h_d2_slots != nullptr);
        if (d2_host_ok) {
            memset(ctx->h_d2_slots, 0, slots_sz);
        }
        if (have_orig_aff && cfg.r2_cpu >= 0) {
            sched_setaffinity(0, sizeof(orig_set), &orig_set);
        }

        const size_t meta_sz = K3_SMALL_SLOTS * sizeof(k3_r2_meta);
        void * meta_ptr = nullptr;
        int meta_rc = 0;
        if (d2_host_ok) {
            if (have_orig_aff && cfg.cpu_core >= 0) {
                pin_cpu(cfg.cpu_core);
            }
            meta_rc = posix_memalign(&meta_ptr, 64, meta_sz);
            if (meta_rc == 0 && meta_ptr != nullptr) {
                memset(meta_ptr, 0, meta_sz);
                ctx->h_r2_meta = (k3_r2_meta *)meta_ptr;
            }
            if (have_orig_aff && cfg.cpu_core >= 0) {
                sched_setaffinity(0, sizeof(orig_set), &orig_set);
            }
        }
        const bool meta_ok = (ctx->h_r2_meta != nullptr);
        bool d2_ok = d2_host_ok && meta_ok;
        if (d2_ok) {
            cudaSetDevice(dev0);
            d2_err = cudaHostGetDevicePointer(&ctx->d_d2_slots0, ctx->h_d2_slots, 0);
            if (d2_err != cudaSuccess) {
                d2_ok = false;
            }
        }
        if (d2_ok) {
            cudaSetDevice(dev1);
            d2_err = cudaHostGetDevicePointer(&ctx->d_d2_slots1, ctx->h_d2_slots, 0);
            if (d2_err != cudaSuccess) {
                d2_ok = false;
            }
        }
        if (!d2_ok) {
            if (d2_err != cudaSuccess) {
                cudaGetLastError();
            }
            fprintf(stderr,
                    "[k3] warn: dual_numa alloc failed (d2_host=%d meta_rc=%d cuda_err=%s), falling back to dual_numa=0\n",
                    (int)d2_host_ok, meta_rc, cudaGetErrorString(d2_err));
            if (ctx->h_d2_slots) {
                cudaFreeHost(ctx->h_d2_slots);
                ctx->h_d2_slots = nullptr;
            }
            ctx->d_d2_slots0 = nullptr;
            ctx->d_d2_slots1 = nullptr;
            if (ctx->h_r2_meta) {
                free(ctx->h_r2_meta);
                ctx->h_r2_meta = nullptr;
            }
            ctx->cfg.small_dual_numa = false;
        }
        cudaSetDevice(dev1);
    }

    cudaDeviceSynchronize();
    cudaSetDevice(dev0);
    cudaDeviceSynchronize();

    // Open ibverbs HCAs & register MRs
    int n_ib = 0;
    ibv_device ** ib_list = ibv_get_device_list(&n_ib);
    if (!ib_list || n_ib == 0) {
        if (ib_list) ibv_free_device_list(ib_list);
        return fail_init("no ibverbs devices found");
    }
    bool hca_ok = true;
    for (int k = 0; k < 2 && hca_ok; ++k) {
        const char * dn = k3_hca_name(cfg.rank, ctx->peers[k]);
        hca_ok = init_hca(ctx->hca[k], ib_list, n_ib, dn, ctx->peers[k],
                          ctx->h_slots, slots_sz,
                          ctx->h_rx_s[k], K3_SMALL_RX_BYTES,
                          ctx->h_tx0_l, K3_LARGE_TX_BYTES,
                          ctx->h_rx_l[k], K3_LARGE_RX_BYTES,
                          ctx->h_sum_l, K3_LARGE_CHUNK_MAX);
    }
    ibv_free_device_list(ib_list);
    if (!hca_ok) {
        return fail_init("ibverbs HCA init");
    }

    // RDMA QP handshake over base_port (closed after barrier)
    int hs_fd[2]{ -1, -1 };
    if (!tcp_connect_mesh(cfg.rank, cfg.peers, cfg.base_port, ctx->peers, hs_fd, false)) {
        return fail_init("RDMA handshake TCP mesh");
    }
    bool hs_ok = true;
    for (int k = 0; k < 2 && hs_ok; ++k) {
        if (write_all(hs_fd[k], &ctx->hca[k].local, sizeof(k3_qp_info)) != 0) {
            hs_ok = false;
        }
    }
    for (int k = 0; k < 2 && hs_ok; ++k) {
        if (read_all(hs_fd[k], &ctx->hca[k].remote, sizeof(k3_qp_info)) != 0 || !connect_hca(ctx->hca[k])) {
            hs_ok = false;
        }
    }
    if (hs_ok) {
        hs_ok = tcp_barrier_pair(hs_fd[0], hs_fd[1], 0x4B330001u);
    }
    for (int k = 0; k < 2; ++k) {
        if (hs_fd[k] >= 0) close(hs_fd[k]);
    }
    if (!hs_ok) {
        return fail_init("RDMA QP exchange/connect");
    }

    // Dedicated TCP_NODELAY control mesh on base_port + 10
    if (!tcp_connect_mesh(cfg.rank, cfg.peers, cfg.base_port + 10, ctx->peers, ctx->ctrl_fd, true)) {
        return fail_init("control TCP mesh");
    }
    if (!tcp_barrier_pair(ctx->ctrl_fd[0], ctx->ctrl_fd[1], 0x4B330002u)) {
        return fail_init("control TCP mesh barrier");
    }
    if (ctx->cfg.ctrl_rdma && !ctrl_rdma_init(ctx)) {
        fprintf(stderr, "[k3] warn: ctrl_rdma init failed; falling back to TCP control mesh\n");
    }

    if (ctx->cfg.small_dual_numa) {
        ctx->r2_thread = std::thread(k3_r2_main, ctx);
    }
    ctx->spin_thread = std::thread(k3_spin_main, ctx);

    const char * smode_str = "auto(direct2)";
    if (ctx->cfg.small_mode == K3_SMALL_1BLK)          smode_str = "1blk";
    else if (ctx->cfg.small_mode == K3_SMALL_MBLK)     smode_str = "mblk";
    else if (ctx->cfg.small_mode == K3_SMALL_DIRECT2)  smode_str = "direct2";
    else if (ctx->cfg.small_mode == K3_SMALL_P2P_PUSH) smode_str = "p2p_push";

    fprintf(stderr,
            "[k3] init OK rank=%d dev=(%d,%d) hca=(%s->r%d, %s->r%d) cpu=%d fp16_wire=%d q8_wire=%d dual_dma=%d small_mode=%s small_max=%zu r3_nt=%d dual_numa=%d dual_numa_mblk=%d r2_cpu=%d r2_nt=%d direct2_mblk=%d(%d@>=%zu) sub=%zu ctrl_rdma=%d auto_idle=%d port=%d/%d\n",
            cfg.rank, dev0, dev1,
            ctx->hca[0].name, ctx->hca[0].peer_rank,
            ctx->hca[1].name, ctx->hca[1].peer_rank,
            cfg.cpu_core, (int)cfg.fp16_wire, (int)cfg.q8_wire, (int)cfg.dual_dma, smode_str, cfg.small_max_bytes,
            (int)ctx->cfg.small_r3_nt,
            (int)ctx->cfg.small_dual_numa, (int)ctx->cfg.dual_numa_mblk, ctx->cfg.r2_cpu, (int)ctx->cfg.dual_numa_r2_nt,
            (int)cfg.direct2_mblk, cfg.direct2_mblk_blocks, cfg.direct2_mblk_min_bytes,
            cfg.sub_bytes, (int)ctx->ctrl_rdma_ok, (int)ctx->cfg.auto_idle,
            cfg.base_port, cfg.base_port + 10);

    restore_device(prev_dev);
    return ctx;
}

ggml_cuda_k3_ctx * ggml_cuda_k3_get_or_init(int dev0, int dev1) {
    std::lock_guard<std::mutex> lock(g_k3_singleton_mu);
    if (g_k3_singleton) {
        return g_k3_singleton;
    }
    g_k3_singleton = ggml_cuda_k3_init(dev0, dev1);
    return g_k3_singleton;
}

void ggml_cuda_k3_free(ggml_cuda_k3_ctx * ctx) {
    if (!ctx) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_k3_singleton_mu);
        if (g_k3_singleton == ctx) {
            g_k3_singleton = nullptr;
        }
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);

    {
        std::lock_guard<std::mutex> lock(ctx->spin_mu);
        ctx->stop.store(true, std::memory_order_release);
    }
    ctx->spin_cv.notify_all();
    if (ctx->spin_thread.joinable()) {
        ctx->spin_thread.join();
    }
    if (ctx->r2_thread.joinable()) {
        ctx->r2_thread.join();
    }

    // Drain streams before freeing buffers
    if (ctx->comm0) {
        cudaSetDevice(ctx->dev0);
        cudaStreamSynchronize(ctx->comm0);
    }
    if (ctx->h2d0) {
        cudaSetDevice(ctx->dev0);
        cudaStreamSynchronize(ctx->h2d0);
    }
    if (ctx->comm1) {
        cudaSetDevice(ctx->dev1);
        cudaStreamSynchronize(ctx->comm1);
    }
    if (ctx->h2d1) {
        cudaSetDevice(ctx->dev1);
        cudaStreamSynchronize(ctx->h2d1);
    }

    ctrl_rdma_destroy(ctx);
    for (int k = 0; k < 2; ++k) {
        destroy_hca(ctx->hca[k]);
        if (ctx->ctrl_fd[k] >= 0) {
            close(ctx->ctrl_fd[k]);
            ctx->ctrl_fd[k] = -1;
        }
    }

    cudaSetDevice(ctx->dev0);
    if (ctx->d0_f16_tmp)        cudaFree(ctx->d0_f16_tmp);
    if (ctx->d0_seq)            cudaFree(ctx->d0_seq);
    if (ctx->d0_bd)             cudaFree(ctx->d0_bd);
    if (ctx->d0_arr_cnt)        cudaFree(ctx->d0_arr_cnt);
    if (ctx->d0_peer_ready_dev) cudaFree(ctx->d0_peer_ready_dev);
    if (ctx->d0_p2p_buf)        cudaFree(ctx->d0_p2p_buf);
    if (ctx->d0_p2p_ready)      cudaFree(ctx->d0_p2p_ready);
    if (ctx->ev_c0)             cudaEventDestroy(ctx->ev_c0);
    if (ctx->ev_h2d0)           cudaEventDestroy(ctx->ev_h2d0);
    if (ctx->evs0)              cudaEventDestroy(ctx->evs0);
    for (int i = 0; i < K3_MAX_SUB * 2; ++i) {
        if (ctx->ev0[i]) cudaEventDestroy(ctx->ev0[i]);
    }
    for (int i = 0; i < K3_MAX_SUB; ++i) {
        if (ctx->evs0_sub[i]) cudaEventDestroy(ctx->evs0_sub[i]);
    }
    if (ctx->comm0) cudaStreamDestroy(ctx->comm0);
    if (ctx->h2d0)  cudaStreamDestroy(ctx->h2d0);

    cudaSetDevice(ctx->dev1);
    if (ctx->d1_f16_tmp)  cudaFree(ctx->d1_f16_tmp);
    if (ctx->d1_seq)      cudaFree(ctx->d1_seq);
    if (ctx->d1_arr_cnt)  cudaFree(ctx->d1_arr_cnt);
    if (ctx->d1_done_dev) cudaFree(ctx->d1_done_dev);
    if (ctx->ev_c1)       cudaEventDestroy(ctx->ev_c1);
    if (ctx->ev_h2d1)     cudaEventDestroy(ctx->ev_h2d1);
    if (ctx->evs1)        cudaEventDestroy(ctx->evs1);
    for (int i = 0; i < K3_MAX_SUB * 2; ++i) {
        if (ctx->ev1[i]) cudaEventDestroy(ctx->ev1[i]);
    }
    for (int i = 0; i < K3_MAX_SUB; ++i) {
        if (ctx->evs1_sub[i]) cudaEventDestroy(ctx->evs1_sub[i]);
    }
    if (ctx->comm1) cudaStreamDestroy(ctx->comm1);
    if (ctx->h2d1)  cudaStreamDestroy(ctx->h2d1);

    if (ctx->h_slots)    cudaFreeHost(ctx->h_slots);
    if (ctx->h_d2_slots) cudaFreeHost(ctx->h_d2_slots);
    if (ctx->h_r2_meta)  free(ctx->h_r2_meta);
    if (ctx->h_rx_s[0]) cudaFreeHost(ctx->h_rx_s[0]);
    if (ctx->h_rx_s[1]) cudaFreeHost(ctx->h_rx_s[1]);
    if (ctx->h_tx0_l)   cudaFreeHost(ctx->h_tx0_l);
    if (ctx->h_tx1_l)   cudaFreeHost(ctx->h_tx1_l);
    if (ctx->h_sum_l)   cudaFreeHost(ctx->h_sum_l);
    if (ctx->h_rx_l[0]) cudaFreeHost(ctx->h_rx_l[0]);
    if (ctx->h_rx_l[1]) cudaFreeHost(ctx->h_rx_l[1]);

    delete ctx;
    restore_device(prev_dev);
}

size_t ggml_cuda_k3_small_max_bytes(const ggml_cuda_k3_ctx * ctx) {
    return ctx ? ctx->cfg.small_max_bytes : 0;
}
size_t ggml_cuda_k3_large_max_bytes(const ggml_cuda_k3_ctx * ctx) {
    return ctx ? K3_LARGE_MAX_BYTES : 0;
}
bool ggml_cuda_k3_fp16_wire(const ggml_cuda_k3_ctx * ctx) {
    return ctx ? ctx->cfg.fp16_wire : false;
}

void ggml_cuda_k3_advance_small_seq(ggml_cuda_k3_ctx * ctx, uint32_t delta) {
    if (ctx && delta > 0u) {
        ctx->host_small_seq.fetch_add(delta, std::memory_order_release);
        k3_wake_threads(ctx);
    }
}

void ggml_cuda_k3_set_spin_active(ggml_cuda_k3_ctx * ctx, bool active) {
    if (!ctx || !ctx->cfg.auto_idle) {
        return;
    }
    if (active) {
        k3_wake_threads(ctx);
        return;
    }
    if (!ctx->spin_want_active.load(std::memory_order_relaxed)) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx->spin_mu);
    ctx->spin_want_active.store(false, std::memory_order_release);
}

void ggml_cuda_k3_set_spin_active_global(bool active) {
    std::lock_guard<std::mutex> lock(g_k3_singleton_mu);
    if (g_k3_singleton) {
        ggml_cuda_k3_set_spin_active(g_k3_singleton, active);
    }
}

bool ggml_cuda_k3_allreduce_large_submit(
        ggml_cuda_k3_ctx * ctx,
        const void * d0_in,
        const void * d1_in,
        void * d0_out,
        void * d1_out,
        size_t n_elem,
        bool is_f32,
        cudaStream_t cs0,
        cudaStream_t cs1,
        ggml_cuda_k3_large_req * out_req) {
    if (!ctx || !out_req || ctx->failed.load(std::memory_order_acquire)) {
        return false;
    }
    if (n_elem == 0) {
        *out_req = ggml_cuda_k3_large_req{};
        return true;
    }
    if (!d0_in || !d1_in || !d0_out || !d1_out) {
        return false;
    }
    if (ctx->large_active) {
        fprintf(stderr, "[k3] large_submit called while previous large request still active\n");
        return false;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    int cur_dev = prev_dev;
    auto set_dev = [&](int dev) -> bool {
        if (cur_dev == dev) {
            return true;
        }
        if (cudaSetDevice(dev) != cudaSuccess) {
            return false;
        }
        cur_dev = dev;
        return true;
    };
    auto restore_cur_dev = [&]() {
        if (prev_dev >= 0 && prev_dev != cur_dev) {
            cudaSetDevice(prev_dev);
        }
    };

    const bool use_q8_wire = is_f32 && ctx->cfg.q8_wire &&
                             n_elem >= K3_Q8_MIN_ELEMS && (n_elem % K3_Q8_BLOCK_ELEMS == 0u);
    const bool use_f16_wire = !use_q8_wire && ((!is_f32) || ctx->cfg.fp16_wire);
    size_t n_units = 0;
    size_t unit_bytes = 0;
    size_t chunk_units = 0;
    size_t chunk_bytes = 0;
    size_t sub_units = 0;
    size_t sub_bytes = 0;
    size_t n_sub = 0;

    if (use_q8_wire) {
        n_units = n_elem / K3_Q8_BLOCK_ELEMS;
        unit_bytes = K3_Q8_BLOCK_BYTES;
        chunk_units = (n_units + 2u) / 3u;
        chunk_bytes = chunk_units * K3_Q8_BLOCK_BYTES;
        if (chunk_bytes > K3_LARGE_CHUNK_MAX || n_units * K3_Q8_BLOCK_BYTES > K3_LARGE_MAX_BYTES) {
            fprintf(stderr, "[k3] large q8 tensor exceeds max buffer (%zu > %zu bytes)\n",
                    n_units * K3_Q8_BLOCK_BYTES, K3_LARGE_MAX_BYTES);
            return false;
        }
        sub_units = std::max<size_t>(64u, ctx->cfg.sub_bytes / K3_Q8_BLOCK_BYTES);
        const size_t min_sub_blocks = (chunk_units + (size_t)K3_MAX_SUB - 1u) / (size_t)K3_MAX_SUB;
        if (sub_units < min_sub_blocks) {
            sub_units = min_sub_blocks;
        }
        sub_bytes = sub_units * K3_Q8_BLOCK_BYTES;
        n_sub = (chunk_units + sub_units - 1u) / sub_units;
    } else {
        unit_bytes = use_f16_wire ? 2u : 4u;
        n_units = n_elem;
        const size_t raw_chunk_e = (n_elem + 2u) / 3u;
        chunk_units = ((raw_chunk_e + 15u) / 16u) * 16u;
        chunk_bytes = chunk_units * unit_bytes;
        if (chunk_bytes > K3_LARGE_CHUNK_MAX || n_elem * unit_bytes > K3_LARGE_MAX_BYTES) {
            fprintf(stderr, "[k3] large tensor exceeds max buffer (%zu > %zu bytes)\n",
                    n_elem * unit_bytes, K3_LARGE_MAX_BYTES);
            return false;
        }
        // Clamp effective subchunk size so n_sub <= K3_MAX_SUB and aligned to 16 elements.
        sub_units = std::max<size_t>(16u, (ctx->cfg.sub_bytes / unit_bytes) & ~15u);
        size_t min_sub_elem = (chunk_units + (size_t)K3_MAX_SUB - 1u) / (size_t)K3_MAX_SUB;
        min_sub_elem = ((min_sub_elem + 15u) / 16u) * 16u;
        if (sub_units < min_sub_elem) {
            sub_units = min_sub_elem;
        }
        sub_bytes = sub_units * unit_bytes;
        n_sub = (chunk_units + sub_units - 1u) / sub_units;
    }

    const bool use_p2p_reduce = !use_q8_wire && ctx->cfg.large_p2p_reduce && use_f16_wire;
    const bool need_convert = use_q8_wire || (is_f32 && use_f16_wire);

    cudaStreamCaptureStatus cap0 = cudaStreamCaptureStatusNone;
    cudaStreamCaptureStatus cap1 = cudaStreamCaptureStatusNone;
    if (!use_p2p_reduce && prev_dev == ctx->dev1) {
        set_dev(ctx->dev1);
        cudaStreamIsCapturing(cs1, &cap1);
        set_dev(ctx->dev0);
        cudaStreamIsCapturing(cs0, &cap0);
    } else {
        set_dev(ctx->dev0);
        cudaStreamIsCapturing(cs0, &cap0);
        set_dev(ctx->dev1);
        cudaStreamIsCapturing(cs1, &cap1);
    }
    if (cap0 != cudaStreamCaptureStatusNone || cap1 != cudaStreamCaptureStatusNone) {
        restore_cur_dev();
        return false;
    }

    const void * src0 = d0_in;
    const void * src1 = d1_in;
    void * dst0 = d0_out;
    void * dst1 = d1_out;
    if (use_p2p_reduce || need_convert) {
        const size_t wire_bytes = use_q8_wire ? (n_units * K3_Q8_BLOCK_BYTES) : (n_elem * 2u);
        if (!ensure_f16_tmp(ctx, wire_bytes)) {
            restore_cur_dev();
            return false;
        }
    }

    auto chunk_len_units = [&](int r) -> size_t {
        const size_t s = std::min((size_t)r * chunk_units, n_units);
        const size_t e = std::min((size_t)(r + 1) * chunk_units, n_units);
        return e - s;
    };

    // Batched per-device zero-SM parallel DMA D2H:
    // coalesce intermediate subchunks (k=0, k=1, self) into 1 event (ev_sub[si]);
    // keep final subchunk peer event (ev_peer[si*2]) separate from self (ev_sub[si])
    // so final RS TX hits the wire immediately without waiting for self D2H.
    const int rank = ctx->cfg.rank;
    const size_t self_len_u = chunk_len_units(rank);
    const size_t pr_len_u[2] = {
        chunk_len_units(ctx->hca[0].peer_rank),
        chunk_len_units(ctx->hca[1].peer_rank),
    };
    auto enqueue_dev_d2h = [&](const void * src, uint8_t * dst_host, cudaStream_t comm,
                               cudaEvent_t * ev_peer, cudaEvent_t * ev_sub) -> bool {
        for (size_t si = 0; si < n_sub; ++si) {
            const size_t sub_off_u = si * sub_units;
            const size_t off_b = sub_off_u * unit_bytes;
            bool any_peer = false;
            for (int k = 0; k < 2; ++k) {
                if (sub_off_u >= pr_len_u[k]) {
                    continue;
                }
                const int pr = ctx->hca[k].peer_rank;
                const size_t len_b = std::min(sub_units, pr_len_u[k] - sub_off_u) * unit_bytes;
                const size_t buf_off = (size_t)pr * chunk_bytes + off_b;
                if (cudaMemcpyAsync(dst_host + buf_off, (const uint8_t *)src + buf_off, len_b,
                                    cudaMemcpyDeviceToHost, comm) != cudaSuccess) {
                    return false;
                }
                any_peer = true;
            }
            const bool is_last = (si + 1u == n_sub);
            if (is_last && any_peer) {
                if (cudaEventRecord(ev_peer[si * 2u], comm) != cudaSuccess) {
                    return false;
                }
            }
            const bool has_self = (sub_off_u < self_len_u);
            if (has_self) {
                const size_t len_b = std::min(sub_units, self_len_u - sub_off_u) * unit_bytes;
                const size_t buf_off = (size_t)rank * chunk_bytes + off_b;
                if (cudaMemcpyAsync(dst_host + buf_off, (const uint8_t *)src + buf_off, len_b,
                                    cudaMemcpyDeviceToHost, comm) != cudaSuccess) {
                    return false;
                }
            }
            if (is_last ? has_self : (any_peer || has_self)) {
                if (cudaEventRecord(ev_sub[si], comm) != cudaSuccess) {
                    return false;
                }
            }
        }
        return true;
    };

    if (use_p2p_reduce) {
        // Fence comm0 behind BOTH cs0 and cs1 so P2P sum reads fresh GPU0/GPU1 tensors; comm1 still waits on cs1.
        if (!set_dev(ctx->dev1) ||
            cudaEventRecord(ctx->ev_c1, cs1) != cudaSuccess ||
            cudaStreamWaitEvent(ctx->comm1, ctx->ev_c1, 0) != cudaSuccess ||
            (ctx->cfg.dual_dma && cudaStreamWaitEvent(ctx->h2d1, ctx->ev_c1, 0) != cudaSuccess)) {
            restore_cur_dev();
            return false;
        }
        if (!set_dev(ctx->dev0) ||
            cudaEventRecord(ctx->ev_c0, cs0) != cudaSuccess ||
            cudaStreamWaitEvent(ctx->comm0, ctx->ev_c0, 0) != cudaSuccess ||
            cudaStreamWaitEvent(ctx->comm0, ctx->ev_c1, 0) != cudaSuccess ||
            (ctx->cfg.dual_dma && cudaStreamWaitEvent(ctx->h2d0, ctx->ev_c0, 0) != cudaSuccess)) {
            restore_cur_dev();
            return false;
        }
        ggml_cuda_k3_gpu_p2p_sum_to_f16(d0_in, d1_in, ctx->d0_f16_tmp, n_elem, is_f32, ctx->comm0);
        src0 = ctx->d0_f16_tmp;
        if (need_convert) {
            dst0 = ctx->d0_f16_tmp;
            dst1 = ctx->d1_f16_tmp;
        }
        if (!enqueue_dev_d2h(src0, ctx->h_tx0_l, ctx->comm0, ctx->ev0, ctx->evs0_sub)) {
            restore_cur_dev();
            return false;
        }
    } else {
        // Group convert + fence + D2H per device starting on cur_dev to minimize cudaSetDevice calls (2 total).
        auto prep_and_d2h_dev = [&](int dev, const void * d_in, void * tmp,
                                    cudaStream_t cs, cudaStream_t comm, cudaStream_t h2d,
                                    cudaEvent_t ev_c, uint8_t * dst_host,
                                    cudaEvent_t * ev_peer, cudaEvent_t * ev_sub,
                                    const void * & src_out, void * & dst_out) -> bool {
            if (!set_dev(dev)) {
                return false;
            }
            if (use_q8_wire) {
                ggml_cuda_k3_gpu_f32_to_q8_0(d_in, tmp, n_units, cs);
                src_out = tmp;
                dst_out = tmp;
            } else if (need_convert) {
                ggml_cuda_k3_gpu_f32_to_f16(d_in, tmp, n_elem, cs);
                src_out = tmp;
                dst_out = tmp;
            }
            if (cudaEventRecord(ev_c, cs) != cudaSuccess ||
                cudaStreamWaitEvent(comm, ev_c, 0) != cudaSuccess ||
                (ctx->cfg.dual_dma && cudaStreamWaitEvent(h2d, ev_c, 0) != cudaSuccess)) {
                return false;
            }
            return enqueue_dev_d2h(src_out, dst_host, comm, ev_peer, ev_sub);
        };
        const bool ok_devs = (cur_dev == ctx->dev1)
            ? (prep_and_d2h_dev(ctx->dev1, d1_in, ctx->d1_f16_tmp, cs1, ctx->comm1, ctx->h2d1,
                                ctx->ev_c1, ctx->h_tx1_l, ctx->ev1, ctx->evs1_sub, src1, dst1) &&
               prep_and_d2h_dev(ctx->dev0, d0_in, ctx->d0_f16_tmp, cs0, ctx->comm0, ctx->h2d0,
                                ctx->ev_c0, ctx->h_tx0_l, ctx->ev0, ctx->evs0_sub, src0, dst0))
            : (prep_and_d2h_dev(ctx->dev0, d0_in, ctx->d0_f16_tmp, cs0, ctx->comm0, ctx->h2d0,
                                ctx->ev_c0, ctx->h_tx0_l, ctx->ev0, ctx->evs0_sub, src0, dst0) &&
               prep_and_d2h_dev(ctx->dev1, d1_in, ctx->d1_f16_tmp, cs1, ctx->comm1, ctx->h2d1,
                                ctx->ev_c1, ctx->h_tx1_l, ctx->ev1, ctx->evs1_sub, src1, dst1));
        if (!ok_devs) {
            restore_cur_dev();
            return false;
        }
    }

    const uint32_t next_seq = ++ctx->host_large_seq;
    ctx->large_desc.d0_in          = src0;
    ctx->large_desc.d1_in          = src1;
    ctx->large_desc.d0_out         = dst0;
    ctx->large_desc.d1_out         = dst1;
    ctx->large_desc.n_units        = n_units;
    ctx->large_desc.unit_bytes     = unit_bytes;
    ctx->large_desc.chunk_units    = chunk_units;
    ctx->large_desc.chunk_bytes    = chunk_bytes;
    ctx->large_desc.sub_units      = sub_units;
    ctx->large_desc.sub_bytes      = sub_bytes;
    ctx->large_desc.n_sub          = n_sub;
    ctx->large_desc.is_f16         = use_f16_wire ? 1u : 0u;
    ctx->large_desc.is_q8          = use_q8_wire ? 1u : 0u;
    ctx->large_desc.p2p_reduced    = use_p2p_reduce ? 1u : 0u;
    ctx->large_desc.is_allgather   = 0u;
    ctx->large_desc.ag_use_u16     = 0u;
    ctx->large_desc.wait_small_seq = ctx->host_small_seq.load(std::memory_order_relaxed);
    ctx->large_desc.req_seq        = next_seq;
    ctx->large_active              = true;

    out_req->seq       = next_seq;
    out_req->is_f32    = is_f32 ? 1u : 0u;
    out_req->converted = need_convert ? 1u : 0u;
    out_req->pad       = use_q8_wire ? 1u : 0u;
    out_req->n_elem    = n_elem;
    out_req->d0_out    = d0_out;
    out_req->d1_out    = d1_out;

    // Wake NUMA 0 spin thread
    ctx->large_req_seq.store(next_seq, std::memory_order_release);
    k3_wake_threads(ctx);
    restore_cur_dev();
    return true;
}

bool ggml_cuda_k3_allreduce_large_wait(
        ggml_cuda_k3_ctx * ctx,
        ggml_cuda_k3_large_req * req,
        cudaStream_t cs0,
        cudaStream_t cs1) {
    if (!ctx || !req) {
        return false;
    }
    if (req->n_elem == 0 || req->seq == 0) {
        return true;
    }
    while (ctx->large_done_seq.load(std::memory_order_acquire) != req->seq) {
        if (ctx->stop.load(std::memory_order_relaxed)) {
            ctx->large_active = false;
            return false;
        }
        _mm_pause();
    }
    ctx->large_active = false;
    if (ctx->failed.load(std::memory_order_acquire)) {
        return false;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);

    cudaSetDevice(ctx->dev0);
    cudaStreamWaitEvent(cs0, ctx->ev_h2d0, 0);
    if (req->converted) {
        if (req->pad != 0u) {
            ggml_cuda_k3_gpu_q8_0_to_f32(ctx->d0_f16_tmp, req->d0_out, req->n_elem / K3_Q8_BLOCK_ELEMS, cs0);
        } else {
            ggml_cuda_k3_gpu_f16_to_f32(ctx->d0_f16_tmp, req->d0_out, req->n_elem, cs0);
        }
    }

    cudaSetDevice(ctx->dev1);
    cudaStreamWaitEvent(cs1, ctx->ev_h2d1, 0);
    if (req->converted) {
        if (req->pad != 0u) {
            ggml_cuda_k3_gpu_q8_0_to_f32(ctx->d1_f16_tmp, req->d1_out, req->n_elem / K3_Q8_BLOCK_ELEMS, cs1);
        } else {
            ggml_cuda_k3_gpu_f16_to_f32(ctx->d1_f16_tmp, req->d1_out, req->n_elem, cs1);
        }
    }

    restore_device(prev_dev);
    req->seq = 0;
    return true;
}

bool ggml_cuda_k3_allgather_rows_i32(
        ggml_cuda_k3_ctx * ctx,
        int32_t * d0,
        int32_t * d1,
        int64_t row_len,
        int64_t n_rows,
        const int64_t r0_off[3],
        const int64_t r0_cnt[3],
        const int64_t r1_off[3],
        const int64_t r1_cnt[3],
        bool use_u16,
        cudaStream_t cs0,
        cudaStream_t cs1) {
    if (!ctx || !d0 || !d1 || !r0_off || !r0_cnt || !r1_off || !r1_cnt ||
            row_len <= 0 || n_rows <= 0 || ctx->failed.load(std::memory_order_acquire)) {
        return false;
    }
    if (ctx->large_active) {
        fprintf(stderr, "[k3] allgather_rows_i32 called while previous large request still active\n");
        return false;
    }

    int64_t total_rows = 0;
    int64_t max_node_rows = 0;
    for (int r = 0; r < 3; ++r) {
        if (r0_off[r] < 0 || r0_cnt[r] < 0 || r1_off[r] < 0 || r1_cnt[r] < 0) {
            return false;
        }
        if (r1_off[r] != r0_off[r] + r0_cnt[r]) {
            return false;
        }
        const int64_t ncnt = r0_cnt[r] + r1_cnt[r];
        if (r0_off[r] + ncnt > n_rows) {
            return false;
        }
        total_rows += ncnt;
        if (ncnt > max_node_rows) {
            max_node_rows = ncnt;
        }
    }
    if (total_rows != n_rows) {
        return false;
    }
    for (int a = 0; a < 3; ++a) {
        const int64_t a0 = r0_off[a], a1 = a0 + r0_cnt[a] + r1_cnt[a];
        for (int b = a + 1; b < 3; ++b) {
            const int64_t b0 = r0_off[b], b1 = b0 + r0_cnt[b] + r1_cnt[b];
            if (a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1) {
                return false;
            }
        }
    }

    const size_t elem_bytes = use_u16 ? 2u : 4u;
    const size_t row_bytes = (size_t)row_len * elem_bytes;
    const size_t max_node_bytes = (size_t)max_node_rows * row_bytes;
    if (max_node_bytes == 0) {
        return true;
    }
    if (max_node_bytes > K3_LARGE_CHUNK_MAX) {
        fprintf(stderr, "[k3] allgather_rows_i32 node slice exceeds buffer (%zu > %zu bytes)\n",
                max_node_bytes, K3_LARGE_CHUNK_MAX);
        return false;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);

    cudaStreamCaptureStatus cap0 = cudaStreamCaptureStatusNone;
    cudaStreamCaptureStatus cap1 = cudaStreamCaptureStatusNone;
    cudaSetDevice(ctx->dev0);
    cudaStreamIsCapturing(cs0, &cap0);
    cudaSetDevice(ctx->dev1);
    cudaStreamIsCapturing(cs1, &cap1);
    if (cap0 != cudaStreamCaptureStatusNone || cap1 != cudaStreamCaptureStatusNone) {
        restore_device(prev_dev);
        return false;
    }

    const int rank = ctx->cfg.rank;
    const size_t self_r0_cnt = (size_t)r0_cnt[rank];
    const size_t self_r1_cnt = (size_t)r1_cnt[rank];
    const size_t self_b0 = self_r0_cnt * row_bytes;
    const size_t self_b1 = self_r1_cnt * row_bytes;
    const size_t self_bytes = self_b0 + self_b1;
    const size_t tmp_stride = (max_node_bytes + 63u) & ~63u;

    size_t sub_bytes = std::max<size_t>(4096u, ctx->cfg.sub_bytes);
    const size_t min_sub = (max_node_bytes + (size_t)K3_MAX_SUB - 1u) / (size_t)K3_MAX_SUB;
    if (sub_bytes < min_sub) {
        sub_bytes = (min_sub + 63u) & ~63u;
    }
    const size_t n_sub = (max_node_bytes + sub_bytes - 1u) / sub_bytes;
    if (n_sub > (size_t)K3_MAX_SUB) {
        restore_device(prev_dev);
        return false;
    }

    if (use_u16 && !ensure_f16_tmp(ctx, 3u * tmp_stride)) {
        restore_device(prev_dev);
        return false;
    }

    int cur_dev = ctx->dev1;
    auto set_dev = [&](int dev) -> bool {
        if (cur_dev == dev) {
            return true;
        }
        if (cudaSetDevice(dev) != cudaSuccess) {
            return false;
        }
        cur_dev = dev;
        return true;
    };

    const int32_t * d0_self = d0 + (size_t)r0_off[rank] * (size_t)row_len;
    const int32_t * d1_self = d1 + (size_t)r1_off[rank] * (size_t)row_len;
    const uint8_t * src0 = (const uint8_t *)d0_self;
    const uint8_t * src1 = (const uint8_t *)d1_self;

    // Step 1: pack self slices into disjoint tmp slots when use_u16.
    if (use_u16) {
        uint8_t * t0_self = (uint8_t *)ctx->d0_f16_tmp + (size_t)rank * tmp_stride;
        uint8_t * t1_self = (uint8_t *)ctx->d1_f16_tmp + (size_t)rank * tmp_stride;
        if (self_r0_cnt > 0) {
            set_dev(ctx->dev0);
            ggml_cuda_k3_gpu_i32_to_u16(d0_self, t0_self, self_r0_cnt * (size_t)row_len, cs0);
        }
        if (self_r1_cnt > 0) {
            set_dev(ctx->dev1);
            ggml_cuda_k3_gpu_i32_to_u16(d1_self, t1_self, self_r1_cnt * (size_t)row_len, cs1);
        }
        src0 = t0_self;
        src1 = t1_self;
    }

    // Step 2: fence comm0/comm1, h2d0/h2d1 (when dual_dma), and local P2P swap behind cs0/cs1.
    // Fencing h2d0/h2d1 is required so an early peer AG arrival cannot overwrite d0/d1 or tmp
    // while prior kernels on cs0/cs1 (e.g., previous AG u16->i32 unpack) are still executing.
    if (!set_dev(ctx->dev0) ||
        cudaEventRecord(ctx->ev_c0, cs0) != cudaSuccess ||
        cudaStreamWaitEvent(ctx->comm0, ctx->ev_c0, 0) != cudaSuccess ||
        (ctx->cfg.dual_dma && cudaStreamWaitEvent(ctx->h2d0, ctx->ev_c0, 0) != cudaSuccess)) {
        restore_device(prev_dev);
        return false;
    }
    if (!set_dev(ctx->dev1) ||
        cudaEventRecord(ctx->ev_c1, cs1) != cudaSuccess ||
        cudaStreamWaitEvent(ctx->comm1, ctx->ev_c1, 0) != cudaSuccess ||
        (ctx->cfg.dual_dma && cudaStreamWaitEvent(ctx->h2d1, ctx->ev_c1, 0) != cudaSuccess)) {
        restore_device(prev_dev);
        return false;
    }

    // Swap local dev0 <-> dev1 slices directly in d0/d1 concurrently with D2H + RDMA.
    if (!set_dev(ctx->dev0) || cudaStreamWaitEvent(cs0, ctx->ev_c1, 0) != cudaSuccess) {
        restore_device(prev_dev);
        return false;
    }
    if (self_r0_cnt > 0) {
        const size_t off0_e = (size_t)r0_off[rank] * (size_t)row_len;
        const size_t p2p0_b = self_r0_cnt * (size_t)row_len * sizeof(int32_t);
        if (cudaMemcpyPeerAsync(d1 + off0_e, ctx->dev1, d0 + off0_e, ctx->dev0, p2p0_b, cs0) != cudaSuccess) {
            restore_device(prev_dev);
            return false;
        }
    }
    if (cudaEventRecord(ctx->evs0, cs0) != cudaSuccess) {
        restore_device(prev_dev);
        return false;
    }

    if (!set_dev(ctx->dev1) || cudaStreamWaitEvent(cs1, ctx->ev_c0, 0) != cudaSuccess) {
        restore_device(prev_dev);
        return false;
    }
    if (self_r1_cnt > 0) {
        const size_t off1_e = (size_t)r1_off[rank] * (size_t)row_len;
        const size_t p2p1_b = self_r1_cnt * (size_t)row_len * sizeof(int32_t);
        if (cudaMemcpyPeerAsync(d0 + off1_e, ctx->dev0, d1 + off1_e, ctx->dev1, p2p1_b, cs1) != cudaSuccess) {
            restore_device(prev_dev);
            return false;
        }
    }
    if (cudaEventRecord(ctx->evs1, cs1) != cudaSuccess) {
        restore_device(prev_dev);
        return false;
    }

    // Step 3: D2H self subchunks into h_tx0_l[0..self_bytes), batched per device (1x set_dev per device).
    if (!set_dev(ctx->dev0)) {
        restore_device(prev_dev);
        return false;
    }
    for (size_t si = 0; si < n_sub; ++si) {
        const size_t sub_off = si * sub_bytes;
        if (sub_off >= self_bytes || sub_off >= self_b0) {
            break;
        }
        const size_t sub_end = std::min(sub_off + sub_bytes, self_bytes);
        const size_t len0 = std::min(sub_end, self_b0) - sub_off;
        if (cudaMemcpyAsync(ctx->h_tx0_l + sub_off, src0 + sub_off, len0,
                            cudaMemcpyDeviceToHost, ctx->comm0) != cudaSuccess ||
            cudaEventRecord(ctx->ev0[si], ctx->comm0) != cudaSuccess) {
            restore_device(prev_dev);
            return false;
        }
    }
    if (!set_dev(ctx->dev1)) {
        restore_device(prev_dev);
        return false;
    }
    for (size_t si = 0; si < n_sub; ++si) {
        const size_t sub_off = si * sub_bytes;
        if (sub_off >= self_bytes) {
            break;
        }
        const size_t sub_end = std::min(sub_off + sub_bytes, self_bytes);
        if (sub_end > self_b0) {
            const size_t off1_global = std::max(sub_off, self_b0);
            const size_t len1 = sub_end - off1_global;
            if (cudaMemcpyAsync(ctx->h_tx0_l + off1_global, src1 + (off1_global - self_b0), len1,
                                cudaMemcpyDeviceToHost, ctx->comm1) != cudaSuccess ||
                cudaEventRecord(ctx->ev1[si], ctx->comm1) != cudaSuccess) {
                restore_device(prev_dev);
                return false;
            }
        }
    }

    // Step 4: submit to k3_spin_main (all ibverbs ops run solely on k3_spin_main).
    const uint32_t next_seq = ++ctx->host_large_seq;
    ctx->large_desc.d0_in          = src0;
    ctx->large_desc.d1_in          = src1;
    ctx->large_desc.d0_out         = d0;
    ctx->large_desc.d1_out         = d1;
    ctx->large_desc.n_units        = (size_t)n_rows;
    ctx->large_desc.unit_bytes     = row_bytes;
    ctx->large_desc.chunk_units    = (size_t)max_node_rows;
    ctx->large_desc.chunk_bytes    = max_node_bytes;
    ctx->large_desc.sub_units      = 0;
    ctx->large_desc.sub_bytes      = sub_bytes;
    ctx->large_desc.n_sub          = n_sub;
    ctx->large_desc.is_f16         = 0u;
    ctx->large_desc.is_q8          = 0u;
    ctx->large_desc.p2p_reduced    = 0u;
    ctx->large_desc.is_allgather   = 1u;
    ctx->large_desc.ag_use_u16     = use_u16 ? 1u : 0u;
    ctx->large_desc.ag_self_bytes  = self_bytes;
    ctx->large_desc.ag_dev0_bytes  = self_b0;
    ctx->large_desc.ag_dev1_bytes  = self_b1;
    for (int k = 0; k < 2; ++k) {
        const int pr = ctx->hca[k].peer_rank;
        const size_t pcnt = (size_t)(r0_cnt[pr] + r1_cnt[pr]);
        ctx->large_desc.ag_peer_off_b[k]   = (size_t)r0_off[pr] * row_bytes;
        ctx->large_desc.ag_peer_bytes[k]   = pcnt * row_bytes;
        ctx->large_desc.ag_peer_tmp_off[k] = (size_t)pr * tmp_stride;
    }
    ctx->large_desc.wait_small_seq = ctx->host_small_seq.load(std::memory_order_relaxed);
    ctx->large_desc.req_seq        = next_seq;
    ctx->large_active              = true;

    ctx->large_req_seq.store(next_seq, std::memory_order_release);
    k3_wake_threads(ctx);
    while (ctx->large_done_seq.load(std::memory_order_acquire) != next_seq) {
        if (ctx->stop.load(std::memory_order_relaxed)) {
            ctx->large_active = false;
            restore_device(prev_dev);
            return false;
        }
        _mm_pause();
    }
    ctx->large_active = false;
    if (ctx->failed.load(std::memory_order_acquire)) {
        restore_device(prev_dev);
        return false;
    }

    // Step 5: fence cs0/cs1 behind remote H2Ds and peer local P2P copy, then unpack peer slices if u16.
    set_dev(ctx->dev0);
    cudaStreamWaitEvent(cs0, ctx->ev_h2d0, 0);
    cudaStreamWaitEvent(cs0, ctx->evs1, 0);
    set_dev(ctx->dev1);
    cudaStreamWaitEvent(cs1, ctx->ev_h2d1, 0);
    cudaStreamWaitEvent(cs1, ctx->evs0, 0);

    if (use_u16) {
        for (int k = 0; k < 2; ++k) {
            const int pr = ctx->hca[k].peer_rank;
            const size_t pcnt = (size_t)(r0_cnt[pr] + r1_cnt[pr]);
            if (pcnt == 0) {
                continue;
            }
            const size_t off_e = (size_t)r0_off[pr] * (size_t)row_len;
            const size_t n_e   = pcnt * (size_t)row_len;
            const uint8_t * tsrc0 = (const uint8_t *)ctx->d0_f16_tmp + (size_t)pr * tmp_stride;
            const uint8_t * tsrc1 = (const uint8_t *)ctx->d1_f16_tmp + (size_t)pr * tmp_stride;
            set_dev(ctx->dev0);
            ggml_cuda_k3_gpu_u16_to_i32(tsrc0, d0 + off_e, n_e, cs0);
            set_dev(ctx->dev1);
            ggml_cuda_k3_gpu_u16_to_i32(tsrc1, d1 + off_e, n_e, cs1);
        }
    }

    restore_device(prev_dev);
    return true;
}

bool ggml_cuda_k3_allreduce_launch(
        ggml_cuda_k3_ctx * ctx,
        const void * d0_in,
        const void * d1_in,
        void * d0_out,
        void * d1_out,
        size_t n_elem,
        bool is_f32,
        cudaStream_t cs0,
        cudaStream_t cs1) {
    if (!ctx || ctx->failed.load(std::memory_order_acquire)) {
        return false;
    }
    if (n_elem == 0) {
        return true;
    }
    if (!d0_in || !d1_in || !d0_out || !d1_out) {
        return false;
    }

    const bool use_f16_wire = (!is_f32) || ctx->cfg.fp16_wire;
    const size_t wire_bytes = n_elem * (use_f16_wire ? 2u : 4u);

    if (wire_bytes <= ctx->cfg.small_max_bytes) {
        // Small path: CUDA-Graph capture safe!
        int prev_dev = -1;
        cudaGetDevice(&prev_dev);

        // Update host_small_seq and wake spinning threads BEFORE launching non-captured GPU kernels.
        cudaStreamCaptureStatus cap0 = cudaStreamCaptureStatusNone;
        cudaSetDevice(ctx->dev0);
        cudaStreamIsCapturing(cs0, &cap0);
        if (cap0 == cudaStreamCaptureStatusNone) {
            ctx->host_small_seq.fetch_add(1u, std::memory_order_release);
            k3_wake_threads(ctx);
        }

        const int mode = !is_f32 ? K3_MODE_F16 : (use_f16_wire ? K3_MODE_F32_TO_F16 : K3_MODE_F32);
        const bool use_p2p_push = (ctx->cfg.small_mode == K3_SMALL_P2P_PUSH) &&
                                  ctx->d0_p2p_buf != nullptr &&
                                  ctx->d0_p2p_ready != nullptr;
        const bool use_direct2  = (ctx->cfg.small_mode == K3_SMALL_AUTO || ctx->cfg.small_mode == K3_SMALL_DIRECT2) ||
                                  (ctx->cfg.small_mode == K3_SMALL_P2P_PUSH && !use_p2p_push);
        const bool use_mblk     = (ctx->cfg.small_mode == K3_SMALL_MBLK);

        if (use_p2p_push) {
            const int threads = (wire_bytes <= 8192) ? 512 : 1024;
            // Launch GPU1 first so its posted PCIe P2P writes start before GPU0 begins polling local VRAM.
            cudaSetDevice(ctx->dev1);
            ggml_cuda_k3_gpu_launch_small_p2p_push_gpu1(
                d1_in, d1_out, ctx->d_slots1, ctx->d0_p2p_buf, ctx->d0_p2p_ready,
                ctx->d1_seq, (uint32_t)n_elem, mode, threads, cs1);
            cudaSetDevice(ctx->dev0);
            ggml_cuda_k3_gpu_launch_small_p2p_push_gpu0(
                d0_in, d0_out, ctx->d_slots0, ctx->d0_p2p_buf, ctx->d0_p2p_ready,
                ctx->d0_seq, (uint32_t)n_elem, (uint32_t)wire_bytes, mode, threads, cs0);
        } else if (use_direct2) {
            const bool mblk_enabled = ctx->cfg.small_dual_numa
                ? (ctx->cfg.dual_numa_mblk && ctx->d_d2_slots0 != nullptr && ctx->d_d2_slots1 != nullptr)
                : ctx->cfg.direct2_mblk;
            const bool use_direct2_mblk =
                mblk_enabled &&
                wire_bytes >= ctx->cfg.direct2_mblk_min_bytes &&
                ctx->d0_arr_cnt != nullptr &&
                ctx->d1_arr_cnt != nullptr;
            if (use_direct2_mblk) {
                void * d_mblk0 = ctx->cfg.small_dual_numa ? ctx->d_d2_slots0 : ctx->d_slots0;
                void * d_mblk1 = ctx->cfg.small_dual_numa ? ctx->d_d2_slots1 : ctx->d_slots1;
                cudaSetDevice(ctx->dev0);
                ggml_cuda_k3_gpu_launch_small_direct2_mblk(
                    d0_in, d0_out, d_mblk0, ctx->d0_seq, ctx->d0_arr_cnt,
                    (uint32_t)n_elem, (uint32_t)wire_bytes, mode,
                    ctx->cfg.direct2_mblk_blocks, 1, cs0);
                cudaSetDevice(ctx->dev1);
                ggml_cuda_k3_gpu_launch_small_direct2_mblk(
                    d1_in, d1_out, d_mblk1, ctx->d1_seq, ctx->d1_arr_cnt,
                    (uint32_t)n_elem, (uint32_t)wire_bytes, mode,
                    ctx->cfg.direct2_mblk_blocks, 0, cs1);
            } else {
                void * d_tx0 = ctx->cfg.small_dual_numa ? ctx->d_d2_slots0 : ctx->d_slots0;
                void * d_tx1 = ctx->cfg.small_dual_numa ? ctx->d_d2_slots1 : ctx->d_slots1;
                const int threads = (wire_bytes <= 8192) ? 512 : 1024;
                cudaSetDevice(ctx->dev0);
                ggml_cuda_k3_gpu_launch_small_direct2(
                    d0_in, d0_out, ctx->d_slots0, d_tx0, ctx->d0_seq,
                    (uint32_t)n_elem, (uint32_t)wire_bytes, mode, threads, 1, cs0);
                cudaSetDevice(ctx->dev1);
                ggml_cuda_k3_gpu_launch_small_direct2(
                    d1_in, d1_out, ctx->d_slots1, d_tx1, ctx->d1_seq,
                    (uint32_t)n_elem, (uint32_t)wire_bytes, mode, threads, 0, cs1);
            }
        } else {
            // Launch GPU0 first (waits locally for d0_peer_ready_dev), then GPU1 (signals d0_peer_ready_dev, waits locally on d1_done_dev).
            cudaSetDevice(ctx->dev0);
            if (use_mblk) {
                ggml_cuda_k3_gpu_launch_small_mblk(
                    d0_in, d1_in, d0_out, d1_out,
                    ctx->d_slots0, ctx->d0_peer_ready_dev, ctx->d1_done_dev,
                    ctx->d0_seq, ctx->d0_bd,
                    (uint32_t)n_elem, (uint32_t)wire_bytes, mode, ctx->cfg.mblk_blocks, cs0);
            } else {
                const int threads = (wire_bytes <= 8192) ? 512 : 1024;
                ggml_cuda_k3_gpu_launch_small_1blk(
                    d0_in, d1_in, d0_out, d1_out,
                    ctx->d_slots0, ctx->d0_peer_ready_dev, ctx->d1_done_dev,
                    ctx->d0_seq,
                    (uint32_t)n_elem, (uint32_t)wire_bytes, mode, threads, cs0);
            }

            cudaSetDevice(ctx->dev1);
            ggml_cuda_k3_gpu_launch_gpu1_wait(
                ctx->d0_peer_ready_dev, ctx->d1_done_dev, ctx->d1_seq, cs1);
        }

        restore_device(prev_dev);
        return true;
    }

    // Large path: check capture (must return false if capturing) inside submit().
    ggml_cuda_k3_large_req req{};
    if (!ggml_cuda_k3_allreduce_large_submit(
            ctx, d0_in, d1_in, d0_out, d1_out, n_elem, is_f32, cs0, cs1, &req)) {
        return false;
    }
    return ggml_cuda_k3_allreduce_large_wait(ctx, &req, cs0, cs1);
}

// ---------- Control mesh collectives (dedicated TCP_NODELAY sockets on PORT+10) ----------

bool ggml_cuda_k3_broadcast_bytes(ggml_cuda_k3_ctx * ctx, void * buf, size_t n_bytes, int root) {
    if (!ctx || root < 0 || root >= 3) {
        return false;
    }
    if (n_bytes == 0) {
        return true;
    }
    if (!buf) {
        return false;
    }
    std::lock_guard<std::mutex> lock(ctx->ctrl_mu);
    if (ctx->ctrl_rdma_ok && root == 0 && n_bytes <= K3_CTRL_BCAST_SLOT_BYTES) {
        const uint32_t seq = ++ctx->ctrl_bcast_seq;
        const size_t   off = (size_t)(seq & (K3_CTRL_BCAST_SLOTS - 1u)) * K3_CTRL_BCAST_SLOT_BYTES;
        const uint32_t imm = K3_CTRL_IMM_BCAST_TAG | (seq & K3_CTRL_IMM_MASK);
        if (ctx->cfg.rank == 0) {
            uint8_t * tx = ctx->ctrl_tx_buf + (size_t)(seq & (K3_CTRL_TX_BCAST_SLOTS - 1u)) * K3_CTRL_BCAST_SLOT_BYTES;
            memcpy(tx, buf, n_bytes);
            const bool ok0 = ctrl_rdma_post_wimm(ctx, 0, tx, ctx->ctrl_remote[0].rx_addr + off, (uint32_t)n_bytes, imm);
            const bool ok1 = ok0 && ctrl_rdma_post_wimm(ctx, 1, tx, ctx->ctrl_remote[1].rx_addr + off, (uint32_t)n_bytes, imm);
            if (ok1) {
                return true;
            }
            ctx->ctrl_rdma_ok = false;
            return false;
        } else {
            const int idx = find_peer_idx(ctx->peers, 0);
            if (idx < 0 || !ctrl_rdma_wait_imm(ctx, idx, imm, 50, /*allow_idle_wait=*/true)) {
                ctx->ctrl_rdma_ok = false;
                return false;
            }
            memcpy(buf, ctx->ctrl_rx_buf[idx] + off, n_bytes);
            return true;
        }
    }
    if (ctx->cfg.rank == root) {
        const uint8_t * p = (const uint8_t *)buf;
        if (n_bytes <= 65536) {
            return write_all(ctx->ctrl_fd[0], p, n_bytes) == 0 &&
                   write_all(ctx->ctrl_fd[1], p, n_bytes) == 0;
        }
        return tcp_duplex_two(
            ctx->ctrl_fd[0], p, n_bytes, nullptr, 0,
            ctx->ctrl_fd[1], p, n_bytes, nullptr, 0);
    } else {
        const int idx = find_peer_idx(ctx->peers, root);
        if (idx < 0) {
            return false;
        }
        return read_all(ctx->ctrl_fd[idx], buf, n_bytes) == 0;
    }
}

bool ggml_cuda_k3_allgather_bytes(
        ggml_cuda_k3_ctx * ctx,
        const void * send_buf,
        size_t send_bytes,
        void * recv_buf,
        int root_or_neg1) {
    if (!ctx || (root_or_neg1 != -1 && (root_or_neg1 < 0 || root_or_neg1 >= 3))) {
        return false;
    }
    if (send_bytes == 0) {
        return true;
    }
    if (!send_buf) {
        return false;
    }
    const int rank = ctx->cfg.rank;
    const bool need_recv = (root_or_neg1 == -1) || (root_or_neg1 == rank);
    if (need_recv && !recv_buf) {
        return false;
    }

    std::lock_guard<std::mutex> lock(ctx->ctrl_mu);
    uint8_t * rbuf = (uint8_t *)recv_buf;
    if (root_or_neg1 == -1) {
        if (rbuf + (size_t)rank * send_bytes != send_buf) {
            memmove(rbuf + (size_t)rank * send_bytes, send_buf, send_bytes);
        }
        const uint8_t * sptr = rbuf + (size_t)rank * send_bytes;
        uint8_t * r0 = rbuf + (size_t)ctx->peers[0] * send_bytes;
        uint8_t * r1 = rbuf + (size_t)ctx->peers[1] * send_bytes;
        return tcp_duplex_two(
            ctx->ctrl_fd[0], sptr, send_bytes, r0, send_bytes,
            ctx->ctrl_fd[1], sptr, send_bytes, r1, send_bytes);
    }

    if (rank == root_or_neg1) {
        if (rbuf + (size_t)rank * send_bytes != send_buf) {
            memmove(rbuf + (size_t)rank * send_bytes, send_buf, send_bytes);
        }
        uint8_t * r0 = rbuf + (size_t)ctx->peers[0] * send_bytes;
        uint8_t * r1 = rbuf + (size_t)ctx->peers[1] * send_bytes;
        return tcp_duplex_two(
            ctx->ctrl_fd[0], nullptr, 0, r0, send_bytes,
            ctx->ctrl_fd[1], nullptr, 0, r1, send_bytes);
    } else {
        const int idx = find_peer_idx(ctx->peers, root_or_neg1);
        if (idx < 0) {
            return false;
        }
        return write_all(ctx->ctrl_fd[idx], send_buf, send_bytes) == 0;
    }
}

bool ggml_cuda_k3_barrier(ggml_cuda_k3_ctx * ctx) {
    if (!ctx) {
        return false;
    }
    std::lock_guard<std::mutex> lock(ctx->ctrl_mu);
    const uint32_t tag = ++ctx->ctrl_tag;
    return tcp_barrier_pair(ctx->ctrl_fd[0], ctx->ctrl_fd[1], tag);
}

bool ggml_cuda_k3_gather_topk(
        ggml_cuda_k3_ctx * ctx,
        int n_outputs,
        int k,
        const int32_t * local_ids,
        const float * local_vals,
        const int32_t * local_nan,
        int32_t * out_ids,
        float * out_vals,
        int32_t * out_nan) {
    if (!ctx || n_outputs < 0 || k < 0) {
        return false;
    }
    if (n_outputs == 0 || k == 0) {
        return true;
    }
    if (!local_ids || !local_vals) {
        return false;
    }
    if (ctx->cfg.rank == 0 && (!out_ids || !out_vals)) {
        return false;
    }

    const size_t n_cand = (size_t)n_outputs * (size_t)k;
    const size_t ids_b  = n_cand * sizeof(int32_t);
    const size_t vals_b = n_cand * sizeof(float);
    const size_t nan_b  = (size_t)n_outputs * sizeof(int32_t);
    const size_t send_b = ids_b + vals_b + nan_b;

    std::vector<uint8_t> send_buf(send_b, 0);
    memcpy(send_buf.data(), local_ids, ids_b);
    memcpy(send_buf.data() + ids_b, local_vals, vals_b);
    if (local_nan) {
        memcpy(send_buf.data() + ids_b + vals_b, local_nan, nan_b);
    }

    std::vector<uint8_t> recv_buf(ctx->cfg.rank == 0 ? 3 * send_b : 0);
    bool got_all = false;
    if (send_b <= K3_CTRL_TOPK_SLOT_BYTES) {
        std::lock_guard<std::mutex> lock(ctx->ctrl_mu);
        if (ctx->ctrl_rdma_ok) {
            const uint32_t seq = ++ctx->ctrl_topk_seq;
            const size_t   off = K3_CTRL_BCAST_RX_BYTES + (size_t)(seq & (K3_CTRL_TOPK_SLOTS - 1u)) * K3_CTRL_TOPK_SLOT_BYTES;
            const uint32_t imm = K3_CTRL_IMM_TOPK_TAG | (seq & K3_CTRL_IMM_MASK);
            if (ctx->cfg.rank == 0) {
                memcpy(recv_buf.data(), send_buf.data(), send_b);
                const bool ok0 = ctrl_rdma_wait_imm(ctx, 0, imm, 10, /*allow_idle_wait=*/false);
                const bool ok1 = ok0 && ctrl_rdma_wait_imm(ctx, 1, imm, 10, /*allow_idle_wait=*/false);
                if (!ok1) {
                    ctx->ctrl_rdma_ok = false;
                    return false;
                }
                memcpy(recv_buf.data() + (size_t)ctx->peers[0] * send_b, ctx->ctrl_rx_buf[0] + off, send_b);
                memcpy(recv_buf.data() + (size_t)ctx->peers[1] * send_b, ctx->ctrl_rx_buf[1] + off, send_b);
                got_all = true;
            } else {
                const int idx = find_peer_idx(ctx->peers, 0);
                if (idx < 0) {
                    return false;
                }
                uint8_t * tx = ctx->ctrl_tx_buf + K3_CTRL_TX_BCAST_BYTES + (size_t)(seq & (K3_CTRL_TX_TOPK_SLOTS - 1u)) * K3_CTRL_TOPK_SLOT_BYTES;
                memcpy(tx, send_buf.data(), send_b);
                if (!ctrl_rdma_post_wimm(ctx, idx, tx, ctx->ctrl_remote[idx].rx_addr + off, (uint32_t)send_b, imm)) {
                    ctx->ctrl_rdma_ok = false;
                    return false;
                }
                return true;
            }
        }
    }
    if (!got_all) {
        if (ctx->cfg.rank == 0) {
            recv_buf.resize(3 * send_b);
        }
        if (!ggml_cuda_k3_allgather_bytes(ctx, send_buf.data(), send_b, ctx->cfg.rank == 0 ? recv_buf.data() : nullptr, 0)) {
            return false;
        }
        if (ctx->cfg.rank != 0) {
            return true;
        }
    }

    if (out_ids && out_vals) {
        struct cand {
            float   val;
            int32_t id;
        };
        std::vector<cand> merged;
        merged.reserve((size_t)3 * (size_t)k);

        for (int o = 0; o < n_outputs; ++o) {
            int32_t nan_any = 0;
            merged.clear();
            for (int r = 0; r < 3; ++r) {
                const uint8_t * base = recv_buf.data() + (size_t)r * send_b;
                const int32_t * r_ids  = (const int32_t *)base;
                const float *   r_vals = (const float *)(base + ids_b);
                const int32_t * r_nan  = (const int32_t *)(base + ids_b + vals_b);
                nan_any |= r_nan[o];
                for (int j = 0; j < k; ++j) {
                    const int32_t id = r_ids[(size_t)o * (size_t)k + (size_t)j];
                    const float   v  = r_vals[(size_t)o * (size_t)k + (size_t)j];
                    if (id >= 0 && !std::isnan(v)) {
                        merged.push_back({ v, id });
                    }
                }
            }
            if (out_nan) {
                out_nan[o] = nan_any;
            }
            const size_t keep = std::min((size_t)k, merged.size());
            if (keep > 0) {
                std::partial_sort(merged.begin(), merged.begin() + (ptrdiff_t)keep, merged.end(),
                    [](const cand & a, const cand & b) {
                        if (a.val != b.val) {
                            return a.val > b.val;
                        }
                        return a.id < b.id;
                    });
            }
            for (size_t j = 0; j < keep; ++j) {
                out_ids[(size_t)o * (size_t)k + j]  = merged[j].id;
                out_vals[(size_t)o * (size_t)k + j] = merged[j].val;
            }
            for (size_t j = keep; j < (size_t)k; ++j) {
                out_ids[(size_t)o * (size_t)k + j]  = -1;
                out_vals[(size_t)o * (size_t)k + j] = -INFINITY;
            }
        }
    }
    return true;
}

} // extern "C"
