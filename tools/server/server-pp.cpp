#include "server-pp.h"

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "../../src/llama-ext.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define PP_INF(fmt, ...) LOG_INF("pp   %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define PP_WRN(fmt, ...) LOG_WRN("pp   %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define PP_ERR(fmt, ...) LOG_ERR("pp   %12.*s: " fmt, 12, __func__, __VA_ARGS__)

// ============================================================================
// Worker C staging API wrappers (verified against include/llama.h).
// ============================================================================
static inline void pp_ext_set_layer_range(llama_context * ctx, int32_t il_begin, int32_t il_end) {
    llama_set_layer_range(ctx, il_begin, il_end);
}

static inline void pp_ext_set_hc_input(llama_context * ctx, const float * data, llama_pos pos0, int64_t n_rows) {
    llama_set_hc_input(ctx, data, pos0, n_rows);
}

static inline void pp_ext_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    llama_set_embeddings_nextn(ctx, value, masked);
}

static inline void pp_ext_set_embeddings_nextn_slot(llama_context * ctx, int32_t slot) {
    llama_set_embeddings_nextn_slot(ctx, slot);
}

static inline int32_t pp_ext_get_embeddings_nextn_slots(const llama_context * ctx) {
    return llama_get_embeddings_nextn_slots(ctx);
}

static inline float * pp_ext_get_embeddings_nextn(llama_context * ctx) {
    return llama_get_embeddings_nextn(ctx);
}

namespace {

// ============================================================================
// Wire protocol definitions
// ============================================================================

constexpr uint32_t PP_MAGIC         = 0x3150504Eu; // "NPP1"
constexpr uint32_t PP_PROTO_VERSION = 1u;
constexpr uint32_t PP_MAX_EOS       = 16u;
constexpr uint32_t PP_MAX_DECODE_T  = 8u;
constexpr uint64_t PP_MAX_PAYLOAD   = 4ull << 30;
constexpr size_t   PP_MAX_CKPTS     = 64;

enum pp_msg_type : uint32_t {
    MSG_HELLO          = 1,
    MSG_HELLO_ACK      = 2,
    MSG_MEM_OP         = 3,
    MSG_MEM_OP_ACK     = 4,
    MSG_REQ_INIT       = 5,
    MSG_PREFILL_START  = 6,
    MSG_PREFILL_UBATCH = 7,
    MSG_PREFILL_END    = 8,
    MSG_DECODE_STEP    = 9,
    MSG_STEP_COMMIT    = 10,
    MSG_REQ_END        = 11,
    MSG_ERROR          = 12,
};

enum pp_conn_role : uint32_t {
    PP_ROLE_STAGE_FWD   = 1, // Stage 0->1 or Stage 1->2 forward stream
    PP_ROLE_HEAD_COMMIT = 2, // Stage 0->2 direct commit/ack subscriber
};

enum pp_mem_op_kind : uint32_t {
    PP_MEM_CLEAR        = 1,
    PP_MEM_SEQ_RM       = 2,
    PP_MEM_SEQ_CP       = 3,
    PP_MEM_CKPT_SAVE    = 4,
    PP_MEM_CKPT_RESTORE = 5,
    PP_MEM_CKPT_ERASE   = 6,
};

enum pp_ub_flags : uint32_t {
    PP_UB_FLAG_IS_EMBD    = 1u << 0,
    PP_UB_FLAG_FINAL      = 1u << 1,
    PP_UB_FLAG_HAS_MROPE  = 1u << 2,
    PP_UB_FLAG_CKPT_AFTER = 1u << 3,
};

enum pp_stop_flags : uint32_t {
    PP_STOP_IGNORE_EOS   = 1u << 0,
    PP_STOP_DISABLE_SPEC = 1u << 1,
};

struct pp_msg_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t type;
    uint32_t flags;
    uint64_t payload_len;
};
static_assert(sizeof(pp_msg_hdr) == 24, "pp_msg_hdr must be 24 bytes");

struct pp_hello {
    int32_t  stage_id;
    uint32_t role;
    int32_t  layer_begin;
    int32_t  layer_end;
    int32_t  n_layer;
    int32_t  n_embd;
    int32_t  n_stream;
    int32_t  vocab_size;
    uint32_t mtp_enabled;
    uint32_t fp16_wire;
    uint32_t reserved[2];
};

struct pp_mem_op {
    uint32_t op;
    int32_t  seq_id;
    int32_t  seq_id_dst;
    int32_t  p0;
    int32_t  p1;
    uint32_t req_id;
    uint64_t ckpt_id;
    int64_t  n_tokens;
    int32_t  pos_min;
    int32_t  pos_max;
    uint32_t flags;
    uint32_t reserved;
};

struct pp_mem_op_ack {
    uint32_t op;
    int32_t  seq_id;
    int32_t  err_code;
    int32_t  pos_max;
    uint32_t req_id;
    uint32_t reserved;
    uint64_t ckpt_id;
};

struct pp_req_init {
    uint32_t req_id;
    int32_t  seq_id;
    int32_t  n_draft_max;
    uint32_t seed;
    float    temp;
    float    top_p;
    int32_t  top_k;
    float    min_p;
    float    repeat_penalty;
    float    presence_penalty;
    float    frequency_penalty;
    int32_t  penalty_last_n;
    uint32_t greedy;
    uint32_t n_eos;
    uint32_t stop_flags;
    uint32_t reserved;
    int32_t  eos_tokens[PP_MAX_EOS];
};

struct pp_prefill_start {
    uint32_t req_id;
    int32_t  seq_id;
    int32_t  pos0;
    int32_t  n_tokens;
    int32_t  ub_size;
    int32_t  save_ckpt_pos;
    uint64_t save_ckpt_id;
    uint32_t flags;
    uint32_t reserved;
};

struct pp_prefill_ubatch_hdr {
    uint32_t req_id;
    uint32_t ub_idx;
    int32_t  pos0;
    int32_t  n_tok;
    uint32_t fp16_wire;
    uint32_t ub_flags;
    uint32_t n_mrope_pos;
    uint32_t seq_id;
    uint64_t n_img_embd_bytes;
    uint64_t streams_bytes;
};

struct pp_prefill_end {
    uint32_t req_id;
    int32_t  seq_id;
    int32_t  pos_last;
    uint32_t flags;
};

struct pp_decode_step_hdr {
    uint32_t req_id;
    int32_t  seq_id;
    int32_t  pos0;
    int32_t  n_tok;
    uint32_t fp16_wire;
    uint32_t flags;
    int32_t  tokens[PP_MAX_DECODE_T];
    uint64_t streams_bytes;
};

// Exact 64-byte commit broadcast directly from Stage 2 to Stage 0 and Stage 1.
struct pp_step_commit {
    uint32_t req_id;            //  0..4
    int16_t  seq_id;            //  4..6
    uint8_t  n_emitted;         //  6..7
    uint8_t  n_draft;           //  7..8
    int32_t  emitted_tokens[8]; //  8..40
    int32_t  next_draft[4];     // 40..56
    int32_t  rollback_pos;      // 56..60
    uint16_t hit_eos;           // 60..62
    int16_t  err_code;          // 62..64
};
static_assert(sizeof(pp_step_commit) == 64, "pp_step_commit must be 64 bytes");

struct pp_req_end {
    uint32_t req_id;
    int32_t  seq_id;
    int32_t  final_pos;
    uint32_t reason;
};

struct pp_error_msg {
    uint32_t req_id;
    int32_t  stage_id;
    int32_t  err_code;
    char     msg[116];
};
static_assert(sizeof(pp_error_msg) == 128, "pp_error_msg must be 128 bytes");

// ============================================================================
// Small utilities & parsing
// ============================================================================

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int env_int(const char * name, int def) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::atoi(v);
}

static bool env_bool(const char * name, bool def) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::atoi(v) != 0;
}

static std::string env_str(const char * name, const char * def = "") {
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string(def);
}

static bool parse_host_port(const std::string & s, pp_peer_addr & out) {
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= s.size()) {
        return false;
    }
    out.host = s.substr(0, colon);
    out.port = std::atoi(s.substr(colon + 1).c_str());
    return out.port > 0 && out.port <= 65535;
}

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        const size_t comma = s.find(',', start);
        const std::string part = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!part.empty()) {
            out.push_back(part);
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

static void fill_err_msg(pp_error_msg & e, uint32_t req_id, int32_t stage_id, int32_t err_code, const std::string & msg) {
    std::memset(&e, 0, sizeof(e));
    e.req_id   = req_id;
    e.stage_id = stage_id;
    e.err_code = err_code;
    std::snprintf(e.msg, sizeof(e.msg), "%s", msg.c_str());
}

// ============================================================================
// Socket helpers (TCP_NODELAY, 16 MiB buffers, EINTR-safe exact read/write)
// ============================================================================

static void close_fd(int & fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

static void shutdown_fd(int fd) {
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
    }
}

static inline void refresh_quickack(int fd) {
#ifdef TCP_QUICKACK
    static const bool quickack_on = env_bool("LLAMA_PP_QUICKACK", true);
    if (quickack_on && fd >= 0) {
        int qa = 1;
        (void) setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
    }
#else
    (void) fd;
#endif
}

static void tune_socket(int fd, int sockbuf_bytes, int recv_timeout_ms, const char * label) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    refresh_quickack(fd);
#ifdef SO_BUSY_POLL
    static const int busy_poll_us = env_int("LLAMA_PP_BUSY_POLL_US", 50);
    if (busy_poll_us > 0) {
        int bp = busy_poll_us;
        (void) setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &bp, sizeof(bp));
    }
#endif
    if (sockbuf_bytes > 0) {
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sockbuf_bytes, sizeof(sockbuf_bytes));
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sockbuf_bytes, sizeof(sockbuf_bytes));
        int eff_rcv = 0, eff_snd = 0;
        socklen_t len = sizeof(int);
        getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &eff_rcv, &len);
        len = sizeof(int);
        getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &eff_snd, &len);
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            PP_INF("sock tuning (%s): TCP_NODELAY=1 req=%d eff_rcv=%d eff_snd=%d\n",
                   label, sockbuf_bytes, eff_rcv, eff_snd);
        }
    }
    if (recv_timeout_ms > 0) {
        timeval tv = {};
        tv.tv_sec  = recv_timeout_ms / 1000;
        tv.tv_usec = (recv_timeout_ms % 1000) * 1000;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
}

static bool send_all(int fd, const void * data, size_t n) {
    if (fd < 0) {
        return false;
    }
    const char * p = (const char *) data;
    while (n > 0) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (k == 0) {
            return false;
        }
        p += k;
        n -= (size_t) k;
    }
    return true;
}

static bool recv_all(int fd, void * data, size_t n) {
    if (fd < 0) {
        return false;
    }
    char * p = (char *) data;
    while (n > 0) {
        const ssize_t k = ::recv(fd, p, n, 0);
        if (k < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (k == 0) {
            return false;
        }
        p += k;
        n -= (size_t) k;
    }
    return true;
}

static bool send_frame(int fd, uint32_t type, uint32_t flags, const void * payload, uint64_t len) {
    pp_msg_hdr hdr = { PP_MAGIC, PP_PROTO_VERSION, type, flags, len };
    if (len <= 512) {
        uint8_t stack_buf[sizeof(pp_msg_hdr) + 512];
        std::memcpy(stack_buf, &hdr, sizeof(hdr));
        if (len > 0 && payload != nullptr) {
            std::memcpy(stack_buf + sizeof(hdr), payload, (size_t) len);
        }
        return send_all(fd, stack_buf, sizeof(hdr) + (size_t) len);
    }
    if (!send_all(fd, &hdr, sizeof(hdr))) {
        return false;
    }
    return len == 0 || send_all(fd, payload, (size_t) len);
}

static bool send_frame_2(int fd, uint32_t type, uint32_t flags,
                         const void * subhdr, size_t subhdr_len,
                         const void * body, size_t body_len,
                         std::vector<uint8_t> * scratch = nullptr) {
    const uint64_t total_payload = (uint64_t) subhdr_len + (uint64_t) body_len;
    pp_msg_hdr hdr = { PP_MAGIC, PP_PROTO_VERSION, type, flags, total_payload };
    // Coalesce decode-step sized frames (~74 KB) into one send syscall to avoid TCP splitting.
    if (scratch != nullptr && total_payload <= (256u << 10)) {
        const size_t total = sizeof(hdr) + (size_t) total_payload;
        scratch->resize(total);
        uint8_t * dst = scratch->data();
        std::memcpy(dst, &hdr, sizeof(hdr));
        dst += sizeof(hdr);
        if (subhdr_len > 0) {
            std::memcpy(dst, subhdr, subhdr_len);
            dst += subhdr_len;
        }
        if (body_len > 0) {
            std::memcpy(dst, body, body_len);
        }
        return send_all(fd, scratch->data(), total);
    }
    if (!send_all(fd, &hdr, sizeof(hdr))) {
        return false;
    }
    if (subhdr_len > 0 && !send_all(fd, subhdr, subhdr_len)) {
        return false;
    }
    return body_len == 0 || send_all(fd, body, body_len);
}

static bool recv_hdr(int fd, pp_msg_hdr & hdr) {
    if (!recv_all(fd, &hdr, sizeof(hdr))) {
        return false;
    }
    if (hdr.magic != PP_MAGIC || hdr.version != PP_PROTO_VERSION || hdr.payload_len > PP_MAX_PAYLOAD) {
        PP_ERR("bad frame hdr magic=0x%08x ver=%u type=%u len=%llu\n",
               hdr.magic, hdr.version, hdr.type, (unsigned long long) hdr.payload_len);
        return false;
    }
    return true;
}

template <typename T>
static bool send_struct(int fd, uint32_t type, const T & v, uint32_t flags = 0) {
    return send_frame(fd, type, flags, &v, sizeof(T));
}

template <typename T>
static bool recv_struct_body(int fd, const pp_msg_hdr & hdr, T & v) {
    if (hdr.payload_len != sizeof(T)) {
        PP_ERR("size mismatch for type=%u: got %llu expected %zu\n",
               hdr.type, (unsigned long long) hdr.payload_len, sizeof(T));
        return false;
    }
    return recv_all(fd, &v, sizeof(T));
}

static int connect_tcp(const pp_peer_addr & addr, int sockbuf_bytes, int recv_timeout_ms, int timeout_ms, const std::atomic<bool> * stop = nullptr) {
    const double deadline = now_ms() + (timeout_ms > 0 ? (double) timeout_ms : 0.0);
    int attempt = 0;
    while (true) {
        if (stop && stop->load(std::memory_order_relaxed)) {
            return -1;
        }
        addrinfo hints = {};
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo * res = nullptr;
        const std::string port_s = std::to_string(addr.port);
        if (getaddrinfo(addr.host.c_str(), port_s.c_str(), &hints, &res) == 0 && res != nullptr) {
            int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (fd >= 0) {
                tune_socket(fd, sockbuf_bytes, recv_timeout_ms, "connect");
                if (::connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
                    freeaddrinfo(res);
                    return fd;
                }
                ::close(fd);
            }
            freeaddrinfo(res);
        }
        if (timeout_ms <= 0 || now_ms() >= deadline) {
            return -1;
        }
        if ((attempt++ % 10) == 0) {
            PP_INF("waiting for peer %s:%d...\n", addr.host.c_str(), addr.port);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
}

static int listen_tcp(int port) {
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        return -1;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr = {};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port        = htons((uint16_t) port);
    if (::bind(lfd, (sockaddr *) &addr, sizeof(addr)) != 0 || ::listen(lfd, 8) != 0) {
        ::close(lfd);
        return -1;
    }
    return lfd;
}

static int accept_tcp_poll(int lfd, int timeout_ms) {
    pollfd pfd = {};
    pfd.fd     = lfd;
    pfd.events = POLLIN;
    const int r = ::poll(&pfd, 1, timeout_ms);
    if (r <= 0) {
        return -1;
    }
    return ::accept(lfd, nullptr, nullptr);
}

// ============================================================================
// Pinned host memory buffer (cudaMallocHost via backend host buft, CPU fallback)
// ============================================================================

struct pp_pinned_f32 {
    ggml_backend_buffer_t buf  = nullptr;
    float *               data = nullptr;
    size_t                cap  = 0; // floats

    pp_pinned_f32() = default;
    pp_pinned_f32(const pp_pinned_f32 &) = delete;
    pp_pinned_f32 & operator=(const pp_pinned_f32 &) = delete;
    ~pp_pinned_f32() { release(); }

    void ensure(const llama_model * model, size_t n_floats) {
        if (n_floats <= cap && data != nullptr) {
            return;
        }
        release();
        ggml_backend_dev_t dev = model ? llama_model_get_device(model, 0) : nullptr;
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (buft == nullptr) {
            buft = ggml_backend_cpu_buffer_type();
        }
        const size_t bytes = n_floats * sizeof(float);
        buf = ggml_backend_buft_alloc_buffer(buft, bytes);
        if (buf == nullptr) {
            buft = ggml_backend_cpu_buffer_type();
            buf  = ggml_backend_buft_alloc_buffer(buft, bytes);
        }
        if (buf == nullptr) {
            throw std::runtime_error("server-pp: failed to allocate host buffer");
        }
        data = (float *) ggml_backend_buffer_get_base(buf);
        cap  = n_floats;
    }

    void release() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        data = nullptr;
        cap  = 0;
    }
};

// ============================================================================
// Fast FP32 <-> FP16 wire conversion (runtime F16C/AVX2 + ggml fallback)
// ============================================================================

static bool cpu_has_avx2_f16c() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    return ok;
#else
    return false;
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,f16c")))
static void conv_f32_to_f16_f16c(const float * src, uint16_t * dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a = _mm256_loadu_ps(src + i);
        const __m256 b = _mm256_loadu_ps(src + i + 8);
        const __m128i ha = _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT);
        const __m128i hb = _mm256_cvtps_ph(b, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *) (dst + i),     ha);
        _mm_storeu_si128((__m128i *) (dst + i + 8), hb);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 a = _mm256_loadu_ps(src + i);
        const __m128i ha = _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *) (dst + i), ha);
    }
    if (i < n) {
        ggml_fp32_to_fp16_row(src + i, (ggml_fp16_t *) (dst + i), (int64_t) (n - i));
    }
}

__attribute__((target("avx2,f16c")))
static void conv_f16_to_f32_f16c(const uint16_t * src, float * dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i ha = _mm_loadu_si128((const __m128i *) (src + i));
        const __m128i hb = _mm_loadu_si128((const __m128i *) (src + i + 8));
        _mm256_storeu_ps(dst + i,     _mm256_cvtph_ps(ha));
        _mm256_storeu_ps(dst + i + 8, _mm256_cvtph_ps(hb));
    }
    for (; i + 8 <= n; i += 8) {
        const __m128i ha = _mm_loadu_si128((const __m128i *) (src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(ha));
    }
    if (i < n) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) (src + i), dst + i, (int64_t) (n - i));
    }
}
#endif

static void conv_f32_to_f16_chunk(const float * src, uint16_t * dst, size_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_f16c()) {
        conv_f32_to_f16_f16c(src, dst, n);
        return;
    }
#endif
    ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, (int64_t) n);
}

static void conv_f16_to_f32_chunk(const uint16_t * src, float * dst, size_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx2_f16c()) {
        conv_f16_to_f32_f16c(src, dst, n);
        return;
    }
#endif
    ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, (int64_t) n);
}

// Persistent lightweight barrier pool for large prefill FP32<->FP16 conversions.
// Small decode buffers (< 262144 floats, e.g. T=4 = 36864 floats) convert inline with zero wakeup latency.
struct pp_conv_pool {
    int n_threads = 1;
    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    bool stopping = false;
    uint64_t gen  = 0;
    int pending   = 0;

    bool to_f16 = true;
    const void * src = nullptr;
    void *       dst = nullptr;
    size_t       n   = 0;

    explicit pp_conv_pool(int nt) {
        n_threads = std::max(1, std::min(8, nt));
        if (n_threads > 1) {
            workers.reserve((size_t) (n_threads - 1));
            for (int tid = 1; tid < n_threads; ++tid) {
                workers.emplace_back([this, tid]() { worker_main(tid); });
            }
        }
    }

    ~pp_conv_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
            gen++;
        }
        cv_go.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    void run_slice(int tid) {
        const size_t n_blocks = (n + 15u) / 16u;
        const size_t b0 = (n_blocks * (size_t) tid) / (size_t) n_threads;
        const size_t b1 = (n_blocks * (size_t) (tid + 1)) / (size_t) n_threads;
        const size_t i0 = b0 * 16u;
        const size_t i1 = std::min(n, b1 * 16u);
        if (i1 <= i0) {
            return;
        }
        if (to_f16) {
            conv_f32_to_f16_chunk(((const float *) src) + i0, ((uint16_t *) dst) + i0, i1 - i0);
        } else {
            conv_f16_to_f32_chunk(((const uint16_t *) src) + i0, ((float *) dst) + i0, i1 - i0);
        }
    }

    void worker_main(int tid) {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_go.wait(lk, [&]() { return stopping || gen != seen; });
                if (stopping) {
                    return;
                }
                seen = gen;
            }
            run_slice(tid);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--pending == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void f32_to_f16(const float * s, uint16_t * d, size_t count) {
        std::lock_guard<std::mutex> call_lk(call_mu);
        if (n_threads <= 1 || count < 262144u) {
            conv_f32_to_f16_chunk(s, d, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            to_f16  = true;
            src     = s;
            dst     = d;
            n       = count;
            pending = n_threads - 1;
            gen++;
        }
        cv_go.notify_all();
        run_slice(0);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending == 0; });
    }

    void f16_to_f32(const uint16_t * s, float * d, size_t count) {
        std::lock_guard<std::mutex> call_lk(call_mu);
        if (n_threads <= 1 || count < 262144u) {
            conv_f16_to_f32_chunk(s, d, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            to_f16  = false;
            src     = s;
            dst     = d;
            n       = count;
            pending = n_threads - 1;
            gen++;
        }
        cv_go.notify_all();
        run_slice(0);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending == 0; });
    }
};

// ============================================================================
// Local memory & checkpoint manager (used identically on Stages 0, 1, 2)
// ============================================================================

struct pp_ckpt_entry {
    uint64_t             ckpt_id  = 0;
    llama_seq_id         seq_id   = 0;
    int64_t              n_tokens = 0;
    llama_pos            pos_min  = 0;
    llama_pos            pos_max  = 0;
    std::vector<uint8_t> data_tgt;
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;
};

struct pp_stage_mem {
    std::map<uint64_t, pp_ckpt_entry> ckpts;
    std::deque<uint64_t>              ckpt_order;
    std::vector<uint8_t>              step_snap; // fallback partial snapshot when n_rs_seq < n_tok - 1
    bool                              step_snap_valid = false;
    llama_pos                         step_snap_pos0  = 0;

    static bool save_partial_state(llama_context * ctx, llama_seq_id seq_id, std::vector<uint8_t> & out) {
        if (!ctx) {
            out.clear();
            return true;
        }
        const size_t sz = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (sz == 0) {
            out.clear();
            return true;
        }
        out.resize(sz);
        const size_t got = llama_state_seq_get_data_ext(ctx, out.data(), sz, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (got == 0) {
            out.clear();
            return false;
        }
        out.resize(got);
        return true;
    }

    static bool load_partial_state(llama_context * ctx, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
        if (!ctx || data.empty()) {
            return true;
        }
        return llama_state_seq_set_data_ext(ctx, data.data(), data.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
    }

    bool ckpt_save(llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec,
                   uint64_t ckpt_id, llama_seq_id seq_id, int64_t n_tokens, llama_pos pos_min, llama_pos pos_max) {
        pp_ckpt_entry e;
        e.ckpt_id  = ckpt_id;
        e.seq_id   = seq_id;
        e.n_tokens = n_tokens;
        e.pos_min  = pos_min < 0 ? llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id) : pos_min;
        e.pos_max  = pos_max < 0 ? llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id) : pos_max;
        if (!save_partial_state(ctx_tgt, seq_id, e.data_tgt)) {
            return false;
        }
        if (ctx_dft && !save_partial_state(ctx_dft, seq_id, e.data_dft)) {
            return false;
        }
        if (spec) {
            common_speculative_get_state(spec, seq_id, e.data_spec);
        }
        auto it = ckpts.find(ckpt_id);
        if (it != ckpts.end()) {
            it->second = std::move(e);
            return true;
        }
        while (ckpts.size() >= PP_MAX_CKPTS && !ckpt_order.empty()) {
            const uint64_t oldest = ckpt_order.front();
            ckpt_order.pop_front();
            ckpts.erase(oldest);
        }
        ckpts.emplace(ckpt_id, std::move(e));
        ckpt_order.push_back(ckpt_id);
        return true;
    }

    bool ckpt_restore(llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec,
                      uint64_t ckpt_id, llama_seq_id seq_id, llama_pos rm_from_pos, llama_pos & out_pos_max) {
        auto it = ckpts.find(ckpt_id);
        if (it == ckpts.end()) {
            PP_ERR("ckpt_restore: missing ckpt_id=%llu\n", (unsigned long long) ckpt_id);
            return false;
        }
        const auto & e = it->second;
        if (!load_partial_state(ctx_tgt, seq_id, e.data_tgt)) {
            PP_ERR("ckpt_restore: load_partial_state(tgt) failed ckpt_id=%llu\n", (unsigned long long) ckpt_id);
            return false;
        }
        if (ctx_dft && !load_partial_state(ctx_dft, seq_id, e.data_dft)) {
            PP_ERR("ckpt_restore: load_partial_state(dft) failed ckpt_id=%llu\n", (unsigned long long) ckpt_id);
            return false;
        }
        if (spec && !e.data_spec.empty()) {
            common_speculative_set_state(spec, seq_id, e.data_spec);
        }
        const llama_pos p_rm = rm_from_pos >= 0 ? rm_from_pos : (e.pos_max + 1);
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, p_rm, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, p_rm, -1);
        }
        out_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id);
        return true;
    }

    void ckpt_erase(uint64_t ckpt_id, llama_seq_id seq_id_filter = -1) {
        if (ckpt_id == UINT64_MAX && seq_id_filter < 0) {
            ckpts.clear();
            ckpt_order.clear();
            return;
        }
        if (ckpt_id == UINT64_MAX && seq_id_filter >= 0) {
            for (auto it = ckpts.begin(); it != ckpts.end(); ) {
                if (it->second.seq_id == seq_id_filter) {
                    it = ckpts.erase(it);
                } else {
                    ++it;
                }
            }
            std::deque<uint64_t> kept;
            for (uint64_t id : ckpt_order) {
                if (ckpts.count(id)) {
                    kept.push_back(id);
                }
            }
            ckpt_order.swap(kept);
            return;
        }
        ckpts.erase(ckpt_id);
        auto it = std::find(ckpt_order.begin(), ckpt_order.end(), ckpt_id);
        if (it != ckpt_order.end()) {
            ckpt_order.erase(it);
        }
    }

    // Prepare decode rollback for a verify batch of n_tok tokens at [pos0, pos0 + n_tok).
    // Fast path: NemoChonk's built-in rs_replay (llama_memory_seq_rm) when n_rs_seq >= n_tok - 1.
    // Fallback:  host partial-state snapshot before the verify batch (replayed on partial reject).
    bool begin_decode_step(const pp_config & cfg, llama_context * ctx_tgt, llama_seq_id seq_id,
                           llama_pos pos0, int32_t n_tok) {
        step_snap_valid = false;
        if (n_tok <= 1) {
            return true;
        }
        const uint32_t n_rs = llama_n_rs_seq(ctx_tgt);
        if (!cfg.force_ckpt_rollback && n_rs >= (uint32_t) (n_tok - 1)) {
            return true; // rs_replay fast path
        }
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            PP_WRN("stage %d: llama_n_rs_seq=%u < %d (force_ckpt=%d); using partial-state snapshot+replay fallback\n",
                   cfg.stage_id, n_rs, n_tok - 1, (int) cfg.force_ckpt_rollback);
        }
        step_snap_pos0  = pos0;
        step_snap_valid = save_partial_state(ctx_tgt, seq_id, step_snap);
        return step_snap_valid;
    }

    // Roll back ctx_tgt (and ctx_dft if non-null) from [pos0, pos0 + n_tok) to [pos0, pos0 + n_emitted).
    // replay_fn is called ONLY on the fallback path (when rs_replay was unavailable or forced off)
    // and must re-run the first n_emitted tokens through ctx_tgt with output=false.
    bool rollback_decode_step(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id,
                              llama_pos pos0, int32_t n_emitted, int32_t n_tok,
                              const std::function<bool(int32_t n_keep)> & replay_fn) {
        if (n_emitted >= n_tok) {
            step_snap_valid = false;
            return true;
        }
        const llama_pos rollback_pos = pos0 + n_emitted;
        if (!step_snap_valid) {
            // Fast path: rs_replay rolls back recurrent GDP + KV + indexer in-place with zero copy.
            const bool ok_tgt = llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, rollback_pos, -1);
            if (!ok_tgt) {
                PP_ERR("rs_replay seq_rm failed on ctx_tgt seq=%d rollback_pos=%d (pos0=%d n_tok=%d)\n",
                       seq_id, (int) rollback_pos, (int) pos0, n_tok);
                return false;
            }
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, rollback_pos, -1);
            }
            return true;
        }
        // Fallback path: restore partial recurrent snapshot from before pos0, trim [pos0, -1), replay n_emitted.
        const bool ok_load = load_partial_state(ctx_tgt, seq_id, step_snap);
        step_snap_valid = false;
        if (!ok_load) {
            PP_ERR("fallback load_partial_state failed seq=%d pos0=%d\n", seq_id, (int) pos0);
            return false;
        }
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, step_snap_pos0, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, rollback_pos, -1);
        }
        if (n_emitted > 0 && replay_fn) {
            return replay_fn(n_emitted);
        }
        return true;
    }

    int32_t apply_mem_op(const pp_mem_op & op, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, llama_pos & out_pos_max) {
        out_pos_max = -1;
        switch (op.op) {
            case PP_MEM_CLEAR:
                if (op.seq_id < 0 || llama_n_seq_max(ctx_tgt) == 1) {
                    llama_memory_clear(llama_get_memory(ctx_tgt), false);
                    if (ctx_dft) {
                        llama_memory_clear(llama_get_memory(ctx_dft), false);
                    }
                    ckpt_erase(UINT64_MAX, op.seq_id);
                } else {
                    llama_memory_seq_rm(llama_get_memory(ctx_tgt), op.seq_id, -1, -1);
                    if (ctx_dft) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), op.seq_id, -1, -1);
                    }
                    ckpt_erase(UINT64_MAX, op.seq_id);
                }
                return 0;
            case PP_MEM_SEQ_RM: {
                const bool ok = llama_memory_seq_rm(llama_get_memory(ctx_tgt), op.seq_id, op.p0, op.p1);
                if (ctx_dft) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), op.seq_id, op.p0, -1);
                }
                out_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), op.seq_id);
                return ok ? 0 : -1;
            }
            case PP_MEM_SEQ_CP:
                llama_memory_seq_cp(llama_get_memory(ctx_tgt), op.seq_id, op.seq_id_dst, op.p0, op.p1);
                if (ctx_dft) {
                    llama_memory_seq_cp(llama_get_memory(ctx_dft), op.seq_id, op.seq_id_dst, op.p0, op.p1);
                }
                out_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), op.seq_id_dst);
                return 0;
            case PP_MEM_CKPT_SAVE: {
                const bool ok = ckpt_save(ctx_tgt, ctx_dft, spec, op.ckpt_id, op.seq_id, op.n_tokens, op.pos_min, op.pos_max);
                out_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), op.seq_id);
                return ok ? 0 : -2;
            }
            case PP_MEM_CKPT_RESTORE:
                return ckpt_restore(ctx_tgt, ctx_dft, spec, op.ckpt_id, op.seq_id, op.p0, out_pos_max) ? 0 : -3;
            case PP_MEM_CKPT_ERASE:
                ckpt_erase(op.ckpt_id, -1);
                return 0;
            default:
                return -99;
        }
    }
};

// ============================================================================
// Hello validation helper
// ============================================================================

static pp_hello make_hello(const pp_config & cfg, const llama_context * ctx_tgt, const common_speculative * spec, uint32_t role) {
    pp_hello h = {};
    const llama_model * model = llama_get_model(ctx_tgt);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    h.stage_id    = cfg.stage_id;
    h.role        = role;
    h.layer_begin = cfg.layer_begin;
    h.layer_end   = cfg.layer_end;
    h.n_layer     = cfg.n_layer;
    h.n_embd      = cfg.n_embd;
    h.n_stream    = cfg.n_stream;
    h.vocab_size  = llama_vocab_n_tokens(vocab);
    h.mtp_enabled = (cfg.is_tail() && cfg.spec_enabled && spec != nullptr) ? 1u : 0u;
    h.fp16_wire   = cfg.fp16_wire ? 1u : 0u;
    return h;
}

static bool validate_peer_hello(const pp_config & cfg, const pp_hello & remote, const llama_context * ctx_tgt, std::string & err) {
    const llama_model * model = llama_get_model(ctx_tgt);
    const int32_t vocab_size  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (remote.n_embd != cfg.n_embd) {
        err = "n_embd mismatch";
        return false;
    }
    if (remote.n_stream != cfg.n_stream) {
        err = "n_stream mismatch";
        return false;
    }
    if (remote.n_layer != cfg.n_layer) {
        err = "n_layer mismatch";
        return false;
    }
    if (remote.vocab_size != vocab_size) {
        err = "vocab_size mismatch";
        return false;
    }
    if (remote.fp16_wire != (cfg.fp16_wire ? 1u : 0u)) {
        err = "fp16_wire mismatch";
        return false;
    }
    if (remote.layer_begin < 0 || remote.layer_end > cfg.n_layer || remote.layer_begin >= remote.layer_end) {
        err = "invalid remote layer range";
        return false;
    }
    return true;
}

// ============================================================================
// Prefill TX / RX queue types
// ============================================================================

struct pp_tx_job {
    int                    slot = 0;
    bool                   stop = false;
    uint32_t               req_id = 0;
    uint32_t               ub_idx = 0;
    llama_pos              pos0   = 0;
    int32_t                n_tok  = 0;
    uint32_t               seq_id = 0;
    uint32_t               ub_flags = 0;
    const float *          streams_f32 = nullptr; // points into nextn slot or bounce buf
    std::vector<int32_t>   tokens;
    std::vector<llama_pos> mrope_pos;
    std::vector<float>     img_embd_f32;
    std::vector<uint8_t>   img_embd_raw; // Stage 1 passthrough verbatim
    bool                   img_is_raw = false;
};

struct pp_rx_job {
    int                    slot   = 0;
    bool                   is_end = false;
    bool                   is_err = false;
    pp_prefill_end         end_msg = {};
    pp_prefill_ubatch_hdr  hdr = {};
    std::vector<int32_t>   tokens;
    std::vector<llama_pos> mrope_pos;
    std::vector<float>     img_embd_f32;
    std::vector<uint8_t>   img_embd_raw;
    std::string            err;
};

static bool send_prefill_ubatch(int fd, bool fp16_wire, int32_t n_embd, int32_t n_stream,
                                const pp_tx_job & job, pp_conv_pool & conv,
                                std::vector<uint16_t> & wire_streams,
                                std::vector<uint16_t> & wire_img,
                                std::vector<uint8_t> & hdr_buf) {
    const size_t n_stream_floats = (size_t) job.n_tok * (size_t) n_stream * (size_t) n_embd;
    const uint64_t streams_bytes = fp16_wire ? n_stream_floats * sizeof(uint16_t)
                                             : n_stream_floats * sizeof(float);
    uint64_t img_bytes = 0;
    const void * img_ptr = nullptr;
    if (job.ub_flags & PP_UB_FLAG_IS_EMBD) {
        if (job.img_is_raw) {
            img_bytes = job.img_embd_raw.size();
            img_ptr   = job.img_embd_raw.data();
        } else if (!job.img_embd_f32.empty()) {
            const size_t ni = job.img_embd_f32.size();
            if (fp16_wire) {
                wire_img.resize(ni);
                conv.f32_to_f16(job.img_embd_f32.data(), wire_img.data(), ni);
                img_bytes = ni * sizeof(uint16_t);
                img_ptr   = wire_img.data();
            } else {
                img_bytes = ni * sizeof(float);
                img_ptr   = job.img_embd_f32.data();
            }
        }
    }

    const bool has_toks = !(job.ub_flags & PP_UB_FLAG_IS_EMBD);
    const size_t toks_bytes  = has_toks ? job.tokens.size() * sizeof(int32_t) : 0;
    const size_t mrope_bytes = (job.ub_flags & PP_UB_FLAG_HAS_MROPE) ? job.mrope_pos.size() * sizeof(llama_pos) : 0;

    pp_prefill_ubatch_hdr u = {};
    u.req_id           = job.req_id;
    u.ub_idx           = job.ub_idx;
    u.pos0             = job.pos0;
    u.n_tok            = job.n_tok;
    u.fp16_wire        = fp16_wire ? 1u : 0u;
    u.ub_flags         = job.ub_flags;
    u.n_mrope_pos      = (uint32_t) job.mrope_pos.size();
    u.seq_id           = job.seq_id;
    u.n_img_embd_bytes = img_bytes;
    u.streams_bytes    = streams_bytes;

    const uint64_t payload_len = sizeof(u) + toks_bytes + mrope_bytes + img_bytes + streams_bytes;
    pp_msg_hdr fh = { PP_MAGIC, PP_PROTO_VERSION, MSG_PREFILL_UBATCH, 0, payload_len };

    hdr_buf.resize(sizeof(fh) + sizeof(u) + toks_bytes + mrope_bytes);
    uint8_t * p = hdr_buf.data();
    std::memcpy(p, &fh, sizeof(fh)); p += sizeof(fh);
    std::memcpy(p, &u,  sizeof(u));  p += sizeof(u);
    if (toks_bytes > 0) {
        std::memcpy(p, job.tokens.data(), toks_bytes);
        p += toks_bytes;
    }
    if (mrope_bytes > 0) {
        std::memcpy(p, job.mrope_pos.data(), mrope_bytes);
        p += mrope_bytes;
    }
    if (!send_all(fd, hdr_buf.data(), hdr_buf.size())) {
        return false;
    }
    if (img_bytes > 0 && !send_all(fd, img_ptr, (size_t) img_bytes)) {
        return false;
    }
    if (fp16_wire) {
        wire_streams.resize(n_stream_floats);
        conv.f32_to_f16(job.streams_f32, wire_streams.data(), n_stream_floats);
        return send_all(fd, wire_streams.data(), (size_t) streams_bytes);
    }
    return send_all(fd, job.streams_f32, (size_t) streams_bytes);
}

static bool recv_prefill_ubatch(int fd, const pp_msg_hdr & fh, bool decode_img_f32,
                                int32_t n_embd, int32_t n_stream,
                                pp_conv_pool & conv,
                                pp_pinned_f32 & dst_f32,
                                const llama_model * model,
                                std::vector<uint16_t> & wire_streams,
                                std::vector<uint16_t> & wire_img,
                                pp_rx_job & out) {
    pp_prefill_ubatch_hdr u = {};
    if (fh.payload_len < sizeof(u) || !recv_all(fd, &u, sizeof(u))) {
        out.err = "short MSG_PREFILL_UBATCH hdr";
        return false;
    }
    if (u.n_tok <= 0) {
        out.err = "invalid n_tok in MSG_PREFILL_UBATCH";
        return false;
    }
    const size_t n_stream_floats = (size_t) u.n_tok * (size_t) n_stream * (size_t) n_embd;
    const uint64_t expected_streams = u.fp16_wire ? n_stream_floats * sizeof(uint16_t)
                                                  : n_stream_floats * sizeof(float);
    if (u.streams_bytes != expected_streams) {
        out.err = "streams_bytes mismatch in MSG_PREFILL_UBATCH";
        return false;
    }
    const bool has_toks = !(u.ub_flags & PP_UB_FLAG_IS_EMBD);
    const size_t toks_bytes  = has_toks ? (size_t) u.n_tok * sizeof(int32_t) : 0;
    const size_t mrope_bytes = (u.ub_flags & PP_UB_FLAG_HAS_MROPE) ? (size_t) u.n_mrope_pos * sizeof(llama_pos) : 0;
    if (fh.payload_len != sizeof(u) + toks_bytes + mrope_bytes + u.n_img_embd_bytes + u.streams_bytes) {
        out.err = "payload_len mismatch in MSG_PREFILL_UBATCH";
        return false;
    }

    out.hdr = u;
    if (toks_bytes > 0) {
        out.tokens.resize((size_t) u.n_tok);
        if (!recv_all(fd, out.tokens.data(), toks_bytes)) {
            out.err = "short tokens recv";
            return false;
        }
    } else {
        out.tokens.clear();
    }
    if (mrope_bytes > 0) {
        out.mrope_pos.resize((size_t) u.n_mrope_pos);
        if (!recv_all(fd, out.mrope_pos.data(), mrope_bytes)) {
            out.err = "short mrope recv";
            return false;
        }
    } else {
        out.mrope_pos.clear();
    }
    if (u.n_img_embd_bytes > 0) {
        if (decode_img_f32) {
            const size_t ni = (size_t) u.n_tok * (size_t) n_embd;
            const uint64_t exp_img = u.fp16_wire ? ni * sizeof(uint16_t) : ni * sizeof(float);
            if (u.n_img_embd_bytes != exp_img) {
                out.err = "img_embd_bytes mismatch";
                return false;
            }
            out.img_embd_f32.resize(ni);
            if (u.fp16_wire) {
                wire_img.resize(ni);
                if (!recv_all(fd, wire_img.data(), (size_t) exp_img)) {
                    out.err = "short img_embd recv";
                    return false;
                }
                conv.f16_to_f32(wire_img.data(), out.img_embd_f32.data(), ni);
            } else {
                if (!recv_all(fd, out.img_embd_f32.data(), (size_t) exp_img)) {
                    out.err = "short img_embd recv";
                    return false;
                }
            }
        } else {
            out.img_embd_raw.resize((size_t) u.n_img_embd_bytes);
            if (!recv_all(fd, out.img_embd_raw.data(), (size_t) u.n_img_embd_bytes)) {
                out.err = "short img_embd raw recv";
                return false;
            }
        }
    } else {
        out.img_embd_f32.clear();
        out.img_embd_raw.clear();
    }

    dst_f32.ensure(model, n_stream_floats);
    if (u.fp16_wire) {
        wire_streams.resize(n_stream_floats);
        if (!recv_all(fd, wire_streams.data(), (size_t) u.streams_bytes)) {
            out.err = "short fp16 streams recv";
            return false;
        }
        conv.f16_to_f32(wire_streams.data(), dst_f32.data, n_stream_floats);
    } else {
        if (!recv_all(fd, dst_f32.data, (size_t) u.streams_bytes)) {
            out.err = "short f32 streams recv";
            return false;
        }
    }
    return true;
}

static bool build_stage_batch(common_batch & batch,
                              llama_seq_id seq_id,
                              llama_pos pos0,
                              int32_t n_tok,
                              const int32_t * tokens,
                              const llama_pos * mrope_pos,
                              bool is_embd,
                              const float * img_embd,
                              int32_t n_embd,
                              bool output_last,
                              bool output_all,
                              std::vector<float> & zero_embd) {
    batch.clear();
    if (is_embd) {
        if (!img_embd) {
            zero_embd.assign((size_t) n_embd, 0.0f);
        }
        for (int32_t i = 0; i < n_tok; ++i) {
            llama_pos pos[GGML_MROPE_SECTIONS] = {};
            if (mrope_pos) {
                for (int j = 0; j < std::min(4, GGML_MROPE_SECTIONS); ++j) {
                    pos[j] = mrope_pos[(size_t) i * 4 + j];
                }
            } else {
                const llama_pos p = pos0 + i;
                for (int j = 0; j < GGML_MROPE_SECTIONS; ++j) {
                    pos[j] = p;
                }
            }
            const float * e = img_embd ? (img_embd + (size_t) i * (size_t) n_embd) : zero_embd.data();
            const bool out = output_all || (output_last && i == n_tok - 1);
            if (batch.add_embd({ e, 1, (size_t) n_embd }, pos, seq_id, out) < 0) {
                return false;
            }
        }
        return true;
    }

    for (int32_t i = 0; i < n_tok; ++i) {
        const llama_token tok = tokens ? tokens[i] : 0;
        const bool out = output_all || (output_last && i == n_tok - 1);
        if (batch.add(tok, pos0 + i, seq_id, out) < 0) {
            return false;
        }
    }
    return true;
}

// Asynchronous double-buffered sender used on Stages 0 and 1 during prefill.
struct pp_async_sender {
    int                   fd       = -1;
    bool                  fp16     = true;
    int32_t               n_embd   = 0;
    int32_t               n_stream = 3;
    pp_conv_pool *        conv     = nullptr;
    bool                  overlap  = true;

    std::mutex              mu;
    std::condition_variable cv;
    std::deque<pp_tx_job>   q;
    bool                    slot_busy[2] = { false, false };
    bool                    err          = false;
    bool                    started      = false;
    std::thread             th;

    std::vector<uint16_t> wire_streams;
    std::vector<uint16_t> wire_img;
    std::vector<uint8_t>  hdr_buf;
    std::vector<float>    bounce[2]; // used only if nextn slots share one address

    void start(int sock_fd, bool fp16_wire, int32_t embd, int32_t stream, pp_conv_pool * pool, bool use_overlap) {
        fd       = sock_fd;
        fp16     = fp16_wire;
        n_embd   = embd;
        n_stream = stream;
        conv     = pool;
        overlap  = use_overlap;
        slot_busy[0] = slot_busy[1] = false;
        err = false;
        q.clear();
        if (overlap) {
            started = true;
            th = std::thread([this]() { run(); });
        } else {
            started = false;
        }
    }

    bool wait_slot(int slot) {
        if (!overlap) {
            return !err;
        }
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return err || !slot_busy[slot]; });
        return !err;
    }

    bool submit(pp_tx_job && job) {
        if (!overlap) {
            if (err) {
                return false;
            }
            if (!send_prefill_ubatch(fd, fp16, n_embd, n_stream, job, *conv, wire_streams, wire_img, hdr_buf)) {
                err = true;
                return false;
            }
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            if (err) {
                return false;
            }
            slot_busy[job.slot & 1] = true;
            q.push_back(std::move(job));
        }
        cv.notify_one();
        return true;
    }

    bool drain() {
        if (!started) {
            return !err;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            pp_tx_job sentinel;
            sentinel.stop = true;
            q.push_back(std::move(sentinel));
        }
        cv.notify_one();
        if (th.joinable()) {
            th.join();
        }
        started = false;
        return !err;
    }

    void run() {
        while (true) {
            pp_tx_job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return !q.empty(); });
                job = std::move(q.front());
                q.pop_front();
            }
            if (job.stop) {
                return;
            }
            bool ok = true;
            {
                std::lock_guard<std::mutex> lk(mu);
                ok = !err;
            }
            if (ok) {
                ok = send_prefill_ubatch(fd, fp16, n_embd, n_stream, job, *conv, wire_streams, wire_img, hdr_buf);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) {
                    err = true;
                }
                slot_busy[job.slot & 1] = false;
            }
            cv.notify_all();
        }
    }
};

} // namespace

// ============================================================================
// Public config & env helpers
// ============================================================================

int pp_stage_from_env() {
    const int s = env_int("LLAMA_PP_STAGE", -1);
    return (s >= 0 && s <= 2) ? s : -1;
}

bool pp_is_head_env() {
    return pp_stage_from_env() == 0;
}

bool pp_is_worker_env() {
    const int s = pp_stage_from_env();
    return s == 1 || s == 2;
}

pp_config pp_config::from_env(const llama_model * model) {
    pp_config cfg;
    cfg.stage_id = pp_stage_from_env();
    if (!cfg.enabled()) {
        return cfg;
    }

    const std::string splits_s = env_str("LLAMA_PP_SPLITS", "14,26");
    const auto splits = split_csv(splits_s);
    if (splits.size() >= 2) {
        cfg.split0 = std::atoi(splits[0].c_str());
        cfg.split1 = std::atoi(splits[1].c_str());
    }

    if (model != nullptr) {
        cfg.n_layer = llama_model_n_layer(model);
        cfg.n_embd  = llama_model_n_embd(model);
    } else {
        cfg.n_layer = 40;
        cfg.n_embd  = 3072;
    }
    cfg.n_stream = std::max(1, env_int("LLAMA_PP_N_STREAM", 3));

    if (cfg.stage_id == 0) {
        cfg.layer_begin = 0;
        cfg.layer_end   = cfg.split0;
    } else if (cfg.stage_id == 1) {
        cfg.layer_begin = cfg.split0;
        cfg.layer_end   = cfg.split1;
    } else {
        cfg.layer_begin = cfg.split1;
        cfg.layer_end   = cfg.n_layer;
    }

    const auto peers_s = split_csv(env_str("LLAMA_PP_PEERS", ""));
    for (const auto & p : peers_s) {
        pp_peer_addr a;
        if (parse_host_port(p, a)) {
            cfg.peers.push_back(a);
        }
    }

    const std::string next_s = env_str("LLAMA_PP_NEXT", "");
    if (!next_s.empty()) {
        parse_host_port(next_s, cfg.next);
    }

    cfg.listen_port         = env_int("LLAMA_PP_LISTEN", 9556);
    cfg.fp16_wire           = env_bool("LLAMA_PP_FP16_WIRE", true);
    cfg.ub_small            = std::max(16, env_int("LLAMA_PP_UB_SMALL", 512));
    cfg.ub_large            = std::max(cfg.ub_small, env_int("LLAMA_PP_UB_LARGE", 1024));
    cfg.conv_threads        = std::max(1, std::min(8, env_int("LLAMA_PP_CONV_THREADS", 4)));
    cfg.sockbuf_bytes       = env_int("LLAMA_PP_SOCKBUF", 16 * 1024 * 1024);
    cfg.connect_timeout_ms  = env_int("LLAMA_PP_CONNECT_TIMEOUT_MS", 120000);
    cfg.recv_timeout_ms     = env_int("LLAMA_PP_RECV_TIMEOUT_MS", 0);
    cfg.overlap             = env_bool("LLAMA_PP_OVERLAP", true);
    cfg.spec_enabled        = env_bool("LLAMA_PP_SPEC", true);
    cfg.force_ckpt_rollback = env_bool("LLAMA_PP_FORCE_CKPT_ROLLBACK", false);
    return cfg;
}

bool pp_config::valid() const {
    if (!enabled()) {
        return false;
    }
    if (split0 <= 0 || split1 <= split0 || split1 >= n_layer) {
        return false;
    }
    if (n_embd <= 0 || n_stream <= 0) {
        return false;
    }
    if (is_head()) {
        return peers.size() >= 2;
    }
    if (is_middle()) {
        return listen_port > 0 && !next.host.empty() && next.port > 0;
    }
    return listen_port > 0;
}

int32_t pp_config::pick_ub_size(int32_t n_eval, int32_t ctx_ubatch, int32_t ctx_batch) const {
    int32_t ub = (n_eval <= 4096) ? ub_small : ub_large;
    if (ctx_ubatch > 0) {
        ub = std::min(ub, ctx_ubatch);
    }
    if (ctx_batch > 0) {
        ub = std::min(ub, ctx_batch);
    }
    return std::max(1, ub);
}

void pp_configure_ctx(const pp_config & cfg, llama_context * ctx_tgt) {
    if (!cfg.enabled() || !ctx_tgt) {
        return;
    }
    pp_ext_set_layer_range(ctx_tgt, cfg.layer_begin, cfg.layer_end);
    // Stages 0 & 1 emit unmasked [n_stream * n_embd * n_tokens] hyper-connection streams via nextn.
    // Stage 2 uses nextn (width n_embd) to feed its local MTP drafter.
    if (cfg.is_head() || cfg.is_middle()) {
        pp_ext_set_embeddings_nextn(ctx_tgt, true, false);
    } else if (cfg.is_tail() && cfg.spec_enabled) {
        pp_ext_set_embeddings_nextn(ctx_tgt, true, false);
    }
    PP_INF("configured stage=%d layers=[%d,%d)/%d n_embd=%d n_stream=%d fp16=%d ub=%d/%d overlap=%d\n",
           cfg.stage_id, cfg.layer_begin, cfg.layer_end, cfg.n_layer,
           cfg.n_embd, cfg.n_stream, (int) cfg.fp16_wire, cfg.ub_small, cfg.ub_large, (int) cfg.overlap);
}

// ============================================================================
// Head client (Stage 0)
// ============================================================================

struct pp_head_client {
    pp_config       cfg;
    llama_context * ctx_tgt = nullptr;
    pp_conv_pool    conv;
    pp_stage_mem    mem;

    int fd_s1   = -1; // Stage 0 -> Stage 1 forward channel
    int fd_s2   = -1; // Stage 0 -> Stage 2 direct commit/ack channel
    bool connected = false;
    std::string last_err;

    // Active decode state (updated from Stage 2's direct MSG_STEP_COMMIT)
    uint32_t    active_req_id  = 0;
    llama_seq_id active_seq_id = 0;
    llama_pos   active_pos     = 0;
    llama_token active_last_tok = 0;
    int32_t     active_n_draft = 0;
    llama_token active_draft[4] = {};

    // Reusable buffers
    std::vector<uint16_t> wire_dec;
    std::vector<uint8_t>  pkt_dec;
    std::vector<float>    zero_embd;
    std::vector<int32_t>  last_step_tokens;
    float *                        seen_slot_ptr[2] = { nullptr, nullptr };
    bool                           slots_distinct   = false;
    std::unique_ptr<common_batch>  dec_batch;
    pp_async_sender                tx;

    pp_head_client(const pp_config & c, llama_context * ctx)
        : cfg(c), ctx_tgt(ctx), conv(c.conv_threads) {}

    ~pp_head_client() {
        disconnect();
    }

    void disconnect() {
        tx.drain();
        close_fd(fd_s1);
        close_fd(fd_s2);
        connected = false;
    }

    bool fail(const std::string & msg) {
        last_err = msg;
        PP_ERR("%s\n", msg.c_str());
        return false;
    }

    bool do_handshake(int fd, uint32_t role, const char * peer_name) {
        const pp_hello hi = make_hello(cfg, ctx_tgt, nullptr, role);
        if (!send_struct(fd, MSG_HELLO, hi)) {
            return fail(std::string("failed to send MSG_HELLO to ") + peer_name);
        }
        pp_msg_hdr rh = {};
        if (!recv_hdr(fd, rh)) {
            return fail(std::string("failed to recv MSG_HELLO_ACK from ") + peer_name);
        }
        if (rh.type == MSG_ERROR) {
            pp_error_msg em = {};
            if (recv_struct_body(fd, rh, em)) {
                return fail(std::string(peer_name) + " rejected hello: " + em.msg);
            }
            return fail(std::string(peer_name) + " rejected hello");
        }
        if (rh.type != MSG_HELLO_ACK) {
            return fail(std::string("unexpected hello ack type from ") + peer_name);
        }
        pp_hello ack = {};
        if (!recv_struct_body(fd, rh, ack)) {
            return fail(std::string("bad MSG_HELLO_ACK body from ") + peer_name);
        }
        std::string verr;
        if (!validate_peer_hello(cfg, ack, ctx_tgt, verr)) {
            return fail(std::string(peer_name) + " hello mismatch: " + verr);
        }
        PP_INF("connected to %s (stage=%d layers=[%d,%d) mtp=%u fp16=%u)\n",
               peer_name, ack.stage_id, ack.layer_begin, ack.layer_end, ack.mtp_enabled, ack.fp16_wire);
        return true;
    }

    bool wait_commit_msg(uint32_t expect_req_id, pp_step_result & out, double t0_ms) {
        pp_msg_hdr hdr = {};
        if (!recv_hdr(fd_s2, hdr)) {
            disconnect();
            return fail("lost Stage 2 commit socket while waiting for MSG_STEP_COMMIT");
        }
        refresh_quickack(fd_s2);
        if (hdr.type == MSG_ERROR) {
            pp_error_msg em = {};
            recv_struct_body(fd_s2, hdr, em);
            out.err_code = em.err_code ? em.err_code : -1;
            out.err_msg  = em.msg;
            return fail(std::string("Stage 2 error: ") + em.msg);
        }
        if (hdr.type != MSG_STEP_COMMIT) {
            return fail("unexpected message type on Stage 2 commit socket: " + std::to_string(hdr.type));
        }
        pp_step_commit sc = {};
        if (!recv_struct_body(fd_s2, hdr, sc)) {
            return fail("bad MSG_STEP_COMMIT body");
        }
        if (sc.req_id != expect_req_id) {
            return fail("MSG_STEP_COMMIT req_id mismatch");
        }
        out.req_id       = sc.req_id;
        out.seq_id       = sc.seq_id;
        out.n_emitted    = sc.n_emitted;
        out.n_draft_next = sc.n_draft;
        out.rollback_pos = sc.rollback_pos;
        out.hit_eos      = sc.hit_eos != 0;
        out.err_code     = sc.err_code;
        out.t_step_ms    = now_ms() - t0_ms;
        for (int i = 0; i < std::min<int>(8, sc.n_emitted); ++i) {
            out.emitted_tokens[i] = sc.emitted_tokens[i];
        }
        for (int i = 0; i < std::min<int>(4, sc.n_draft); ++i) {
            out.next_draft[i] = sc.next_draft[i];
        }
        if (sc.err_code != 0) {
            out.err_msg = "stage 2 step error " + std::to_string(sc.err_code);
            return fail(out.err_msg);
        }
        if (sc.n_emitted < 1 || sc.n_emitted > 8 || sc.n_draft > 4) {
            return fail("invalid counts in MSG_STEP_COMMIT");
        }
        return true;
    }

    bool send_mem_op_sync(const pp_mem_op & op) {
        if (!connected && !pp_head_connect(*this)) {
            return false;
        }
        if (!send_struct(fd_s1, MSG_MEM_OP, op)) {
            disconnect();
            return fail("failed to send MSG_MEM_OP to Stage 1");
        }
        pp_msg_hdr hdr = {};
        if (!recv_hdr(fd_s2, hdr)) {
            disconnect();
            return fail("lost Stage 2 commit socket waiting for MSG_MEM_OP_ACK");
        }
        if (hdr.type == MSG_ERROR) {
            pp_error_msg em = {};
            recv_struct_body(fd_s2, hdr, em);
            return fail(std::string("remote mem_op error: ") + em.msg);
        }
        if (hdr.type != MSG_MEM_OP_ACK) {
            return fail("expected MSG_MEM_OP_ACK, got " + std::to_string(hdr.type));
        }
        pp_mem_op_ack ack = {};
        if (!recv_struct_body(fd_s2, hdr, ack)) {
            return fail("bad MSG_MEM_OP_ACK body");
        }
        if (ack.err_code != 0) {
            return fail("remote mem_op failed op=" + std::to_string(op.op) + " err=" + std::to_string(ack.err_code));
        }
        return true;
    }
};

pp_head_client * pp_head_create(const pp_config & cfg, llama_context * ctx_tgt) {
    return new pp_head_client(cfg, ctx_tgt);
}

void pp_head_destroy(pp_head_client * h) {
    delete h;
}

bool pp_head_connect(pp_head_client & h) {
    if (h.connected) {
        return true;
    }
    if (!h.cfg.is_head() || !h.cfg.valid()) {
        return h.fail("invalid PP Stage 0 configuration (need LLAMA_PP_PEERS=s1:port,s2:port and valid splits)");
    }
    h.disconnect();

    h.fd_s1 = connect_tcp(h.cfg.peers[0], h.cfg.sockbuf_bytes, h.cfg.recv_timeout_ms, h.cfg.connect_timeout_ms);
    if (h.fd_s1 < 0) {
        return h.fail("failed to connect to Stage 1 " + h.cfg.peers[0].host + ":" + std::to_string(h.cfg.peers[0].port));
    }
    if (!h.do_handshake(h.fd_s1, PP_ROLE_STAGE_FWD, "Stage1")) {
        h.disconnect();
        return false;
    }
    h.fd_s2 = connect_tcp(h.cfg.peers[1], h.cfg.sockbuf_bytes, h.cfg.recv_timeout_ms, h.cfg.connect_timeout_ms);
    if (h.fd_s2 < 0) {
        h.disconnect();
        return h.fail("failed to connect to Stage 2 " + h.cfg.peers[1].host + ":" + std::to_string(h.cfg.peers[1].port));
    }
    if (!h.do_handshake(h.fd_s2, PP_ROLE_HEAD_COMMIT, "Stage2")) {
        h.disconnect();
        return false;
    }
    h.connected = true;
    return true;
}

bool pp_head_is_connected(const pp_head_client & h) {
    return h.connected;
}

void pp_head_disconnect(pp_head_client & h) {
    h.disconnect();
}

std::string pp_head_last_error(const pp_head_client & h) {
    return h.last_err;
}

bool pp_head_mem_clear(pp_head_client & h, llama_seq_id seq_id) {
    pp_mem_op op = {};
    op.op     = PP_MEM_CLEAR;
    op.seq_id = seq_id;
    return h.send_mem_op_sync(op);
}

bool pp_head_mem_seq_rm(pp_head_client & h, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    pp_mem_op op = {};
    op.op     = PP_MEM_SEQ_RM;
    op.seq_id = seq_id;
    op.p0     = p0;
    op.p1     = p1;
    return h.send_mem_op_sync(op);
}

bool pp_head_mem_seq_cp(pp_head_client & h, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    pp_mem_op op = {};
    op.op         = PP_MEM_SEQ_CP;
    op.seq_id     = seq_id_src;
    op.seq_id_dst = seq_id_dst;
    op.p0         = p0;
    op.p1         = p1;
    return h.send_mem_op_sync(op);
}

bool pp_head_ckpt_save(pp_head_client & h, llama_seq_id seq_id, uint64_t ckpt_id, int64_t n_tokens, llama_pos pos_min, llama_pos pos_max) {
    pp_mem_op op = {};
    op.op       = PP_MEM_CKPT_SAVE;
    op.seq_id   = seq_id;
    op.ckpt_id  = ckpt_id;
    op.n_tokens = n_tokens;
    op.pos_min  = pos_min;
    op.pos_max  = pos_max;
    return h.send_mem_op_sync(op);
}

bool pp_head_ckpt_restore(pp_head_client & h, llama_seq_id seq_id, uint64_t ckpt_id, llama_pos rm_from_pos) {
    pp_mem_op op = {};
    op.op      = PP_MEM_CKPT_RESTORE;
    op.seq_id  = seq_id;
    op.ckpt_id = ckpt_id;
    op.p0      = rm_from_pos;
    return h.send_mem_op_sync(op);
}

bool pp_head_ckpt_erase(pp_head_client & h, uint64_t ckpt_id) {
    pp_mem_op op = {};
    op.op      = PP_MEM_CKPT_ERASE;
    op.ckpt_id = ckpt_id;
    return h.send_mem_op_sync(op);
}

bool pp_head_req_init(pp_head_client & h,
                      uint32_t req_id,
                      llama_seq_id seq_id,
                      const pp_sampling_params & sp,
                      int32_t n_draft_max) {
    if (!h.connected && !pp_head_connect(h)) {
        return false;
    }
    pp_req_init ri = {};
    ri.req_id            = req_id;
    ri.seq_id            = seq_id;
    ri.n_draft_max       = std::max(0, std::min(4, n_draft_max));
    ri.seed              = sp.seed;
    ri.temp              = sp.temp;
    ri.top_p             = sp.top_p;
    ri.top_k             = sp.top_k;
    ri.min_p             = sp.min_p;
    ri.repeat_penalty    = sp.repeat_penalty;
    ri.presence_penalty  = sp.presence_penalty;
    ri.frequency_penalty = sp.frequency_penalty;
    ri.penalty_last_n    = sp.penalty_last_n;
    ri.greedy            = (sp.greedy || sp.temp <= 0.0f) ? 1u : 0u;
    ri.stop_flags        = sp.stop_flags | (sp.ignore_eos ? PP_STOP_IGNORE_EOS : 0u);
    ri.n_eos             = (uint32_t) std::min<size_t>(PP_MAX_EOS, sp.eos_tokens.size());
    for (uint32_t i = 0; i < ri.n_eos; ++i) {
        ri.eos_tokens[i] = sp.eos_tokens[i];
    }
    if (!send_struct(h.fd_s1, MSG_REQ_INIT, ri)) {
        h.disconnect();
        return h.fail("failed to send MSG_REQ_INIT");
    }
    h.active_req_id  = req_id;
    h.active_seq_id  = seq_id;
    h.active_n_draft = 0;
    return true;
}

bool pp_head_prefill(pp_head_client & h,
                     uint32_t req_id,
                     llama_seq_id seq_id,
                     const llama_token * tokens,
                     int32_t n_tokens,
                     llama_pos pos0,
                     const pp_media_provider * media,
                     llama_pos save_ckpt_pos,
                     uint64_t save_ckpt_id,
                     const pp_ckpt_callback_t & on_stage0_ckpt,
                     pp_step_result & out) {
    out = {};
    if (n_tokens <= 0 || !tokens) {
        return h.fail("pp_head_prefill called with empty tokens");
    }
    if (!h.connected && !pp_head_connect(h)) {
        return false;
    }

    static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
    static const bool pp_ramp = env_bool("LLAMA_PP_PREFILL_RAMP", true);
    const double t0_ms = now_ms();
    double pf_comp_ms = 0.0, pf_tx_wait_ms = 0.0, pf_wait_commit_ms = 0.0;
    int pf_n_ub = 0, pf_n_tok = 0;
    const int32_t ctx_ub = (int32_t) llama_n_ubatch(h.ctx_tgt);
    const int32_t ctx_b  = (int32_t) llama_n_batch(h.ctx_tgt);
    int32_t max_ub = std::min(ctx_ub > 0 ? ctx_ub : INT32_MAX, ctx_b > 0 ? ctx_b : INT32_MAX);
    if (max_ub == INT32_MAX) {
        max_ub = h.cfg.ub_large;
    }
    const int32_t eff_small = std::max(1, std::min(h.cfg.ub_small, max_ub));
    const int32_t eff_large = std::max(eff_small, std::min(h.cfg.ub_large, max_ub));
    const int32_t ub        = h.cfg.pick_ub_size(n_tokens, ctx_ub, ctx_b);
    const bool    use_ramp  = pp_ramp && n_tokens >= 4 * eff_large && eff_small < eff_large;
    const bool has_images = media != nullptr && !media->images.empty();
    const bool is_mrope   = media != nullptr && media->is_mrope;

    pp_prefill_start ps = {};
    ps.req_id        = req_id;
    ps.seq_id        = seq_id;
    ps.pos0          = pos0;
    ps.n_tokens      = n_tokens;
    ps.ub_size       = use_ramp ? eff_large : ub;
    ps.save_ckpt_pos = save_ckpt_pos;
    ps.save_ckpt_id  = save_ckpt_id;
    if (!send_struct(h.fd_s1, MSG_PREFILL_START, ps)) {
        h.disconnect();
        return h.fail("failed to send MSG_PREFILL_START");
    }

    h.seen_slot_ptr[0] = h.seen_slot_ptr[1] = nullptr;
    h.slots_distinct = (pp_ext_get_embeddings_nextn_slots(h.ctx_tgt) >= 2);
    h.tx.start(h.fd_s1, h.cfg.fp16_wire, h.cfg.n_embd, h.cfg.n_stream, &h.conv, h.cfg.overlap);

    common_batch batch(h.ctx_tgt);
    int32_t row      = 0;
    llama_pos cur_pos = pos0;
    uint32_t ub_idx  = 0;
    size_t img_idx   = 0;
    bool ok          = true;

    while (row < n_tokens && ok) {
        const bool in_img = has_images && img_idx < media->images.size() && row == media->images[img_idx].first;
        int32_t n_take = 0;
        std::shared_ptr<const std::vector<float>> img_vec;
        int32_t img_row_off = 0;

        if (in_img) {
            const int32_t img_beg = media->images[img_idx].first;
            const int32_t img_end = media->images[img_idx].second;
            if (!media->encode) {
                ok = h.fail("pp_head_prefill: media image chunk without encode callback");
                break;
            }
            img_vec = media->encode(img_beg);
            if (!img_vec || img_vec->size() < (size_t) (img_end - img_beg) * (size_t) h.cfg.n_embd) {
                ok = h.fail("pp_head_prefill: media encode failed at row " + std::to_string(img_beg));
                break;
            }
            // Stream the image chunk in sub-ubatches of <= ub rows.
            int32_t img_cur = img_beg;
            while (img_cur < img_end && ok) {
                n_take = std::min(ub, img_end - img_cur);
                img_row_off = img_cur - img_beg;
                const bool is_final = (img_cur + n_take == n_tokens);
                uint32_t ub_flags = PP_UB_FLAG_IS_EMBD;
                if (is_final) {
                    ub_flags |= PP_UB_FLAG_FINAL;
                }
                if (is_mrope) {
                    ub_flags |= PP_UB_FLAG_HAS_MROPE;
                }

                const int slot = (int) (ub_idx & 1u);
                const double tw0 = pp_prof ? now_ms() : 0.0;
                const bool slot_ok = h.tx.wait_slot(slot);
                if (pp_prof) {
                    pf_tx_wait_ms += now_ms() - tw0;
                }
                if (!slot_ok) {
                    ok = h.fail("prefill sender failed before image ubatch");
                    break;
                }
                pp_ext_set_embeddings_nextn_slot(h.ctx_tgt, slot);

                const float * e_ptr = img_vec->data() + (size_t) img_row_off * (size_t) h.cfg.n_embd;
                const llama_pos * mpos = is_mrope ? (media->pos.data() + (size_t) img_cur * 4) : nullptr;
                if (!build_stage_batch(batch, seq_id, cur_pos, n_take, nullptr, mpos, true, e_ptr, h.cfg.n_embd, false, false, h.zero_embd)) {
                    ok = h.fail("failed to build Stage 0 image batch");
                    break;
                }
                const double tc0 = pp_prof ? now_ms() : 0.0;
                const int32_t rc = llama_process(h.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (pp_prof) {
                    pf_comp_ms += now_ms() - tc0;
                    pf_n_ub += 1;
                    pf_n_tok += n_take;
                }
                if (rc != 0) {
                    ok = h.fail("Stage 0 llama_process(image) failed rc=" + std::to_string(rc));
                    break;
                }
                float * nxt_ptr = pp_ext_get_embeddings_nextn(h.ctx_tgt);
                if (!nxt_ptr) {
                    ok = h.fail("Stage 0 llama_get_embeddings_nextn returned null");
                    break;
                }
                h.seen_slot_ptr[slot] = nxt_ptr;
                if (h.seen_slot_ptr[0] != nullptr && h.seen_slot_ptr[1] != nullptr) {
                    h.slots_distinct = (h.seen_slot_ptr[0] != h.seen_slot_ptr[1]);
                }
                const size_t n_floats = (size_t) n_take * (size_t) h.cfg.n_stream * (size_t) h.cfg.n_embd;

                pp_tx_job job;
                job.slot     = slot;
                job.req_id   = req_id;
                job.ub_idx   = ub_idx;
                job.pos0     = cur_pos;
                job.n_tok    = n_take;
                job.seq_id   = (uint32_t) seq_id;
                job.ub_flags = ub_flags;
                // Bounce-copy until slot 0 and slot 1 pointers are proven distinct (prevents overwrite if single-buffered).
                if (h.cfg.overlap && !h.slots_distinct) {
                    h.tx.bounce[slot].assign(nxt_ptr, nxt_ptr + n_floats);
                    job.streams_f32 = h.tx.bounce[slot].data();
                } else {
                    job.streams_f32 = nxt_ptr;
                }
                if (is_mrope) {
                    job.mrope_pos.assign(mpos, mpos + (size_t) n_take * 4);
                }
                job.img_embd_f32.assign(e_ptr, e_ptr + (size_t) n_take * (size_t) h.cfg.n_embd);

                const double ts0 = pp_prof ? now_ms() : 0.0;
                const bool sub_ok = h.tx.submit(std::move(job));
                if (pp_prof) {
                    pf_tx_wait_ms += now_ms() - ts0;
                }
                if (!sub_ok) {
                    ok = h.fail("Stage 0 failed to enqueue image ubatch");
                    break;
                }

                if (is_mrope) {
                    llama_pos max_t = cur_pos;
                    for (int32_t k = 0; k < n_take; ++k) {
                        max_t = std::max(max_t, mpos[(size_t) k * 4] + 1);
                    }
                    cur_pos = max_t;
                } else {
                    cur_pos += n_take;
                }
                img_cur += n_take;
                ub_idx++;
            }
            row = img_end;
            img_idx++;
            continue;
        }

        // Contiguous text segment up to next image chunk (or end of prompt).
        int32_t seg_end = n_tokens;
        if (has_images && img_idx < media->images.size()) {
            seg_end = std::min(seg_end, media->images[img_idx].first);
        }
        if (use_ramp) {
            const int32_t ramp_edge = 2 * eff_small;
            const int32_t rem_total = n_tokens - row;
            if (row < ramp_edge) {
                n_take = std::min(eff_small, ramp_edge - row);
            } else if (rem_total <= ramp_edge) {
                n_take = (rem_total > eff_small) ? eff_small : rem_total;
            } else {
                const int32_t tail_start = n_tokens - ramp_edge;
                n_take = std::min(eff_large, tail_start - row);
            }
            n_take = std::min(n_take, seg_end - row);
        } else {
            n_take = std::min(ub, seg_end - row);
        }
        bool ckpt_after = false;
        if (save_ckpt_pos > cur_pos && save_ckpt_pos <= cur_pos + n_take) {
            n_take = (int32_t) (save_ckpt_pos - cur_pos);
            ckpt_after = true;
        }
        const bool is_final = (row + n_take == n_tokens);
        if (is_final) {
            ckpt_after = false;
        }
        uint32_t ub_flags = 0;
        if (is_final) {
            ub_flags |= PP_UB_FLAG_FINAL;
        }
        if (ckpt_after) {
            ub_flags |= PP_UB_FLAG_CKPT_AFTER;
        }

        const int slot = (int) (ub_idx & 1u);
        const double tw0 = pp_prof ? now_ms() : 0.0;
        const bool slot_ok = h.tx.wait_slot(slot);
        if (pp_prof) {
            pf_tx_wait_ms += now_ms() - tw0;
        }
        if (!slot_ok) {
            ok = h.fail("prefill sender failed before text ubatch");
            break;
        }
        pp_ext_set_embeddings_nextn_slot(h.ctx_tgt, slot);

        if (!build_stage_batch(batch, seq_id, cur_pos, n_take, tokens + row, nullptr, false, nullptr, h.cfg.n_embd, false, false, h.zero_embd)) {
            ok = h.fail("failed to build Stage 0 text batch");
            break;
        }
        const double tc0 = pp_prof ? now_ms() : 0.0;
        const int32_t rc = llama_process(h.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (pp_prof) {
            pf_comp_ms += now_ms() - tc0;
            pf_n_ub += 1;
            pf_n_tok += n_take;
        }
        if (rc != 0) {
            ok = h.fail("Stage 0 llama_process(text) failed rc=" + std::to_string(rc));
            break;
        }
        float * nxt_ptr = pp_ext_get_embeddings_nextn(h.ctx_tgt);
        if (!nxt_ptr) {
            ok = h.fail("Stage 0 llama_get_embeddings_nextn returned null");
            break;
        }
        h.seen_slot_ptr[slot] = nxt_ptr;
        if (h.seen_slot_ptr[0] != nullptr && h.seen_slot_ptr[1] != nullptr) {
            h.slots_distinct = (h.seen_slot_ptr[0] != h.seen_slot_ptr[1]);
        }
        const size_t n_floats = (size_t) n_take * (size_t) h.cfg.n_stream * (size_t) h.cfg.n_embd;

        if (ckpt_after && on_stage0_ckpt) {
            const llama_pos pmin = llama_memory_seq_pos_min(llama_get_memory(h.ctx_tgt), seq_id);
            const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(h.ctx_tgt), seq_id);
            on_stage0_ckpt(row + n_take, pmin, pmax);
        }

        pp_tx_job job;
        job.slot     = slot;
        job.req_id   = req_id;
        job.ub_idx   = ub_idx;
        job.pos0     = cur_pos;
        job.n_tok    = n_take;
        job.seq_id   = (uint32_t) seq_id;
        job.ub_flags = ub_flags;
        job.tokens.assign(tokens + row, tokens + row + n_take);
        if (h.cfg.overlap && !h.slots_distinct) {
            h.tx.bounce[slot].assign(nxt_ptr, nxt_ptr + n_floats);
            job.streams_f32 = h.tx.bounce[slot].data();
        } else {
            job.streams_f32 = nxt_ptr;
        }
        const double ts0 = pp_prof ? now_ms() : 0.0;
        const bool sub_ok = h.tx.submit(std::move(job));
        if (pp_prof) {
            pf_tx_wait_ms += now_ms() - ts0;
        }
        if (!sub_ok) {
            ok = h.fail("Stage 0 failed to enqueue text ubatch");
            break;
        }

        cur_pos += n_take;
        row     += n_take;
        ub_idx++;
    }

    const double td0 = pp_prof ? now_ms() : 0.0;
    const bool tx_ok = h.tx.drain();
    if (pp_prof) {
        pf_tx_wait_ms += now_ms() - td0;
    }
    if (!ok || !tx_ok) {
        pp_error_msg em;
        fill_err_msg(em, req_id, 0, -1, h.last_err.empty() ? "Stage 0 prefill tx failed" : h.last_err);
        send_struct(h.fd_s1, MSG_ERROR, em);
        h.disconnect();
        return false;
    }

    pp_prefill_end pe = {};
    pe.req_id   = req_id;
    pe.seq_id   = seq_id;
    pe.pos_last = cur_pos - 1;
    if (!send_struct(h.fd_s1, MSG_PREFILL_END, pe)) {
        h.disconnect();
        return h.fail("failed to send MSG_PREFILL_END");
    }

    const double twc0 = pp_prof ? now_ms() : 0.0;
    if (!h.wait_commit_msg(req_id, out, t0_ms)) {
        return false;
    }
    if (pp_prof) {
        const double pf_end_ms = now_ms();
        pf_wait_commit_ms = pf_end_ms - twc0;
        PP_INF("[PP_PROF] s0 prefill n_tok=%d n_ub=%d total=%.2fms comp=%.2fms tx_wait=%.2fms wait_commit=%.2fms\n",
               pf_n_tok, pf_n_ub, pf_end_ms - t0_ms, pf_comp_ms, pf_tx_wait_ms, pf_wait_commit_ms);
    }

    h.active_req_id   = req_id;
    h.active_seq_id   = seq_id;
    h.active_pos      = out.rollback_pos;
    h.active_last_tok = out.emitted_tokens[out.n_emitted - 1];
    h.active_n_draft  = out.n_draft_next;
    for (int i = 0; i < out.n_draft_next; ++i) {
        h.active_draft[i] = out.next_draft[i];
    }
    return true;
}

bool pp_head_decode_step(pp_head_client & h,
                         uint32_t req_id,
                         llama_seq_id seq_id,
                         pp_step_result & out) {
    out = {};
    if (!h.connected) {
        return h.fail("pp_head_decode_step called while disconnected");
    }
    static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
    static int d_cnt = 0;
    static double d_comp_ms = 0, d_tx_ms = 0, d_wait_ms = 0, d_rb_ms = 0, d_tot_ms = 0;
    const double t0_ms = now_ms();
    const llama_pos pos0 = h.active_pos;
    const int32_t n_draft = std::max(0, std::min(4, h.active_n_draft));
    const int32_t n_tok   = 1 + n_draft;

    h.last_step_tokens.resize((size_t) n_tok);
    h.last_step_tokens[0] = h.active_last_tok;
    for (int32_t i = 0; i < n_draft; ++i) {
        h.last_step_tokens[(size_t) (i + 1)] = h.active_draft[i];
    }

    if (!h.mem.begin_decode_step(h.cfg, h.ctx_tgt, seq_id, pos0, n_tok)) {
        return h.fail("Stage 0 begin_decode_step failed");
    }

    if (!h.dec_batch) {
        h.dec_batch = std::make_unique<common_batch>(h.ctx_tgt);
    }
    common_batch & batch = *h.dec_batch;
    if (!build_stage_batch(batch, seq_id, pos0, n_tok, h.last_step_tokens.data(), nullptr, false, nullptr, h.cfg.n_embd, false, false, h.zero_embd)) {
        return h.fail("Stage 0 failed to build decode batch");
    }
    pp_ext_set_embeddings_nextn_slot(h.ctx_tgt, 0);
    const double tdc0 = pp_prof ? now_ms() : 0.0;
    const int32_t rc = llama_process(h.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (pp_prof) {
        d_comp_ms += now_ms() - tdc0;
    }
    if (rc != 0) {
        return h.fail("Stage 0 llama_process(decode) failed rc=" + std::to_string(rc));
    }
    float * nxt_ptr = pp_ext_get_embeddings_nextn(h.ctx_tgt);
    if (!nxt_ptr) {
        return h.fail("Stage 0 decode nextn ptr null");
    }

    const double tdt0 = pp_prof ? now_ms() : 0.0;
    const size_t n_floats = (size_t) n_tok * (size_t) h.cfg.n_stream * (size_t) h.cfg.n_embd;
    const size_t streams_bytes = h.cfg.fp16_wire ? n_floats * sizeof(uint16_t) : n_floats * sizeof(float);

    pp_decode_step_hdr dh = {};
    dh.req_id        = req_id;
    dh.seq_id        = seq_id;
    dh.pos0          = pos0;
    dh.n_tok         = n_tok;
    dh.fp16_wire     = h.cfg.fp16_wire ? 1u : 0u;
    dh.streams_bytes = streams_bytes;
    for (int32_t i = 0; i < n_tok; ++i) {
        dh.tokens[i] = h.last_step_tokens[(size_t) i];
    }

    const void * wire_ptr = nxt_ptr;
    if (h.cfg.fp16_wire) {
        h.wire_dec.resize(n_floats);
        h.conv.f32_to_f16(nxt_ptr, h.wire_dec.data(), n_floats);
        wire_ptr = h.wire_dec.data();
    }

    if (!send_frame_2(h.fd_s1, MSG_DECODE_STEP, 0, &dh, sizeof(dh), wire_ptr, streams_bytes, &h.pkt_dec)) {
        h.disconnect();
        return h.fail("Stage 0 failed to send MSG_DECODE_STEP");
    }
    const double tdw0 = pp_prof ? now_ms() : 0.0;
    if (pp_prof) {
        d_tx_ms += tdw0 - tdt0;
    }

    out.n_draft_sent = n_draft;
    if (!h.wait_commit_msg(req_id, out, t0_ms)) {
        return false;
    }
    const double tdr0 = pp_prof ? now_ms() : 0.0;
    if (pp_prof) {
        d_wait_ms += tdr0 - tdw0;
    }

    if (out.n_emitted < n_tok) {
        const bool rb_ok = h.mem.rollback_decode_step(
                h.ctx_tgt, nullptr, seq_id, pos0, out.n_emitted, n_tok,
                [&](int32_t n_keep) -> bool {
                    common_batch rb(h.ctx_tgt);
                    if (!build_stage_batch(rb, seq_id, pos0, n_keep, h.last_step_tokens.data(), nullptr, false, nullptr, h.cfg.n_embd, false, false, h.zero_embd)) {
                        return false;
                    }
                    return llama_process(h.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, rb.get()) == 0;
                });
        if (!rb_ok) {
            return h.fail("Stage 0 decode rollback failed");
        }
    } else {
        h.mem.step_snap_valid = false;
    }
    if (pp_prof) {
        const double td_end = now_ms();
        d_rb_ms += td_end - tdr0;
        d_tot_ms += td_end - t0_ms;
        d_cnt += 1;
        if (d_cnt % 32 == 0) {
            PP_INF("[PP_PROF] s0 dec avg32: comp=%.2fms tx=%.2fms wait_commit=%.2fms rb=%.2fms total=%.2fms\n",
                   d_comp_ms / 32.0, d_tx_ms / 32.0, d_wait_ms / 32.0, d_rb_ms / 32.0, d_tot_ms / 32.0);
            d_comp_ms = d_tx_ms = d_wait_ms = d_rb_ms = d_tot_ms = 0.0;
        }
    }

    h.active_pos      = out.rollback_pos;
    h.active_last_tok = out.emitted_tokens[out.n_emitted - 1];
    h.active_n_draft  = out.n_draft_next;
    for (int i = 0; i < out.n_draft_next; ++i) {
        h.active_draft[i] = out.next_draft[i];
    }
    return true;
}

bool pp_head_req_end(pp_head_client & h,
                     uint32_t req_id,
                     llama_seq_id seq_id,
                     llama_pos final_pos,
                     uint32_t reason) {
    h.active_n_draft = 0;
    if (!h.connected) {
        return true;
    }
    pp_req_end re = { req_id, seq_id, final_pos, reason };
    if (!send_struct(h.fd_s1, MSG_REQ_END, re)) {
        h.disconnect();
        return h.fail("failed to send MSG_REQ_END");
    }
    return true;
}

// ============================================================================
// Worker helpers (Stage 1 & Stage 2)
// ============================================================================

namespace {

struct pp_rx_pipe {
    int                   fd      = -1;
    bool                  decode_img = false;
    int32_t               n_embd  = 0;
    int32_t               n_stream = 3;
    const llama_model *   model   = nullptr;
    pp_conv_pool *        conv    = nullptr;
    bool                  overlap = true;

    pp_pinned_f32         rx_f32[2];
    std::vector<uint16_t> wire_streams;
    std::vector<uint16_t> wire_img;

    std::mutex              mu;
    std::condition_variable cv;
    std::deque<pp_rx_job>   ready;
    bool                    slot_busy[2] = { false, false };
    bool                    done = false;
    std::thread             th;

    void start(int sock_fd, bool want_img_f32, int32_t embd, int32_t stream,
               const llama_model * mdl, pp_conv_pool * pool, bool use_overlap) {
        fd         = sock_fd;
        decode_img = want_img_f32;
        n_embd     = embd;
        n_stream   = stream;
        model      = mdl;
        conv       = pool;
        overlap    = use_overlap;
        slot_busy[0] = slot_busy[1] = false;
        done = false;
        ready.clear();
        if (overlap) {
            th = std::thread([this]() { run(); });
        }
    }

    bool recv_one_sync(pp_rx_job & out) {
        pp_msg_hdr hdr = {};
        if (!recv_hdr(fd, hdr)) {
            out.is_err = true;
            out.err    = "EOF/error reading prefill stream";
            return true;
        }
        if (hdr.type == MSG_PREFILL_END) {
            out.is_end = true;
            if (!recv_struct_body(fd, hdr, out.end_msg)) {
                out.is_err = true;
                out.err    = "bad MSG_PREFILL_END";
            }
            return true;
        }
        if (hdr.type == MSG_ERROR) {
            pp_error_msg em = {};
            recv_struct_body(fd, hdr, em);
            out.is_err = true;
            out.err    = em.msg;
            return true;
        }
        if (hdr.type != MSG_PREFILL_UBATCH) {
            out.is_err = true;
            out.err    = "unexpected msg during prefill: " + std::to_string(hdr.type);
            return true;
        }
        out.slot = 0;
        if (!recv_prefill_ubatch(fd, hdr, decode_img, n_embd, n_stream, *conv, rx_f32[0], model, wire_streams, wire_img, out)) {
            out.is_err = true;
        }
        return false;
    }

    bool next(pp_rx_job & out) {
        if (!overlap) {
            recv_one_sync(out);
            return true;
        }
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return !ready.empty(); });
        out = std::move(ready.front());
        ready.pop_front();
        return true;
    }

    void release_slot(int slot) {
        if (!overlap) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            slot_busy[slot & 1] = false;
        }
        cv.notify_all();
    }

    void finish() {
        if (th.joinable()) {
            th.join();
        }
    }

    void run() {
        int slot = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return !slot_busy[slot]; });
            }
            pp_msg_hdr hdr = {};
            pp_rx_job job;
            job.slot = slot;
            if (!recv_hdr(fd, hdr)) {
                job.is_err = true;
                job.err    = "EOF/error reading prefill stream";
                std::lock_guard<std::mutex> lk(mu);
                ready.push_back(std::move(job));
                done = true;
                cv.notify_all();
                return;
            }
            if (hdr.type == MSG_PREFILL_END) {
                job.is_end = true;
                if (!recv_struct_body(fd, hdr, job.end_msg)) {
                    job.is_err = true;
                    job.err    = "bad MSG_PREFILL_END";
                }
                std::lock_guard<std::mutex> lk(mu);
                ready.push_back(std::move(job));
                done = true;
                cv.notify_all();
                return;
            }
            if (hdr.type == MSG_ERROR) {
                pp_error_msg em = {};
                recv_struct_body(fd, hdr, em);
                job.is_err = true;
                job.err    = em.msg;
                std::lock_guard<std::mutex> lk(mu);
                ready.push_back(std::move(job));
                done = true;
                cv.notify_all();
                return;
            }
            if (hdr.type != MSG_PREFILL_UBATCH) {
                job.is_err = true;
                job.err    = "unexpected msg during prefill: " + std::to_string(hdr.type);
                std::lock_guard<std::mutex> lk(mu);
                ready.push_back(std::move(job));
                done = true;
                cv.notify_all();
                return;
            }
            if (!recv_prefill_ubatch(fd, hdr, decode_img, n_embd, n_stream, *conv, rx_f32[slot], model, wire_streams, wire_img, job)) {
                job.is_err = true;
                std::lock_guard<std::mutex> lk(mu);
                ready.push_back(std::move(job));
                done = true;
                cv.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                slot_busy[slot] = true;
                ready.push_back(std::move(job));
            }
            cv.notify_all();
            slot ^= 1;
        }
    }
};

// ============================================================================
// Stage 1 (Middle): [split0, split1)
// ============================================================================

static void serve_stage1_conn(int fd_in, int & fd_s2, const pp_config & cfg, llama_context * ctx_tgt,
                              pp_conv_pool & conv_rx, pp_conv_pool & conv_tx,
                              pp_stage_mem & mem, const std::atomic<bool> * stop) {
    const llama_model * model = llama_get_model(ctx_tgt);

    pp_msg_hdr h0 = {};
    pp_hello remote_h = {};
    if (!recv_hdr(fd_in, h0) || h0.type != MSG_HELLO || !recv_struct_body(fd_in, h0, remote_h)) {
        PP_WRN("%s", "Stage 1: invalid hello from Stage 0\n");
        return;
    }
    std::string verr;
    if (!validate_peer_hello(cfg, remote_h, ctx_tgt, verr)) {
        pp_error_msg em;
        fill_err_msg(em, 0, 1, -1, verr);
        send_struct(fd_in, MSG_ERROR, em);
        return;
    }

    // Ensure upstream connection to Stage 2 is alive.
    if (fd_s2 < 0) {
        fd_s2 = connect_tcp(cfg.next, cfg.sockbuf_bytes, cfg.recv_timeout_ms, cfg.connect_timeout_ms, stop);
        if (fd_s2 < 0) {
            pp_error_msg em;
            fill_err_msg(em, 0, 1, -2, "Stage 1 cannot connect to Stage 2");
            send_struct(fd_in, MSG_ERROR, em);
            return;
        }
        const pp_hello hi = make_hello(cfg, ctx_tgt, nullptr, PP_ROLE_STAGE_FWD);
        pp_msg_hdr ah = {};
        pp_hello ack = {};
        if (!send_struct(fd_s2, MSG_HELLO, hi) || !recv_hdr(fd_s2, ah) || ah.type != MSG_HELLO_ACK ||
            !recv_struct_body(fd_s2, ah, ack) || !validate_peer_hello(cfg, ack, ctx_tgt, verr)) {
            close_fd(fd_s2);
            pp_error_msg em;
            fill_err_msg(em, 0, 1, -3, "Stage 1->2 handshake failed");
            send_struct(fd_in, MSG_ERROR, em);
            return;
        }
        PP_INF("Stage 1 connected to Stage 2 (layers=[%d,%d) mtp=%u)\n",
               ack.layer_begin, ack.layer_end, ack.mtp_enabled);
    }

    if (!send_struct(fd_in, MSG_HELLO_ACK, make_hello(cfg, ctx_tgt, nullptr, PP_ROLE_STAGE_FWD))) {
        return;
    }

    pp_rx_pipe rx;
    pp_async_sender tx;
    pp_pinned_f32 dec_f32;
    std::vector<uint16_t> dec_wire_in, dec_wire_out;
    std::vector<uint8_t>  dec_pkt_out;
    std::vector<float>    zero_embd;
    common_batch batch(ctx_tgt);
    float * seen_slot_ptr[2] = { nullptr, nullptr };
    bool    slots_distinct   = false;

    while (!(stop && stop->load(std::memory_order_relaxed))) {
        pp_msg_hdr hdr = {};
        if (!recv_hdr(fd_in, hdr)) {
            PP_INF("%s", "Stage 1: Stage 0 disconnected\n");
            break;
        }

        if (hdr.type == MSG_MEM_OP) {
            pp_mem_op op = {};
            if (!recv_struct_body(fd_in, hdr, op)) {
                break;
            }
            llama_pos pmax = -1;
            const int32_t rc = mem.apply_mem_op(op, ctx_tgt, nullptr, nullptr, pmax);
            if (rc != 0) {
                PP_ERR("Stage 1 mem_op=%u failed rc=%d\n", op.op, rc);
            }
            if (!send_struct(fd_s2, MSG_MEM_OP, op)) {
                close_fd(fd_s2);
                break;
            }
            // Wait for Stage 2's ack on our full-duplex s1->s2 socket so pipeline stays ordered.
            pp_msg_hdr ah = {};
            pp_mem_op_ack ack = {};
            if (!recv_hdr(fd_s2, ah) || ah.type != MSG_MEM_OP_ACK || !recv_struct_body(fd_s2, ah, ack)) {
                close_fd(fd_s2);
                break;
            }
            continue;
        }

        if (hdr.type == MSG_REQ_INIT) {
            pp_req_init ri = {};
            if (!recv_struct_body(fd_in, hdr, ri) || !send_struct(fd_s2, MSG_REQ_INIT, ri)) {
                close_fd(fd_s2);
                break;
            }
            continue;
        }

        if (hdr.type == MSG_REQ_END) {
            pp_req_end re = {};
            if (!recv_struct_body(fd_in, hdr, re) || !send_struct(fd_s2, MSG_REQ_END, re)) {
                close_fd(fd_s2);
                break;
            }
            continue;
        }

        if (hdr.type == MSG_PREFILL_START) {
            static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
            const double pf_t0 = pp_prof ? now_ms() : 0.0;
            double pf_rx_ms = 0.0, pf_comp_ms = 0.0, pf_tx_wait_ms = 0.0, pf_wait_commit_ms = 0.0;
            int pf_n_ub = 0, pf_n_tok = 0;
            pp_prefill_start ps = {};
            if (!recv_struct_body(fd_in, hdr, ps) || !send_struct(fd_s2, MSG_PREFILL_START, ps)) {
                close_fd(fd_s2);
                break;
            }
            seen_slot_ptr[0] = seen_slot_ptr[1] = nullptr;
            slots_distinct = (pp_ext_get_embeddings_nextn_slots(ctx_tgt) >= 2);
            rx.start(fd_in, /*want_img_f32=*/false, cfg.n_embd, cfg.n_stream, model, &conv_rx, cfg.overlap);
            tx.start(fd_s2, cfg.fp16_wire, cfg.n_embd, cfg.n_stream, &conv_tx, cfg.overlap);

            bool ok = true;
            pp_prefill_end pe = {};
            while (true) {
                const double tr0 = pp_prof ? now_ms() : 0.0;
                pp_rx_job rj;
                rx.next(rj);
                if (pp_prof) {
                    pf_rx_ms += now_ms() - tr0;
                }
                if (rj.is_err) {
                    PP_ERR("Stage 1 prefill rx error: %s\n", rj.err.c_str());
                    ok = false;
                    break;
                }
                if (rj.is_end) {
                    pe = rj.end_msg;
                    break;
                }
                const auto & u = rj.hdr;
                const int s_in = rj.slot;
                const int s_out = (int) (u.ub_idx & 1u);
                const size_t n_floats = (size_t) u.n_tok * (size_t) cfg.n_stream * (size_t) cfg.n_embd;

                const double tw0 = pp_prof ? now_ms() : 0.0;
                const bool slot_ok = tx.wait_slot(s_out);
                if (pp_prof) {
                    pf_tx_wait_ms += now_ms() - tw0;
                }
                if (!slot_ok) {
                    rx.release_slot(s_in);
                    ok = false;
                    break;
                }

                pp_ext_set_hc_input(ctx_tgt, rx.rx_f32[s_in].data, u.pos0, u.n_tok);
                pp_ext_set_embeddings_nextn_slot(ctx_tgt, s_out);

                const bool is_embd = (u.ub_flags & PP_UB_FLAG_IS_EMBD) != 0;
                const llama_pos * mpos = (u.ub_flags & PP_UB_FLAG_HAS_MROPE) ? rj.mrope_pos.data() : nullptr;
                if (!build_stage_batch(batch, (llama_seq_id) u.seq_id, u.pos0, u.n_tok,
                                       rj.tokens.empty() ? nullptr : rj.tokens.data(),
                                       mpos, is_embd, nullptr, cfg.n_embd, false, false, zero_embd)) {
                    rx.release_slot(s_in);
                    ok = false;
                    break;
                }
                const double tc0 = pp_prof ? now_ms() : 0.0;
                const int32_t rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (pp_prof) {
                    pf_comp_ms += now_ms() - tc0;
                    pf_n_ub += 1;
                    pf_n_tok += u.n_tok;
                }
                if (rc != 0) {
                    PP_ERR("Stage 1 llama_process(prefill) failed rc=%d\n", rc);
                    rx.release_slot(s_in);
                    ok = false;
                    break;
                }
                float * nxt_ptr = pp_ext_get_embeddings_nextn(ctx_tgt);
                rx.release_slot(s_in);
                if (!nxt_ptr) {
                    ok = false;
                    break;
                }
                seen_slot_ptr[s_out] = nxt_ptr;
                if (seen_slot_ptr[0] != nullptr && seen_slot_ptr[1] != nullptr) {
                    slots_distinct = (seen_slot_ptr[0] != seen_slot_ptr[1]);
                }

                if (u.ub_flags & PP_UB_FLAG_CKPT_AFTER) {
                    mem.ckpt_save(ctx_tgt, nullptr, nullptr, ps.save_ckpt_id, (llama_seq_id) u.seq_id, -1, -1, -1);
                }

                pp_tx_job tj;
                tj.slot       = s_out;
                tj.req_id     = u.req_id;
                tj.ub_idx     = u.ub_idx;
                tj.pos0       = u.pos0;
                tj.n_tok      = u.n_tok;
                tj.seq_id     = u.seq_id;
                tj.ub_flags   = u.ub_flags;
                tj.tokens     = std::move(rj.tokens);
                tj.mrope_pos  = std::move(rj.mrope_pos);
                tj.img_embd_raw = std::move(rj.img_embd_raw);
                tj.img_is_raw = true;
                if (cfg.overlap && !slots_distinct) {
                    tx.bounce[s_out].assign(nxt_ptr, nxt_ptr + n_floats);
                    tj.streams_f32 = tx.bounce[s_out].data();
                } else {
                    tj.streams_f32 = nxt_ptr;
                }
                const double ts0 = pp_prof ? now_ms() : 0.0;
                const bool sub_ok = tx.submit(std::move(tj));
                if (pp_prof) {
                    pf_tx_wait_ms += now_ms() - ts0;
                }
                if (!sub_ok) {
                    ok = false;
                    break;
                }
            }

            rx.finish();
            const double td0 = pp_prof ? now_ms() : 0.0;
            const bool tx_ok = tx.drain();
            if (pp_prof) {
                pf_tx_wait_ms += now_ms() - td0;
            }
            if (!ok || !tx_ok) {
                pp_error_msg em;
                fill_err_msg(em, ps.req_id, 1, -1, "Stage 1 prefill failed");
                send_struct(fd_s2, MSG_ERROR, em);
                close_fd(fd_s2);
                break;
            }
            if (!send_struct(fd_s2, MSG_PREFILL_END, pe)) {
                close_fd(fd_s2);
                break;
            }
            // Wait for Stage 2's direct commit reply on s1->s2 full-duplex socket.
            const double twc0 = pp_prof ? now_ms() : 0.0;
            pp_msg_hdr ch = {};
            pp_step_commit sc = {};
            if (!recv_hdr(fd_s2, ch) || ch.type != MSG_STEP_COMMIT || !recv_struct_body(fd_s2, ch, sc)) {
                close_fd(fd_s2);
                break;
            }
            if (pp_prof) {
                const double pf_end = now_ms();
                pf_wait_commit_ms = pf_end - twc0;
                PP_INF("[PP_PROF] s1 prefill n_tok=%d n_ub=%d total=%.2fms comp=%.2fms rx_wait=%.2fms tx_wait=%.2fms wait_commit=%.2fms\n",
                       pf_n_tok, pf_n_ub, pf_end - pf_t0, pf_comp_ms, pf_rx_ms, pf_tx_wait_ms, pf_wait_commit_ms);
            }
            continue;
        }

        if (hdr.type == MSG_DECODE_STEP) {
            static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
            static int d_cnt = 0;
            static double d_rx_ms = 0, d_comp_ms = 0, d_tx_ms = 0, d_wait_ms = 0, d_rb_ms = 0;
            const double td_t0 = pp_prof ? now_ms() : 0.0;
            pp_decode_step_hdr dh = {};
            if (hdr.payload_len < sizeof(dh) || !recv_all(fd_in, &dh, sizeof(dh))) {
                break;
            }
            if (dh.n_tok < 1 || dh.n_tok > (int32_t) PP_MAX_DECODE_T) {
                PP_ERR("Stage 1: invalid decode n_tok=%d\n", dh.n_tok);
                break;
            }
            const size_t n_floats = (size_t) dh.n_tok * (size_t) cfg.n_stream * (size_t) cfg.n_embd;
            const uint64_t exp_bytes = dh.fp16_wire ? n_floats * sizeof(uint16_t) : n_floats * sizeof(float);
            if (dh.streams_bytes != exp_bytes || hdr.payload_len != sizeof(dh) + exp_bytes) {
                PP_ERR("%s", "Stage 1: decode payload size mismatch\n");
                break;
            }
            dec_f32.ensure(model, n_floats);
            if (dh.fp16_wire) {
                dec_wire_in.resize(n_floats);
                if (!recv_all(fd_in, dec_wire_in.data(), (size_t) exp_bytes)) {
                    break;
                }
                refresh_quickack(fd_in);
                conv_rx.f16_to_f32(dec_wire_in.data(), dec_f32.data, n_floats);
            } else {
                if (!recv_all(fd_in, dec_f32.data, (size_t) exp_bytes)) {
                    break;
                }
                refresh_quickack(fd_in);
            }

            const llama_seq_id seq_id = (llama_seq_id) dh.seq_id;
            if (!mem.begin_decode_step(cfg, ctx_tgt, seq_id, dh.pos0, dh.n_tok)) {
                break;
            }
            if (pp_prof) {
                d_rx_ms += now_ms() - td_t0;
            }
            pp_ext_set_hc_input(ctx_tgt, dec_f32.data, dh.pos0, dh.n_tok);
            pp_ext_set_embeddings_nextn_slot(ctx_tgt, 0);
            if (!build_stage_batch(batch, seq_id, dh.pos0, dh.n_tok, dh.tokens, nullptr, false, nullptr, cfg.n_embd, false, false, zero_embd)) {
                break;
            }
            const double tdc0 = pp_prof ? now_ms() : 0.0;
            const int32_t rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (pp_prof) {
                d_comp_ms += now_ms() - tdc0;
            }
            if (rc != 0) {
                PP_ERR("Stage 1 llama_process(decode) failed rc=%d\n", rc);
                break;
            }
            float * nxt_ptr = pp_ext_get_embeddings_nextn(ctx_tgt);
            if (!nxt_ptr) {
                break;
            }

            const double tdt0 = pp_prof ? now_ms() : 0.0;
            const void * wire_ptr = nxt_ptr;
            if (cfg.fp16_wire) {
                dec_wire_out.resize(n_floats);
                conv_tx.f32_to_f16(nxt_ptr, dec_wire_out.data(), n_floats);
                wire_ptr = dec_wire_out.data();
            }
            if (!send_frame_2(fd_s2, MSG_DECODE_STEP, 0, &dh, sizeof(dh), wire_ptr, (size_t) exp_bytes, &dec_pkt_out)) {
                close_fd(fd_s2);
                break;
            }
            const double tdw0 = pp_prof ? now_ms() : 0.0;
            if (pp_prof) {
                d_tx_ms += tdw0 - tdt0;
            }

            // Receive direct 64-byte commit from Stage 2 and trim local KV/GDP state in parallel with Stage 0.
            pp_msg_hdr ch = {};
            pp_step_commit sc = {};
            if (!recv_hdr(fd_s2, ch) || ch.type != MSG_STEP_COMMIT || !recv_struct_body(fd_s2, ch, sc)) {
                close_fd(fd_s2);
                break;
            }
            refresh_quickack(fd_s2);
            const double tdr0 = pp_prof ? now_ms() : 0.0;
            if (pp_prof) {
                d_wait_ms += tdr0 - tdw0;
            }
            if (sc.err_code != 0) {
                PP_ERR("Stage 1 saw Stage 2 err_code=%d\n", (int) sc.err_code);
                mem.step_snap_valid = false;
                continue;
            }
            if (sc.n_emitted < dh.n_tok) {
                const bool rb_ok = mem.rollback_decode_step(
                        ctx_tgt, nullptr, seq_id, dh.pos0, sc.n_emitted, dh.n_tok,
                        [&](int32_t n_keep) -> bool {
                            pp_ext_set_hc_input(ctx_tgt, dec_f32.data, dh.pos0, n_keep);
                            common_batch rb(ctx_tgt);
                            if (!build_stage_batch(rb, seq_id, dh.pos0, n_keep, dh.tokens, nullptr, false, nullptr, cfg.n_embd, false, false, zero_embd)) {
                                return false;
                            }
                            return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, rb.get()) == 0;
                        });
                if (!rb_ok) {
                    PP_ERR("%s", "Stage 1 decode rollback failed\n");
                    break;
                }
            } else {
                mem.step_snap_valid = false;
            }
            if (pp_prof) {
                d_rb_ms += now_ms() - tdr0;
                d_cnt += 1;
                if (d_cnt % 32 == 0) {
                    PP_INF("[PP_PROF] s1 dec avg32: rx=%.2fms comp=%.2fms tx=%.2fms wait_commit=%.2fms rb=%.2fms\n",
                           d_rx_ms / 32.0, d_comp_ms / 32.0, d_tx_ms / 32.0, d_wait_ms / 32.0, d_rb_ms / 32.0);
                    d_rx_ms = d_comp_ms = d_tx_ms = d_wait_ms = d_rb_ms = 0.0;
                }
            }
            continue;
        }

        if (hdr.type == MSG_ERROR) {
            pp_error_msg em = {};
            recv_struct_body(fd_in, hdr, em);
            PP_WRN("Stage 1 received MSG_ERROR: %s\n", em.msg);
            send_struct(fd_s2, MSG_ERROR, em);
            continue;
        }

        PP_ERR("Stage 1: unknown msg type=%u\n", hdr.type);
        break;
    }
}

static void pp_serve_stage1(const pp_config & cfg, llama_context * ctx_tgt, const std::atomic<bool> * stop) {
    pp_configure_ctx(cfg, ctx_tgt);
    const int lfd = listen_tcp(cfg.listen_port);
    if (lfd < 0) {
        PP_ERR("Stage 1: failed to bind port %d\n", cfg.listen_port);
        return;
    }
    PP_INF("Stage 1 listening on :%d -> Stage 2 %s:%d\n",
           cfg.listen_port, cfg.next.host.c_str(), cfg.next.port);

    pp_conv_pool conv_rx(cfg.conv_threads);
    pp_conv_pool conv_tx(cfg.conv_threads);
    pp_stage_mem mem;
    int fd_s2 = -1;

    while (!(stop && stop->load(std::memory_order_relaxed))) {
        const int fd_in = accept_tcp_poll(lfd, 200);
        if (fd_in < 0) {
            continue;
        }
        tune_socket(fd_in, cfg.sockbuf_bytes, cfg.recv_timeout_ms, "stage1-in");
        serve_stage1_conn(fd_in, fd_s2, cfg, ctx_tgt, conv_rx, conv_tx, mem, stop);
        int tmp = fd_in;
        close_fd(tmp);
    }

    close_fd(fd_s2);
    int ltmp = lfd;
    close_fd(ltmp);
}

// ============================================================================
// Stage 2 (Tail): [split1, n_layer) + output head + local MTP drafter (n_max=3)
// ============================================================================

struct pp_stage2_state {
    const pp_config &    cfg;
    llama_context *      ctx_tgt = nullptr;
    llama_context *      ctx_dft = nullptr;
    common_speculative * spec    = nullptr;
    const llama_vocab *  vocab   = nullptr;
    pp_conv_pool         conv;
    pp_stage_mem         mem;

    // Direct commit subscriber socket from Stage 0 (protected for concurrent accept/reconnect).
    std::mutex commit_mu;
    int        commit_fd_s0 = -1;

    // Active request sampler & speculative state
    bool                 req_active     = false;
    uint32_t             req_id         = 0;
    llama_seq_id         req_seq_id     = 0;
    int32_t              req_n_draft_max = 0;
    bool                 req_greedy     = false;
    bool                 req_ignore_eos = false;
    bool                 req_spec_on          = false;
    bool                 req_first_dec_logged = false;
    float                req_temp             = 1.0f;
    uint32_t             req_seed       = LLAMA_DEFAULT_SEED;
    std::vector<llama_token> req_eos;
    common_sampler_ptr   smpl;

    llama_tokens         last_draft;
    std::vector<std::vector<llama_token_data>> last_draft_q;
    llama_tokens         dummy_prompt;
    llama_tokens         dec_draft;
    std::vector<int32_t> dec_idxs;

    pp_stage2_state(const pp_config & c, llama_context * tgt, llama_context * dft, common_speculative * sp)
        : cfg(c), ctx_tgt(tgt), ctx_dft(dft), spec(sp),
          vocab(llama_model_get_vocab(llama_get_model(tgt))),
          conv(c.conv_threads) {}

    ~pp_stage2_state() {
        std::lock_guard<std::mutex> lk(commit_mu);
        close_fd(commit_fd_s0);
    }

    void set_commit_fd_s0(int fd) {
        std::lock_guard<std::mutex> lk(commit_mu);
        close_fd(commit_fd_s0);
        commit_fd_s0 = fd;
    }

    template <typename T>
    void broadcast_both(int fd_s1, uint32_t type, const T & v) {
        // Write Stage 0 FIRST (on critical path for SSE + next decode step), then Stage 1.
        {
            std::lock_guard<std::mutex> lk(commit_mu);
            if (commit_fd_s0 >= 0) {
                if (!send_struct(commit_fd_s0, type, v)) {
                    PP_WRN("%s", "Stage 2: failed write to Stage 0 commit socket\n");
                    close_fd(commit_fd_s0);
                }
            }
        }
        if (fd_s1 >= 0) {
            if (!send_struct(fd_s1, type, v)) {
                PP_WRN("%s", "Stage 2: failed write to Stage 1 socket\n");
            }
        }
    }

    bool is_eos(llama_token tok) const {
        if (req_ignore_eos) {
            return false;
        }
        if (llama_vocab_is_eog(vocab, tok)) {
            return true;
        }
        return std::find(req_eos.begin(), req_eos.end(), tok) != req_eos.end();
    }

    void init_request(const pp_req_init & ri) {
        req_active      = true;
        req_id          = ri.req_id;
        req_seq_id      = (llama_seq_id) ri.seq_id;
        req_greedy      = ri.greedy != 0 || ri.temp <= 0.0f;
        req_ignore_eos  = (ri.stop_flags & PP_STOP_IGNORE_EOS) != 0;
        req_temp        = ri.temp;
        req_seed        = ri.seed;
        req_eos.assign(ri.eos_tokens, ri.eos_tokens + std::min<uint32_t>(PP_MAX_EOS, ri.n_eos));

        const bool want_spec = cfg.spec_enabled && spec != nullptr && !(ri.stop_flags & PP_STOP_DISABLE_SPEC);
        req_spec_on = want_spec && ri.n_draft_max > 0;
        req_n_draft_max = req_spec_on ? std::min<int32_t>(ri.n_draft_max, common_speculative_n_max(spec)) : 0;
        if (req_n_draft_max > 4) {
            req_n_draft_max = 4;
        }

        common_params_sampling sparams;
        sparams.seed            = ri.seed;
        sparams.temp            = req_greedy ? 0.0f : ri.temp;
        sparams.top_p           = req_greedy ? 1.0f : ri.top_p;
        sparams.top_k           = req_greedy ? 0    : ri.top_k;
        sparams.min_p           = req_greedy ? 0.0f : ri.min_p;
        sparams.penalty_repeat  = ri.repeat_penalty;
        sparams.penalty_present = ri.presence_penalty;
        sparams.penalty_freq    = ri.frequency_penalty;
        sparams.penalty_last_n  = ri.penalty_last_n;
        sparams.ignore_eos      = req_ignore_eos;
        sparams.samplers.clear();
        if (ri.repeat_penalty != 1.0f || ri.presence_penalty != 0.0f || ri.frequency_penalty != 0.0f) {
            sparams.samplers.push_back(COMMON_SAMPLER_TYPE_PENALTIES);
        }
        if (!req_greedy && ri.top_k > 0) {
            sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TOP_K);
        }
        if (!req_greedy && ri.top_p < 1.0f) {
            sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TOP_P);
        }
        if (!req_greedy && ri.min_p > 0.0f) {
            sparams.samplers.push_back(COMMON_SAMPLER_TYPE_MIN_P);
        }
        sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TEMPERATURE);
        smpl.reset(common_sampler_init(llama_get_model(ctx_tgt), sparams));
        last_draft.clear();
        last_draft_q.clear();
        req_first_dec_logged = false;

        static const bool tp_topk_env = getenv("LLAMA_TP_GPU_TOPK") != nullptr && atoi(getenv("LLAMA_TP_GPU_TOPK")) != 0;
        const bool has_penalties = (ri.repeat_penalty != 1.0f || ri.presence_penalty != 0.0f || ri.frequency_penalty != 0.0f);
        int32_t want_topk_k = 0;
        float   want_min_p  = 0.0f;
        if (tp_topk_env && !has_penalties) {
            if (req_greedy) {
                want_topk_k = 64;
                want_min_p  = 0.0f;
            } else if (ri.top_k > 0 && ri.top_k <= 64) {
                want_topk_k = 64;
                want_min_p  = 0.0f;
            } else if (ri.top_k <= 0 && ri.top_p >= 1.0f && ri.min_p > 0.0f && ri.min_p <= 1.0f) {
                want_topk_k = 64;
                want_min_p  = ri.min_p;
            }
        }
        llama_set_tp_gpu_topk(ctx_tgt, want_topk_k, want_min_p);

        static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
        if (pp_prof) {
            const llama_pos dft_pmax = ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), req_seq_id) : -1;
            PP_INF("[PP_PROF] s2 req_init id=%u temp=%.3f top_k=%d top_p=%.3f min_p=%.4f greedy=%d spec_on=%d n_draft_max=%d dft_pos_max=%d tp_topk_k=%d\n",
                   ri.req_id, ri.temp, ri.top_k, ri.top_p, ri.min_p, (int) req_greedy,
                   (int) req_spec_on, req_n_draft_max, (int) dft_pmax, want_topk_k);
        }
    }

    void draft_from(llama_seq_id seq_id, llama_pos pos_next, llama_token id_last) {
        last_draft.clear();
        last_draft_q.clear();
        if (!req_spec_on || req_n_draft_max <= 0 || !spec || !ctx_dft) {
            return;
        }
        const int32_t n_ctx = (int32_t) llama_n_ctx(ctx_tgt);
        const int32_t n_max = std::min<int32_t>(req_n_draft_max, std::max<int32_t>(0, n_ctx - pos_next - 2));
        if (n_max <= 0) {
            return;
        }
        const bool use_rej = !req_greedy && req_temp > 0.0f;
        common_speculative_get_draft_params(spec, seq_id) = {
            /* .drafting = */ true,
            /* .n_max    = */ n_max,
            /* .pos0     = */ pos_next,
            /* .id_last  = */ id_last,
            /* .prompt   = */ &dummy_prompt,
            /* .result   = */ &last_draft,
            /* .result_q = */ use_rej ? &last_draft_q : nullptr,
            /* .temp     = */ req_temp,
            /* .seed     = */ req_seed,
        };
        common_speculative_draft(spec);
        if ((int32_t) last_draft.size() > 4) {
            last_draft.resize(4);
            if (last_draft_q.size() > 4) {
                last_draft_q.resize(4);
            }
        }
        // Keep ctx_dft KV trimmed cleanly to [0, pos_next) for next step's catch-up process().
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pos_next, -1);
    }

    void serve_fwd_loop(int fd_in, const std::atomic<bool> * stop) {
        const llama_model * model = llama_get_model(ctx_tgt);
        pp_rx_pipe rx;
        pp_pinned_f32 dec_f32;
        std::vector<uint16_t> dec_wire_in;
        std::vector<float>    zero_embd;
        common_batch batch(ctx_tgt);
        int32_t last_prefill_out_idx = -1;

        while (!(stop && stop->load(std::memory_order_relaxed))) {
            pp_msg_hdr hdr = {};
            if (!recv_hdr(fd_in, hdr)) {
                PP_INF("%s", "Stage 2: Stage 1 forward socket closed\n");
                break;
            }

            if (hdr.type == MSG_MEM_OP) {
                pp_mem_op op = {};
                if (!recv_struct_body(fd_in, hdr, op)) {
                    break;
                }
                llama_pos pmax = -1;
                const int32_t rc = mem.apply_mem_op(op, ctx_tgt, ctx_dft, spec, pmax);
                if (rc != 0) {
                    PP_ERR("Stage 2 mem_op=%u failed rc=%d\n", op.op, rc);
                }
                pp_mem_op_ack ack = {};
                ack.op       = op.op;
                ack.seq_id   = op.seq_id;
                ack.err_code = rc;
                ack.pos_max  = pmax;
                ack.req_id   = op.req_id;
                ack.ckpt_id  = op.ckpt_id;
                broadcast_both(fd_in, MSG_MEM_OP_ACK, ack);
                continue;
            }

            if (hdr.type == MSG_REQ_INIT) {
                pp_req_init ri = {};
                if (!recv_struct_body(fd_in, hdr, ri)) {
                    break;
                }
                init_request(ri);
                continue;
            }

            if (hdr.type == MSG_REQ_END) {
                pp_req_end re = {};
                if (!recv_struct_body(fd_in, hdr, re)) {
                    break;
                }
                req_active = false;
                last_draft.clear();
                last_draft_q.clear();
                smpl.reset();
                continue;
            }

            if (hdr.type == MSG_PREFILL_START) {
                static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
                static const int mtp_pf_window = getenv("LLAMA_PP_MTP_PF_WINDOW") ? atoi(getenv("LLAMA_PP_MTP_PF_WINDOW")) : 4096;
                const double pf_t0 = pp_prof ? now_ms() : 0.0;
                double pf_rx_ms = 0.0, pf_comp_ms = 0.0, pf_mtp_ms = 0.0;
                int pf_n_ub = 0, pf_n_tok = 0, pf_mtp_skip_tok = 0;
                pp_prefill_start ps = {};
                if (!recv_struct_body(fd_in, hdr, ps)) {
                    break;
                }
                const int32_t pf_end_pos = ps.pos0 + ps.n_tokens;
                const int32_t win_start_pos = (mtp_pf_window > 0 && ps.n_tokens > mtp_pf_window)
                    ? (pf_end_pos - mtp_pf_window)
                    : ps.pos0;
                last_prefill_out_idx = -1;
                last_draft.clear();
                last_draft_q.clear();

                rx.start(fd_in, /*want_img_f32=*/(spec != nullptr && req_spec_on),
                         cfg.n_embd, cfg.n_stream, model, &conv, cfg.overlap);

                bool ok = true;
                pp_prefill_end pe = {};
                while (true) {
                    const double tr0 = pp_prof ? now_ms() : 0.0;
                    pp_rx_job rj;
                    rx.next(rj);
                    if (pp_prof) {
                        pf_rx_ms += now_ms() - tr0;
                    }
                    if (rj.is_err) {
                        PP_ERR("Stage 2 prefill rx error: %s\n", rj.err.c_str());
                        ok = false;
                        break;
                    }
                    if (rj.is_end) {
                        pe = rj.end_msg;
                        break;
                    }
                    const auto & u = rj.hdr;
                    const int s_in = rj.slot;
                    const bool is_embd  = (u.ub_flags & PP_UB_FLAG_IS_EMBD) != 0;
                    const bool is_final = (u.ub_flags & PP_UB_FLAG_FINAL) != 0;
                    const llama_pos * mpos = (u.ub_flags & PP_UB_FLAG_HAS_MROPE) ? rj.mrope_pos.data() : nullptr;

                    pp_ext_set_hc_input(ctx_tgt, rx.rx_f32[s_in].data, u.pos0, u.n_tok);
                    if (!build_stage_batch(batch, (llama_seq_id) u.seq_id, u.pos0, u.n_tok,
                                           rj.tokens.empty() ? nullptr : rj.tokens.data(),
                                           mpos, is_embd,
                                           rj.img_embd_f32.empty() ? nullptr : rj.img_embd_f32.data(),
                                           cfg.n_embd, is_final, false, zero_embd)) {
                        rx.release_slot(s_in);
                        ok = false;
                        break;
                    }
                    const double tc0 = pp_prof ? now_ms() : 0.0;
                    const int32_t rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (pp_prof) {
                        pf_comp_ms += now_ms() - tc0;
                        pf_n_ub += 1;
                        pf_n_tok += u.n_tok;
                    }
                    if (rc != 0) {
                        PP_ERR("Stage 2 llama_process(prefill) failed rc=%d\n", rc);
                        rx.release_slot(s_in);
                        ok = false;
                        break;
                    }
                    // ctx_tgt has finished consuming rx.rx_f32[s_in]; common_speculative_process only reads
                    // batch (owned by local rj) and ctx_tgt's h_nextn, so release early to overlap rx.
                    rx.release_slot(s_in);
                    if (req_spec_on && spec != nullptr) {
                        const double tm0 = pp_prof ? now_ms() : 0.0;
                        const bool skip_mtp_pf = !is_final && (u.pos0 + u.n_tok <= win_start_pos);
                        const bool sp_ok = skip_mtp_pf
                            ? common_speculative_sync_pending_h(spec, batch)
                            : common_speculative_process(spec, batch);
                        if (skip_mtp_pf) {
                            pf_mtp_skip_tok += u.n_tok;
                        }
                        if (pp_prof) {
                            pf_mtp_ms += now_ms() - tm0;
                        }
                        if (!sp_ok) {
                            PP_ERR("Stage 2 %s(prefill) failed\n",
                                   skip_mtp_pf ? "common_speculative_sync_pending_h" : "common_speculative_process");
                            ok = false;
                            break;
                        }
                    }

                    if (smpl && !rj.tokens.empty()) {
                        for (int32_t tok : rj.tokens) {
                            if (tok != LLAMA_TOKEN_NULL) {
                                common_sampler_accept(smpl.get(), tok, false);
                            }
                        }
                    }
                    if (u.ub_flags & PP_UB_FLAG_CKPT_AFTER) {
                        mem.ckpt_save(ctx_tgt, ctx_dft, spec, ps.save_ckpt_id, (llama_seq_id) u.seq_id, -1, -1, -1);
                    }
                    if (is_final) {
                        last_prefill_out_idx = u.n_tok - 1;
                    }
                }
                rx.finish();

                pp_step_commit sc = {};
                sc.req_id = ps.req_id;
                sc.seq_id = (int16_t) ps.seq_id;
                if (!ok || !smpl || last_prefill_out_idx < 0) {
                    sc.err_code = -1;
                    broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                    continue;
                }

                // Sample first token from final prefill row and warm local MTP draft.
                const llama_token tok0 = common_sampler_sample(smpl.get(), ctx_tgt, last_prefill_out_idx);
                common_sampler_accept(smpl.get(), tok0, true);
                const bool hit_eos = is_eos(tok0);
                const llama_pos pos_next = pe.pos_last + 1;

                if (!hit_eos && req_spec_on && spec != nullptr) {
                    // Reset draft sampler cleanly; pending_h was already populated by process() above.
                    common_speculative_begin(spec, (llama_seq_id) ps.seq_id, {});
                    draft_from((llama_seq_id) ps.seq_id, pos_next, tok0);
                }

                sc.n_emitted         = 1;
                sc.emitted_tokens[0] = tok0;
                sc.n_draft           = (uint8_t) last_draft.size();
                for (size_t i = 0; i < last_draft.size(); ++i) {
                    sc.next_draft[i] = last_draft[i];
                }
                sc.rollback_pos = pos_next;
                sc.hit_eos      = hit_eos ? 1u : 0u;
                sc.err_code     = 0;
                if (pp_prof) {
                    PP_INF("[PP_PROF] s2 prefill n_tok=%d n_ub=%d mtp_pf_skip=%d total=%.2fms compute=%.2fms rx_wait=%.2fms mtp_pf=%.2fms\n",
                           pf_n_tok, pf_n_ub, pf_mtp_skip_tok, now_ms() - pf_t0, pf_comp_ms, pf_rx_ms, pf_mtp_ms);
                }
                // Broadcast 64-byte commit simultaneously to Stage 0 AND Stage 1!
                broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                continue;
            }

            if (hdr.type == MSG_DECODE_STEP) {
                static const bool pp_prof = getenv("LLAMA_PP_PROFILE") && atoi(getenv("LLAMA_PP_PROFILE")) != 0;
                static int d_cnt = 0;
                static int d_emitted = 0;
                static double d_rx_ms = 0, d_comp_ms = 0, d_mtp_p_ms = 0, d_smp_ms = 0, d_rb_ms = 0, d_dft_ms = 0;
                const double td_t0 = pp_prof ? now_ms() : 0.0;
                pp_decode_step_hdr dh = {};
                if (hdr.payload_len < sizeof(dh) || !recv_all(fd_in, &dh, sizeof(dh))) {
                    break;
                }
                if (dh.n_tok < 1 || dh.n_tok > (int32_t) PP_MAX_DECODE_T) {
                    PP_ERR("Stage 2: invalid decode n_tok=%d\n", dh.n_tok);
                    break;
                }
                const size_t n_floats = (size_t) dh.n_tok * (size_t) cfg.n_stream * (size_t) cfg.n_embd;
                const uint64_t exp_bytes = dh.fp16_wire ? n_floats * sizeof(uint16_t) : n_floats * sizeof(float);
                if (dh.streams_bytes != exp_bytes || hdr.payload_len != sizeof(dh) + exp_bytes) {
                    PP_ERR("%s", "Stage 2: decode payload size mismatch\n");
                    break;
                }
                dec_f32.ensure(model, n_floats);
                if (dh.fp16_wire) {
                    dec_wire_in.resize(n_floats);
                    if (!recv_all(fd_in, dec_wire_in.data(), (size_t) exp_bytes)) {
                        break;
                    }
                    refresh_quickack(fd_in);
                    conv.f16_to_f32(dec_wire_in.data(), dec_f32.data, n_floats);
                } else {
                    if (!recv_all(fd_in, dec_f32.data, (size_t) exp_bytes)) {
                        break;
                    }
                    refresh_quickack(fd_in);
                }

                const llama_seq_id seq_id = (llama_seq_id) dh.seq_id;
                pp_step_commit sc = {};
                sc.req_id = dh.req_id;
                sc.seq_id = (int16_t) seq_id;

                if (!smpl || !mem.begin_decode_step(cfg, ctx_tgt, seq_id, dh.pos0, dh.n_tok)) {
                    sc.err_code = -2;
                    broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                    continue;
                }

                if (pp_prof) {
                    d_rx_ms += now_ms() - td_t0;
                }
                pp_ext_set_hc_input(ctx_tgt, dec_f32.data, dh.pos0, dh.n_tok);
                if (!build_stage_batch(batch, seq_id, dh.pos0, dh.n_tok, dh.tokens, nullptr, false, nullptr, cfg.n_embd, false, true, zero_embd)) {
                    sc.err_code = -3;
                    broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                    continue;
                }
                const double tdc0 = pp_prof ? now_ms() : 0.0;
                const int32_t rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (pp_prof) {
                    d_comp_ms += now_ms() - tdc0;
                }
                if (rc != 0) {
                    PP_ERR("Stage 2 llama_process(decode) failed rc=%d\n", rc);
                    sc.err_code = -4;
                    broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                    continue;
                }
                if (req_spec_on && spec != nullptr) {
                    const double tdm0 = pp_prof ? now_ms() : 0.0;
                    const bool sp_ok = common_speculative_process(spec, batch);
                    if (pp_prof) {
                        d_mtp_p_ms += now_ms() - tdm0;
                    }
                    if (!sp_ok) {
                        PP_ERR("%s", "Stage 2 common_speculative_process(decode) failed\n");
                        sc.err_code = -5;
                        broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                        continue;
                    }
                }
                const double tds0 = pp_prof ? now_ms() : 0.0;

                // Speculative verification (exact greedy/sample-and-match or probabilistic rejection).
                std::vector<llama_token> accepted;
                bool step_use_rej = false;
                const size_t step_draft_q_sz = last_draft_q.size();
                if (dh.n_tok == 1) {
                    const llama_token id = common_sampler_sample(smpl.get(), ctx_tgt, 0);
                    common_sampler_accept(smpl.get(), id, true);
                    accepted.push_back(id);
                } else {
                    dec_draft.assign(dh.tokens + 1, dh.tokens + dh.n_tok);
                    dec_idxs.resize((size_t) dh.n_tok);
                    for (int32_t i = 0; i < dh.n_tok; ++i) {
                        dec_idxs[(size_t) i] = i;
                    }
                    const bool draft_matches = (last_draft.size() == dec_draft.size() &&
                                                std::equal(last_draft.begin(), last_draft.end(), dec_draft.begin()));
                    const bool use_rej = !req_greedy && req_temp > 0.0f &&
                                         draft_matches && last_draft_q.size() == dec_draft.size();
                    step_use_rej = use_rej;
                    if (use_rej) {
                        accepted = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx_tgt, dec_idxs, dec_draft, last_draft_q);
                    } else {
                        accepted = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, dec_idxs, dec_draft);
                    }
                }
                if (accepted.empty()) {
                    sc.err_code = -6;
                    broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                    continue;
                }

                bool hit_eos = false;
                for (size_t i = 0; i < accepted.size(); ++i) {
                    if (is_eos(accepted[i])) {
                        accepted.resize(i + 1);
                        hit_eos = true;
                        break;
                    }
                }

                const int32_t n_emitted = (int32_t) accepted.size();
                if (req_spec_on && spec != nullptr) {
                    common_speculative_accept(spec, seq_id, (uint16_t) (n_emitted - 1));
                }

                if (pp_prof) {
                    d_smp_ms += now_ms() - tds0;
                }
                const double tdr0 = pp_prof ? now_ms() : 0.0;
                const llama_pos rollback_pos = dh.pos0 + n_emitted;
                if (n_emitted < dh.n_tok) {
                    const bool rb_ok = mem.rollback_decode_step(
                            ctx_tgt, ctx_dft, seq_id, dh.pos0, n_emitted, dh.n_tok,
                            [&](int32_t n_keep) -> bool {
                                pp_ext_set_hc_input(ctx_tgt, dec_f32.data, dh.pos0, n_keep);
                                common_batch rb(ctx_tgt);
                                if (!build_stage_batch(rb, seq_id, dh.pos0, n_keep, dh.tokens, nullptr, false, nullptr, cfg.n_embd, false, false, zero_embd)) {
                                    return false;
                                }
                                return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, rb.get()) == 0;
                            });
                    if (!rb_ok) {
                        sc.err_code = -7;
                        broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                        continue;
                    }
                } else {
                    mem.step_snap_valid = false;
                }

                if (pp_prof) {
                    d_rb_ms += now_ms() - tdr0;
                }
                // Draft next n_max=3 tokens 100% locally on Stage 2 (TP=2, 0 network hops).
                last_draft.clear();
                last_draft_q.clear();
                const double tdf0 = pp_prof ? now_ms() : 0.0;
                if (!hit_eos && req_spec_on && spec != nullptr) {
                    draft_from(seq_id, rollback_pos, accepted.back());
                }
                if (pp_prof) {
                    if (!req_first_dec_logged) {
                        req_first_dec_logged = true;
                        const llama_pos dft_pmax = ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id) : -1;
                        PP_INF("[PP_PROF] s2 req_first_dec id=%u use_rej=%d n_draft=%d n_emitted=%d dft_pos_max=%d draft_q_sz=%zu\n",
                               dh.req_id, (int) step_use_rej, (int) (dh.n_tok - 1), n_emitted, (int) dft_pmax, step_draft_q_sz);
                    }
                    d_dft_ms  += now_ms() - tdf0;
                    d_emitted += n_emitted;
                    d_cnt     += 1;
                    if (d_cnt % 32 == 0) {
                        PP_INF("[PP_PROF] s2 dec avg32: rx=%.2fms compute=%.2fms mtp_proc=%.2fms sample=%.2fms rb=%.2fms mtp_draft=%.2fms emit=%.2f\n",
                               d_rx_ms / 32.0, d_comp_ms / 32.0, d_mtp_p_ms / 32.0,
                               d_smp_ms / 32.0, d_rb_ms / 32.0, d_dft_ms / 32.0, (double) d_emitted / 32.0);
                        d_rx_ms = d_comp_ms = d_mtp_p_ms = d_smp_ms = d_rb_ms = d_dft_ms = 0.0;
                        d_emitted = 0;
                    }
                }

                sc.n_emitted = (uint8_t) std::min<int32_t>(8, n_emitted);
                for (int32_t i = 0; i < sc.n_emitted; ++i) {
                    sc.emitted_tokens[i] = accepted[(size_t) i];
                }
                sc.n_draft = (uint8_t) std::min<size_t>(4, last_draft.size());
                for (uint8_t i = 0; i < sc.n_draft; ++i) {
                    sc.next_draft[i] = last_draft[i];
                }
                sc.rollback_pos = rollback_pos;
                sc.hit_eos      = hit_eos ? 1u : 0u;
                sc.err_code     = 0;

                // Broadcast 64-byte commit simultaneously to Stage 0 AND Stage 1!
                broadcast_both(fd_in, MSG_STEP_COMMIT, sc);
                continue;
            }

            if (hdr.type == MSG_ERROR) {
                pp_error_msg em = {};
                recv_struct_body(fd_in, hdr, em);
                PP_WRN("Stage 2 received MSG_ERROR: %s\n", em.msg);
                req_active = false;
                last_draft.clear();
                last_draft_q.clear();
                continue;
            }

            PP_ERR("Stage 2: unknown msg type=%u\n", hdr.type);
            break;
        }
    }
};

static void pp_serve_stage2(const pp_config & cfg, llama_context * ctx_tgt, llama_context * ctx_dft,
                            common_speculative * spec, const std::atomic<bool> * stop) {
    pp_configure_ctx(cfg, ctx_tgt);
    static const bool tp_topk_dft_env = env_bool("LLAMA_TP_GPU_TOPK_DFT", true);
    if (ctx_dft) {
        llama_set_tp_gpu_topk(ctx_dft, tp_topk_dft_env ? 16 : 0, 0.0f);
    }
    const int lfd = listen_tcp(cfg.listen_port);
    if (lfd < 0) {
        PP_ERR("Stage 2: failed to bind port %d\n", cfg.listen_port);
        return;
    }
    PP_INF("Stage 2 listening on :%d (mtp=%d n_max=%d)\n",
           cfg.listen_port,
           (int) (cfg.spec_enabled && spec != nullptr),
           spec ? common_speculative_n_max(spec) : 0);

    pp_stage2_state st(cfg, ctx_tgt, ctx_dft, spec);
    std::atomic<bool> fwd_running{false};
    std::atomic<bool> fwd_stop{false};
    std::thread fwd_thread;
    int fwd_fd_cur = -1;

    auto join_fwd = [&]() {
        fwd_stop.store(true, std::memory_order_relaxed);
        if (fwd_fd_cur >= 0) {
            shutdown_fd(fwd_fd_cur);
        }
        if (fwd_thread.joinable()) {
            fwd_thread.join();
        }
        if (fwd_fd_cur >= 0) {
            close_fd(fwd_fd_cur);
        }
        fwd_stop.store(false, std::memory_order_relaxed);
        fwd_running.store(false, std::memory_order_relaxed);
    };

    while (!(stop && stop->load(std::memory_order_relaxed))) {
        const int fd = accept_tcp_poll(lfd, 200);
        if (fd < 0) {
            continue;
        }
        tune_socket(fd, cfg.sockbuf_bytes, cfg.recv_timeout_ms, "stage2-in");

        pp_msg_hdr hh = {};
        pp_hello remote = {};
        if (!recv_hdr(fd, hh) || hh.type != MSG_HELLO || !recv_struct_body(fd, hh, remote)) {
            int tmp = fd;
            close_fd(tmp);
            continue;
        }
        std::string verr;
        if (!validate_peer_hello(cfg, remote, ctx_tgt, verr)) {
            pp_error_msg em;
            fill_err_msg(em, 0, 2, -1, verr);
            send_struct(fd, MSG_ERROR, em);
            int tmp = fd;
            close_fd(tmp);
            continue;
        }
        if (!send_struct(fd, MSG_HELLO_ACK, make_hello(cfg, ctx_tgt, spec, remote.role))) {
            int tmp = fd;
            close_fd(tmp);
            continue;
        }

        if (remote.role == PP_ROLE_HEAD_COMMIT) {
            PP_INF("Stage 2 accepted Stage 0 direct commit subscriber (stage=%d)\n", remote.stage_id);
            st.set_commit_fd_s0(fd);
            continue;
        }

        if (remote.role == PP_ROLE_STAGE_FWD) {
            // Always join any prior forward thread and close its fd before reusing fwd_thread.
            join_fwd();
            PP_INF("Stage 2 accepted Stage 1 forward stream (layers=[%d,%d))\n",
                   remote.layer_begin, remote.layer_end);
            fwd_fd_cur = fd;
            fwd_stop.store(false, std::memory_order_relaxed);
            fwd_running.store(true, std::memory_order_relaxed);
            fwd_thread = std::thread([&st, fd, &fwd_stop, &fwd_running]() {
                st.serve_fwd_loop(fd, &fwd_stop);
                fwd_running.store(false, std::memory_order_relaxed);
            });
            continue;
        }

        int tmp = fd;
        close_fd(tmp);
    }

    join_fwd();
    int ltmp = lfd;
    close_fd(ltmp);
}

} // namespace

void pp_serve(const pp_config & cfg,
              llama_context * ctx_tgt,
              llama_context * ctx_dft,
              common_speculative * spec,
              const std::atomic<bool> * stop) {
    if (!cfg.valid()) {
        PP_ERR("pp_serve: invalid config for stage=%d\n", cfg.stage_id);
        return;
    }
    if (cfg.is_middle()) {
        pp_serve_stage1(cfg, ctx_tgt, stop);
    } else if (cfg.is_tail()) {
        pp_serve_stage2(cfg, ctx_tgt, ctx_dft, spec, stop);
    }
}
