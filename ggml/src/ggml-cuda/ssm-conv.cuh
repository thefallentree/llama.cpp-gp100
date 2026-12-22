#include "common-context.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// Piggybacked rs_replay pending-input GET_ROWS (spk, spv, spgb) executed as extra CTAs of ssm_conv_state.
struct ggml_cuda_ssm_conv_rep_gather {
    const float *   src;
    const int32_t * rows;
    float *         dst;
    int64_t         ne00;
    int64_t         src_s1;    // elements
    int64_t         dst_s1;    // elements
    int             cta_begin;
    int             cta_count;
};

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
// T: the type of x and the result, the window is read rounded to T
template <typename T>
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const T *       x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
    int             n_rep;
    int             rep_ctas;
    int             conv_blocks_y;
    ggml_cuda_ssm_conv_rep_gather rep[3];
    const float *   x_seg[3]    = {};
    int64_t         x_seg_c[3]  = {};
    int64_t         x_seg_st[3] = {};
    int64_t         x_seg_ss[3] = {};
};

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

bool ggml_cuda_ssm_conv_concat3_enabled();

bool ggml_cuda_ssm_conv_prefill_enabled();

// Prefill ssm_conv + silu on [prefix | x] (d_conv = 4) without concat/transpose/cont,
// with optional store of the last n_dst (1..3) columns of [prefix | x]. Strides in elements.
struct ggml_cuda_ssm_conv_prefill {
    const float * prefix;   // [C, 3, S] (stride 1 along C, p_st along t, p_ss along S)
    int64_t       p_st;
    int64_t       p_ss;
    const float * x;        // [C, n_t, S]
    int64_t       x_st;
    int64_t       x_ss;
    float *       store;    // nullptr for Slice A; [C, n_dst, S] for Slice B
    int64_t       store_st;
    int64_t       store_ss;
    int64_t       n_dst;    // 0 for Slice A; 1..3 for Slice B
};

void ggml_cuda_op_ssm_conv_prefill(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_prefill & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);
