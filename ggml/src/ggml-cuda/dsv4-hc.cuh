#pragma once

#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
// fused RMS_NORM(x, eps) -> MUL_MAT(w, norm_x) for DSV4/DS4.1 hyper-connection projections (w: [K, 24] F32)
bool ggml_cuda_dsv4_hc_rms_mm_supported(const ggml_tensor * rms, const ggml_tensor * mm);
void ggml_cuda_op_dsv4_hc_rms_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mm);

// UNARY(SILU) of a SCALE, contiguous f32
void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, ggml_tensor * scale, ggml_tensor * silu);


// fast tiny (K, M <= 4) hyper-connection MUL_MAT (e.g. NemoChonk hc_read/hc_write/hc_mix)
bool ggml_cuda_tiny_hc_mm_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_tiny_hc_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// fused NemoChonk streams = mix @ streams + w @ u
bool ggml_cuda_nemochonk_hc_write_mix_add_supported(const ggml_tensor * mm_mix, const ggml_tensor * mm_w, const ggml_tensor * add_dst);
void ggml_cuda_op_nemochonk_hc_write_mix_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_mix, const ggml_tensor * mm_w, ggml_tensor * add_dst);

// fused NemoChonk HC write + read(+norm) (single and dual), with optional fused ADD producing u
// Env kill-switch: GGML_CUDA_FN_HC_ADD_FUSE (default 1, 0 disables u_add_node fusion).
bool ggml_cuda_nemochonk_hc_add_fuse_enabled();
bool ggml_cuda_nemochonk_hc_write_read_norm_supported(
        const ggml_tensor * mm_mix, const ggml_tensor * mm_w, const ggml_tensor * add_dst,
        const ggml_tensor * mm_a, const ggml_tensor * rmsn_a, const ggml_tensor * mul_a,
        const ggml_tensor * u_add_node = nullptr);
void ggml_cuda_op_nemochonk_hc_write_read_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix, const ggml_tensor * mm_w, ggml_tensor * add_dst,
        const ggml_tensor * mm_a, const ggml_tensor * rmsn_a, ggml_tensor * mul_a,
        const ggml_tensor * u_add_node = nullptr);
bool ggml_cuda_nemochonk_hc_write_read_norm_dual_supported(
        const ggml_tensor * mm_mix, const ggml_tensor * mm_w, const ggml_tensor * add_dst,
        const ggml_tensor * mm_a, const ggml_tensor * rmsn_a, const ggml_tensor * mul_a,
        const ggml_tensor * mm_b, const ggml_tensor * rmsn_b, const ggml_tensor * mul_b,
        const ggml_tensor * u_add_node = nullptr);
void ggml_cuda_op_nemochonk_hc_write_read_norm_dual(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_mix, const ggml_tensor * mm_w, ggml_tensor * add_dst,
        const ggml_tensor * mm_a, const ggml_tensor * rmsn_a, ggml_tensor * mul_a,
        const ggml_tensor * mm_b, const ggml_tensor * rmsn_b, ggml_tensor * mul_b,
        const ggml_tensor * u_add_node = nullptr);

// fused NemoChonk GDP post-norm: rms_norm(reshape(x * silu(wg_out))) * ssm_norm (with optional fused CONT)
bool ggml_cuda_nemochonk_gdp_post_norm_enabled();
bool ggml_cuda_nemochonk_gdp_post_norm_supported(
        const ggml_tensor * cont_node,
        const ggml_tensor * x_in,
        const ggml_tensor * silu_node,
        const ggml_tensor * mul0_node,
        const ggml_tensor * rmsn_node,
        const ggml_tensor * mul1_node,
        const ggml_tensor * norm,
        bool                check_alloc = true);
void ggml_cuda_op_nemochonk_gdp_post_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cont_node,
        const ggml_tensor * x_in,
        const ggml_tensor * silu_node,
        const ggml_tensor * rmsn_node,
        const ggml_tensor * norm,
        ggml_tensor *       mul1_node);

// fused NemoChonk GDP r=3 prologue (d=128, v=64, r=3):
//   q_pad, k_sc, v_c2, g_pad, b_c2 from (mixed, alpha_mm, dt_b, ssm_a, beta_mm)
bool ggml_cuda_nemochonk_gdp_prep_r3_enabled();
void ggml_cuda_op_nemochonk_gdp_prep_r3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mixed,
        const ggml_tensor * beta_mm,
        const ggml_tensor * alpha_mm,
        const ggml_tensor * dt_b,
        const ggml_tensor * ssm_a,
        int64_t q_off,
        int64_t k_off0, int64_t k_off1, int64_t k_off2,
        int64_t v_off0, int64_t v_off1, int64_t v_off2,
        int64_t b_off0, int64_t b_off1, int64_t b_off2,
        float eps_q, float q_scale,
        float eps_k, float k_scale,
        bool has_clamp, float clamp_min, float clamp_max,
        ggml_tensor * q_dst,
        ggml_tensor * k_dst,
        ggml_tensor * v_dst,
        ggml_tensor * g_dst,
        ggml_tensor * b_dst);
