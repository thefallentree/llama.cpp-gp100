#pragma once

#include "common-context.cuh"

// IQ2_S / IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M MUL_MAT_ID mat-vec for up to MMVQ_MAX_BATCH_SIZE tokens on sm_60 (GP100: no DP4A, HFMA2 at twice the
// FP32 rate): the hot expert pairs of Project Maya's files. The activations are the converted rows of the Q2_K / Q3_K kernel
// (mmid-kq-sm60.cu, shared between gate and up), the grid bytes are masked into half subnormals with their sign bits from a
// shared table and multiplied with HFMA2 (mmid-iq-sm60-math.cuh). GGML_CUDA_MMID_IQ_SM60=0 turns it off (the generic mmvq path
// with the emulated dp4a takes the op).
bool ggml_cuda_mmid_vec_iq_sm60_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

// pairs whose expert is not in src0 (the cold experts of a hot/cold layer, computed by the host tier) are left untouched
void ggml_cuda_mmid_vec_iq_sm60(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// Fused gate + up + GLU (SWIGLU / SWIGLU_CLAMP / etc.) on IQ1_M / IQ2_XXS / IQ2_XS for sm_60 decode batches.
bool ggml_cuda_mmid_iq_gate_up_glu_supported(
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, const ggml_tensor * pad = nullptr);
void ggml_cuda_mmid_iq_gate_up_glu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu, ggml_tensor * pad = nullptr);

// whether the last ggml_cuda_mmid_vec_iq_sm60 of the calling thread took its converted rows from the cache
bool ggml_cuda_mmid_vec_iq_sm60_last_hit();
