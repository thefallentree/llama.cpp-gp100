#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "norm.cuh"
#include "convert.cuh"
#include "fn-nemochonk.cuh"
#include "mmvq-f16-sm60.cuh"
#include <cstdint>

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void __launch_bounds__(block_size, 1) norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// converted copy of dst, see [TAG_CONVERT_SCRATCH]; strides in blocks
template <typename T_convert>
struct rms_norm_convert_dst {
    T_convert * data           = nullptr;
    int64_t     stride_row     = 0;
    int64_t     stride_channel = 0;
    int64_t     stride_sample  = 0;
};

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
// T_convert block_q8_1: also write dst as q8_1 rows in the MMVQ src1 layout, same bits as quantize_q8_1
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float, typename T_convert = void, bool do_pre_add = false>
static __global__ void __launch_bounds__(block_size, 1) rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    const rms_norm_convert_dst<T_convert> convert = {},
                                    const float * pre_a                = nullptr,
                                    const float * pre_b                = nullptr,
                                    float *       pre_dst              = nullptr) {
    constexpr bool do_convert = !std::is_void_v<T_convert>;
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_convert || std::is_same_v<T_convert, block_q8_1>, "only q8_1 conversion is supported");
    static_assert(!do_convert || (do_vec && block_size % 8 == 0), "q8_1 output needs the vec path, 8 lanes per block");
    static_assert(!do_pre_add || !do_add, "fusing the preceding add is not supported together with the trailing add");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            // the preceding add: contiguous and the same shape as x, so the same offset applies
            [[maybe_unused]] const float * pre_ac   = nullptr;
            [[maybe_unused]] const float * pre_bc   = nullptr;
            [[maybe_unused]] float *       pre_dstc = nullptr;
            if constexpr (do_pre_add) {
                pre_ac   = pre_a   + sample*stride_sample + channel*stride_channel + row*stride_row;
                pre_bc   = pre_b   + sample*stride_sample + channel*stride_channel + row*stride_row;
                pre_dstc = pre_dst + sample*stride_sample + channel*stride_channel + row*stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                [[maybe_unused]] const float4 * mul4 = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        if constexpr (do_pre_add) {
                            const float4 a = ((const float4 *) pre_ac)[i];
                            const float4 b = ((const float4 *) pre_bc)[i];
                            xs[k] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                            ((float4 *) pre_dstc)[i] = xs[k];
                        } else {
                            xs[k] = rms_norm_load4(xc, i);
                        }
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                        if constexpr (do_convert) {
                            xs[k] = r;
                        }
                    }
                }

                if constexpr (do_convert) {
                    block_q8_1 * q8c = convert.data + sample*convert.stride_sample + channel*convert.stride_channel + row*convert.stride_row;

                    // one q8_1 block = 8 float4 on 8 consecutive lanes; ncols4 % 8 == 0, so a group agrees on i < ncols4
#pragma unroll
                    for (int k = 0; k < vpt; k++) {
                        const int  i     = tid + k*block_size;
                        const bool valid = i < ncols4;

                        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (valid) {
                            // quantize the value after the cast to T
                            v = make_float4(ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].x)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].y)),
                                            ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].z)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].w)));
                        }

                        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                        amax = warp_reduce_max<8>(amax);

                        const float d = amax / 127.0f;
                        const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
                        const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
                        const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
                        const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

                        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

                        if (valid) {
                            block_q8_1 * b = q8c + i/8;
                            char4 qv;
                            qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                            ((char4 *) b->qs)[i % 8] = qv;
                            if (i % 8 == 0) {
                                b->ds = make_half2(d, d * sum);
                            }
                        }
                    }

                    // zero padding blocks, as quantize_q8_1 writes them
                    for (int ib = ncols/QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1; ib += block_size) {
                        block_q8_1 * b = q8c + ib;
#pragma unroll
                        for (int j = 0; j < QK8_1/4; ++j) {
                            ((int *) b->qs)[j] = 0;
                        }
                        b->ds = make_half2(0.0f, 0.0f);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    float xi;
                    if constexpr (do_pre_add) {
                        // each thread writes the columns it reads back below, so no synchronization is needed
                        xi = pre_ac[col] + pre_bc[col];
                        pre_dstc[col] = xi;
                    } else {
                        xi = ggml_cuda_cast<float>(xc[col]);
                    }
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void __launch_bounds__(block_size, 1) l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, T_convert, do_pre_add>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, convert, pre_a, pre_b, pre_dst); \
    } while (0)

// returns false (and launches nothing) only with T_convert when the row does not take the vec path
template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T_convert = void, bool do_pre_add = false, typename T>
static bool rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f, const rms_norm_convert_dst<T_convert> convert = {}, const float * pre_a = nullptr, const float * pre_b = nullptr, float * pre_dst = nullptr) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }
    if constexpr (do_pre_add) {
        vec = vec && ((uintptr_t) pre_a & 15) == 0 && ((uintptr_t) pre_b & 15) == 0 && ((uintptr_t) pre_dst & 15) == 0;
    }

    const int n4 = ncols / 4;
    if constexpr (!std::is_void_v<T_convert>) {
        if (!vec || ncols % QK8_1 != 0 || n4 > 4096) {
            return false;
        }
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else {
            RMS_NORM_LAUNCH(1024, 4, true);
        }
        return true;
    } else if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            if constexpr (std::is_same_v<T, nv_bfloat16>) {
                // an SM with 1536 threads holds only one 1024-thread block, too few BF16 loads in flight
                RMS_NORM_LAUNCH(512,  2, true);
            } else {
                RMS_NORM_LAUNCH(1024, 1, true);
            }
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
    return true;
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

// with convert.data set: launches only if the q8_1 rows can be written too, returns whether it launched
template <typename T>
static bool rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  const rms_norm_convert_dst<block_q8_1> & convert = {},
                                  const float *  pre_a   = nullptr,
                                  const float *  pre_b   = nullptr,
                                  float *        pre_dst = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        GGML_ASSERT(convert.data == nullptr);
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return true;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (convert.data != nullptr) {
        GGML_ASSERT(add_t == nullptr);
        return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false, float, block_q8_1>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, convert);
    }

    if (add_t == nullptr && pre_a != nullptr) {
        GGML_ASSERT(pre_b != nullptr && pre_dst != nullptr);
        if constexpr (std::is_same_v<T, float>) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false, float, void, /*do_pre_add*/true>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, {},
                pre_a, pre_b, pre_dst);
            return true;
        } else {
            GGML_ABORT("the fused add + rms_norm needs F32");
        }
    }

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
    return true;
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

static inline bool a16_ranges_overlap(const void * a, const size_t na, const void * b, const size_t nb) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return a0 < b0 + nb && b0 < a0 + na;
}

static inline bool norm_3072_a16_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NORM_3072_A16") == nullptr ||
                                atoi(getenv("GGML_CUDA_NORM_3072_A16")) != 0;
    return enabled;
}

// Specialized F32 [ADD ->] RMS_NORM + MUL (NCOLS in {768, 3072}, 1 <= nrows <= 8) with optional
// fused bit-exact a16_cache (ACT_MODE=1) or fn_act (ACT_MODE=2) output. Matches
// rms_norm_f32<float, 256, vpt, true, ...> arithmetic and block_reduce<SUM, 256> order exactly
// while keeping STACK:0, LOCAL:0 on sm_60.
// Non-__restrict__ x/add_y/add_dst/dst permit exact same-pointer, same-stride in-place aliasing.
template <int NCOLS, bool HAS_ADD, bool WRITE_ADD, int ACT_MODE = 1>
static __global__ void __launch_bounds__(256)
rms_norm_mul_a16_f32(
        const float * x,
        const float * add_y,
        float *       add_dst,
        float *       dst,
        const float * __restrict__ mul,
        void *        __restrict__ act_p0,
        void *        __restrict__ act_p1,
        const int64_t              x_stride_row,
        const int64_t              y_stride_row,
        const float                eps) {
    static_assert(NCOLS == 768 || NCOLS == 3072, "supported NCOLS: 768 or 3072");
    static_assert(!WRITE_ADD || HAS_ADD, "WRITE_ADD requires HAS_ADD");
    static_assert(ACT_MODE == 0 || ACT_MODE == 1 || ACT_MODE == 2, "ACT_MODE: 0=none, 1=a16, 2=fn");
    constexpr int ncols4  = NCOLS / 4;             // 192 (768, 6 full warps) or 768 (3072, 8 full warps x 3)
    constexpr int nblocks = NCOLS / 32;            // 24 (768) or 96 (3072)
    constexpr int n_iters = (NCOLS + 1023) / 1024; // 1 (768) or 3 (3072)
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float *  xc   = x   + (int64_t) row * x_stride_row;
    float *        dstc = dst + (int64_t) row * NCOLS;
    const float4 * mul4 = (const float4 *) mul;
    [[maybe_unused]] const float * yc       = HAS_ADD   ? (add_y   + (int64_t) row * y_stride_row) : nullptr;
    [[maybe_unused]] float *       add_dstc = WRITE_ADD ? (add_dst + (int64_t) row * NCOLS)        : nullptr;

    float4 xs[n_iters];
    float  tmp = 0.0f;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int col4 = tid + it * 256;
        if (NCOLS == 3072 || col4 < ncols4) {
            float4 v = ((const float4 *) xc)[col4];
            if constexpr (HAS_ADD) {
                const float4 yv = ((const float4 *) yc)[col4];
                v.x += yv.x;
                v.y += yv.y;
                v.z += yv.z;
                v.w += yv.w;
                if constexpr (WRITE_ADD) {
                    ((float4 *) add_dstc)[col4] = v;
                }
            }
            xs[it] = v;
            tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float scale = rsqrtf(tmp / NCOLS + eps);

#if defined(FP16_AVAILABLE)
    [[maybe_unused]] const unsigned int gmask = 0xFFu << ((tid & (WARP_SIZE - 1)) & ~7);
    [[maybe_unused]] half2 * a16_aq_row  = (ACT_MODE == 1) ? ((half2 *) act_p0 + (size_t) row * (nblocks * 16)) : nullptr;
    [[maybe_unused]] half2 * a16_ads_row = (ACT_MODE == 1) ? ((half2 *) act_p1 + (size_t) row * nblocks)        : nullptr;
#endif

    float fn_amax = 0.0f;

#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int col4 = tid + it * 256;
        if (NCOLS == 3072 || col4 < ncols4) {
            const float4 m = mul4[col4];
            const float4 r = make_float4(scale * xs[it].x * m.x,
                                         scale * xs[it].y * m.y,
                                         scale * xs[it].z * m.z,
                                         scale * xs[it].w * m.w);
            ((float4 *) dstc)[col4] = r;

            if constexpr (ACT_MODE == 1) {
#if defined(FP16_AVAILABLE)
                ggml_cuda_a16_quantize_reg4(
                        r.x, r.y, r.z, r.w,
                        a16_aq_row,
                        a16_ads_row,
                        col4 >> 3, tid & 7, gmask);
#else
                GGML_UNUSED_VARS(act_p0, act_p1);
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            } else if constexpr (ACT_MODE == 2) {
                xs[it]  = r;
                fn_amax = fmaxf(fn_amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
            }
        }
    }
    if constexpr (ACT_MODE == 2) {
#if defined(FP16_AVAILABLE)
        // s_sum[0..7] held the SUM reduction; s_sum[8..15] is disjoint within the 32-float smem allocation.
        fn_amax = block_reduce<block_reduce_method::MAX, 256>(fn_amax, s_sum + 8);
        constexpr float fn_gain = 400.0f / (float) NCOLS;
        const float     fn_s    = fn_amax > 0.0f ? fn_gain / fn_amax : 0.0f;
        uint2 *         fn_X4   = reinterpret_cast<uint2 *>((half *) act_p0 + (size_t) row * NCOLS);
        float *         fn_xs   = (float *) act_p1;
#pragma unroll
        for (int it = 0; it < n_iters; ++it) {
            const int col4 = tid + it * 256;
            if (NCOLS == 3072 || col4 < ncols4) {
                const half2 h0 = __halves2half2(__float2half_rn(xs[it].x * fn_s), __float2half_rn(xs[it].y * fn_s));
                const half2 h1 = __halves2half2(__float2half_rn(xs[it].z * fn_s), __float2half_rn(xs[it].w * fn_s));
                fn_X4[col4] = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                                         *reinterpret_cast<const uint32_t *>(&h1));
            }
        }
        if (tid == 0) {
            fn_xs[row] = fn_amax > 0.0f ? fn_amax / fn_gain : 0.0f;
        }
#else
        GGML_UNUSED_VARS(act_p0, act_p1, fn_amax);
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    }
    if constexpr (ACT_MODE == 0) {
        GGML_UNUSED_VARS(act_p0, act_p1, fn_amax);
    }
}

// Single-CTA (512-thread) dual F32 RMS_NORM + MUL (3072 each half) + CONCAT -> [6144, T]
// with fused fn_act quantization (single row-wide amax across all 6144 cols).
// Launch: grid = (T, 1, 1), block = 512.
static __global__ void __launch_bounds__(512)
dual_rms_norm_mul_concat_fn_f32(
        const float * e_x,
        const float * e_w,
        const float * h_x,
        const float * h_w,
        float *       __restrict__ dst,
        half *        __restrict__ fn_X,
        float *       __restrict__ fn_xs,
        const int64_t              e_stride_row,
        const int64_t              h_stride_row,
        const float                e_eps,
        const float                h_eps) {
#if defined(FP16_AVAILABLE)
    constexpr int ncols    = 3072;
    constexpr int cat_cols = 6144;
    constexpr int n_iters  = 3;
    ggml_cuda_pdl_lc();
    const int row      = blockIdx.x;
    const int tid      = threadIdx.x;
    const int half_idx = tid >> 8;
    const int ltid     = tid & 255;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;

    __shared__ float s_sum[16];
    __shared__ float s_scale[2];
    __shared__ float s_amax[16];

    ggml_cuda_pdl_sync();

    const float *  xc   = (half_idx == 0) ? (e_x + (int64_t) row * e_stride_row)
                                          : (h_x + (int64_t) row * h_stride_row);
    const float4 * mul4 = (const float4 *) ((half_idx == 0) ? e_w : h_w);
    float *        dstc = dst + (int64_t) row * cat_cols + half_idx * ncols;

    float4 xs[n_iters];
    float  tmp = 0.0f;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int col4 = ltid + it * 256;
        xs[it] = ((const float4 *) xc)[col4];
        tmp += xs[it].x * xs[it].x + xs[it].y * xs[it].y + xs[it].z * xs[it].z + xs[it].w * xs[it].w;
    }
    tmp = warp_reduce_sum<32>(tmp);
    if (lane == 0) {
        s_sum[warp_id] = tmp;
    }
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum<32>(v);
        if (lane == 0) {
            s_scale[0] = rsqrtf(v / ncols + e_eps);
        }
    } else if (warp_id == 8) {
        float v = (lane < 8) ? s_sum[8 + lane] : 0.0f;
        v = warp_reduce_sum<32>(v);
        if (lane == 0) {
            s_scale[1] = rsqrtf(v / ncols + h_eps);
        }
    }
    __syncthreads();

    const float scale = s_scale[half_idx];
    float amax = 0.0f;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int    col4 = ltid + it * 256;
        const float4 m    = mul4[col4];
        const float4 r    = make_float4(scale * xs[it].x * m.x,
                                        scale * xs[it].y * m.y,
                                        scale * xs[it].z * m.z,
                                        scale * xs[it].w * m.w);
        ((float4 *) dstc)[col4] = r;
        xs[it] = r;
        amax   = fmaxf(amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
    }
    amax = warp_reduce_max<32>(amax);
    if (lane == 0) {
        s_amax[warp_id] = amax;
    }
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < 16) ? s_amax[lane] : 0.0f;
        m = warp_reduce_max<32>(m);
        if (lane == 0) {
            s_amax[0] = m;
        }
    }
    __syncthreads();

    const float     m       = s_amax[0];
    constexpr float fn_gain = 400.0f / (float) cat_cols;
    const float     fn_s    = m > 0.0f ? fn_gain / m : 0.0f;
    uint2 *         fn_X4   = reinterpret_cast<uint2 *>(fn_X + (size_t) row * cat_cols + half_idx * ncols);
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int   col4 = ltid + it * 256;
        const half2 h0   = __halves2half2(__float2half_rn(xs[it].x * fn_s), __float2half_rn(xs[it].y * fn_s));
        const half2 h1   = __halves2half2(__float2half_rn(xs[it].z * fn_s), __float2half_rn(xs[it].w * fn_s));
        fn_X4[col4] = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                                 *reinterpret_cast<const uint32_t *>(&h1));
    }
    if (tid == 0) {
        fn_xs[row] = m > 0.0f ? m / fn_gain : 0.0f;
    }
#else
    GGML_UNUSED_VARS(e_x, e_w, h_x, h_w, dst, fn_X, fn_xs, e_stride_row, h_stride_row, e_eps, h_eps);
    NO_DEVICE_CODE;
#endif
}

// Fused dual F32 RMS_NORM + MUL (NCOLS == 3072 each half) + CONCAT(dim=0) -> [6144, T]
// with optional bit-exact a16_cache output for the concatenated [6144, T] tensor (e.g. eh_proj).
// Launch: grid = (T, 2), block = 256, smem = 32 * sizeof(float).
// grid.y == 0 writes cols [0..3071] and a16 blocks [0..95];
// grid.y == 1 writes cols [3072..6143] and a16 blocks [96..191].
template <bool WRITE_A16>
static __global__ void __launch_bounds__(256)
dual_rms_norm_mul_concat_a16_f32(
        const float * e_x,
        const float * e_w,
        const float * h_x,
        const float * h_w,
        float *       __restrict__ dst,
        half2 *       __restrict__ a16_aq,
        half2 *       __restrict__ a16_ads,
        const int64_t              e_stride_row,
        const int64_t              h_stride_row,
        const float                e_eps,
        const float                h_eps) {
    constexpr int ncols        = 3072;
    constexpr int cat_cols     = 6144;
    constexpr int nblocks_half = ncols / 32;     // 96
    constexpr int nblocks_cat  = cat_cols / 32;  // 192
    constexpr int n_iters      = 3;              // 3 * 256 * 4 = 3072
    ggml_cuda_pdl_lc();
    const int row      = blockIdx.x;
    const int half_idx = blockIdx.y;
    const int tid      = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float *  xc   = (half_idx == 0) ? (e_x + (int64_t) row * e_stride_row)
                                          : (h_x + (int64_t) row * h_stride_row);
    const float4 * mul4 = (const float4 *) ((half_idx == 0) ? e_w : h_w);
    const float    eps  = (half_idx == 0) ? e_eps : h_eps;
    float *        dstc = dst + (int64_t) row * cat_cols + half_idx * ncols;

    float4 xs[n_iters];
    float  tmp = 0.0f;
#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int col4 = tid + it * 256;
        xs[it] = ((const float4 *) xc)[col4];
        tmp += xs[it].x * xs[it].x + xs[it].y * xs[it].y + xs[it].z * xs[it].z + xs[it].w * xs[it].w;
    }
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

#if defined(FP16_AVAILABLE)
    [[maybe_unused]] const unsigned int gmask = 0xFFu << ((tid & (WARP_SIZE - 1)) & ~7);
    [[maybe_unused]] half2 * a16_aq_row = WRITE_A16
        ? (a16_aq  + (size_t) row * (nblocks_cat * 16) + (size_t) half_idx * (nblocks_half * 16))
        : nullptr;
    [[maybe_unused]] half2 * a16_ads_row = WRITE_A16
        ? (a16_ads + (size_t) row * nblocks_cat + (size_t) half_idx * nblocks_half)
        : nullptr;
#endif

#pragma unroll
    for (int it = 0; it < n_iters; ++it) {
        const int    col4 = tid + it * 256;
        const float4 m    = mul4[col4];
        const float4 r    = make_float4(scale * xs[it].x * m.x,
                                        scale * xs[it].y * m.y,
                                        scale * xs[it].z * m.z,
                                        scale * xs[it].w * m.w);
        ((float4 *) dstc)[col4] = r;

        if constexpr (WRITE_A16) {
#if defined(FP16_AVAILABLE)
            ggml_cuda_a16_quantize_reg4(
                    r.x, r.y, r.z, r.w,
                    a16_aq_row,
                    a16_ads_row,
                    col4 >> 3, tid & 7, gmask);
#else
            GGML_UNUSED_VARS(a16_aq, a16_ads);
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    }
    if constexpr (!WRITE_A16) {
        GGML_UNUSED_VARS(a16_aq, a16_ads);
    }
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // [TAG_CONVERT_SCRATCH] also write the q8_1 rows for the matmuls linked by graph_optimize
    ggml_tensor * scratch = ggml_cuda_convert_scratch(mul_tensor);
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        const int64_t nrows = ne01*ne02*ne03;

        rms_norm_convert_dst<block_q8_1> convert;
        convert.data           = (block_q8_1 *) scratch->data;
        convert.stride_row     = GGML_PAD(ne00, MATRIX_ROW_PADDING)/QK8_1;
        convert.stride_channel = convert.stride_row*ne01;
        convert.stride_sample  = convert.stride_channel*ne02;

        if (nrows*convert.stride_row*(int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch) &&
                ggml_is_contiguous(mul_tensor) && ggml_are_same_shape(mul_tensor, rms_norm_src)) {
            bool written = false;
            rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
                written = rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                                      ne00, ne01, ne02, ne03,
                                      /*s00*/ s01, s02, s03,
                                      /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                                      mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                                      /*add_s00*/ 0, 0, 0,
                                      0, 0, 0, 0,
                                      eps, stream, convert);
            });
            if (written) {
                ctx.convert_scratch_set(scratch, nrows, GGML_TYPE_Q8_1);
                return;
            }
        }
    }

    const bool is_768  = (ne00 == 768);
    const bool is_3072 = (ne00 == 3072) && norm_3072_a16_enabled();
    if (scratch == nullptr && ctx.curr_stream_no == 0 &&
            (is_768 || is_3072) && ne01 >= 1 && ne01 <= 8 && ne02 == 1 && ne03 == 1 &&
            rms_norm_src->type == GGML_TYPE_F32 && mul_tensor->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(mul_tensor) && ggml_are_same_shape(mul_tensor, rms_norm_src) &&
            mul_ncols == ne00 && mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1 &&
            ggml_cuda_is_aligned(rms_norm_src, 16) && ggml_cuda_is_aligned(mul_src, 16) &&
            s01 >= ne00 && (s01 % 4) == 0 &&
            (((uintptr_t) mul_tensor->data) % 16 == 0)) {
        const size_t src0_bytes = (size_t) (ne01 - 1) * rms_norm_src->nb[1] + (size_t) ne00 * sizeof(float);
        const size_t dst_bytes  = (size_t) (ne01 - 1) * mul_tensor->nb[1]   + (size_t) ne00 * sizeof(float);
        const size_t mul_bytes  = (size_t) ne00 * sizeof(float);
        const bool src0_ok = !a16_ranges_overlap(mul_tensor->data, dst_bytes, rms_norm_src->data, src0_bytes) ||
                             (mul_tensor->data == rms_norm_src->data && s01 == ne00);
        const bool mul_ok  = !a16_ranges_overlap(mul_tensor->data, dst_bytes, mul_src->data, mul_bytes);
        if (src0_ok && mul_ok) {
            const ggml_cuda_kernel_launch_params launch_params{
                dim3((unsigned int) ne01, 1, 1), dim3(256, 1, 1), 32 * sizeof(float), stream
            };
            if (ggml_cuda_fn_act_producer_fuse_enabled()) {
                half *  fn_X  = nullptr;
                float * fn_xs = nullptr;
                if (ggml_cuda_fn_act_try_reserve(
                            ctx, mul_tensor, mul_tensor->data, ne00, ne01,
                            (int64_t) (mul_tensor->nb[1] / sizeof(float)), fn_X, fn_xs)) {
                    if (is_768) {
                        ggml_cuda_kernel_launch(
                                rms_norm_mul_a16_f32<768, false, false, 2>, launch_params,
                                (const float *) rms_norm_src->data, nullptr, nullptr, (float *) mul_tensor->data,
                                (const float *) mul_src->data, (void *) fn_X, (void *) fn_xs, s01, 0, eps);
                    } else {
                        ggml_cuda_kernel_launch(
                                rms_norm_mul_a16_f32<3072, false, false, 2>, launch_params,
                                (const float *) rms_norm_src->data, nullptr, nullptr, (float *) mul_tensor->data,
                                (const float *) mul_src->data, (void *) fn_X, (void *) fn_xs, s01, 0, eps);
                    }
                    return;
                }
            } else {
                half2 * a16_aq  = nullptr;
                half2 * a16_ads = nullptr;
                if (ggml_cuda_a16_cache_try_reserve(
                            ctx, mul_tensor, mul_tensor->data, ne00, ne01,
                            (int64_t) (mul_tensor->nb[1] / sizeof(float)), a16_aq, a16_ads)) {
                    if (is_768) {
                        ggml_cuda_kernel_launch(
                                rms_norm_mul_a16_f32<768, false, false, 1>, launch_params,
                                (const float *) rms_norm_src->data, nullptr, nullptr, (float *) mul_tensor->data,
                                (const float *) mul_src->data, (void *) a16_aq, (void *) a16_ads, s01, 0, eps);
                    } else {
                        ggml_cuda_kernel_launch(
                                rms_norm_mul_a16_f32<3072, false, false, 1>, launch_params,
                                (const float *) rms_norm_src->data, nullptr, nullptr, (float *) mul_tensor->data,
                                (const float *) mul_src->data, (void *) a16_aq, (void *) a16_ads, s01, 0, eps);
                    }
                    return;
                }
            }
        }
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
}

// ADD -> RMS_NORM -> MUL in one launch: the residual add is computed in the prologue of the
// norm kernel and its result is still written out, since it is the residual stream of the next
// layer. ggml_cuda_can_fuse checks that the ADD operands are contiguous and not broadcast.
void ggml_cuda_op_rms_norm_fused_pre_add(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               add_tensor,
                                         ggml_tensor *               dst,
                                         ggml_tensor *               mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    GGML_ASSERT(rms_norm_src == add_tensor);
    GGML_ASSERT(ggml_is_contiguous(add_tensor));
    GGML_ASSERT(ggml_are_same_shape(add_tensor, add_tensor->src[0]) && ggml_is_contiguous(add_tensor->src[0]));
    GGML_ASSERT(ggml_are_same_shape(add_tensor, add_tensor->src[1]) && ggml_is_contiguous(add_tensor->src[1]));

    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream, {},
                          (const float *) add_tensor->src[0]->data,
                          (const float *) add_tensor->src[1]->data,
                          (float *)       add_tensor->data);
}


void ggml_cuda_op_add_rms_norm_mul_a16(ggml_backend_cuda_context & ctx,
                                       ggml_tensor *               add_dst,
                                       const ggml_tensor *         rms_norm,
                                       ggml_tensor *               mul_dst,
                                       const bool                  write_add) {
    const ggml_tensor * a = add_dst->src[0];
    const ggml_tensor * b = add_dst->src[1];
    const ggml_tensor * mul_src = (mul_dst->src[0] == rms_norm) ? mul_dst->src[1] :
                                  (mul_dst->src[1] == rms_norm) ? mul_dst->src[0] : nullptr;
    GGML_ASSERT(mul_src != nullptr);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = add_dst->ne[0];
    const int64_t ne01 = add_dst->ne[1];
    GGML_ASSERT((ne00 == 768 || ne00 == 3072) && ne01 >= 1 && ne01 <= 8);
    GGML_ASSERT(add_dst->ne[2] == 1 && add_dst->ne[3] == 1);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && mul_src->type == GGML_TYPE_F32 &&
                add_dst->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32 && mul_dst->type == GGML_TYPE_F32);
    GGML_ASSERT(a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) && mul_src->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(add_dst) && ggml_is_contiguous(mul_dst) && ggml_is_contiguous(mul_src));

    const int64_t s_a1 = (int64_t) (a->nb[1] / sizeof(float));
    const int64_t s_b1 = (int64_t) (b->nb[1] / sizeof(float));
    GGML_ASSERT(s_a1 >= ne00 && (s_a1 % 4) == 0 && s_b1 >= ne00 && (s_b1 % 4) == 0);

    void * act_p0   = nullptr;
    void * act_p1   = nullptr;
    int    act_mode = 0;
    const bool try_act = (ne00 == 768) || norm_3072_a16_enabled();
    if (try_act) {
        if (ggml_cuda_fn_act_producer_fuse_enabled()) {
            half *  fn_X  = nullptr;
            float * fn_xs = nullptr;
            if (ggml_cuda_fn_act_try_reserve(
                        ctx, mul_dst, mul_dst->data, ne00, ne01,
                        (int64_t) (mul_dst->nb[1] / sizeof(float)), fn_X, fn_xs)) {
                act_p0   = (void *) fn_X;
                act_p1   = (void *) fn_xs;
                act_mode = 2;
            }
        } else {
            half2 * a16_aq  = nullptr;
            half2 * a16_ads = nullptr;
            if (ggml_cuda_a16_cache_try_reserve(
                        ctx, mul_dst, mul_dst->data, ne00, ne01,
                        (int64_t) (mul_dst->nb[1] / sizeof(float)), a16_aq, a16_ads)) {
                act_p0   = (void *) a16_aq;
                act_p1   = (void *) a16_ads;
                act_mode = 1;
            }
        }
    }

    float * add_out = write_add ? (float *) add_dst->data : nullptr;
    const ggml_cuda_kernel_launch_params launch_params{
        dim3((unsigned int) ne01, 1, 1), dim3(256, 1, 1), 32 * sizeof(float), ctx.stream()
    };

    auto launch_add_norm = [&](auto ncols_tag) {
        constexpr int NC = decltype(ncols_tag)::value;
        if (write_add) {
            if (act_mode == 2) {
                ggml_cuda_kernel_launch(rms_norm_mul_a16_f32<NC, true, true, 2>, launch_params,
                        (const float *) a->data, (const float *) b->data, add_out, (float *) mul_dst->data,
                        (const float *) mul_src->data, act_p0, act_p1, s_a1, s_b1, eps);
            } else if (act_mode == 1) {
                ggml_cuda_kernel_launch(rms_norm_mul_a16_f32<NC, true, true, 1>, launch_params,
                        (const float *) a->data, (const float *) b->data, add_out, (float *) mul_dst->data,
                        (const float *) mul_src->data, act_p0, act_p1, s_a1, s_b1, eps);
            } else {
                ggml_cuda_kernel_launch(rms_norm_mul_a16_f32<NC, true, true, 0>, launch_params,
                        (const float *) a->data, (const float *) b->data, add_out, (float *) mul_dst->data,
                        (const float *) mul_src->data, nullptr, nullptr, s_a1, s_b1, eps);
            }
        } else {
            if (act_mode == 2) {
                ggml_cuda_kernel_launch(rms_norm_mul_a16_f32<NC, true, false, 2>, launch_params,
                        (const float *) a->data, (const float *) b->data, nullptr, (float *) mul_dst->data,
                        (const float *) mul_src->data, act_p0, act_p1, s_a1, s_b1, eps);
            } else if (act_mode == 1) {
                ggml_cuda_kernel_launch(rms_norm_mul_a16_f32<NC, true, false, 1>, launch_params,
                        (const float *) a->data, (const float *) b->data, nullptr, (float *) mul_dst->data,
                        (const float *) mul_src->data, act_p0, act_p1, s_a1, s_b1, eps);
            } else {
                ggml_cuda_kernel_launch(rms_norm_mul_a16_f32<NC, true, false, 0>, launch_params,
                        (const float *) a->data, (const float *) b->data, nullptr, (float *) mul_dst->data,
                        (const float *) mul_src->data, nullptr, nullptr, s_a1, s_b1, eps);
            }
        }
    };
    if (ne00 == 768) {
        launch_add_norm(std::integral_constant<int, 768>{});
    } else {
        launch_add_norm(std::integral_constant<int, 3072>{});
    }
}

void ggml_cuda_op_dual_rms_norm_mul_concat_a16(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         e_rms,
                                               const ggml_tensor *         e_mul,
                                               const ggml_tensor *         h_rms,
                                               const ggml_tensor *         h_mul,
                                               ggml_tensor *               comb_dst) {
    const ggml_tensor * e_x = e_rms->src[0];
    const ggml_tensor * h_x = h_rms->src[0];
    const ggml_tensor * e_w = (e_mul->src[0] == e_rms) ? e_mul->src[1] :
                              (e_mul->src[1] == e_rms) ? e_mul->src[0] : nullptr;
    const ggml_tensor * h_w = (h_mul->src[0] == h_rms) ? h_mul->src[1] :
                              (h_mul->src[1] == h_rms) ? h_mul->src[0] : nullptr;
    GGML_ASSERT(e_w != nullptr && h_w != nullptr);

    float e_eps = 0.0f;
    float h_eps = 0.0f;
    memcpy(&e_eps, e_rms->op_params, sizeof(float));
    memcpy(&h_eps, h_rms->op_params, sizeof(float));
    GGML_ASSERT(e_eps >= 0.0f && h_eps >= 0.0f);

    const int64_t T = comb_dst->ne[1];
    GGML_ASSERT(comb_dst->ne[0] == 6144 && T >= 1 && T <= 8 && comb_dst->ne[2] == 1 && comb_dst->ne[3] == 1);
    GGML_ASSERT(e_x->ne[0] == 3072 && h_x->ne[0] == 3072 && e_x->ne[1] == T && h_x->ne[1] == T);
    GGML_ASSERT(e_x->type == GGML_TYPE_F32 && h_x->type == GGML_TYPE_F32 &&
                e_w->type == GGML_TYPE_F32 && h_w->type == GGML_TYPE_F32 &&
                comb_dst->type == GGML_TYPE_F32);
    GGML_ASSERT(e_x->nb[0] == sizeof(float) && h_x->nb[0] == sizeof(float) &&
                e_w->nb[0] == sizeof(float) && h_w->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(comb_dst) && ggml_is_contiguous(e_w) && ggml_is_contiguous(h_w));

    const int64_t e_s1 = (int64_t) (e_x->nb[1] / sizeof(float));
    const int64_t h_s1 = (int64_t) (h_x->nb[1] / sizeof(float));
    GGML_ASSERT(e_s1 >= 3072 && (e_s1 % 4) == 0 && h_s1 >= 3072 && (h_s1 % 4) == 0);

    if (ggml_cuda_fn_act_producer_fuse_enabled()) {
        half *  fn_X  = nullptr;
        float * fn_xs = nullptr;
        if (ggml_cuda_fn_act_try_reserve(
                    ctx, comb_dst, comb_dst->data, 6144, T,
                    (int64_t) (comb_dst->nb[1] / sizeof(float)), fn_X, fn_xs)) {
            const ggml_cuda_kernel_launch_params launch_params_fn{
                dim3((unsigned int) T, 1, 1), dim3(512, 1, 1), 0, ctx.stream()
            };
            ggml_cuda_kernel_launch(dual_rms_norm_mul_concat_fn_f32, launch_params_fn,
                    (const float *) e_x->data, (const float *) e_w->data,
                    (const float *) h_x->data, (const float *) h_w->data,
                    (float *) comb_dst->data, fn_X, fn_xs,
                    e_s1, h_s1, e_eps, h_eps);
            return;
        }
    }

    half2 * a16_aq  = nullptr;
    half2 * a16_ads = nullptr;
    const bool write_a16 = !ggml_cuda_fn_act_producer_fuse_enabled() &&
                           ggml_cuda_a16_cache_try_reserve(
                               ctx, comb_dst, comb_dst->data, 6144, T,
                               (int64_t) (comb_dst->nb[1] / sizeof(float)), a16_aq, a16_ads);

    const ggml_cuda_kernel_launch_params launch_params{
        dim3((unsigned int) T, 2, 1), dim3(256, 1, 1), 32 * sizeof(float), ctx.stream()
    };

    if (write_a16) {
        ggml_cuda_kernel_launch(dual_rms_norm_mul_concat_a16_f32<true>, launch_params,
                (const float *) e_x->data, (const float *) e_w->data,
                (const float *) h_x->data, (const float *) h_w->data,
                (float *) comb_dst->data, a16_aq, a16_ads,
                e_s1, h_s1, e_eps, h_eps);
    } else {
        ggml_cuda_kernel_launch(dual_rms_norm_mul_concat_a16_f32<false>, launch_params,
                (const float *) e_x->data, (const float *) e_w->data,
                (const float *) h_x->data, (const float *) h_w->data,
                (float *) comb_dst->data, nullptr, nullptr,
                e_s1, h_s1, e_eps, h_eps);
    }
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
