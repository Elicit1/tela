#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::rife::ops {

enum class ActKind : std::uint8_t { none, leaky_relu, prelu };

void rgb_u8_to_chw_f32_pad(const std::uint8_t* src_rgb, float* dst_chw, int h_in, int w_in, int h_pad, int w_pad,
                           cudaStream_t stream);

void chw_f32_crop_to_rgb_u8(const float* src_chw, std::uint8_t* dst_rgb, int h_pad, int w_pad, int h_out, int w_out,
                            cudaStream_t stream);

void fill_constant_f32(float* dst, std::size_t count, float value, cudaStream_t stream);

void mean_abs_diff_f32(const float* a, const float* b, std::size_t count, float* accum_out, cudaStream_t stream);

void bilinear_resize_f32(const float* src, float* dst, int c, int h_in, int w_in, int h_out, int w_out,
                         float scale_x, float scale_y, bool is_flow4, cudaStream_t stream);

void pack_block_input_f16(const float* img0, const float* img1, const float* f0, const float* f1,
                          const float* timestep, const float* mask, const float* feat, const float* flow,
                          __half* dst_f16, int h_in, int w_in, int h_out, int w_out, cudaStream_t stream);

void conv2d_3x3_f32_in_f16_w(const float* src, const __half* weight, const float* bias, float* dst,
                             int c_in, int c_out, int h_in, int w_in, int stride, bool leaky,
                             cudaStream_t stream);

void conv_transpose2d_4x4_s2_p1_f32_in_f16_w(const float* src, const __half* weight, const float* bias, float* dst,
                                             int c_in, int c_out, int h_in, int w_in, cudaStream_t stream);

void im2col_3x3_f16(const __half* src, __half* col, int c_in, int h_in, int w_in, int h_out, int w_out,
                    int y_start, int rows, int stride, cudaStream_t stream);

void im2col_2x2_parity_f16(const __half* src, __half* col, int c_in, int h_in, int w_in,
                           int y_start, int rows, int dy, int dx, cudaStream_t stream);

void conv2d_3x3_direct_f16(const __half* src, const __half* weight, __half* dst, int c_in, int c_out,
                           int h_in, int w_in, int h_out, int w_out, int y_start, int rows, int stride,
                           cudaStream_t stream);

void conv2d_2x2_parity_direct_f16(const __half* src, const __half* weight, __half* dst, int c_in, int c_out,
                                  int h_in, int w_in, int y_start, int rows, int dy, int dx, cudaStream_t stream);

void conv_epilogue_f16(const __half* gemm_out, const float* bias, const float* prelu_slope, __half* dst,
                       int c_out, int h_out, int w_out, int y_start, int rows, ActKind act, cudaStream_t stream);

void resconv_epilogue_f16(const __half* gemm_out, const __half* skip, const float* bias, const float* beta,
                          __half* dst, int c, int h, int w, int y_start, int rows, cudaStream_t stream);

void deconv_pixel_shuffle2_to_f32(const __half* sub00, const __half* sub01, const __half* sub10,
                                  const __half* sub11, const float* bias, float* dst_f32, int c_out,
                                  int h_in, int w_in, int y_start, int rows, cudaStream_t stream);

void backward_warp_f32(const float* src, const float* flow2, float* dst, int c, int h, int w, cudaStream_t stream);

void scale_flow_inplace_f32(float* flow4, int h, int w, float sx, float sy, cudaStream_t stream);

void add_inplace_f32(float* dst, const float* delta, std::size_t count, cudaStream_t stream);

void average_ensemble_f32(float* flow_fwd, const float* flow_rev, float* mask_fwd, const float* mask_rev,
                          float* feat_fwd, const float* feat_rev, int h, int w, cudaStream_t stream);

void swap_flow_neg_mask_f32(const float* flow_in, const float* mask_in, float* flow_out, float* mask_out, int h, int w,
                            cudaStream_t stream);

void blend_frames_f32(const float* w0, const float* w1, const float* mask, float* dst, int h, int w,
                      cudaStream_t stream);

}
