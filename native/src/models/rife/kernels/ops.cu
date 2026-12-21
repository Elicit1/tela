#include "models/rife/kernels/ops.h"

#include "core/check.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::models::rife::ops {
namespace {

constexpr int k_threads = 256;
constexpr float k_leaky = 0.2f;

inline int grid_for(std::size_t count) noexcept {
  return static_cast<int>((count + k_threads - 1) / k_threads);
}

__device__ __forceinline__ float leaky_f32(float v) { return v >= 0.0f ? v : v * k_leaky; }

__device__ __forceinline__ float bilinear_sample_align_false(const float* plane, int h, int w, float sy, float sx) {
  sy = fminf(fmaxf(sy, 0.0f), float(h - 1));
  sx = fminf(fmaxf(sx, 0.0f), float(w - 1));
  const float y0f = floorf(sy);
  const float x0f = floorf(sx);
  const int y0 = min(max(int(y0f), 0), h - 1);
  const int x0 = min(max(int(x0f), 0), w - 1);
  const int y1 = min(y0 + 1, h - 1);
  const int x1 = min(x0 + 1, w - 1);
  const float wy = sy - float(y0);
  const float wx = sx - float(x0);
  const float v00 = plane[std::size_t(y0) * w + x0];
  const float v01 = plane[std::size_t(y0) * w + x1];
  const float v10 = plane[std::size_t(y1) * w + x0];
  const float v11 = plane[std::size_t(y1) * w + x1];
  const float top = fmaf(v01 - v00, wx, v00);
  const float bot = fmaf(v11 - v10, wx, v10);
  return fmaf(bot - top, wy, top);
}

__global__ void rgb_u8_to_chw_f32_pad_kernel(const std::uint8_t* __restrict__ src_rgb, float* __restrict__ dst_chw,
                                             int h_in, int w_in, int h_pad, int w_pad) {
  const std::size_t hw = std::size_t(h_pad) * w_pad;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= hw) return;
  const int y = int(idx / w_pad);
  const int x = int(idx - std::size_t(y) * w_pad);
  const int sy = min(y, h_in - 1);
  const int sx = min(x, w_in - 1);
  const std::size_t base = (std::size_t(sy) * w_in + sx) * 3u;
  constexpr float k_inv = 1.0f / 255.0f;
  dst_chw[idx] = float(src_rgb[base]) * k_inv;
  dst_chw[hw + idx] = float(src_rgb[base + 1]) * k_inv;
  dst_chw[2 * hw + idx] = float(src_rgb[base + 2]) * k_inv;
}

__global__ void chw_f32_crop_to_rgb_u8_kernel(const float* __restrict__ src_chw, std::uint8_t* __restrict__ dst_rgb,
                                              int h_pad, int w_pad, int h_out, int w_out) {
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t hw_pad = std::size_t(h_pad) * w_pad;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= hw_out) return;
  const int y = int(idx / w_out);
  const int x = int(idx - std::size_t(y) * w_out);
  const std::size_t sidx = std::size_t(y) * w_pad + x;
  const std::size_t base = idx * 3u;
  const float r = fminf(fmaxf(src_chw[sidx], 0.0f), 1.0f);
  const float g = fminf(fmaxf(src_chw[hw_pad + sidx], 0.0f), 1.0f);
  const float b = fminf(fmaxf(src_chw[2 * hw_pad + sidx], 0.0f), 1.0f);
  dst_rgb[base] = static_cast<std::uint8_t>(__float2int_rn(r * 255.0f));
  dst_rgb[base + 1] = static_cast<std::uint8_t>(__float2int_rn(g * 255.0f));
  dst_rgb[base + 2] = static_cast<std::uint8_t>(__float2int_rn(b * 255.0f));
}

__global__ void fill_constant_f32_kernel(float* __restrict__ dst, std::size_t count, float value) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) dst[idx] = value;
}

__global__ void __launch_bounds__(k_threads)
    mean_abs_diff_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, std::size_t count,
                             float* __restrict__ sum_out) {
  __shared__ float smem[k_threads / 32];
  const std::size_t tid = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * k_threads;
  float local = 0.0f;
  for (std::size_t i = tid; i < count; i += stride) local += fabsf(a[i] - b[i]);
  const float total = kernels::block_reduce_sum<k_threads>(local, smem);
  if (threadIdx.x == 0) atomicAdd(sum_out, total / float(count));
}

__global__ void bilinear_resize_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, int c, int h_in,
                                           int w_in, int h_out, int w_out, float scale_x, float scale_y,
                                           bool is_flow4) {
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t hw_in = std::size_t(h_in) * w_in;
  const std::size_t total = std::size_t(c) * hw_out;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx / hw_out);
  const std::size_t rem = idx - std::size_t(ch) * hw_out;
  const int oy = int(rem / w_out);
  const int ox = int(rem - std::size_t(oy) * w_out);
  const float sy = fmaf(float(oy) + 0.5f, float(h_in) / float(h_out), -0.5f);
  const float sx = fmaf(float(ox) + 0.5f, float(w_in) / float(w_out), -0.5f);
  float val = bilinear_sample_align_false(src + std::size_t(ch) * hw_in, h_in, w_in, sy, sx);
  if (is_flow4) val *= ((ch & 1) == 0) ? scale_x : scale_y;
  dst[idx] = val;
}

__global__ void pack_block_input_f16_kernel(const float* __restrict__ img0, const float* __restrict__ img1,
                                            const float* __restrict__ f0, const float* __restrict__ f1,
                                            const float* __restrict__ timestep, const float* __restrict__ mask,
                                            const float* __restrict__ feat, const float* __restrict__ flow,
                                            __half* __restrict__ dst, int total_c, int h_in, int w_in, int h_out,
                                            int w_out) {
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t hw_in = std::size_t(h_in) * w_in;
  const std::size_t total = std::size_t(total_c) * hw_out;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx / hw_out);
  const std::size_t rem = idx - std::size_t(ch) * hw_out;
  const int oy = int(rem / w_out);
  const int ox = int(rem - std::size_t(oy) * w_out);

  const float* src_plane = nullptr;
  float mul = 1.0f;
  if (ch < 3) src_plane = img0 + std::size_t(ch) * hw_in;
  else if (ch < 6) src_plane = img1 + std::size_t(ch - 3) * hw_in;
  else if (ch < 10) src_plane = f0 + std::size_t(ch - 6) * hw_in;
  else if (ch < 14) src_plane = f1 + std::size_t(ch - 10) * hw_in;
  else if (ch == 14) src_plane = timestep;
  else if (ch == 15) src_plane = mask;
  else if (ch < 24) src_plane = feat + std::size_t(ch - 16) * hw_in;
  else {
    const int fc = ch - 24;
    src_plane = flow + std::size_t(fc) * hw_in;
    mul = ((fc & 1) == 0) ? (float(w_out) / float(w_in)) : (float(h_out) / float(h_in));
  }

  float val;
  if (h_in == h_out && w_in == w_out) {
    val = src_plane[rem];
  } else {
    const float sy = fmaf(float(oy) + 0.5f, float(h_in) / float(h_out), -0.5f);
    const float sx = fmaf(float(ox) + 0.5f, float(w_in) / float(w_out), -0.5f);
    val = bilinear_sample_align_false(src_plane, h_in, w_in, sy, sx);
  }
  dst[idx] = __float2half_rn(val * mul);
}

__global__ void conv2d_3x3_f32_in_f16_w_kernel(const float* __restrict__ src, const __half* __restrict__ weight,
                                               const float* __restrict__ bias, float* __restrict__ dst, int c_in,
                                               int c_out, int h_in, int w_in, int h_out, int w_out, int stride,
                                               bool leaky) {
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t hw_in = std::size_t(h_in) * w_in;
  const std::size_t total = std::size_t(c_out) * hw_out;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int co = int(idx / hw_out);
  const std::size_t rem = idx - std::size_t(co) * hw_out;
  const int oy = int(rem / w_out);
  const int ox = int(rem - std::size_t(oy) * w_out);

  float acc = bias ? bias[co] : 0.0f;
  const __half* w_co = weight + std::size_t(co) * c_in * 9;
  for (int ci = 0; ci < c_in; ++ci) {
    const float* x_ci = src + std::size_t(ci) * hw_in;
    const __half* w_ci = w_co + std::size_t(ci) * 9;
    for (int ky = 0; ky < 3; ++ky) {
      const int iy = oy * stride + ky - 1;
      if (iy < 0 || iy >= h_in) continue;
      for (int kx = 0; kx < 3; ++kx) {
        const int ix = ox * stride + kx - 1;
        if (ix < 0 || ix >= w_in) continue;
        acc = fmaf(x_ci[std::size_t(iy) * w_in + ix], __half2float(w_ci[ky * 3 + kx]), acc);
      }
    }
  }
  dst[idx] = leaky ? leaky_f32(acc) : acc;
}

__global__ void conv_transpose2d_4x4_s2_p1_f32_in_f16_w_kernel(const float* __restrict__ src,
                                                               const __half* __restrict__ weight,
                                                               const float* __restrict__ bias,
                                                               float* __restrict__ dst, int c_in, int c_out, int h_in,
                                                               int w_in, int h_out, int w_out) {
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t hw_in = std::size_t(h_in) * w_in;
  const std::size_t total = std::size_t(c_out) * hw_out;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int co = int(idx / hw_out);
  const std::size_t rem = idx - std::size_t(co) * hw_out;
  const int oy = int(rem / w_out);
  const int ox = int(rem - std::size_t(oy) * w_out);
  const int iy0 = oy >> 1;
  const int ix0 = ox >> 1;
  const int dy = oy & 1;
  const int dx = ox & 1;

  float acc = bias ? bias[co] : 0.0f;
  for (int ci = 0; ci < c_in; ++ci) {
    const float* x_ci = src + std::size_t(ci) * hw_in;
    const __half* w_cico = weight + (std::size_t(ci) * c_out + co) * 16;
    for (int r = 0; r < 2; ++r) {
      const int sy = iy0 + r + dy - 1;
      if (sy < 0 || sy >= h_in) continue;
      const int ky = 3 - dy - 2 * r;
      for (int s = 0; s < 2; ++s) {
        const int sx = ix0 + s + dx - 1;
        if (sx < 0 || sx >= w_in) continue;
        const int kx = 3 - dx - 2 * s;
        acc = fmaf(x_ci[std::size_t(sy) * w_in + sx], __half2float(w_cico[ky * 4 + kx]), acc);
      }
    }
  }
  dst[idx] = acc;
}

__global__ void im2col_3x3_f16_kernel(const __half* __restrict__ src, __half* __restrict__ col, int c_in, int h_in,
                                      int w_in, int w_out, int y_start, int rows, int stride) {
  const std::size_t n = std::size_t(rows) * w_out;
  const std::size_t k = std::size_t(c_in) * 9;
  const std::size_t total = k * n;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int p = int(idx / n);
  const std::size_t pos = idx - std::size_t(p) * n;
  const int lr = int(pos / w_out);
  const int ox = int(pos - std::size_t(lr) * w_out);
  const int oy = y_start + lr;
  const int ci = p / 9;
  const int rem_k = p - ci * 9;
  const int ky = rem_k / 3;
  const int kx = rem_k - ky * 3;
  const int iy = oy * stride + ky - 1;
  const int ix = ox * stride + kx - 1;
  if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
    col[idx] = src[(std::size_t(ci) * h_in + iy) * w_in + ix];
  } else {
    col[idx] = __float2half_rn(0.0f);
  }
}

__global__ void im2col_2x2_parity_f16_kernel(const __half* __restrict__ src, __half* __restrict__ col, int c_in,
                                             int h_in, int w_in, int y_start, int rows, int dy, int dx) {
  const std::size_t n = std::size_t(rows) * w_in;
  const std::size_t k = std::size_t(c_in) * 4;
  const std::size_t total = k * n;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int p = int(idx / n);
  const std::size_t pos = idx - std::size_t(p) * n;
  const int lr = int(pos / w_in);
  const int ix0 = int(pos - std::size_t(lr) * w_in);
  const int iy0 = y_start + lr;
  const int ci = p >> 2;
  const int r = (p >> 1) & 1;
  const int s = p & 1;
  const int sy = iy0 + r + dy - 1;
  const int sx = ix0 + s + dx - 1;
  if (sy >= 0 && sy < h_in && sx >= 0 && sx < w_in) {
    col[idx] = src[(std::size_t(ci) * h_in + sy) * w_in + sx];
  } else {
    col[idx] = __float2half_rn(0.0f);
  }
}

__global__ void conv2d_3x3_direct_f16_kernel(const __half* __restrict__ src, const __half* __restrict__ weight,
                                             __half* __restrict__ dst, int c_in, int c_out, int h_in, int w_in,
                                             int w_out, int y_start, int rows, int stride) {
  const std::size_t n = std::size_t(rows) * w_out;
  const std::size_t total = std::size_t(c_out) * n;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int co = int(idx / n);
  const std::size_t pos = idx - std::size_t(co) * n;
  const int lr = int(pos / w_out);
  const int ox = int(pos - std::size_t(lr) * w_out);
  const int oy = y_start + lr;
  const __half* w_co = weight + std::size_t(co) * c_in * 9;
  const std::size_t hw_in = std::size_t(h_in) * w_in;
  float acc = 0.0f;
  for (int ci = 0; ci < c_in; ++ci) {
    const __half* x_ci = src + std::size_t(ci) * hw_in;
    const __half* w_ci = w_co + std::size_t(ci) * 9;
    for (int ky = 0; ky < 3; ++ky) {
      const int iy = oy * stride + ky - 1;
      if (iy < 0 || iy >= h_in) continue;
      for (int kx = 0; kx < 3; ++kx) {
        const int ix = ox * stride + kx - 1;
        if (ix < 0 || ix >= w_in) continue;
        acc = fmaf(__half2float(x_ci[std::size_t(iy) * w_in + ix]), __half2float(w_ci[ky * 3 + kx]), acc);
      }
    }
  }
  dst[idx] = __float2half_rn(acc);
}

__global__ void conv2d_2x2_parity_direct_f16_kernel(const __half* __restrict__ src, const __half* __restrict__ weight,
                                                    __half* __restrict__ dst, int c_in, int c_out, int h_in, int w_in,
                                                    int y_start, int rows, int dy, int dx) {
  const std::size_t n = std::size_t(rows) * w_in;
  const std::size_t total = std::size_t(c_out) * n;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int co = int(idx / n);
  const std::size_t pos = idx - std::size_t(co) * n;
  const int lr = int(pos / w_in);
  const int ix0 = int(pos - std::size_t(lr) * w_in);
  const int iy0 = y_start + lr;
  const __half* w_co = weight + std::size_t(co) * c_in * 4;
  const std::size_t hw_in = std::size_t(h_in) * w_in;
  float acc = 0.0f;
  for (int ci = 0; ci < c_in; ++ci) {
    const __half* x_ci = src + std::size_t(ci) * hw_in;
    const __half* w_ci = w_co + std::size_t(ci) * 4;
    for (int r = 0; r < 2; ++r) {
      const int sy = iy0 + r + dy - 1;
      if (sy < 0 || sy >= h_in) continue;
      for (int s = 0; s < 2; ++s) {
        const int sx = ix0 + s + dx - 1;
        if (sx < 0 || sx >= w_in) continue;
        acc = fmaf(__half2float(x_ci[std::size_t(sy) * w_in + sx]), __half2float(w_ci[r * 2 + s]), acc);
      }
    }
  }
  dst[idx] = __float2half_rn(acc);
}

__global__ void conv_epilogue_f16_kernel(const __half* __restrict__ gemm_out, const float* __restrict__ bias,
                                         const float* __restrict__ prelu_slope, __half* __restrict__ dst, int c_out,
                                         int h_out, int w_out, int y_start, int rows, ActKind act) {
  const std::size_t n = std::size_t(rows) * w_out;
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t total = std::size_t(c_out) * n;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int co = int(idx / n);
  const std::size_t pos = idx - std::size_t(co) * n;
  float v = __half2float(gemm_out[idx]) + (bias ? bias[co] : 0.0f);
  if (act == ActKind::leaky_relu) v = leaky_f32(v);
  else if (act == ActKind::prelu && v < 0.0f) v *= prelu_slope[co];
  dst[std::size_t(co) * hw_out + std::size_t(y_start) * w_out + pos] = __float2half_rn(v);
}

__global__ void resconv_epilogue_f16_kernel(const __half* __restrict__ gemm_out, const __half* __restrict__ skip,
                                            const float* __restrict__ bias, const float* __restrict__ beta,
                                            __half* __restrict__ dst, int c, int h, int w, int y_start, int rows) {
  const std::size_t n = std::size_t(rows) * w;
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(c) * n;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx / n);
  const std::size_t pos = idx - std::size_t(ch) * n;
  const std::size_t dst_idx = std::size_t(ch) * hw + std::size_t(y_start) * w + pos;
  const float b = beta ? beta[ch] : 1.0f;
  const float conv_val = __half2float(gemm_out[idx]) + (bias ? bias[ch] : 0.0f);
  const float res = fmaf(conv_val, b, __half2float(skip[dst_idx]));
  dst[dst_idx] = __float2half_rn(leaky_f32(res));
}

__global__ void deconv_pixel_shuffle2_to_f32_kernel(const __half* __restrict__ sub00,
                                                    const __half* __restrict__ sub01,
                                                    const __half* __restrict__ sub10,
                                                    const __half* __restrict__ sub11, const float* __restrict__ bias,
                                                    float* __restrict__ dst_f32, int c_out, int h_in, int w_in,
                                                    int y_start, int rows) {
  const int h_out = h_in * 4;
  const int w_out = w_in * 4;
  const std::size_t n_sub = std::size_t(rows) * w_in;
  const std::size_t total = std::size_t(c_out) * 4u * n_sub;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const std::size_t t = idx / n_sub;
  const std::size_t pos = idx - t * n_sub;
  const int p = int(t & 3u);
  const int ct = int(t >> 2);
  const int dy = p >> 1;
  const int dx = p & 1;
  const int lr = int(pos / w_in);
  const int ix = int(pos - std::size_t(lr) * w_in);
  const int iy = y_start + lr;

  const __half* src = (p == 0) ? sub00 : ((p == 1) ? sub01 : ((p == 2) ? sub10 : sub11));
  const float val = __half2float(src[std::size_t(ct) * n_sub + pos]) + (bias ? bias[ct] : 0.0f);

  const int oy = iy * 2 + dy;
  const int ox = ix * 2 + dx;
  const int c = ct >> 2;
  const int sy = (ct >> 1) & 1;
  const int sx = ct & 1;
  const std::size_t out_idx = (std::size_t(c) * h_out + (oy * 2 + sy)) * w_out + (ox * 2 + sx);
  dst_f32[out_idx] = val;
}

__global__ void backward_warp_f32_kernel(const float* __restrict__ src, const float* __restrict__ flow2,
                                         float* __restrict__ dst, int c, int h, int w) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(c) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx / hw);
  const std::size_t pos = idx - std::size_t(ch) * hw;
  const int y = int(pos / w);
  const int x = int(pos - std::size_t(y) * w);

  float sx = (w > 1) ? (float(x) + flow2[pos]) : 0.0f;
  float sy = (h > 1) ? (float(y) + flow2[hw + pos]) : 0.0f;
  sx = fminf(fmaxf(sx, 0.0f), float(w - 1));
  sy = fminf(fmaxf(sy, 0.0f), float(h - 1));
  const int x0 = min(max(int(floorf(sx)), 0), w - 1);
  const int y0 = min(max(int(floorf(sy)), 0), h - 1);
  const int x1 = min(x0 + 1, w - 1);
  const int y1 = min(y0 + 1, h - 1);
  const float wx = sx - float(x0);
  const float wy = sy - float(y0);
  const float* plane = src + std::size_t(ch) * hw;
  const float v00 = plane[std::size_t(y0) * w + x0];
  const float v01 = plane[std::size_t(y0) * w + x1];
  const float v10 = plane[std::size_t(y1) * w + x0];
  const float v11 = plane[std::size_t(y1) * w + x1];
  const float top = fmaf(v01 - v00, wx, v00);
  const float bot = fmaf(v11 - v10, wx, v10);
  dst[idx] = fmaf(bot - top, wy, top);
}

__global__ void scale_flow_inplace_f32_kernel(float* __restrict__ flow4, std::size_t hw, float sx, float sy) {
  const std::size_t total = hw * 4u;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx / hw);
  flow4[idx] *= ((ch & 1) == 0) ? sx : sy;
}

__global__ void add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ delta, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) dst[idx] += delta[idx];
}

__global__ void average_ensemble_f32_kernel(float* __restrict__ flow_fwd, const float* __restrict__ flow_rev,
                                            float* __restrict__ mask_fwd, const float* __restrict__ mask_rev,
                                            float* __restrict__ feat_fwd, const float* __restrict__ feat_rev,
                                            std::size_t hw) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= hw) return;
  flow_fwd[idx] = 0.5f * (flow_fwd[idx] + flow_rev[2 * hw + idx]);
  flow_fwd[hw + idx] = 0.5f * (flow_fwd[hw + idx] + flow_rev[3 * hw + idx]);
  flow_fwd[2 * hw + idx] = 0.5f * (flow_fwd[2 * hw + idx] + flow_rev[idx]);
  flow_fwd[3 * hw + idx] = 0.5f * (flow_fwd[3 * hw + idx] + flow_rev[hw + idx]);
  mask_fwd[idx] = 0.5f * (mask_fwd[idx] - mask_rev[idx]);
  for (int c = 0; c < 8; ++c) {
    const std::size_t o = std::size_t(c) * hw + idx;
    feat_fwd[o] = 0.5f * (feat_fwd[o] + feat_rev[o]);
  }
}

__global__ void swap_flow_neg_mask_f32_kernel(const float* __restrict__ flow_in, const float* __restrict__ mask_in,
                                              float* __restrict__ flow_out, float* __restrict__ mask_out,
                                              std::size_t hw) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= hw) return;
  flow_out[idx] = flow_in[2 * hw + idx];
  flow_out[hw + idx] = flow_in[3 * hw + idx];
  flow_out[2 * hw + idx] = flow_in[idx];
  flow_out[3 * hw + idx] = flow_in[hw + idx];
  mask_out[idx] = -mask_in[idx];
}

__global__ void blend_frames_f32_kernel(const float* __restrict__ w0, const float* __restrict__ w1,
                                        const float* __restrict__ mask, float* __restrict__ dst, std::size_t hw) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= hw) return;
  const float m = 1.0f / (1.0f + expf(-mask[idx]));
  const float im = 1.0f - m;
  dst[idx] = fmaf(w0[idx], m, w1[idx] * im);
  dst[hw + idx] = fmaf(w0[hw + idx], m, w1[hw + idx] * im);
  dst[2 * hw + idx] = fmaf(w0[2 * hw + idx], m, w1[2 * hw + idx] * im);
}

}

void rgb_u8_to_chw_f32_pad(const std::uint8_t* src_rgb, float* dst_chw, int h_in, int w_in, int h_pad, int w_pad,
                           cudaStream_t stream) {
  const std::size_t hw = std::size_t(h_pad) * w_pad;
  if (hw == 0) return;
  rgb_u8_to_chw_f32_pad_kernel<<<grid_for(hw), k_threads, 0, stream>>>(src_rgb, dst_chw, h_in, w_in, h_pad, w_pad);
  CUDA_CHECK(cudaGetLastError());
}

void chw_f32_crop_to_rgb_u8(const float* src_chw, std::uint8_t* dst_rgb, int h_pad, int w_pad, int h_out, int w_out,
                            cudaStream_t stream) {
  const std::size_t hw = std::size_t(h_out) * w_out;
  if (hw == 0) return;
  chw_f32_crop_to_rgb_u8_kernel<<<grid_for(hw), k_threads, 0, stream>>>(src_chw, dst_rgb, h_pad, w_pad, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void fill_constant_f32(float* dst, std::size_t count, float value, cudaStream_t stream) {
  if (count == 0) return;
  fill_constant_f32_kernel<<<grid_for(count), k_threads, 0, stream>>>(dst, count, value);
  CUDA_CHECK(cudaGetLastError());
}

void mean_abs_diff_f32(const float* a, const float* b, std::size_t count, float* accum_out, cudaStream_t stream) {
  if (count == 0) return;
  CUDA_CHECK(cudaMemsetAsync(accum_out, 0, sizeof(float), stream));
  const int blocks = static_cast<int>((count + k_threads * 4 - 1) / (k_threads * 4));
  const int capped = blocks < 256 ? blocks : 256;
  mean_abs_diff_f32_kernel<<<capped, k_threads, 0, stream>>>(a, b, count, accum_out);
  CUDA_CHECK(cudaGetLastError());
}

void bilinear_resize_f32(const float* src, float* dst, int c, int h_in, int w_in, int h_out, int w_out,
                         float scale_x, float scale_y, bool is_flow4, cudaStream_t stream) {
  const std::size_t total = std::size_t(c) * h_out * w_out;
  if (total == 0) return;
  bilinear_resize_f32_kernel<<<grid_for(total), k_threads, 0, stream>>>(src, dst, c, h_in, w_in, h_out, w_out,
                                                                        scale_x, scale_y, is_flow4);
  CUDA_CHECK(cudaGetLastError());
}

void pack_block_input_f16(const float* img0, const float* img1, const float* f0, const float* f1,
                          const float* timestep, const float* mask, const float* feat, const float* flow,
                          __half* dst_f16, int h_in, int w_in, int h_out, int w_out, cudaStream_t stream) {
  const int total_c = (flow != nullptr) ? 28 : 15;
  const std::size_t total = std::size_t(total_c) * h_out * w_out;
  if (total == 0) return;
  pack_block_input_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      img0, img1, f0, f1, timestep, mask, feat, flow, dst_f16, total_c, h_in, w_in, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void conv2d_3x3_f32_in_f16_w(const float* src, const __half* weight, const float* bias, float* dst,
                             int c_in, int c_out, int h_in, int w_in, int stride, bool leaky,
                             cudaStream_t stream) {
  const int h_out = (h_in + stride - 1) / stride;
  const int w_out = (w_in + stride - 1) / stride;
  const std::size_t total = std::size_t(c_out) * h_out * w_out;
  if (total == 0) return;
  conv2d_3x3_f32_in_f16_w_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      src, weight, bias, dst, c_in, c_out, h_in, w_in, h_out, w_out, stride, leaky);
  CUDA_CHECK(cudaGetLastError());
}

void conv_transpose2d_4x4_s2_p1_f32_in_f16_w(const float* src, const __half* weight, const float* bias, float* dst,
                                             int c_in, int c_out, int h_in, int w_in, cudaStream_t stream) {
  const int h_out = h_in * 2;
  const int w_out = w_in * 2;
  const std::size_t total = std::size_t(c_out) * h_out * w_out;
  if (total == 0) return;
  conv_transpose2d_4x4_s2_p1_f32_in_f16_w_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      src, weight, bias, dst, c_in, c_out, h_in, w_in, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void im2col_3x3_f16(const __half* src, __half* col, int c_in, int h_in, int w_in, int h_out, int w_out,
                    int y_start, int rows, int stride, cudaStream_t stream) {
  (void)h_out;
  const std::size_t total = std::size_t(c_in) * 9u * rows * w_out;
  if (total == 0) return;
  im2col_3x3_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      src, col, c_in, h_in, w_in, w_out, y_start, rows, stride);
  CUDA_CHECK(cudaGetLastError());
}

void im2col_2x2_parity_f16(const __half* src, __half* col, int c_in, int h_in, int w_in,
                           int y_start, int rows, int dy, int dx, cudaStream_t stream) {
  const std::size_t total = std::size_t(c_in) * 4u * rows * w_in;
  if (total == 0) return;
  im2col_2x2_parity_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      src, col, c_in, h_in, w_in, y_start, rows, dy, dx);
  CUDA_CHECK(cudaGetLastError());
}

void conv2d_3x3_direct_f16(const __half* src, const __half* weight, __half* dst, int c_in, int c_out,
                           int h_in, int w_in, int h_out, int w_out, int y_start, int rows, int stride,
                           cudaStream_t stream) {
  (void)h_out;
  const std::size_t total = std::size_t(c_out) * rows * w_out;
  if (total == 0) return;
  conv2d_3x3_direct_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      src, weight, dst, c_in, c_out, h_in, w_in, w_out, y_start, rows, stride);
  CUDA_CHECK(cudaGetLastError());
}

void conv2d_2x2_parity_direct_f16(const __half* src, const __half* weight, __half* dst, int c_in, int c_out,
                                  int h_in, int w_in, int y_start, int rows, int dy, int dx, cudaStream_t stream) {
  const std::size_t total = std::size_t(c_out) * rows * w_in;
  if (total == 0) return;
  conv2d_2x2_parity_direct_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      src, weight, dst, c_in, c_out, h_in, w_in, y_start, rows, dy, dx);
  CUDA_CHECK(cudaGetLastError());
}

void conv_epilogue_f16(const __half* gemm_out, const float* bias, const float* prelu_slope, __half* dst,
                       int c_out, int h_out, int w_out, int y_start, int rows, ActKind act, cudaStream_t stream) {
  const std::size_t total = std::size_t(c_out) * rows * w_out;
  if (total == 0) return;
  conv_epilogue_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      gemm_out, bias, prelu_slope, dst, c_out, h_out, w_out, y_start, rows, act);
  CUDA_CHECK(cudaGetLastError());
}

void resconv_epilogue_f16(const __half* gemm_out, const __half* skip, const float* bias, const float* beta,
                          __half* dst, int c, int h, int w, int y_start, int rows, cudaStream_t stream) {
  const std::size_t total = std::size_t(c) * rows * w;
  if (total == 0) return;
  resconv_epilogue_f16_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      gemm_out, skip, bias, beta, dst, c, h, w, y_start, rows);
  CUDA_CHECK(cudaGetLastError());
}

void deconv_pixel_shuffle2_to_f32(const __half* sub00, const __half* sub01, const __half* sub10,
                                  const __half* sub11, const float* bias, float* dst_f32, int c_out,
                                  int h_in, int w_in, int y_start, int rows, cudaStream_t stream) {
  const std::size_t total = std::size_t(c_out) * 4u * rows * w_in;
  if (total == 0) return;
  deconv_pixel_shuffle2_to_f32_kernel<<<grid_for(total), k_threads, 0, stream>>>(
      sub00, sub01, sub10, sub11, bias, dst_f32, c_out, h_in, w_in, y_start, rows);
  CUDA_CHECK(cudaGetLastError());
}

void backward_warp_f32(const float* src, const float* flow2, float* dst, int c, int h, int w, cudaStream_t stream) {
  const std::size_t total = std::size_t(c) * h * w;
  if (total == 0) return;
  backward_warp_f32_kernel<<<grid_for(total), k_threads, 0, stream>>>(src, flow2, dst, c, h, w);
  CUDA_CHECK(cudaGetLastError());
}

void scale_flow_inplace_f32(float* flow4, int h, int w, float sx, float sy, cudaStream_t stream) {
  const std::size_t hw = std::size_t(h) * w;
  if (hw == 0) return;
  scale_flow_inplace_f32_kernel<<<grid_for(hw * 4u), k_threads, 0, stream>>>(flow4, hw, sx, sy);
  CUDA_CHECK(cudaGetLastError());
}

void add_inplace_f32(float* dst, const float* delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  add_inplace_f32_kernel<<<grid_for(count), k_threads, 0, stream>>>(dst, delta, count);
  CUDA_CHECK(cudaGetLastError());
}

void average_ensemble_f32(float* flow_fwd, const float* flow_rev, float* mask_fwd, const float* mask_rev,
                          float* feat_fwd, const float* feat_rev, int h, int w, cudaStream_t stream) {
  const std::size_t hw = std::size_t(h) * w;
  if (hw == 0) return;
  average_ensemble_f32_kernel<<<grid_for(hw), k_threads, 0, stream>>>(
      flow_fwd, flow_rev, mask_fwd, mask_rev, feat_fwd, feat_rev, hw);
  CUDA_CHECK(cudaGetLastError());
}

void swap_flow_neg_mask_f32(const float* flow_in, const float* mask_in, float* flow_out, float* mask_out, int h, int w,
                            cudaStream_t stream) {
  const std::size_t hw = std::size_t(h) * w;
  if (hw == 0) return;
  swap_flow_neg_mask_f32_kernel<<<grid_for(hw), k_threads, 0, stream>>>(
      flow_in, mask_in, flow_out, mask_out, hw);
  CUDA_CHECK(cudaGetLastError());
}

void blend_frames_f32(const float* w0, const float* w1, const float* mask, float* dst, int h, int w,
                      cudaStream_t stream) {
  const std::size_t hw = std::size_t(h) * w;
  if (hw == 0) return;
  blend_frames_f32_kernel<<<grid_for(hw), k_threads, 0, stream>>>(w0, w1, mask, dst, hw);
  CUDA_CHECK(cudaGetLastError());
}

}
