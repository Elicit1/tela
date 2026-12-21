#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/rife/kernels/ops.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::rife;

void copy_h2d(Arena& dst, const void* src, std::size_t bytes, cudaStream_t s) {
  dst.resize(bytes);
  CUDA_CHECK(cudaMemcpyAsync(dst.at(0), src, bytes, cudaMemcpyHostToDevice, s));
}

template <class T>
std::vector<T> copy_d2h(const void* src, std::size_t count, cudaStream_t s) {
  std::vector<T> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return out;
}

void check_backward_warp_oracle(cudaStream_t s) {
  const int c = 3, h = 9, w = 11;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> fdist(-4.0f, 4.0f);

  std::vector<float> src(std::size_t(c) * h * w);
  std::vector<float> flow(std::size_t(2) * h * w);
  for (float& v : src) v = dist(rng);
  for (float& v : flow) v = fdist(rng);

  Arena d_src, d_flow, d_out;
  copy_h2d(d_src, src.data(), src.size() * sizeof(float), s);
  copy_h2d(d_flow, flow.data(), flow.size() * sizeof(float), s);
  d_out.resize(src.size() * sizeof(float));

  ops::backward_warp_f32(reinterpret_cast<const float*>(d_src.at(0)), reinterpret_cast<const float*>(d_flow.at(0)),
                         reinterpret_cast<float*>(d_out.at(0)), c, h, w, s);
  const auto got = copy_d2h<float>(d_out.at(0), src.size(), s);

  float max_err = 0.0f;
  for (int ch = 0; ch < c; ++ch) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t hw = std::size_t(h) * w;
        const std::size_t pos = std::size_t(y) * w + x;
        // PyTorch grid_sample(..., padding_mode='border', align_corners=True) in FP64.
        double gx = (-1.0 + 2.0 * double(x) / double(w - 1)) + double(flow[pos]) / (double(w - 1) / 2.0);
        double gy = (-1.0 + 2.0 * double(y) / double(h - 1)) + double(flow[hw + pos]) / (double(h - 1) / 2.0);
        double sx = std::clamp((gx + 1.0) * double(w - 1) / 2.0, 0.0, double(w - 1));
        double sy = std::clamp((gy + 1.0) * double(h - 1) / 2.0, 0.0, double(h - 1));
        const int x0 = std::clamp(int(std::floor(sx)), 0, w - 1);
        const int y0 = std::clamp(int(std::floor(sy)), 0, h - 1);
        const int x1 = std::min(x0 + 1, w - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const double wx = sx - double(x0);
        const double wy = sy - double(y0);
        const double v00 = src[std::size_t(ch) * hw + std::size_t(y0) * w + x0];
        const double v01 = src[std::size_t(ch) * hw + std::size_t(y0) * w + x1];
        const double v10 = src[std::size_t(ch) * hw + std::size_t(y1) * w + x0];
        const double v11 = src[std::size_t(ch) * hw + std::size_t(y1) * w + x1];
        const double ref = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy;
        max_err = std::max(max_err, std::fabs(got[std::size_t(ch) * hw + pos] - float(ref)));
      }
    }
  }
  require(max_err < 1e-5f, "backward_warp_f32 matches FP64 grid_sample oracle");
  std::printf("  backward_warp_f32 max_err=%.2e\n", max_err);
}

void check_conv_transpose_and_pixel_shuffle_oracle(cudaStream_t s) {
  const int c_in = 6, c_out = 8, h_in = 4, w_in = 5;
  const int h_t = h_in * 2, w_t = w_in * 2;
  const int c_ps = c_out / 4, h_ps = h_t * 2, w_ps = w_t * 2;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> x(std::size_t(c_in) * h_in * w_in);
  std::vector<__half> x_h(x.size());
  std::vector<float> w_orig(std::size_t(c_in) * c_out * 16);
  std::vector<float> bias(c_out);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = dist(rng);
    x_h[i] = __float2half_rn(x[i]);
    x[i] = __half2float(x_h[i]);
  }
  for (float& v : w_orig) v = __half2float(__float2half_rn(dist(rng)));
  for (float& v : bias) v = dist(rng);

  std::vector<std::vector<__half>> sub_w(4, std::vector<__half>(std::size_t(c_out) * c_in * 4));
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      auto& dst = sub_w[std::size_t(dy * 2 + dx)];
      for (int co = 0; co < c_out; ++co) {
        for (int ci = 0; ci < c_in; ++ci) {
          for (int r = 0; r < 2; ++r) {
            const int ky = 3 - dy - 2 * r;
            for (int ss = 0; ss < 2; ++ss) {
              const int kx = 3 - dx - 2 * ss;
              dst[std::size_t(co) * (c_in * 4) + ((ci * 2 + r) * 2 + ss)] =
                  __float2half_rn(w_orig[((std::size_t(ci) * c_out + co) * 4 + ky) * 4 + kx]);
            }
          }
        }
      }
    }
  }

  Arena d_x, d_bias, d_out, d_sw[4], d_sub[4];
  copy_h2d(d_x, x_h.data(), x_h.size() * sizeof(__half), s);
  copy_h2d(d_bias, bias.data(), bias.size() * sizeof(float), s);
  d_out.resize(std::size_t(c_ps) * h_ps * w_ps * sizeof(float));
  for (int p = 0; p < 4; ++p) {
    copy_h2d(d_sw[p], sub_w[std::size_t(p)].data(), sub_w[std::size_t(p)].size() * sizeof(__half), s);
    d_sub[p].resize(std::size_t(c_out) * h_in * w_in * sizeof(__half));
    ops::conv2d_2x2_parity_direct_f16(reinterpret_cast<const __half*>(d_x.at(0)),
                                      reinterpret_cast<const __half*>(d_sw[p].at(0)),
                                      reinterpret_cast<__half*>(d_sub[p].at(0)), c_in, c_out, h_in, w_in, 0, h_in,
                                      p >> 1, p & 1, s);
  }
  ops::deconv_pixel_shuffle2_to_f32(
      reinterpret_cast<const __half*>(d_sub[0].at(0)), reinterpret_cast<const __half*>(d_sub[1].at(0)),
      reinterpret_cast<const __half*>(d_sub[2].at(0)), reinterpret_cast<const __half*>(d_sub[3].at(0)),
      reinterpret_cast<const float*>(d_bias.at(0)), reinterpret_cast<float*>(d_out.at(0)), c_out, h_in, w_in, 0, h_in,
      s);
  const auto got = copy_d2h<float>(d_out.at(0), std::size_t(c_ps) * h_ps * w_ps, s);

  // Naive FP64 ConvTranspose2d(k=4, s=2, p=1) + PixelShuffle(2) oracle.
  std::vector<double> ct(std::size_t(c_out) * h_t * w_t, 0.0);
  for (int co = 0; co < c_out; ++co)
    for (int y = 0; y < h_t; ++y)
      for (int xx = 0; xx < w_t; ++xx) ct[(std::size_t(co) * h_t + y) * w_t + xx] = bias[co];
  for (int ci = 0; ci < c_in; ++ci) {
    for (int sy = 0; sy < h_in; ++sy) {
      for (int sx = 0; sx < w_in; ++sx) {
        const double xv = x[(std::size_t(ci) * h_in + sy) * w_in + sx];
        for (int co = 0; co < c_out; ++co) {
          for (int ky = 0; ky < 4; ++ky) {
            const int oy = sy * 2 + ky - 1;
            if (oy < 0 || oy >= h_t) continue;
            for (int kx = 0; kx < 4; ++kx) {
              const int ox = sx * 2 + kx - 1;
              if (ox < 0 || ox >= w_t) continue;
              ct[(std::size_t(co) * h_t + oy) * w_t + ox] +=
                  xv * w_orig[((std::size_t(ci) * c_out + co) * 4 + ky) * 4 + kx];
            }
          }
        }
      }
    }
  }
  float max_err = 0.0f;
  for (int c = 0; c < c_ps; ++c) {
    for (int oy = 0; oy < h_t; ++oy) {
      for (int ox = 0; ox < w_t; ++ox) {
        for (int sy = 0; sy < 2; ++sy) {
          for (int sx = 0; sx < 2; ++sx) {
            const int ct_ch = c * 4 + sy * 2 + sx;
            const double ref = ct[(std::size_t(ct_ch) * h_t + oy) * w_t + ox];
            const float g = got[(std::size_t(c) * h_ps + (oy * 2 + sy)) * w_ps + (ox * 2 + sx)];
            max_err = std::max(max_err, std::fabs(g - float(ref)));
          }
        }
      }
    }
  }
  require(max_err < 5e-3f, "deconv_pixel_shuffle2 matches FP64 ConvTranspose2d+PixelShuffle oracle");
  std::printf("  deconv_ps2 max_err=%.2e\n", max_err);
}

void check_blend_ensemble_and_mad(cudaStream_t s) {
  const int h = 4, w = 5;
  const std::size_t hw = std::size_t(h) * w;
  std::vector<float> w0(3 * hw, 0.2f), w1(3 * hw, 0.8f), mask(hw, 0.0f), out(3 * hw, 0.0f);
  Arena d_w0, d_w1, d_m, d_o, d_mad;
  copy_h2d(d_w0, w0.data(), w0.size() * sizeof(float), s);
  copy_h2d(d_w1, w1.data(), w1.size() * sizeof(float), s);
  copy_h2d(d_m, mask.data(), mask.size() * sizeof(float), s);
  d_o.resize(out.size() * sizeof(float));
  d_mad.resize(sizeof(float));

  ops::blend_frames_f32(reinterpret_cast<const float*>(d_w0.at(0)), reinterpret_cast<const float*>(d_w1.at(0)),
                        reinterpret_cast<const float*>(d_m.at(0)), reinterpret_cast<float*>(d_o.at(0)), h, w, s);
  const auto blended = copy_d2h<float>(d_o.at(0), out.size(), s);
  for (float v : blended) require(std::fabs(v - 0.5f) < 1e-5f, "sigmoid(0) blends 0.2/0.8 to 0.5");

  ops::mean_abs_diff_f32(reinterpret_cast<const float*>(d_w0.at(0)), reinterpret_cast<const float*>(d_w1.at(0)),
                         w0.size(), reinterpret_cast<float*>(d_mad.at(0)), s);
  const auto mad = copy_d2h<float>(d_mad.at(0), 1, s);
  require(std::fabs(mad[0] - 0.6f) < 1e-5f, "mean_abs_diff_f32 matches |0.2 - 0.8| = 0.6");
  std::printf("  blend+mad ok (mad=%.4f)\n", mad[0]);
}

void check_rgb_pad_crop_roundtrip(cudaStream_t s) {
  const int h = 13, w = 17, hp = 64, wp = 64;
  std::vector<std::uint8_t> rgb(std::size_t(h) * w * 3);
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 29 + 7) & 255);
  Arena d_in, d_chw, d_out;
  copy_h2d(d_in, rgb.data(), rgb.size(), s);
  d_chw.resize(std::size_t(3) * hp * wp * sizeof(float));
  d_out.resize(rgb.size());
  ops::rgb_u8_to_chw_f32_pad(reinterpret_cast<const std::uint8_t*>(d_in.at(0)), reinterpret_cast<float*>(d_chw.at(0)),
                             h, w, hp, wp, s);
  ops::chw_f32_crop_to_rgb_u8(reinterpret_cast<const float*>(d_chw.at(0)), reinterpret_cast<std::uint8_t*>(d_out.at(0)),
                              hp, wp, h, w, s);
  const auto got = copy_d2h<std::uint8_t>(d_out.at(0), rgb.size(), s);
  require(got == rgb, "rgb_u8 pad/crop roundtrip is bit-exact");
  std::printf("  rgb_pad_crop bit-exact\n");
}

}

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
  gpu::Stream st = gpu::Stream::create(true);
  check_backward_warp_oracle(st.get());
  check_conv_transpose_and_pixel_shuffle_oracle(st.get());
  check_blend_ensemble_and_mad(st.get());
  check_rgb_pad_crop_roundtrip(st.get());
  std::printf("rife_ops: PASS\n");
  return 0;
}
