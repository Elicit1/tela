#include "models/rife/ifnet.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "kernels/linear/blas.h"
#include "models/rife/kernels/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::rife {
namespace {

constexpr std::size_t k_im2col_cap_bytes = static_cast<std::size_t>(64) << 20;
constexpr std::size_t k_gemm_ws_bytes = static_cast<std::size_t>(4) << 20;

std::size_t tensor_elem_count(const TensorView& tv) {
  std::size_t n = 1;
  for (std::int64_t d : tv.shape) n *= static_cast<std::size_t>(d);
  return n;
}

void copy_as_f16(const Safetensors& st, std::string_view name, __half* dst, std::size_t count) {
  const TensorView& tv = st.at(name);
  if (tensor_elem_count(tv) != count) {
    throw std::runtime_error("rife: tensor shape mismatch for " + std::string(name));
  }
  if (tv.dtype == Dtype::f16) {
    std::memcpy(dst, tv.data, count * sizeof(__half));
    return;
  }
  std::vector<__half> tmp(count);
  read_into(st, name, tmp.data(), count);
  std::memcpy(dst, tmp.data(), count * sizeof(__half));
}

void copy_as_f32(const Safetensors& st, std::string_view name, float* dst, std::size_t count) {
  const TensorView& tv = st.at(name);
  if (tensor_elem_count(tv) != count) {
    throw std::runtime_error("rife: tensor shape mismatch for " + std::string(name));
  }
  if (tv.dtype == Dtype::f32) {
    std::memcpy(dst, tv.data, count * sizeof(float));
    return;
  }
  std::vector<float> tmp(count);
  read_into(st, name, tmp.data(), count);
  std::memcpy(dst, tmp.data(), count * sizeof(float));
}

void repack_lastconv_sub_weights(const __half* orig, int c_in, int c_out, __half* dst_sub[4]) {
  // Upstream PyTorch ConvTranspose2d(c_in, c_out, k=4, s=2, p=1) layout: [c_in, c_out, 4, 4].
  // Split into 4 parity 2x2 matrices [c_out, c_in * 4] with ky = 3 - dy - 2*r, kx = 3 - dx - 2*s.
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      __half* out = dst_sub[dy * 2 + dx];
      for (int co = 0; co < c_out; ++co) {
        for (int ci = 0; ci < c_in; ++ci) {
          const __half* src = orig + (std::size_t(ci) * c_out + co) * 16u;
          for (int r = 0; r < 2; ++r) {
            const int ky = 3 - dy - 2 * r;
            for (int s = 0; s < 2; ++s) {
              const int kx = 3 - dx - 2 * s;
              out[std::size_t(co) * (c_in * 4) + ((ci * 2 + r) * 2 + s)] = src[ky * 4 + kx];
            }
          }
        }
      }
    }
  }
}

std::pair<int, int> stage_size(int h_pad, int w_pad, int blk_scale, float user_scale) {
  const double eff = double(blk_scale) / double(user_scale);
  auto round4 = [](double v) {
    int n = static_cast<int>(std::llround(v));
    if (n < 4) n = 4;
    return (n + 3) & ~3;
  };
  const int hs = (std::fabs(eff - 1.0) < 1e-4) ? h_pad : round4(double(h_pad) / eff);
  const int ws = (std::fabs(eff - 1.0) < 1e-4) ? w_pad : round4(double(w_pad) / eff);
  return {std::min(hs, h_pad), std::min(ws, w_pad)};
}

}

IfNet::~IfNet() noexcept { release_vram(); }

void IfNet::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  free_scratch();
  weights_arena_.release();
  head_ = {};
  blocks_.clear();
  cfg_ = {};
  loaded_ = false;
}

void IfNet::free_scratch() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  scratch_arena_.release();
  u8_in_ = u8_out_ = nullptr;
  mad_dev_ = nullptr;
  img_[0] = img_[1] = nullptr;
  f_[0] = f_[1] = nullptr;
  head_tmp_ = nullptr;
  t_fwd_ = t_rev_ = nullptr;
  flow_ = mask_ = feat_ = nullptr;
  warped_img0_ = warped_img1_ = wf0_ = wf1_ = nullptr;
  out_f32_ = tmp_fwd_ = tmp_rev_ = tmp_s_ = nullptr;
  flow_swap_ = mask_neg_ = nullptr;
  blk_in_f16_ = act_a_ = act_b_ = col_buf_ = gemm_buf_ = nullptr;
  for (auto& p : sub_buf_) p = nullptr;
  gemm_ws_ = nullptr;
  h_in_ = w_in_ = h_pad_ = w_pad_ = 0;
  col_cap_elems_ = gemm_cap_elems_ = sub_cap_elems_ = 0;
}

void IfNet::load(const Safetensors& st, const Config& cfg, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  release_vram();
  cfg_ = cfg;

  auto layout = [&](Bump& b, bool assign) {
    auto alloc_h = [&](std::size_t n) { return b.alloc<__half>(n, 256); };
    auto alloc_f = [&](std::size_t n) { return b.alloc<float>(n, 256); };
    static constexpr std::size_t k_head_w_counts[4] = {16 * 3 * 9, 16 * 16 * 9, 16 * 16 * 9, 16 * 4 * 16};
    static constexpr std::size_t k_head_b_counts[4] = {16, 16, 16, 4};
    for (int i = 0; i < 4; ++i) {
      __half* wp = alloc_h(k_head_w_counts[i]);
      float* bp = alloc_f(k_head_b_counts[i]);
      if (assign) {
        head_.cnn_w[i] = wp;
        head_.cnn_b[i] = bp;
      }
    }
    if (assign) blocks_.assign(std::size_t(cfg_.num_blocks), BlockWeights{});
    for (int bi = 0; bi < cfg_.num_blocks; ++bi) {
      const BlockConfig& bc = cfg_.blocks[std::size_t(bi)];
      const int mid = bc.channels / 2;
      __half* c0w = alloc_h(std::size_t(mid) * bc.in_planes * 9u);
      float* c0b = alloc_f(std::size_t(mid));
      float* c0p = cfg_.has_prelu ? alloc_f(std::size_t(mid)) : nullptr;
      __half* c1w = alloc_h(std::size_t(bc.channels) * mid * 9u);
      float* c1b = alloc_f(std::size_t(bc.channels));
      float* c1p = cfg_.has_prelu ? alloc_f(std::size_t(bc.channels)) : nullptr;
      if (assign) {
        BlockWeights& bw = blocks_[std::size_t(bi)];
        bw.conv0_w[0] = c0w;
        bw.conv0_b[0] = c0b;
        bw.conv0_prelu[0] = c0p;
        bw.conv0_w[1] = c1w;
        bw.conv0_b[1] = c1b;
        bw.conv0_prelu[1] = c1p;
        bw.res.resize(std::size_t(bc.resconv_count));
      }
      for (int r = 0; r < bc.resconv_count; ++r) {
        __half* rw = alloc_h(std::size_t(bc.channels) * bc.channels * 9u);
        float* rb = alloc_f(std::size_t(bc.channels));
        float* rbeta = cfg_.has_beta ? alloc_f(std::size_t(bc.channels)) : nullptr;
        if (assign) blocks_[std::size_t(bi)].res[std::size_t(r)] = {rw, rb, rbeta};
      }
      for (int p = 0; p < 4; ++p) {
        __half* sw = alloc_h(std::size_t(k_lastconv_out_channels) * bc.channels * 4u);
        if (assign) blocks_[std::size_t(bi)].last_sub_w[p] = sw;
      }
      float* lb = alloc_f(k_lastconv_out_channels);
      if (assign) blocks_[std::size_t(bi)].last_b = lb;
    }
  };

  Bump measure = Bump::measure();
  layout(measure, false);
  const std::size_t total_bytes = measure.bytes(256);

  std::vector<std::byte> host_blob(total_bytes, std::byte{0});
  Bump host_bump = Bump::over(host_blob.data(), total_bytes);
  std::vector<__half> raw_last_w;

  auto fill_head = [&] {
    static constexpr std::size_t k_hw[4] = {16 * 3 * 9, 16 * 16 * 9, 16 * 16 * 9, 16 * 4 * 16};
    static constexpr std::size_t k_hb[4] = {16, 16, 16, 4};
    for (int i = 0; i < 4; ++i) {
      __half* wp = host_bump.alloc<__half>(k_hw[i], 256);
      float* bp = host_bump.alloc<float>(k_hb[i], 256);
      copy_as_f16(st, "encode.cnn" + std::to_string(i) + ".weight", wp, k_hw[i]);
      copy_as_f32(st, "encode.cnn" + std::to_string(i) + ".bias", bp, k_hb[i]);
    }
  };
  fill_head();

  for (int bi = 0; bi < cfg_.num_blocks; ++bi) {
    const std::string pfx = "block" + std::to_string(bi) + ".";
    const BlockConfig& bc = cfg_.blocks[std::size_t(bi)];
    const int mid = bc.channels / 2;
    const std::size_t c0n = std::size_t(mid) * bc.in_planes * 9u;
    const std::size_t c1n = std::size_t(bc.channels) * mid * 9u;

    __half* c0w = host_bump.alloc<__half>(c0n, 256);
    float* c0b = host_bump.alloc<float>(std::size_t(mid), 256);
    copy_as_f16(st, pfx + "conv0.0.0.weight", c0w, c0n);
    copy_as_f32(st, pfx + "conv0.0.0.bias", c0b, std::size_t(mid));
    if (cfg_.has_prelu) {
      float* c0p = host_bump.alloc<float>(std::size_t(mid), 256);
      copy_as_f32(st, pfx + "conv0.0.1.weight", c0p, std::size_t(mid));
    }

    __half* c1w = host_bump.alloc<__half>(c1n, 256);
    float* c1b = host_bump.alloc<float>(std::size_t(bc.channels), 256);
    copy_as_f16(st, pfx + "conv0.1.0.weight", c1w, c1n);
    copy_as_f32(st, pfx + "conv0.1.0.bias", c1b, std::size_t(bc.channels));
    if (cfg_.has_prelu) {
      float* c1p = host_bump.alloc<float>(std::size_t(bc.channels), 256);
      copy_as_f32(st, pfx + "conv0.1.1.weight", c1p, std::size_t(bc.channels));
    }

    for (int r = 0; r < bc.resconv_count; ++r) {
      const std::string rpfx = pfx + "convblock." + std::to_string(r) + ".";
      const std::size_t rn = std::size_t(bc.channels) * bc.channels * 9u;
      __half* rw = host_bump.alloc<__half>(rn, 256);
      float* rb = host_bump.alloc<float>(std::size_t(bc.channels), 256);
      copy_as_f16(st, rpfx + "conv.weight", rw, rn);
      copy_as_f32(st, rpfx + "conv.bias", rb, std::size_t(bc.channels));
      if (cfg_.has_beta) {
        float* rbeta = host_bump.alloc<float>(std::size_t(bc.channels), 256);
        copy_as_f32(st, rpfx + "beta", rbeta, std::size_t(bc.channels));
      }
    }

    const std::size_t sub_n = std::size_t(k_lastconv_out_channels) * bc.channels * 4u;
    __half* dst_sub[4]{};
    for (int p = 0; p < 4; ++p) dst_sub[p] = host_bump.alloc<__half>(sub_n, 256);
    raw_last_w.resize(sub_n * 4u);
    copy_as_f16(st, pfx + "lastconv.0.weight", raw_last_w.data(), raw_last_w.size());
    repack_lastconv_sub_weights(raw_last_w.data(), bc.channels, k_lastconv_out_channels, dst_sub);

    float* lb = host_bump.alloc<float>(k_lastconv_out_channels, 256);
    copy_as_f32(st, pfx + "lastconv.0.bias", lb, k_lastconv_out_channels);
  }

  weights_arena_.resize(total_bytes);
  Bump dev_bump = Bump::over(weights_arena_.at(0), total_bytes);
  layout(dev_bump, true);
  CUDA_CHECK(cudaMemcpyAsync(weights_arena_.at(0), host_blob.data(), total_bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  slot_idx_[0] = 0;
  slot_idx_[1] = 1;
  loaded_ = true;
}

void IfNet::prepare(int h_in, int w_in, float scale, bool ensemble) {
  if (!loaded_) throw std::runtime_error("rife: IfNet is not loaded");
  gpu::DeviceGuard dg(device_);
  const int mult = pad_multiple_for_scale(scale);
  const int h_pad = padded_dim(h_in, std::max(mult, cfg_.pad_multiple));
  const int w_pad = padded_dim(w_in, std::max(mult, cfg_.pad_multiple));
  if (scratch_arena_.capacity() > 0 && h_in == h_in_ && w_in == w_in_ && h_pad == h_pad_ && w_pad == w_pad_ &&
      std::fabs(scale - prep_scale_) < 1e-6f && ensemble == prep_ensemble_) {
    return;
  }

  h_in_ = h_in;
  w_in_ = w_in;
  h_pad_ = h_pad;
  w_pad_ = w_pad;
  prep_scale_ = scale;
  prep_ensemble_ = ensemble;

  const std::size_t hw_in = std::size_t(h_in) * w_in;
  const std::size_t hw = std::size_t(h_pad) * w_pad;
  const std::size_t half_hw = std::size_t(h_pad / 2) * (w_pad / 2);

  std::size_t max_blk_in = 0;
  std::size_t max_act = 0;
  std::size_t max_tmp_s = 0;
  std::size_t max_col_k = 0;
  std::size_t max_gemm_c = 0;
  for (int bi = 0; bi < cfg_.num_blocks; ++bi) {
    const BlockConfig& bc = cfg_.blocks[std::size_t(bi)];
    const auto [hs, ws] = stage_size(h_pad, w_pad, bc.scale, scale);
    const std::size_t hws = std::size_t(hs) * ws;
    const std::size_t hwq = std::size_t(hs / 4) * (ws / 4);
    max_blk_in = std::max(max_blk_in, std::size_t(bc.in_planes) * hws);
    max_act = std::max(max_act, std::size_t(bc.channels / 2) * (std::size_t(hs / 2) * (ws / 2)));
    max_act = std::max(max_act, std::size_t(bc.channels) * hwq);
    max_tmp_s = std::max(max_tmp_s, std::size_t(k_tmp_channels) * hws);
    max_col_k = std::max(max_col_k, std::size_t(bc.channels) * 9u);
    max_col_k = std::max(max_col_k, std::size_t(bc.in_planes) * 9u);
    max_gemm_c = std::max(max_gemm_c, std::size_t(bc.channels));
    max_gemm_c = std::max(max_gemm_c, std::size_t(k_lastconv_out_channels));
  }

  col_cap_elems_ = std::max<std::size_t>(k_im2col_cap_bytes / sizeof(__half), max_col_k * std::size_t(w_pad));
  gemm_cap_elems_ = std::max<std::size_t>(max_gemm_c * std::size_t(std::max(1, h_pad / 4)) * std::size_t(w_pad),
                                          max_gemm_c * std::size_t(w_pad));
  const std::size_t gemm_cap_limit = static_cast<std::size_t>(64) << 20;
  gemm_cap_elems_ = std::min(gemm_cap_elems_, gemm_cap_limit / sizeof(__half));
  gemm_cap_elems_ = std::max(gemm_cap_elems_, max_gemm_c * std::size_t(w_pad));
  const std::size_t sub_elems = std::size_t(k_lastconv_out_channels) * std::size_t(w_pad / 4) *
                                std::size_t(std::max(1, h_pad / 4));
  sub_cap_elems_ = std::min<std::size_t>(sub_elems, static_cast<std::size_t>(16) << 20);
  sub_cap_elems_ = std::max(sub_cap_elems_, std::size_t(k_lastconv_out_channels) * std::size_t(std::max(1, w_pad / 4)));
  const std::size_t sub_cap = sub_cap_elems_;

  auto place = [&](Bump& b, bool assign) {
    auto alloc_u8 = [&](std::size_t n) { return b.alloc<std::uint8_t>(n, 256); };
    auto alloc_f = [&](std::size_t n) { return b.alloc<float>(n, 256); };
    auto alloc_h = [&](std::size_t n) { return b.alloc<__half>(n, 256); };

    auto* u8i = alloc_u8(hw_in * 3u);
    auto* u8o = alloc_u8(hw_in * 3u);
    auto* madd = alloc_f(1);
    auto* i0 = alloc_f(hw * 3u);
    auto* i1 = alloc_f(hw * 3u);
    auto* ff0 = alloc_f(hw * 4u);
    auto* ff1 = alloc_f(hw * 4u);
    auto* htmp = alloc_f(std::max(std::size_t(k_head_mid_channels) * half_hw, std::size_t(k_head_out_channels) * hw));
    auto* tf = alloc_f(hw);
    auto* tr = ensemble ? alloc_f(hw) : nullptr;
    auto* fl = alloc_f(hw * 4u);
    auto* mk = alloc_f(hw);
    auto* ft = alloc_f(hw * 8u);
    auto* wi0 = alloc_f(hw * 3u);
    auto* wi1 = alloc_f(hw * 3u);
    auto* wff0 = alloc_f(hw * 4u);
    auto* wff1 = alloc_f(hw * 4u);
    auto* of = alloc_f(hw * 3u);
    auto* tmpf = alloc_f(hw * std::size_t(k_tmp_channels));
    auto* tmpr = ensemble ? alloc_f(hw * std::size_t(k_tmp_channels)) : nullptr;
    auto* tmps = alloc_f(max_tmp_s);
    auto* fsw = ensemble ? alloc_f(hw * 4u) : nullptr;
    auto* mng = ensemble ? alloc_f(hw) : nullptr;
    auto* bin = alloc_h(max_blk_in);
    auto* aa = alloc_h(max_act);
    auto* ab = alloc_h(max_act);
    auto* col = alloc_h(col_cap_elems_);
    auto* gb = alloc_h(gemm_cap_elems_);
    __half* sb[4]{};
    for (int p = 0; p < 4; ++p) sb[p] = alloc_h(sub_cap);
    std::byte* gws = b.alloc<std::byte>(k_gemm_ws_bytes, 256);

    if (assign) {
      u8_in_ = u8i;
      u8_out_ = u8o;
      mad_dev_ = madd;
      img_[0] = i0;
      img_[1] = i1;
      f_[0] = ff0;
      f_[1] = ff1;
      head_tmp_ = htmp;
      t_fwd_ = tf;
      t_rev_ = tr;
      flow_ = fl;
      mask_ = mk;
      feat_ = ft;
      warped_img0_ = wi0;
      warped_img1_ = wi1;
      wf0_ = wff0;
      wf1_ = wff1;
      out_f32_ = of;
      tmp_fwd_ = tmpf;
      tmp_rev_ = tmpr;
      tmp_s_ = tmps;
      flow_swap_ = fsw;
      mask_neg_ = mng;
      blk_in_f16_ = bin;
      act_a_ = aa;
      act_b_ = ab;
      col_buf_ = col;
      gemm_buf_ = gb;
      for (int p = 0; p < 4; ++p) sub_buf_[p] = sb[p];
      gemm_ws_ = gws;
    }
  };

  Bump measure = Bump::measure();
  place(measure, false);
  scratch_arena_.resize(measure.bytes(256));
  Bump dev_bump = Bump::over(scratch_arena_.at(0), scratch_arena_.capacity());
  place(dev_bump, true);
}

void IfNet::upload_and_encode(int slot, const std::uint8_t* rgb_host, cudaStream_t stream) {
  if (!loaded_ || scratch_arena_.capacity() == 0) throw std::runtime_error("rife: IfNet is not prepared");
  const int phys = slot_idx_[slot & 1];
  const std::size_t nbytes = std::size_t(h_in_) * w_in_ * 3u;
  CUDA_CHECK(cudaMemcpyAsync(u8_in_, rgb_host, nbytes, cudaMemcpyHostToDevice, stream));
  ops::rgb_u8_to_chw_f32_pad(u8_in_, img_[phys], h_in_, w_in_, h_pad_, w_pad_, stream);

  const int hh = h_pad_ / 2;
  const int ww = w_pad_ / 2;
  ops::conv2d_3x3_f32_in_f16_w(img_[phys], head_.cnn_w[0], head_.cnn_b[0], head_tmp_, 3, k_head_mid_channels,
                               h_pad_, w_pad_, 2, true, stream);
  ops::conv2d_3x3_f32_in_f16_w(head_tmp_, head_.cnn_w[1], head_.cnn_b[1], f_[phys], k_head_mid_channels,
                               k_head_mid_channels, hh, ww, 1, true, stream);
  ops::conv2d_3x3_f32_in_f16_w(f_[phys], head_.cnn_w[2], head_.cnn_b[2], head_tmp_, k_head_mid_channels,
                               k_head_mid_channels, hh, ww, 1, true, stream);
  ops::conv_transpose2d_4x4_s2_p1_f32_in_f16_w(head_tmp_, head_.cnn_w[3], head_.cnn_b[3], f_[phys],
                                               k_head_mid_channels, k_head_out_channels, hh, ww, stream);
}

float IfNet::compute_pair_mad(cudaStream_t stream) {
  const std::size_t count = std::size_t(h_pad_) * w_pad_ * 3u;
  ops::mean_abs_diff_f32(img_[slot_idx_[0]], img_[slot_idx_[1]], count, mad_dev_, stream);
  float mad = 0.0f;
  CUDA_CHECK(cudaMemcpyAsync(&mad, mad_dev_, sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return mad;
}

void IfNet::swap_slots() noexcept { std::swap(slot_idx_[0], slot_idx_[1]); }

void IfNet::run_conv3x3_f16(const __half* src, const __half* w, const float* b, const float* prelu_or_beta,
                            const __half* skip, __half* dst, int c_in, int c_out, int h_in, int w_in, int stride,
                            bool is_resconv, cudaStream_t stream) {
  const int h_out = (h_in + stride - 1) / stride;
  const int w_out = (w_in + stride - 1) / stride;
  const std::size_t k = std::size_t(c_in) * 9u;
  const std::size_t max_rows_col = std::max<std::size_t>(1, col_cap_elems_ / (k * std::size_t(w_out)));
  const std::size_t max_rows_gemm =
      std::max<std::size_t>(1, gemm_cap_elems_ / (std::size_t(c_out) * std::size_t(w_out)));
  const int row_chunk = static_cast<int>(std::min({std::size_t(h_out), max_rows_col, max_rows_gemm}));

  for (int y0 = 0; y0 < h_out; y0 += row_chunk) {
    const int rows = std::min(row_chunk, h_out - y0);
    const int n = rows * w_out;
    ops::im2col_3x3_f16(src, col_buf_, c_in, h_in, w_in, h_out, w_out, y0, rows, stride, stream);
    linear::DenseGemm g{};
    g.w = col_buf_;
    g.x = w;
    g.y = gemm_buf_;
    g.m = c_out;
    g.n = n;
    g.k = static_cast<int>(k);
    g.ab_type = CUDA_R_16F;
    g.cd_type = CUDA_R_16F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = false;
    g.trans_x = false;
    g.workspace = gemm_ws_;
    g.workspace_bytes = k_gemm_ws_bytes;
    if (!linear::try_dense_gemm(g, stream)) {
      ops::conv2d_3x3_direct_f16(src, w, gemm_buf_, c_in, c_out, h_in, w_in, h_out, w_out, y0, rows, stride, stream);
    }
    if (is_resconv) {
      ops::resconv_epilogue_f16(gemm_buf_, skip, b, prelu_or_beta, dst, c_out, h_out, w_out, y0, rows, stream);
    } else {
      const ops::ActKind act = (prelu_or_beta != nullptr) ? ops::ActKind::prelu : ops::ActKind::leaky_relu;
      ops::conv_epilogue_f16(gemm_buf_, b, prelu_or_beta, dst, c_out, h_out, w_out, y0, rows, act, stream);
    }
  }
}

void IfNet::run_block(int block_idx, int h_s, int w_s, const float* img0, const float* img1, const float* f0,
                      const float* f1, const float* t_plane, const float* mask_in, const float* feat_in,
                      const float* flow_in, float* tmp_out, cudaStream_t stream) {
  const BlockConfig& bc = cfg_.blocks[std::size_t(block_idx)];
  const BlockWeights& bw = blocks_[std::size_t(block_idx)];
  const int mid = bc.channels / 2;
  const int h2 = h_s / 2;
  const int w2 = w_s / 2;
  const int h4 = h_s / 4;
  const int w4 = w_s / 4;

  ops::pack_block_input_f16(img0, img1, f0, f1, t_plane, mask_in, feat_in, flow_in, blk_in_f16_, h_pad_, w_pad_, h_s,
                            w_s, stream);
  run_conv3x3_f16(blk_in_f16_, bw.conv0_w[0], bw.conv0_b[0], bw.conv0_prelu[0], nullptr, act_a_, bc.in_planes, mid,
                  h_s, w_s, 2, false, stream);
  run_conv3x3_f16(act_a_, bw.conv0_w[1], bw.conv0_b[1], bw.conv0_prelu[1], nullptr, act_b_, mid, bc.channels, h2, w2,
                  2, false, stream);

  __half* cur = act_b_;
  __half* nxt = act_a_;
  for (int r = 0; r < bc.resconv_count; ++r) {
    const ResConvWeights& rw = bw.res[std::size_t(r)];
    run_conv3x3_f16(cur, rw.w, rw.b, rw.beta, cur, nxt, bc.channels, bc.channels, h4, w4, 1, true, stream);
    std::swap(cur, nxt);
  }

  const std::size_t k = std::size_t(bc.channels) * 4u;
  const std::size_t max_rows_sub =
      std::max<std::size_t>(1, sub_cap_elems_ / (std::size_t(k_lastconv_out_channels) * std::size_t(w4)));
  const std::size_t max_rows_col = std::max<std::size_t>(1, col_cap_elems_ / (k * std::size_t(w4)));
  const int row_chunk = static_cast<int>(std::min({std::size_t(h4), max_rows_sub, max_rows_col}));
  float* tmp_dst = (h_s == h_pad_ && w_s == w_pad_) ? tmp_out : tmp_s_;

  for (int y0 = 0; y0 < h4; y0 += row_chunk) {
    const int rows = std::min(row_chunk, h4 - y0);
    const int n = rows * w4;
    for (int p = 0; p < 4; ++p) {
      const int dy = p >> 1;
      const int dx = p & 1;
      ops::im2col_2x2_parity_f16(cur, col_buf_, bc.channels, h4, w4, y0, rows, dy, dx, stream);
      linear::DenseGemm g{};
      g.w = col_buf_;
      g.x = bw.last_sub_w[p];
      g.y = sub_buf_[p];
      g.m = k_lastconv_out_channels;
      g.n = n;
      g.k = static_cast<int>(k);
      g.ab_type = CUDA_R_16F;
      g.cd_type = CUDA_R_16F;
      g.compute = CUBLAS_COMPUTE_32F;
      g.trans_w = false;
      g.trans_x = false;
      g.workspace = gemm_ws_;
      g.workspace_bytes = k_gemm_ws_bytes;
      if (!linear::try_dense_gemm(g, stream)) {
        ops::conv2d_2x2_parity_direct_f16(cur, bw.last_sub_w[p], sub_buf_[p], bc.channels, k_lastconv_out_channels,
                                          h4, w4, y0, rows, dy, dx, stream);
      }
    }
    ops::deconv_pixel_shuffle2_to_f32(sub_buf_[0], sub_buf_[1], sub_buf_[2], sub_buf_[3], bw.last_b, tmp_dst,
                                       k_lastconv_out_channels, h4, w4, y0, rows, stream);
  }

  const float sx = float(w_pad_) / float(w_s);
  const float sy = float(h_pad_) / float(h_s);
  if (h_s != h_pad_ || w_s != w_pad_) {
    ops::bilinear_resize_f32(tmp_s_, tmp_out, k_tmp_channels, h_s, w_s, h_pad_, w_pad_, 1.0f, 1.0f, false, stream);
    ops::scale_flow_inplace_f32(tmp_out, h_pad_, w_pad_, sx, sy, stream);
  }
}

void IfNet::interpolate_pair(float timestep, float scale, bool ensemble, MaskMode mask_mode, std::uint8_t* dst_rgb_host,
                             cudaStream_t stream) {
  if (!loaded_ || scratch_arena_.capacity() == 0) throw std::runtime_error("rife: IfNet is not prepared");
  if (ensemble && !prep_ensemble_) prepare(h_in_, w_in_, scale, true);

  const float* img0 = img_[slot_idx_[0]];
  const float* img1 = img_[slot_idx_[1]];
  const float* f0 = f_[slot_idx_[0]];
  const float* f1 = f_[slot_idx_[1]];
  const std::size_t hw = std::size_t(h_pad_) * w_pad_;

  ops::fill_constant_f32(t_fwd_, hw, timestep, stream);
  if (ensemble) ops::fill_constant_f32(t_rev_, hw, 1.0f - timestep, stream);

  float* tmp_flow = tmp_fwd_;
  float* tmp_mask = tmp_fwd_ + 4u * hw;
  float* tmp_feat = tmp_fwd_ + 5u * hw;
  float* rev_flow = ensemble ? tmp_rev_ : nullptr;
  float* rev_mask = ensemble ? (tmp_rev_ + 4u * hw) : nullptr;
  float* rev_feat = ensemble ? (tmp_rev_ + 5u * hw) : nullptr;

  for (int bi = 0; bi < cfg_.num_blocks; ++bi) {
    const auto [hs, ws] = stage_size(h_pad_, w_pad_, cfg_.blocks[std::size_t(bi)].scale, scale);
    if (bi == 0) {
      run_block(bi, hs, ws, img0, img1, f0, f1, t_fwd_, nullptr, nullptr, nullptr, tmp_fwd_, stream);
      if (ensemble) {
        run_block(bi, hs, ws, img1, img0, f1, f0, t_rev_, nullptr, nullptr, nullptr, tmp_rev_, stream);
        ops::average_ensemble_f32(tmp_flow, rev_flow, tmp_mask, rev_mask, tmp_feat, rev_feat, h_pad_, w_pad_, stream);
      }
      CUDA_CHECK(cudaMemcpyAsync(flow_, tmp_flow, 4u * hw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(mask_, tmp_mask, hw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(feat_, tmp_feat, 8u * hw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
      ops::backward_warp_f32(img0, flow_, warped_img0_, 3, h_pad_, w_pad_, stream);
      ops::backward_warp_f32(img1, flow_ + 2u * hw, warped_img1_, 3, h_pad_, w_pad_, stream);
      ops::backward_warp_f32(f0, flow_, wf0_, 4, h_pad_, w_pad_, stream);
      ops::backward_warp_f32(f1, flow_ + 2u * hw, wf1_, 4, h_pad_, w_pad_, stream);

      run_block(bi, hs, ws, warped_img0_, warped_img1_, wf0_, wf1_, t_fwd_, mask_, feat_, flow_, tmp_fwd_, stream);
      if (ensemble) {
        ops::swap_flow_neg_mask_f32(flow_, mask_, flow_swap_, mask_neg_, h_pad_, w_pad_, stream);
        run_block(bi, hs, ws, warped_img1_, warped_img0_, wf1_, wf0_, t_rev_, mask_neg_, feat_, flow_swap_, tmp_rev_,
                  stream);
        ops::average_ensemble_f32(tmp_flow, rev_flow, tmp_mask, rev_mask, tmp_feat, rev_feat, h_pad_, w_pad_, stream);
      }
      ops::add_inplace_f32(flow_, tmp_flow, 4u * hw, stream);
      if (mask_mode == MaskMode::accum) {
        ops::add_inplace_f32(mask_, tmp_mask, hw, stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(mask_, tmp_mask, hw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(feat_, tmp_feat, 8u * hw * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
  }

  ops::backward_warp_f32(img0, flow_, warped_img0_, 3, h_pad_, w_pad_, stream);
  ops::backward_warp_f32(img1, flow_ + 2u * hw, warped_img1_, 3, h_pad_, w_pad_, stream);
  ops::blend_frames_f32(warped_img0_, warped_img1_, mask_, out_f32_, h_pad_, w_pad_, stream);
  ops::chw_f32_crop_to_rgb_u8(out_f32_, u8_out_, h_pad_, w_pad_, h_in_, w_in_, stream);
  CUDA_CHECK(cudaMemcpyAsync(dst_rgb_host, u8_out_, std::size_t(h_in_) * w_in_ * 3u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

}
