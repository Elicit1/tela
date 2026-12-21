#include "models/h3/dit_tiled.h"

#include "core/log.h"
#include "models/common/sampler.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/layout.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

std::vector<float> crop_video_latent(std::span<const float> src, int t, int h, int w, int y0, int y1, int x0, int x1) {
  if (src.empty()) return {};
  const int th = y1 - y0;
  const int tw = x1 - x0;
  const std::size_t expected = std::size_t(latent_channels) * t * h * w;
  if (src.size() != expected) throw std::runtime_error("tile: video latent size mismatch");
  std::vector<float> out(std::size_t(latent_channels) * t * th * tw);
  for (int c = 0; c < latent_channels; ++c) {
    for (int f = 0; f < t; ++f) {
      for (int y = 0; y < th; ++y) {
        const std::size_t src_off = ((std::size_t(c) * t + f) * h + (y0 + y)) * w + x0;
        const std::size_t dst_off = ((std::size_t(c) * t + f) * th + y) * tw;
        std::copy_n(src.data() + src_off, std::size_t(tw), out.data() + dst_off);
      }
    }
  }
  return out;
}

layout::Layout crop_layout(const layout::Layout& full, int full_h, int full_w, int y0, int y1, int x0, int x1,
                           const std::vector<float>* full_cond_video, std::vector<float>* out_cond_video) {
  const int py0 = y0 / patch;
  const int py1 = y1 / patch;
  const int px0 = x0 / patch;
  const int px1 = x1 / patch;
  const int pth = py1 - py0;
  const int ptw = px1 - px0;
  std::vector<layout::Segment> segs;
  std::vector<double> pos;
  segs.reserve(full.segments.size());
  int cursor = 0;
  int cond_cursor = 0;
  if (out_cond_video) out_cond_video->clear();
  for (const layout::Segment& s : full.segments) {
    const bool is_video = s.kind == layout::Kind::video;
    const bool is_full_cond = s.kind == layout::Kind::cond && s.h * patch == full_h && s.w * patch == full_w;
    if (s.kind == layout::Kind::cond && !is_full_cond)
      throw std::runtime_error("tile: incompatible cond segment grid for spatial tiling");
    if (is_video || is_full_cond) {
      const int n = s.t * pth * ptw;
      segs.push_back({cursor, cursor + n, s.kind, s.t, pth, ptw, s.is_sparse});
      for (int tt = 0; tt < s.t; ++tt) {
        for (int ph = py0; ph < py1; ++ph) {
          for (int pw = px0; pw < px1; ++pw) {
            const int logical = s.begin + (tt * s.h + ph) * s.w + pw;
            const int eng = full.engine_row[std::size_t(logical)];
            pos.push_back(full.positions[std::size_t(eng) * 3 + 0]);
            pos.push_back(full.positions[std::size_t(eng) * 3 + 1]);
            pos.push_back(full.positions[std::size_t(eng) * 3 + 2]);
            if (is_full_cond && full_cond_video && out_cond_video) {
              const int src_row = cond_cursor + (tt * s.h + ph) * s.w + pw;
              const std::size_t off = std::size_t(src_row) * video_in;
              out_cond_video->insert(out_cond_video->end(), full_cond_video->begin() + off,
                                     full_cond_video->begin() + off + video_in);
            }
          }
        }
      }
      if (is_full_cond) cond_cursor += s.end - s.begin;
      cursor += n;
    } else {
      const int n = s.end - s.begin;
      segs.push_back({cursor, cursor + n, s.kind, s.t, s.h, s.w, s.is_sparse});
      for (int r = s.begin; r < s.end; ++r) {
        const int eng = full.engine_row[std::size_t(r)];
        pos.push_back(full.positions[std::size_t(eng) * 3 + 0]);
        pos.push_back(full.positions[std::size_t(eng) * 3 + 1]);
        pos.push_back(full.positions[std::size_t(eng) * 3 + 2]);
      }
      if (s.kind == layout::Kind::ref_img) {
        if (full_cond_video && out_cond_video) {
          const std::size_t off = std::size_t(cond_cursor) * video_in;
          out_cond_video->insert(out_cond_video->end(), full_cond_video->begin() + off,
                                 full_cond_video->begin() + off + std::size_t(n) * video_in);
        }
        cond_cursor += n;
      }
      cursor += n;
    }
  }
  return layout::regroup(segs, pos, full.tags);
}

void apply_mask_output_host(std::span<const float> clean, std::span<const float> mask, std::vector<float>& denoised) {
  if (mask.empty() || clean.empty()) return;
  for (std::size_t i = 0; i < denoised.size(); ++i) {
    const float m = std::clamp(mask[i], 0.f, 1.f);
    denoised[i] = m * denoised[i] + (1.f - m) * clean[i];
  }
}

void advance_host(const StepCoeffs& sc, std::span<const float> d0, const std::vector<float>* d1,
                  const std::vector<float>* d2, std::span<const float> eps, std::vector<float>& x) {
  for (std::size_t i = 0; i < x.size(); ++i) {
    float next = sc.c_x * x[i] + sc.w0 * d0[i];
    if (d1 && sc.w1 != 0.f) next += sc.w1 * (*d1)[i];
    if (d2 && sc.w2 != 0.f) next += sc.w2 * (*d2)[i];
    if (!eps.empty() && sc.c_eps != 0.f) next += sc.c_eps * eps[i];
    x[i] = next;
  }
}

}

std::vector<std::pair<int, int>> tile_regions(int length, int size, int overlap) {
  if (length <= 0 || (length % patch) != 0 || size < patch || (size % patch) != 0 || overlap < 0 ||
      (overlap % patch) != 0 || overlap >= size)
    throw std::invalid_argument("tile: invalid spatial tile grid");
  if (length <= size) return {{0, length}};
  std::vector<std::pair<int, int>> out;
  const int stride = size - overlap;
  for (int start = 0; start + size <= length; start += stride) out.emplace_back(start, start + size);
  if (out.empty() || out.back().second != length) out.emplace_back(length - size, length);
  return out;
}

std::vector<float> tile_feather(const std::vector<std::pair<int, int>>& spans, std::size_t index) {
  const auto [start, end] = spans[index];
  const int len = end - start;
  std::vector<float> weights(std::size_t(len), 1.f);
  if (index > 0) {
    const int shared = spans[index - 1].second - start;
    for (int i = 0; i < shared && i < len; ++i)
      weights[std::size_t(i)] *= (float(i) + 0.5f) / float(shared);
  }
  if (index + 1 < spans.size()) {
    const int shared = end - spans[index + 1].first;
    for (int i = 0; i < shared && i < len; ++i)
      weights[std::size_t(len - shared + i)] *= 1.f - (float(i) + 0.5f) / float(shared);
  }
  return weights;
}

Request build_tile_request(const Request& full, int y0, int y1, int x0, int x1) {
  Request req;
  req.text = full.text;
  req.cond_audio = full.cond_audio;
  req.visual_aug = full.visual_aug;
  req.audio_aug = full.audio_aug;
  req.video_t = full.video_t;
  req.video_h = y1 - y0;
  req.video_w = x1 - x0;
  req.audio_t = full.audio_t;
  req.audio_scale = full.audio_scale;
  req.audio = full.audio;
  req.noise_audio = full.noise_audio;
  req.clean_audio = full.clean_audio;
  req.video = crop_video_latent(full.video, full.video_t, full.video_h, full.video_w, y0, y1, x0, x1);
  req.noise_video = crop_video_latent(full.noise_video, full.video_t, full.video_h, full.video_w, y0, y1, x0, x1);
  req.clean_video = crop_video_latent(full.clean_video, full.video_t, full.video_h, full.video_w, y0, y1, x0, x1);
  req.mask_audio = full.mask_audio;
  req.mask_video = crop_video_latent(full.mask_video, full.video_t, full.video_h, full.video_w, y0, y1, x0, x1);
  req.prefix = full.prefix;
  if (!full.prefix.original_first.empty())
    req.prefix.original_first = crop_video_latent(full.prefix.original_first, 1, full.video_h, full.video_w, y0, y1, x0, x1);
  req.sampler = full.sampler;
  req.sigmas = full.sigmas;
  req.shift_video = full.shift_video;
  req.shift_audio = full.shift_audio;
  req.cfg_scale = full.cfg_scale;
  req.guidance = full.guidance;
  req.text_uncond = full.text_uncond;
  req.diff_diffusion = false;
  req.layout = crop_layout(full.layout, full.video_h, full.video_w, y0, y1, x0, x1, &full.cond_video, &req.cond_video);
  if (full.has_cfg())
    req.layout_uncond = crop_layout(full.layout_uncond, full.video_h, full.video_w, y0, y1, x0, x1, nullptr, nullptr);
  return req;
}

Result render_tiled(Model& model, const Request& full, const plan::Settings& attention, cudaStream_t stream) {
  if (full.has_controls()) throw std::runtime_error("tile: spatial tiling cannot be combined with --controlnet");
  if (!full.dwd_adapter.empty()) throw std::runtime_error("tile: spatial tiling cannot be combined with --dwd-adapter");
  if (full.stop_after_step > 0) throw std::runtime_error("tile: spatial tiling cannot be combined with --stop-after-step");
  if (full.layout_no_kf.rows > 0) throw std::runtime_error("tile: spatial tiling cannot be combined with --keyframe-until");
  const auto ys = tile_regions(full.video_h, full.tile_height_lat, full.tile_overlap_lat);
  const auto xs = tile_regions(full.video_w, full.tile_width_lat, full.tile_overlap_lat);
  if (ys.size() * xs.size() == 1) {
    prepare(model, full, attention, 0, stream);
    return render(model, full, attention, stream);
  }
  if (full.guidance.mode == CfgMode::apg && full.guidance.apg_momentum != 0.f)
    throw std::runtime_error("tile: spatial tiling does not support APG momentum yet");

  const int steps = int(full.sigmas.size()) - 1;
  const std::vector<EvalPoint> evals = eval_schedule(full.sampler, full.sigmas);
  const int eval_count = int(evals.size());
  std::vector<float> sigmas_a(full.sigmas.size());
  for (std::size_t i = 0; i < full.sigmas.size(); ++i)
    sigmas_a[i] = full.sigmas[i] > 0.f ? shift_sigma(full.sigmas[i], full.shift_video, full.shift_audio) : 0.f;

  const std::size_t v_floats = full.video.size();
  const std::size_t a_floats = full.audio.size();
  std::vector<float> xv = full.video;
  std::vector<float> xa = full.audio;
  std::vector<float> d_v(v_floats), d_a(a_floats), w_hw(std::size_t(full.video_h) * full.video_w);
  std::vector<float> prev_v, prev2_v, prev_a, prev2_a;
  Result out;
  RefinedTextCache text_cache;
  int noise_idx = 0;

  std::vector<std::vector<float>> fy_all, fx_all;
  fy_all.reserve(ys.size());
  fx_all.reserve(xs.size());
  for (std::size_t yi = 0; yi < ys.size(); ++yi) fy_all.push_back(tile_feather(ys, yi));
  for (std::size_t xi = 0; xi < xs.size(); ++xi) fx_all.push_back(tile_feather(xs, xi));
  std::vector<Request> tile_reqs;
  tile_reqs.reserve(ys.size() * xs.size());
  for (const auto& [y0, y1] : ys)
    for (const auto& [x0, x1] : xs) tile_reqs.push_back(build_tile_request(full, y0, y1, x0, x1));

  Request prep_req = tile_reqs.front();
  prep_req.step_noise_video.clear();
  prep_req.step_noise_audio.clear();
  prepare(model, prep_req, attention, 0, stream);
  prepare_tiled_guidance(prep_req, text_cache);

  log("tile", std::format("grid={}x{} tile={}x{}px overlap={}px steps={}", xs.size(), ys.size(),
                          full.tile_width_lat * 16, full.tile_height_lat * 16, full.tile_overlap_lat * 16, steps));

  auto eval_step = [&](int eval_idx, const std::vector<float>& cur_v, const std::vector<float>& cur_a,
                       std::vector<float>& pred_v, std::vector<float>& pred_a) {
    const EvalPoint& ev = evals[std::size_t(eval_idx)];
    std::fill(pred_v.begin(), pred_v.end(), 0.f);
    std::fill(w_hw.begin(), w_hw.end(), 0.f);
    bool got_audio = false;
    double eval_ms = 0.0;
    std::size_t tile_idx = 0;
    for (std::size_t yi = 0; yi < ys.size(); ++yi) {
      const auto [y0, y1] = ys[yi];
      const std::vector<float>& fy = fy_all[yi];
      for (std::size_t xi = 0; xi < xs.size(); ++xi, ++tile_idx) {
        const auto [x0, x1] = xs[xi];
        const std::vector<float>& fx = fx_all[xi];
        Request& tr = tile_reqs[tile_idx];
        tr.video = crop_video_latent(cur_v, full.video_t, full.video_h, full.video_w, y0, y1, x0, x1);
        tr.audio = cur_a;
        const Result tile_res = eval_tiled_step(model, tr, attention, ev, eval_idx, eval_count, text_cache, stream);
        out.refiner_ms += tile_res.refiner_ms;
        for (double ms : tile_res.step_ms) eval_ms += ms;
        if (!got_audio && !pred_a.empty()) {
          pred_a = tile_res.audio;
          got_audio = true;
        }
        const int th = y1 - y0;
        const int tw = x1 - x0;
        for (int y = 0; y < th; ++y) {
          for (int x = 0; x < tw; ++x) {
            const float wt = fy[std::size_t(y)] * fx[std::size_t(x)];
            w_hw[std::size_t(y0 + y) * full.video_w + (x0 + x)] += wt;
            for (int c = 0; c < latent_channels; ++c) {
              for (int f = 0; f < full.video_t; ++f) {
                const std::size_t s_off = ((std::size_t(c) * full.video_t + f) * th + y) * tw + x;
                const std::size_t d_off = ((std::size_t(c) * full.video_t + f) * full.video_h + (y0 + y)) * full.video_w + (x0 + x);
                pred_v[d_off] += tile_res.video[s_off] * wt;
              }
            }
          }
        }
      }
    }
    out.step_ms.push_back(eval_ms);
    for (int y = 0; y < full.video_h; ++y) {
      for (int x = 0; x < full.video_w; ++x) {
        const float wt = w_hw[std::size_t(y) * full.video_w + x];
        if (wt <= 0.f) throw std::runtime_error("tile: incomplete spatial tile coverage");
        const float inv = 1.f / wt;
        for (int c = 0; c < latent_channels; ++c) {
          for (int f = 0; f < full.video_t; ++f) {
            const std::size_t d_off = ((std::size_t(c) * full.video_t + f) * full.video_h + y) * full.video_w + x;
            pred_v[d_off] *= inv;
          }
        }
      }
    }
    apply_mask_output_host(full.clean_video, full.mask_video, pred_v);
    apply_mask_output_host(full.clean_audio, full.mask_audio, pred_a);
    if (full.prefix.protect) {
      const std::size_t hw = std::size_t(full.video_h) * full.video_w;
      for (int c = 0; c < latent_channels; ++c) {
        const auto offset = std::size_t(c) * full.video_t * hw;
        std::copy_n(full.clean_video.data() + offset, full.prefix.count * hw, pred_v.data() + offset);
        if (!full.prefix.original_first.empty())
          std::copy_n(full.prefix.original_first.data() + c * hw, hw, pred_v.data() + offset);
      }
    }
  };

  int eval_idx = 0;
  for (int step = 0; step < steps; ++step) {
    eval_step(eval_idx, xv, xa, d_v, d_a);
    const std::vector<float>* eps_v = nullptr;
    const std::vector<float>* eps_a = nullptr;
    const bool sub = has_substep(full.sampler, full.sigmas, step);
    if (sub) {
      const StepCoeffs sub_v = substep_coeffs(full.sampler, full.sigmas, step);
      const StepCoeffs sub_a = substep_coeffs(full.sampler, sigmas_a, step);
      std::vector<float> mid_v = xv, mid_a = xa;
      advance_host(sub_v, d_v, nullptr, nullptr, {}, mid_v);
      advance_host(sub_a, d_a, nullptr, nullptr, {}, mid_a);
      const std::vector<float> d0_v = d_v, d0_a = d_a;
      eval_step(eval_idx + 1, mid_v, mid_a, d_v, d_a);
      if (needs_step_noise(full.sampler) && noise_idx < int(full.step_noise_video.size())) {
        eps_v = &full.step_noise_video[std::size_t(noise_idx)];
        eps_a = &full.step_noise_audio[std::size_t(noise_idx)];
        ++noise_idx;
      }
      const StepCoeffs sc_v = step_coeffs(full.sampler, full.sigmas, step, full.shift_video);
      const StepCoeffs sc_a = step_coeffs(full.sampler, full.sigmas, step, full.shift_audio);
      advance_host(sc_v, d_v, &d0_v, nullptr, eps_v ? *eps_v : std::span<const float>{}, xv);
      advance_host(sc_a, d_a, &d0_a, nullptr, eps_a ? *eps_a : std::span<const float>{}, xa);
    } else {
      if (needs_step_noise(full.sampler) && full.sigmas[std::size_t(step + 1)] > 0.f &&
          noise_idx < int(full.step_noise_video.size())) {
        eps_v = &full.step_noise_video[std::size_t(noise_idx)];
        eps_a = &full.step_noise_audio[std::size_t(noise_idx)];
        ++noise_idx;
      }
      const StepCoeffs sc_v = step_coeffs(full.sampler, full.sigmas, step, full.shift_video);
      const StepCoeffs sc_a = step_coeffs(full.sampler, full.sigmas, step, full.shift_audio);
      advance_host(sc_v, d_v, prev_v.empty() ? nullptr : &prev_v, prev2_v.empty() ? nullptr : &prev2_v,
                   eps_v ? *eps_v : std::span<const float>{}, xv);
      advance_host(sc_a, d_a, prev_a.empty() ? nullptr : &prev_a, prev2_a.empty() ? nullptr : &prev2_a,
                   eps_a ? *eps_a : std::span<const float>{}, xa);
      if (history_count(full.sampler) > 0) {
        if (history_count(full.sampler) >= 2) { prev2_v = std::move(prev_v); prev2_a = std::move(prev_a); }
        prev_v = d_v;
        prev_a = d_a;
      }
    }
    eval_idx += sub ? 2 : 1;
  }
  out.video = std::move(xv);
  out.audio = std::move(xa);
  return out;
}

}
