#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "models/common/fit.h"
#include "models/common/liteca.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit_graph.h"
#include "models/h3/latent_upscaler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::model {

std::vector<float> refvsr_sigma_schedule(float sigma, int steps, float shift) {
  TELA_CHECK(steps == 1 || steps == 2, "refvsr_sigma_schedule: steps must be 1 or 2");
  TELA_CHECK(std::isfinite(sigma) && sigma > 0.f && sigma <= 1.f, "refvsr_sigma_schedule: sigma must be in (0, 1]");
  TELA_CHECK(std::isfinite(shift) && shift > 0.f, "refvsr_sigma_schedule: shift must be positive");
  const double s = double(shift);
  const double start = double(sigma) / (s - (s - 1.0) * double(sigma));
  std::vector<float> sigmas(std::size_t(steps) + 1, 0.f);
  sigmas[0] = sigma;
  for (int i = 1; i < steps; ++i) {
    const double clock = start * double(steps - i) / double(steps);
    sigmas[std::size_t(i)] = float((s * clock) / (1.0 + (s - 1.0) * clock));
  }
  sigmas[std::size_t(steps)] = 0.f;
  return sigmas;
}

}

namespace tela::models::h3 {
namespace {

model::Options stage2_window_options(const model::Options& opts) {
  model::Options s2_opts = opts;
  if (opts.latent_upscaler.has_tiling()) {
    s2_opts.window_frames = 0;
    s2_opts.window_overlap = 0;
  } else if (opts.latent_upscaler.has_windows()) {
    s2_opts.window_frames = opts.latent_upscaler.window_frames;
    s2_opts.window_overlap = opts.latent_upscaler.window_overlap;
  }
  return s2_opts;
}

int round_to_32(double v) noexcept { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); }

bool has_explicit_knot_list(const model::Options& opts) noexcept {
  return opts.has_explicit_knots && opts.pack.knots.size() >= 2;
}

std::vector<float> build_split_full_schedule(const model::Options& opts, const model::StepHead& head, int total) {
  if (has_explicit_knot_list(opts)) {
    if (int(opts.pack.knots.size()) - 1 != total) {
      throw engine::ValidationError(
          std::format("latent-upscaler: explicit --knots has {} steps, expected {}+{}={}",
                      int(opts.pack.knots.size()) - 1, opts.latent_upscaler.stage1_steps,
                      opts.latent_upscaler.stage2_steps, total),
          "latent-upscaler");
    }
    return opts.pack.knots;
  }
  if (opts.steps > 0 && opts.steps != total) {
    throw engine::ValidationError(std::format("latent-upscaler: --steps {} does not match {}+{}={}", opts.steps,
                                              opts.latent_upscaler.stage1_steps, opts.latent_upscaler.stage2_steps,
                                              total),
                                  "latent-upscaler");
  }
  if (total == 6 && head.kind == model::HeadKind::plain && opts.steps == 0 &&
      opts.pack.sampler != model::Sampler::piflow) {
    return {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  }
  const float final_scale =
      (head.kind == model::HeadKind::horizon_basis) ? head.default_final_step_scale : 0.5f;
  return model::shifted_schedule(total, opts.pack.shift_video, 1.0f, final_scale);
}

std::vector<float> unscale_audio_latent(std::span<const float> audio, float audio_scale) {
  std::vector<float> out(audio.begin(), audio.end());
  if (audio_scale != 1.0f && audio_scale != 0.0f) {
    const float inv = 1.0f / audio_scale;
    for (float& v : out) v *= inv;
  }
  return out;
}

}

std::pair<int, int> resolve_upscale_target_size(const model::LatentUpscalerSpec& spec, int src_w, int src_h) {
  if (spec.same_size) return {src_w, src_h};
  if (spec.width > 0 && spec.height > 0) return {spec.width, spec.height};
  return {round_to_32(double(src_w) * spec.scale), round_to_32(double(src_h) * spec.scale)};
}

RefvsrFraming plan_refvsr_framing(int src_frames, int src_w, int src_h, int requested_frames,
                                  const model::LatentUpscalerSpec& spec) {
  TELA_CHECK(src_frames > 0 && src_w > 0 && src_h > 0, "refvsr: invalid source video geometry");
  const int count = requested_frames > 0 ? std::min(src_frames, requested_frames) : src_frames;
  const int native_frames = std::max(5, engine::round_up_frames(count));
  const bool explicit_wh = spec.width > 0 && spec.height > 0;
  const int ow = explicit_wh ? spec.width : std::max(2, (int(std::floor(double(spec.scale) * double(src_w))) / 2) * 2);
  const int oh = explicit_wh ? spec.height : std::max(2, (int(std::floor(double(spec.scale) * double(src_h))) / 2) * 2);
  const double eff_scale = explicit_wh
                               ? std::max({double(spec.scale), double(ow) / double(src_w), double(oh) / double(src_h)})
                               : double(spec.scale);
  const int cw = 128 * std::max(1, int(std::ceil(std::max(double(src_w), double(ow) / eff_scale) / 128.0)));
  const int ch = 128 * std::max(1, int(std::ceil(std::max(double(src_h), double(oh) / eff_scale) / 128.0)));
  const auto ceil32 = [](int v) { return ((v + 31) / 32) * 32; };
  const int stage2_w = std::max(round_to_32(double(cw) * eff_scale), ceil32(ow));
  const int stage2_h = std::max(round_to_32(double(ch) * eff_scale), ceil32(oh));
  return {.active = true,
          .src_frames = count,
          .native_frames = native_frames,
          .src_width = src_w,
          .src_height = src_h,
          .pad_width = cw,
          .pad_height = ch,
          .pad_left = (cw - src_w) / 2,
          .pad_top = (ch - src_h) / 2,
          .stage2_width = stage2_w,
          .stage2_height = stage2_h,
          .crop_x = (stage2_w - ow) / 2,
          .crop_y = (stage2_h - oh) / 2,
          .out_width = ow,
          .out_height = oh};
}

std::vector<std::uint8_t> edge_pad_video_rgb(const std::uint8_t* rgb, int src_frames, int src_w, int src_h,
                                             const RefvsrFraming& f) {
  TELA_CHECK(rgb != nullptr && src_frames > 0 && src_w == f.src_width && src_h == f.src_height && f.active,
             "edge_pad_video_rgb: invalid input or framing");
  const int copy_frames = std::min(src_frames, f.src_frames);
  const std::size_t src_frame_bytes = std::size_t(src_h) * src_w * 3;
  const std::size_t dst_frame_bytes = std::size_t(f.pad_height) * f.pad_width * 3;
  std::vector<std::uint8_t> out(std::size_t(f.native_frames) * dst_frame_bytes);
  for (int fi = 0; fi < copy_frames; ++fi) {
    const std::uint8_t* sf = rgb + std::size_t(fi) * src_frame_bytes;
    std::uint8_t* df = out.data() + std::size_t(fi) * dst_frame_bytes;
    for (int y = 0; y < f.pad_height; ++y) {
      const int sy = std::clamp(y - f.pad_top, 0, src_h - 1);
      const std::uint8_t* srow = sf + std::size_t(sy) * src_w * 3;
      std::uint8_t* drow = df + std::size_t(y) * f.pad_width * 3;
      for (int x = 0; x < f.pad_left; ++x) std::memcpy(drow + std::size_t(x) * 3, srow, 3);
      std::memcpy(drow + std::size_t(f.pad_left) * 3, srow, std::size_t(src_w) * 3);
      const std::uint8_t* last_px = srow + std::size_t(src_w - 1) * 3;
      for (int x = f.pad_left + src_w; x < f.pad_width; ++x) std::memcpy(drow + std::size_t(x) * 3, last_px, 3);
    }
  }
  const std::uint8_t* tail = out.data() + std::size_t(copy_frames - 1) * dst_frame_bytes;
  for (int fi = copy_frames; fi < f.native_frames; ++fi)
    std::memcpy(out.data() + std::size_t(fi) * dst_frame_bytes, tail, dst_frame_bytes);
  return out;
}

void init_refvsr_canvas(const std::uint8_t* rgb, int src_frames, int src_w, int src_h,
                        const model::LatentUpscalerSpec& spec, std::string_view mode_label, tela_inputs& eff,
                        CanvasState& canvas) {
  TELA_CHECK(rgb != nullptr && src_frames >= 1, "refvsr: canvas video has no frames");
  const RefvsrFraming f = plan_refvsr_framing(src_frames, src_w, src_h, eff.frames, spec);
  canvas.active = true;
  canvas.frames = f.native_frames;
  canvas.width = f.pad_width;
  canvas.height = f.pad_height;
  canvas.refvsr_framing = f;
  canvas.orig_rgb = edge_pad_video_rgb(rgb, src_frames, src_w, src_h, f);
  eff.width = f.pad_width;
  eff.height = f.pad_height;
  eff.frames = f.native_frames;
  log("refvsr", std::format("mode={} src={}x{}x{} padded={}x{}x{} stage2={}x{} out={}x{}", mode_label, f.src_width,
                            f.src_height, f.src_frames, f.pad_width, f.pad_height, f.native_frames, f.stage2_width,
                            f.stage2_height, f.out_width, f.out_height));
}

void crop_refvsr_decoded(const RefvsrFraming& f, std::span<const float> orig_audio, int orig_audio_samples,
                         int orig_audio_rate, engine::Decoded& decoded) {
  if (!f.active || decoded.frames.empty()) return;
  if (decoded.width != f.stage2_width || decoded.height != f.stage2_height || decoded.frame_count != f.native_frames)
    throw std::runtime_error("refvsr: decoded output geometry does not match framing plan");
  const bool need_spatial = (f.crop_x != 0 || f.crop_y != 0 || f.out_width != decoded.width ||
                             f.out_height != decoded.height);
  if (need_spatial) {
    const std::size_t src_stride = std::size_t(decoded.width) * 3;
    const std::size_t src_frame = std::size_t(decoded.height) * src_stride;
    const std::size_t dst_stride = std::size_t(f.out_width) * 3;
    const std::size_t dst_frame = std::size_t(f.out_height) * dst_stride;
    std::vector<std::uint8_t> cropped(std::size_t(f.src_frames) * dst_frame);
    for (int fi = 0; fi < f.src_frames; ++fi) {
      const std::uint8_t* sf = decoded.frames.data() + std::size_t(fi) * src_frame;
      std::uint8_t* df = cropped.data() + std::size_t(fi) * dst_frame;
      for (int y = 0; y < f.out_height; ++y) {
        std::memcpy(df + std::size_t(y) * dst_stride,
                    sf + std::size_t(f.crop_y + y) * src_stride + std::size_t(f.crop_x) * 3, dst_stride);
      }
    }
    decoded.frames = std::move(cropped);
    decoded.width = f.out_width;
    decoded.height = f.out_height;
  } else if (f.src_frames < decoded.frame_count) {
    decoded.frames.resize(std::size_t(f.src_frames) * std::size_t(decoded.height) * std::size_t(decoded.width) * 3);
  }
  decoded.frame_count = f.src_frames;
  if (!decoded.audio.empty()) {
    if (!orig_audio.empty() && orig_audio_samples > 0 && orig_audio_rate > 0) {
      const int target = int(std::llround(double(f.src_frames) / 24.0 * double(orig_audio_rate)));
      const int keep = std::clamp(std::min(orig_audio_samples, target), 0, int(orig_audio.size() / 2));
      decoded.audio.assign(orig_audio.begin(), orig_audio.begin() + std::ptrdiff_t(keep) * 2);
      decoded.audio_rate = orig_audio_rate;
    } else if (decoded.audio_rate > 0) {
      const std::size_t target = std::size_t(std::llround(double(f.src_frames) / 24.0 * double(decoded.audio_rate)));
      if (decoded.audio.size() > target * 2) decoded.audio.resize(target * 2);
    }
  }
}

plan::Settings stage2_attention(const model::Options& opts, const plan::Settings& base) noexcept {
  plan::Settings out = base;
  const float refvsr_sigma = opts.latent_upscaler.denoise > 0.f ? opts.latent_upscaler.denoise : 0.5f;
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr && refvsr_sigma <= 0.5f && !out.warmup_explicit) {
    out.warmup = 0.f;
  }
  return out;
}

bool carry_standalone_canvas_audio(bool skip_stage1_dit, bool has_canvas_audio, engine::AudioMode audio_mode,
                                   engine::AudioWindow audio_window) noexcept {
  return skip_stage1_dit && has_canvas_audio && !engine::is_partial_audio_lock(audio_mode, audio_window);
}

engine::AudioMode stage2_audio_mode(model::LatentUpscaleMode mode, engine::AudioMode stage1_mode,
                                    bool has_audio_latent, engine::AudioWindow audio_window) noexcept {
  const bool stage1_generated =
      stage1_mode == engine::AudioMode::generate || engine::is_partial_audio_lock(stage1_mode, audio_window);
  if ((mode == model::LatentUpscaleMode::refine || mode == model::LatentUpscaleMode::refvsr) &&
      stage1_generated && has_audio_latent)
    return engine::AudioMode::locked_latent;
  return stage1_mode;
}

void apply_split_audio_carry(model::LatentUpscaleMode mode, engine::AudioMode audio_mode, int stage1_stop_step,
                             std::vector<float>& stage1_audio_state,
                             std::vector<std::vector<float>>& stage1_step_noise_audio,
                             model::Request& stage2_req, engine::AudioWindow audio_window) noexcept {
  const bool carry =
      audio_mode == engine::AudioMode::generate || engine::is_partial_audio_lock(audio_mode, audio_window);
  if (mode != model::LatentUpscaleMode::split || !carry || stage1_audio_state.empty()) return;
  if (stage2_req.audio.size() == stage1_audio_state.size()) stage2_req.audio = std::move(stage1_audio_state);
  if (stage1_stop_step > 0 &&
      stage1_step_noise_audio.size() >= std::size_t(stage1_stop_step) + stage2_req.step_noise_audio.size()) {
    for (std::size_t i = 0; i < stage2_req.step_noise_audio.size(); ++i) {
      std::vector<float>& src = stage1_step_noise_audio[std::size_t(stage1_stop_step) + i];
      if (src.size() == stage2_req.step_noise_audio[i].size()) stage2_req.step_noise_audio[i] = std::move(src);
    }
  }
}

void resolve_latent_upscaler_mode(model::LatentUpscalerSpec& spec, bool has_spatial_residual, bool emit_log) {
  if (!spec.has_checkpoint()) return;
  if (has_spatial_residual) {
    if (spec.mode == model::LatentUpscaleMode::split)
      throw engine::ValidationError(
          "latent-upscaler: TaoMate-RefVSR upsampler cannot be combined with :<S1>+<S2> split mode",
          "latent-upscaler");
    if (spec.refine_steps > 2)
      throw engine::ValidationError(
          std::format("latent-upscaler: TaoMate-RefVSR upsampler only supports :steps=1 or :steps=2, got :steps={}",
                      spec.refine_steps),
          "latent-upscaler");
    spec.mode = model::LatentUpscaleMode::refvsr;
    if (spec.denoise <= 0.f) spec.denoise = 0.5f;
    if (emit_log)
      log("latent_upscaler",
          std::format("auto-detected TaoMate-RefVSR upsampler (denoise={:g} steps={})", spec.denoise,
                      spec.refvsr_steps()));
  } else if (spec.refine_steps > 0 && spec.mode != model::LatentUpscaleMode::refine) {
    throw engine::ValidationError(
        "latent-upscaler: :steps=<1|2> is only supported on TaoMate-RefVSR upsamplers (or with :denoise=<d>)",
        "latent-upscaler");
  }
}

void write_base_latent(const std::filesystem::path& path, const model::Request& request, const model::Result& result) {
  if (result.video.empty() || request.video_t <= 0 || request.video_h <= 0 || request.video_w <= 0)
    throw engine::ValidationError("save-base-latent: missing video tensor", "save-base-latent");
  const auto audio = unscale_audio_latent(result.audio, request.audio_scale);
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add = [&](const char* name, const std::vector<float>& data, std::vector<std::int64_t> shape) {
    if (!std::ranges::all_of(data, [](float x) { return std::isfinite(x); }))
      throw engine::ValidationError(std::format("save-base-latent: non-finite {}", name), "save-base-latent");
    tensors.emplace_back(name, TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(data.data()),
                                          data.size() * sizeof(float)});
  };
  add("video", result.video, {model::latent_channels, request.video_t, request.video_h, request.video_w});
  const std::vector<std::int64_t> shape{model::audio_in, model::audio_streams, request.audio_t};
  if (!audio.empty()) add("audio", audio, shape);
  if (!result.audio_state.empty()) add("audio_state", result.audio_state, shape);
  const std::vector<std::pair<std::string, std::string>> metadata{
      {"format", "tela_av_latent_v1"}, {"family", "h3"}, {"stage", "base"}};
  write_safetensors(path, tensors, metadata);
}

void check_latent_upscaler_guards(const model::Options& parsed, const engine::Options& common) {
  if (!parsed.save_base_latent.empty()) {
    if (parsed.save_base_latent == parsed.canvas || parsed.save_base_latent == parsed.save_request)
      throw engine::ValidationError("save-base-latent: use a distinct output file", "save-base-latent");
    if (parsed.latent_upscaler.active() && !parsed.canvas.empty() && parsed.mask.empty() &&
        (parsed.latent_upscaler.mode == model::LatentUpscaleMode::refine ||
         parsed.latent_upscaler.mode == model::LatentUpscaleMode::refvsr))
      throw engine::ValidationError("save-base-latent: standalone refine skips the base pass", "save-base-latent");
    if (parsed.latent_upscaler.active() && parsed.latent_upscaler.mode == model::LatentUpscaleMode::split)
      throw engine::ValidationError(
          "save-base-latent: split mode stops before full denoising; use :denoise=<d> (refine) or run without split",
          "save-base-latent");
  }
  const auto& lu = parsed.latent_upscaler;
  if (lu.active() && common.upscaler.has_value())
    throw engine::ValidationError("latent-upscaler: cannot be combined with pixel --upscaler", "latent-upscaler");
  if (parsed.stop_after_step > 0 && common.upscaler.has_value())
    throw engine::ValidationError("stop-after-step: cannot be combined with pixel --upscaler", "stop-after-step");
  if (lu.active() && lu.mode == model::LatentUpscaleMode::upscale_only && !parsed.dwd_adapter.empty())
    throw engine::ValidationError(
        "latent-upscaler: upscale-only mode cannot be combined with --dwd-adapter (add :<S1>+<S2> or :denoise=<d>)",
        "latent-upscaler");
  if (lu.active() && (parsed.stop_after_step > 0 || parsed.pack.resume_step > 0))
    throw engine::ValidationError("latent-upscaler: cannot be combined with --stop-after-step or --resume-step",
                                  "latent-upscaler");
  if (lu.active() && parsed.pack.is_remake)
    throw engine::ValidationError("latent-upscaler: cannot be combined with --remake", "latent-upscaler");
  if (lu.active() && parsed.pack.is_facefix)
    throw engine::ValidationError("latent-upscaler: cannot be combined with --facefix", "latent-upscaler");
  const bool stage2_mask_lock =
      (lu.mode == model::LatentUpscaleMode::split || lu.mode == model::LatentUpscaleMode::refine) &&
      !parsed.canvas.empty() && !parsed.mask.empty() && !is_latent_canvas_path(parsed.canvas);
  const bool standalone_canvas =
      (lu.mode == model::LatentUpscaleMode::refvsr || lu.mode == model::LatentUpscaleMode::refine) &&
      !parsed.canvas.empty() && parsed.mask.empty();
  if (lu.active() && (!parsed.canvas.empty() || !parsed.mask.empty()) && !stage2_mask_lock && !standalone_canvas)
    throw engine::ValidationError(
        "latent-upscaler: --canvas/--mask needs a two-stage mode (:<S1>+<S2> or :denoise=<d>), a media --canvas and "
        "a --mask (or :denoise=<d> / TaoMate-RefVSR with --canvas and no --mask)",
        "latent-upscaler");
  if (lu.has_tiling() && !parsed.controlnet.empty())
    throw engine::ValidationError("latent-upscaler: :tile=<WxH> cannot be combined with --controlnet", "controlnet");
  const bool has_knots = has_explicit_knot_list(parsed);
  if (lu.active() && lu.mode == model::LatentUpscaleMode::split) {
    if (parsed.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("latent-upscaler: :<S1>+<S2> split mode cannot be combined with --denoise < 1.0",
                                    "latent-upscaler");
    const int total = lu.stage1_steps + lu.stage2_steps;
    if (!has_knots && parsed.steps > 0 && parsed.steps != total)
      throw engine::ValidationError(std::format("latent-upscaler: --steps {} does not match {}+{}={}", parsed.steps,
                                                lu.stage1_steps, lu.stage2_steps, total),
                                    "latent-upscaler");
    if (has_knots && int(parsed.pack.knots.size()) - 1 != total)
      throw engine::ValidationError(std::format("latent-upscaler: --knots has {} steps, expected {}+{}={}",
                                                int(parsed.pack.knots.size()) - 1, lu.stage1_steps, lu.stage2_steps,
                                                total),
                                    "latent-upscaler");
    if (lu.split_sigma > 0.f && has_knots &&
        !(lu.split_sigma < parsed.pack.knots[std::size_t(lu.stage1_steps - 1)]))
      throw engine::ValidationError("latent-upscaler: :split sigma must be < stage1 final sigma", "latent-upscaler");
  }
  const int known_steps = has_knots ? int(parsed.pack.knots.size()) - 1 : (parsed.steps > 0 ? parsed.steps : 0);
  if (parsed.stop_after_step > 0 && known_steps > 0 && parsed.stop_after_step >= known_steps)
    throw engine::ValidationError(
        std::format("stop-after-step={} must be < total steps ({})", parsed.stop_after_step, known_steps),
        "stop-after-step");
  if (parsed.pack.resume_step > 0) {
    if (parsed.canvas.empty() || !is_latent_canvas_path(parsed.canvas))
      throw engine::ValidationError("resume-step: requires a latent --canvas <file.safetensors>", "resume-step");
    if (parsed.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("resume-step: cannot be combined with --denoise < 1.0", "resume-step");
    if (known_steps > 0 && parsed.pack.resume_step >= known_steps)
      throw engine::ValidationError(
          std::format("resume-step={} must be < total steps ({})", parsed.pack.resume_step, known_steps),
          "resume-step");
  }
}

void apply_stage2_canvas_lock(std::span<const float> lifted, engine::Canvas& canvas) {
  TELA_CHECK(lifted.size() == canvas.latent.size() && lifted.size() == canvas.mask.size(),
             std::format("canvas lock: {} lifted, {} canvas, {} mask values", lifted.size(), canvas.latent.size(),
                         canvas.mask.size()));
  std::vector<float> blended(lifted.size());
  for (std::size_t i = 0; i < lifted.size(); ++i) {
    const float m = std::clamp(canvas.mask[i], 0.f, 1.f);
    blended[i] =
        (m <= 0.f) ? canvas.latent[i] : (m >= 1.f) ? lifted[i] : (lifted[i] * m + canvas.latent[i] * (1.f - m));
  }
  canvas.init_latent = std::move(blended);
}

TwoStagePlan plan_two_stage_schedule(const model::Options& opts, const model::StepHead& head) {
  const model::LatentUpscalerSpec& spec = opts.latent_upscaler;
  TwoStagePlan p{};
  if (!spec.active()) return p;
  p.active = true;

  auto count_nfes = [](model::Sampler sampler, std::span<const float> knots, int stop_after = 0) {
    if (stop_after > 0 && stop_after + 1 < int(knots.size())) knots = knots.first(std::size_t(stop_after + 1));
    return knots.size() >= 2 ? model::nfe_count(sampler, knots) : 0;
  };

  if (spec.mode == model::LatentUpscaleMode::upscale_only) {
    p.stage1_knots = opts.pack.knots;
    p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots);
    return p;
  }
  if (spec.mode == model::LatentUpscaleMode::refine) {
    p.stage1_knots = opts.pack.knots;
    p.stage2_knots =
        engine::inpaint::denoise_sigmas(opts.pack.knots, spec.denoise, opts.pack.shift_video, spec.refine_steps);
    p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots);
    p.stage2_steps = count_nfes(spec.stage2_sampler.value_or(opts.pack.sampler), p.stage2_knots);
    p.split_sigma = p.stage2_knots.front();
    return p;
  }
  if (spec.mode == model::LatentUpscaleMode::refvsr) {
    const float sigma = spec.denoise > 0.f ? spec.denoise : 0.5f;
    p.stage1_knots = opts.pack.knots;
    p.stage2_knots = model::refvsr_sigma_schedule(sigma, spec.refvsr_steps(), opts.pack.shift_video);
    p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots);
    p.stage2_steps = count_nfes(spec.stage2_sampler.value_or(model::Sampler::euler), p.stage2_knots);
    p.split_sigma = sigma;
    return p;
  }

  const int s1 = spec.stage1_steps;
  const int s2 = spec.stage2_steps;
  const std::vector<float> full = build_split_full_schedule(opts, head, s1 + s2);
  const float default_split = full[std::size_t(s1)];
  const float sigma_split = (spec.split_sigma > 0.f) ? spec.split_sigma : default_split;
  if (spec.split_sigma > 0.f && !(sigma_split > 0.f && sigma_split < full[std::size_t(s1 - 1)])) {
    throw engine::ValidationError(std::format("latent-upscaler: split={:g} must be in (0, {:.4f})", sigma_split,
                                              full[std::size_t(s1 - 1)]),
                                  "latent-upscaler");
  }

  p.stage1_stop_after_step = s1;
  p.split_sigma = sigma_split;
  if (spec.split_sigma > 0.f) {
    p.stage1_knots.assign(full.begin(), full.begin() + s1);
    p.stage1_knots.push_back(sigma_split);
    p.stage1_knots.push_back(0.f);
    if (s2 == 1) {
      p.stage2_knots = {sigma_split, 0.f};
    } else {
      const float final_scale =
          (head.kind == model::HeadKind::horizon_basis) ? head.default_final_step_scale : 0.5f;
      p.stage2_knots = model::shifted_schedule(s2, opts.pack.shift_video,
                                               model::shift_sigma(sigma_split, opts.pack.shift_video, 1.0f),
                                               final_scale);
      p.stage2_knots.front() = sigma_split;
    }
  } else {
    p.stage1_knots = full;
    p.stage2_knots.assign(full.begin() + s1, full.end());
  }
  p.stage1_steps = count_nfes(opts.pack.sampler, p.stage1_knots, p.stage1_stop_after_step);
  p.stage2_steps = count_nfes(spec.stage2_sampler.value_or(opts.pack.sampler), p.stage2_knots);
  return p;
}

std::vector<engine::ProgressBand> planned_two_stage_bands(const TwoStagePlan& plan, int stage1_windows) {
  if (!plan.active || plan.skip_stage1_dit || plan.stage2_steps <= 0) return {{0, 1, 0.0, 1.0}};
  const double w1 = double(std::max(1, plan.stage1_steps) * std::max(1, stage1_windows));
  const double w2 = double(std::max(1, plan.stage2_steps) * std::max(1, plan.stage2_windows));
  return engine::compute_progress_bands(std::array<double, 2>{w1, w2});
}

void check_two_stage_upfront(const model::Options& opts, const model::Model& model, RenderState& s) {
  if (std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(), [](const engine::GuideClipSpec& gc) {
        return gc.mode == engine::AnchorMode::mask;
      }))
    throw engine::ValidationError("--extend cannot be combined with --latent-upscaler (use --extend <clip>:soft)",
                                  "extend");
  s.two_stage = plan_two_stage_schedule(opts, model.weights.head);
  s.two_stage.skip_stage1_dit =
      (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr ||
       (opts.latent_upscaler.mode == model::LatentUpscaleMode::refine && opts.mask.empty())) &&
      s.canvas.active;
  const auto [w2, h2] = s.canvas.refvsr_framing.active
                            ? std::pair<int, int>{s.canvas.refvsr_framing.stage2_width,
                                                  s.canvas.refvsr_framing.stage2_height}
                            : resolve_upscale_target_size(opts.latent_upscaler, s.geometry.width, s.geometry.height);
  s.two_stage.target_width = w2;
  s.two_stage.target_height = h2;
  s.eff_pack.knots = s.two_stage.stage1_knots;

  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::upscale_only) return;

  tela_inputs eff2 = s.eff;
  eff2.width = w2;
  eff2.height = h2;
  engine::PackSettings pack2 = s.eff_pack;
  pack2.knots = s.two_stage.stage2_knots;
  pack2.denoise = 1.0f;
  pack2.resume_step = 0;
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr) {
    pack2.sampler = model::Sampler::euler;
    pack2.visual_aug = model::k_refvsr_visual_aug;
    pack2.audio_aug = 1.0f;
  }
  if (opts.latent_upscaler.stage2_sampler) pack2.sampler = *opts.latent_upscaler.stage2_sampler;
  if (!pack2.sheet_megapixels && pack2.sheet_short_edge <= 0) {
    pack2.sheet_megapixels = double(s.geometry.width) * double(s.geometry.height) / (1024.0 * 1024.0);
  }
  const bool has_canvas_audio = s.canvas.encode_audio_locked || !s.canvas.encoded.audio_latent.empty();
  const bool has_stage1_audio =
      s.geometry.audio_t > 0 &&
      (!s.two_stage.skip_stage1_dit ||
       carry_standalone_canvas_audio(s.two_stage.skip_stage1_dit, has_canvas_audio, pack2.audio_mode,
                                     pack2.audio_window));
  pack2.audio_mode =
      stage2_audio_mode(opts.latent_upscaler.mode, pack2.audio_mode, has_stage1_audio, pack2.audio_window);
  const bool drop_kf = pack2.keyframe_until > 0.f && pack2.knots.front() < pack2.keyframe_until;
  if (drop_kf) {
    pack2.pins.clear();
    pack2.keyframe_until = 0.f;
  }
  const engine::Geometry g2 = engine::geometry(eff2, pack2, (drop_kf || s.keyframes.empty()) ? nullptr : &s.keyframes);
  engine::Geometry g2_fit = g2;
  if (opts.latent_upscaler.has_tiling()) {
    g2_fit.width = std::min(g2_fit.width, opts.latent_upscaler.tile_width);
    g2_fit.height = std::min(g2_fit.height, opts.latent_upscaler.tile_height);
  }
  const int steps2 = std::max(1, int(pack2.knots.size()) - 1);
  const plan::Settings attn2 = stage2_attention(opts, s.eff_attn);
  const model::Options s2_opts = stage2_window_options(opts);
  const engine::WindowPlan wplan2 = plan_h3_windows(s2_opts, model, g2_fit, s.refmod_blocks, attn2, steps2,
                                                    eff2.cfg_scale, !opts.dwd_adapter.empty());
  if (opts.latent_upscaler.has_tiling() && wplan2.is_windowed())
    throw engine::ValidationError(
        "latent-upscaler: :tile=<WxH> requires Stage 2 to fit temporally without context windows; reduce tile size or clip length",
        "latent-upscaler");
  s.two_stage.stage2_windows = wplan2.is_windowed() ? int(wplan2.windows.size()) : 1;
  engine::check_render_compat(
      g2, wplan2,
      {.has_dwd_adapter = !opts.dwd_adapter.empty(),
       .cfg_scale = eff2.cfg_scale,
       .prompt_neg = eff2.prompt_neg ? std::string_view(eff2.prompt_neg) : std::string_view{},
       .keyframe_until = pack2.keyframe_until,
       .ref_tokens_mode = opts.codec_opsd.mode,
       .has_ref_mask = !opts.codec_opsd.ref_mask.empty(),
       .audio_mode = pack2.audio_mode,
       .audio_window = pack2.audio_window,
       .sampler = pack2.sampler,
       .window_blend = opts.window_blend,
       .steps = steps2,
       .guide_clips = opts.guide_clips});
}

namespace {

float cubic_weight(float x) noexcept {
  x = std::fabs(x);
  if (x < 1.f) return ((1.5f * x - 2.5f) * x) * x + 1.f;
  if (x < 2.f) return ((-0.5f * x + 2.5f) * x - 4.f) * x + 2.f;
  return 0.f;
}

struct TapTable {
  std::vector<int> start;
  std::vector<int> count;
  std::vector<float> weights;
};

TapTable build_cubic_taps(int src_len, int dst_len) {
  TapTable tab;
  tab.start.resize(std::size_t(dst_len));
  tab.count.resize(std::size_t(dst_len));
  const float scale = float(src_len) / float(dst_len);
  const float filter_scale = scale > 1.f ? scale : 1.f;
  const float inv_filter = 1.f / filter_scale;
  const float support = 2.f * filter_scale;
  const int max_taps = int(std::ceil(support)) * 2 + 2;
  tab.weights.resize(std::size_t(dst_len) * std::size_t(max_taps), 0.f);
  for (int o = 0; o < dst_len; ++o) {
    const float center = (float(o) + 0.5f) * scale - 0.5f;
    const int lo = std::max(0, int(std::floor(center - support)));
    const int hi = std::min(src_len - 1, int(std::ceil(center + support)));
    tab.start[std::size_t(o)] = lo;
    tab.count[std::size_t(o)] = hi - lo + 1;
    float sum = 0.f;
    for (int i = lo; i <= hi; ++i) {
      const float w = cubic_weight((float(i) - center) * inv_filter);
      tab.weights[std::size_t(o) * std::size_t(max_taps) + std::size_t(i - lo)] = w;
      sum += w;
    }
    if (sum != 0.f) {
      const float inv = 1.f / sum;
      for (int i = lo; i <= hi; ++i)
        tab.weights[std::size_t(o) * std::size_t(max_taps) + std::size_t(i - lo)] *= inv;
    }
  }
  return tab;
}

}

std::vector<std::uint8_t> resize_rgb_bicubic_antialias(const std::uint8_t* src, int frames, int src_h, int src_w,
                                                       int dst_h, int dst_w) {
  TELA_CHECK(src != nullptr && frames > 0 && src_h > 0 && src_w > 0 && dst_h > 0 && dst_w > 0,
             "selflift: invalid resize geometry");
  if (src_h == dst_h && src_w == dst_w)
    return std::vector<std::uint8_t>(src, src + std::size_t(frames) * src_h * src_w * 3);
  const TapTable x_tab = build_cubic_taps(src_w, dst_w);
  const TapTable y_tab = build_cubic_taps(src_h, dst_h);
  const std::size_t x_stride = x_tab.weights.size() / std::size_t(dst_w);
  const std::size_t y_stride = y_tab.weights.size() / std::size_t(dst_h);
  std::vector<std::uint8_t> out(std::size_t(frames) * dst_h * dst_w * 3);
  const int batch = 8;
  std::vector<float> tmp(std::size_t(src_h) * dst_w * 3);
  for (int f0 = 0; f0 < frames; f0 += batch) {
    const int f1 = std::min(frames, f0 + batch);
    for (int f = f0; f < f1; ++f) {
      const std::uint8_t* sf = src + std::size_t(f) * src_h * src_w * 3;
      for (int y = 0; y < src_h; ++y) {
        for (int ox = 0; ox < dst_w; ++ox) {
          const int x0 = x_tab.start[std::size_t(ox)];
          const int cnt = x_tab.count[std::size_t(ox)];
          const float* wt = x_tab.weights.data() + std::size_t(ox) * x_stride;
          float r = 0.f, g = 0.f, b = 0.f;
          for (int k = 0; k < cnt; ++k) {
            const std::uint8_t* p = sf + (std::size_t(y) * src_w + (x0 + k)) * 3;
            const float wk = wt[k];
            r += wk * float(p[0]);
            g += wk * float(p[1]);
            b += wk * float(p[2]);
          }
          float* dst_p = tmp.data() + (std::size_t(y) * dst_w + ox) * 3;
          dst_p[0] = r;
          dst_p[1] = g;
          dst_p[2] = b;
        }
      }
      std::uint8_t* df = out.data() + std::size_t(f) * dst_h * dst_w * 3;
      for (int oy = 0; oy < dst_h; ++oy) {
        const int y0 = y_tab.start[std::size_t(oy)];
        const int cnt = y_tab.count[std::size_t(oy)];
        const float* wt = y_tab.weights.data() + std::size_t(oy) * y_stride;
        for (int ox = 0; ox < dst_w; ++ox) {
          float r = 0.f, g = 0.f, b = 0.f;
          for (int k = 0; k < cnt; ++k) {
            const float* p = tmp.data() + (std::size_t(y0 + k) * dst_w + ox) * 3;
            const float wk = wt[k];
            r += wk * p[0];
            g += wk * p[1];
            b += wk * p[2];
          }
          std::uint8_t* dst_p = df + (std::size_t(oy) * dst_w + ox) * 3;
          dst_p[0] = static_cast<std::uint8_t>(std::clamp(r + 0.5f, 0.f, 255.f));
          dst_p[1] = static_cast<std::uint8_t>(std::clamp(g + 0.5f, 0.f, 255.f));
          dst_p[2] = static_cast<std::uint8_t>(std::clamp(b + 0.5f, 0.f, 255.f));
        }
      }
    }
  }
  return out;
}

void selflift_consistency_lift(std::vector<float>& direct, std::span<const float> anchor, int channels, int t, int h,
                               int w, float rho, float low, float high) {
  const std::size_t spatial = std::size_t(t) * std::size_t(h) * std::size_t(w);
  const std::size_t total = std::size_t(channels) * spatial;
  TELA_CHECK(direct.size() == total && anchor.size() == total && rho > 0.f && rho <= 1.f &&
                 low >= 0.f && low <= high && high <= 1.f,
             "selflift: invalid tensor shape or weights");
  if (spatial == 0) return;
  std::vector<float> risk(spatial, 0.f);
  const float inv_c = 1.f / float(channels);
  for (std::size_t p = 0; p < spatial; ++p) {
    float acc = 0.f;
    for (int c = 0; c < channels; ++c) acc += std::fabs(anchor[std::size_t(c) * spatial + p] - direct[std::size_t(c) * spatial + p]);
    risk[p] = acc * inv_c;
  }
  std::vector<float> sorted = risk;
  const double q = (1.0 - double(rho)) * double(spatial - 1);
  const std::size_t lo_idx = std::size_t(std::floor(q));
  const std::size_t hi_idx = std::min(lo_idx + 1, spatial - 1);
  const float frac = float(q - std::floor(q));
  std::nth_element(sorted.begin(), sorted.begin() + std::ptrdiff_t(lo_idx), sorted.end());
  const float lo_val = sorted[lo_idx];
  float hi_val = lo_val;
  if (hi_idx > lo_idx) hi_val = *std::min_element(sorted.begin() + std::ptrdiff_t(lo_idx + 1), sorted.end());
  const float threshold = lo_val + frac * (hi_val - lo_val);
  const float maximum = *std::max_element(risk.begin(), risk.end());
  const float denom = std::max(maximum - threshold, 1e-8f);
  for (std::size_t p = 0; p < spatial; ++p) {
    const float r = risk[p];
    if (!(r >= threshold && r > 0.f)) continue;
    const float wt = (maximum == threshold) ? high : (low + (high - low) * (r - threshold) / denom);
    for (int c = 0; c < channels; ++c) {
      const std::size_t idx = std::size_t(c) * spatial + p;
      direct[idx] += wt * (anchor[idx] - direct[idx]);
    }
  }
}

namespace {

void lock_stage2_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                        std::span<const float> lifted, cudaStream_t stream, RenderState& s,
                        engine::RenderResult& out) {
  const int frames = s.geometry.frames;
  const int w2 = s.geometry.width;
  const int h2 = s.geometry.height;
  const engine::inpaint::CanvasMedia cm = engine::inpaint::load_canvas(opts.canvas, frames);
  TELA_CHECK(cm.count >= frames,
             std::format("latent-upscaler: canvas has {} frames, {} needed for stage 2", cm.count, frames));
  s.canvas.orig_rgb = vae::fit_cover(cm.frames.data(), frames, cm.width, cm.height, w2, h2);
  s.canvas.orig_mask = engine::inpaint::load_mask(opts.mask, frames, h2, w2);
  s.canvas.frames = frames;
  s.canvas.width = w2;
  s.canvas.height = h2;
  s.canvas.encoded.latent.clear();
  encode_canvas(opts, model, codecs, s.geometry, s.canvas, stream, out);
  apply_stage2_canvas_lock(lifted, s.canvas.encoded);
  log("latent_upscaler", std::format("stage2 canvas lock {}x{} frames={} mask=yes", w2, h2, frames));
}

}

bool run_latent_upscale_handoff(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                model::Result& stage1_res, cudaStream_t stream, RenderState& s,
                                engine::RenderResult& out) {
  if (!s.two_stage.active) return false;

  const model::Request& s1_req = s.wplan.is_windowed() ? s.wpacked.base_request : s.request;
  const int t = s1_req.video_t;
  const int h1 = s1_req.video_h;
  const int w1 = s1_req.video_w;
  const int h2 = s.two_stage.target_height / 16;
  const int w2 = s.two_stage.target_width / 16;

  const bool standalone_refvsr = s.two_stage.skip_stage1_dit;
  std::vector<float> video_up;
  if (opts.latent_upscaler.same_size) {
    model.liteca_cache.reset();
    video_up = std::move(stage1_res.video);
    s.upscale_ms = 0.0;
    log("latent_upscaler", std::format("mode=same_size src={}x{} t={} ms=0.0", w1 * 16, h1 * 16, t));
  } else {
    model.liteca_cache.reset();
    model.arena.release();
    if (model.graph_cache) model.graph_cache->clear();

    const std::size_t mapped =
        model.heap.mapped() + model.branch_heap.mapped() + model::controlnet::mapped_bytes(model);
    const std::size_t avail_no_evict =
        vram::usable_bytes_or_fallback(opts.device, mapped + model.arena.capacity(), opts.vram_budget_bytes, mapped);
    const std::size_t avail_after_park =
        vram::usable_bytes_or_fallback(opts.device, mapped + model.arena.capacity(), opts.vram_budget_bytes, 0);

    model::UpscaleExecOpts exec{};
    exec.device = opts.device;
    exec.arena = &model.arena;
    exec.avail_no_evict_bytes = avail_no_evict;
    exec.avail_after_park_bytes = avail_after_park;
    exec.vram_budget_bytes = opts.vram_budget_bytes;
    exec.cancel_flag = s.relay.cancel;
    exec.on_release_peer_pins = [&] { release_dit_host_pins(model, stream); };
    exec.on_need_park = [&](std::size_t need) {
      ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(256) << 20, "latent_upscaler");
    };
    exec.vae_checkpoint = !opts.video_vae.empty() ? opts.video_vae : opts.video_vae_decode;

    const std::span<const float> lr_video = standalone_refvsr ? std::span<const float>(s.canvas.encoded.latent)
                                                              : std::span<const float>(stage1_res.video);
    const auto up_t0 = Clock::now();
    {
      ScopeGuard clear_up_arena{[&] {
        model.liteca_cache.reset();
        model.arena.release();
        if (model.graph_cache) model.graph_cache->clear();
      }};
      {
        perf::Range nvtx_up("latent_upscale");
        video_up = model::LatentUpscaler::upscale(opts.latent_upscaler.checkpoint, lr_video, t, h1, w1, h2, w2, exec,
                                                  stream);
      }
      s.upscale_ms = since_ms(up_t0);
      s.dit_peak_bytes = std::max(
          {s.dit_peak_bytes,
           model.heap.mapped() + model.branch_heap.mapped() + model::controlnet::mapped_bytes(model) +
               model.arena.capacity(),
           engine::current_vram_used_bytes(opts.device)});
      log("latent_upscaler", std::format("src={}x{} dst={}x{} t={} ms={:.1f}", w1 * 16, h1 * 16, w2 * 16, h2 * 16, t,
                                         s.upscale_ms));
    }
  }

  if (opts.latent_upscaler.selflift && !opts.latent_upscaler.same_size) {
    const auto sl_t0 = Clock::now();
    const std::span<const float> src_lat = standalone_refvsr ? std::span<const float>(s.canvas.encoded.latent)
                                                             : std::span<const float>(stage1_res.video);
    const std::size_t dec_need = codecs.decode_scratch_bytes(t, h1, w1, 0, engine::AudioMode::none);
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, dec_need, std::size_t(256) << 20, "selflift_decode");
    model::Result dec_in;
    dec_in.video.assign(src_lat.begin(), src_lat.end());
    model::Request dec_req;
    dec_req.video_t = t;
    dec_req.video_h = h1;
    dec_req.video_w = w1;
    engine::Geometry g1 = s.geometry;
    g1.width = w1 * 16;
    g1.height = h1 * 16;
    engine::Decoded dec1 =
        codecs.decode(dec_in, dec_req, s.eff, g1, model.arena, stream, engine::AudioMode::none, {}, false);
    codecs.finish_decode();
    std::vector<std::uint8_t> anchor_rgb =
        resize_rgb_bicubic_antialias(dec1.frames.data(), dec1.frame_count, dec1.height, dec1.width, h2 * 16, w2 * 16);
    const int anchor_frames = dec1.frame_count;
    std::vector<std::uint8_t>().swap(dec1.frames);
    const std::size_t enc_need = codecs.canvas_encode_scratch_bytes(anchor_frames, h2 * 16, w2 * 16);
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, enc_need, std::size_t(512) << 20, "selflift_encode");
    const std::vector<float> anchor_lat =
        codecs.encode_canvas(anchor_rgb.data(), anchor_frames, h2 * 16, w2 * 16, model.arena, stream);
    codecs.finish_encode();
    selflift_consistency_lift(video_up, anchor_lat, model::latent_channels, t, h2, w2);
    log("selflift", std::format("src={}x{} dst={}x{} t={} ms={:.1f}", w1 * 16, h1 * 16, w2 * 16, h2 * 16, t,
                                since_ms(sl_t0)));
  }

  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::upscale_only) {
    stage1_res.video = std::move(video_up);
    s.request.video_h = h2;
    s.request.video_w = w2;
    s.geometry.width = w2 * 16;
    s.geometry.height = h2 * 16;
    return false;
  }

  std::vector<float> audio_vae;
  int audio_vae_t = 0;
  if (carry_standalone_canvas_audio(standalone_refvsr, !s.canvas.encoded.audio_latent.empty(), s.eff_pack.audio_mode,
                                    s.eff_pack.audio_window)) {
    audio_vae = std::move(s.canvas.encoded.audio_latent);
    audio_vae_t = s.canvas.encoded.audio_t;
  } else if (!stage1_res.audio.empty() && s1_req.audio_t > 0) {
    audio_vae = unscale_audio_latent(stage1_res.audio, s1_req.audio_scale);
    audio_vae_t = s1_req.audio_t;
  }
  const int s1_stop = s.two_stage.stage1_stop_after_step;
  std::vector<std::vector<float>> stage1_step_noise_audio = std::move(s.request.step_noise_audio);

  if (!s.eff_pack.sheet_megapixels && s.eff_pack.sheet_short_edge <= 0) {
    s.eff_pack.sheet_megapixels = double(s.geometry.width) * double(s.geometry.height) / (1024.0 * 1024.0);
  }
  s.eff.width = s.two_stage.target_width;
  s.eff.height = s.two_stage.target_height;
  if (!standalone_refvsr) s.eff.seed += 1;
  s.eff_pack.knots = s.two_stage.stage2_knots;
  s.eff_pack.denoise = 1.0f;
  s.eff_pack.resume_step = 0;
  const model::Sampler stage1_sampler = s.eff_pack.sampler;
  if (opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr) {
    s.eff_pack.sampler = model::Sampler::euler;
    s.eff_pack.visual_aug = model::k_refvsr_visual_aug;
    s.eff_pack.audio_aug = 1.0f;
  }
  s.eff_attn = stage2_attention(opts, s.eff_attn);
  if (opts.latent_upscaler.stage2_sampler) {
    if (*opts.latent_upscaler.stage2_sampler != stage1_sampler)
      log("latent_upscaler",
          std::format("stage2 sampler={} (stage1 {})",
                      parse::name_of(model::sampler_names, *opts.latent_upscaler.stage2_sampler),
                      parse::name_of(model::sampler_names, stage1_sampler)));
    s.eff_pack.sampler = *opts.latent_upscaler.stage2_sampler;
  }
  s.eff_pack.audio_mode = stage2_audio_mode(opts.latent_upscaler.mode, s.eff_pack.audio_mode, !audio_vae.empty(),
                                            s.eff_pack.audio_window);

  const bool stage2_mask_lock =
      s.canvas.active && !s.canvas.orig_mask.empty() && !opts.canvas.empty() && !is_latent_canvas_path(opts.canvas);
  std::vector<float> preserved_canvas_audio = std::move(s.canvas.audio);
  const int preserved_audio_samples = s.canvas.audio_samples;
  const int preserved_audio_rate = s.canvas.audio_rate;
  const bool preserved_encode_audio_locked = s.canvas.encode_audio_locked;
  const RefvsrFraming preserved_framing = s.canvas.refvsr_framing;
  s.canvas = {};
  s.canvas.audio = std::move(preserved_canvas_audio);
  s.canvas.audio_samples = preserved_audio_samples;
  s.canvas.audio_rate = preserved_audio_rate;
  s.canvas.encode_audio_locked = preserved_encode_audio_locked;
  s.canvas.refvsr_framing = preserved_framing;
  s.canvas.active = true;
  s.canvas.frames = s.geometry.frames;
  s.canvas.width = s.eff.width;
  s.canvas.height = s.eff.height;
  if (!stage2_mask_lock) {
    s.canvas.encoded.latent = std::move(video_up);
    s.canvas.encoded.t = t;
    s.canvas.encoded.h = h2;
    s.canvas.encoded.w = w2;
  }
  if (s.eff_pack.audio_mode == engine::AudioMode::locked_latent && !audio_vae.empty()) {
    s.canvas.encoded.audio_latent = std::move(audio_vae);
    s.canvas.encoded.audio_t = audio_vae_t;
  }

  engine::Encoded enc2 = std::move(*s.stage2_encoded);
  s.stage2_encoded.reset();
  const bool drop_kf = s.eff_pack.keyframe_until > 0.f && s.eff_pack.knots.front() < s.eff_pack.keyframe_until;
  if (drop_kf) {
    enc2.keyframes.clear();
    s.guide_clip_keyframes.clear();
    s.keyframes = {};
    s.eff_pack.pins.clear();
    s.eff_pack.keyframe_until = 0.f;
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  {
    ScopeGuard fin_enc{[&] { codecs.finish_encode(); }};
    if (stage2_mask_lock) {
      lock_stage2_canvas(opts, model, codecs, video_up, stream, s, out);
      video_up.clear();
      video_up.shrink_to_fit();
    }
    if (!drop_kf && !s.keyframes.empty()) {
      const std::size_t kf_need = codecs.encode_scratch_bytes(s.geometry, false, false, false, false, true);
      ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, kf_need, std::size_t(256) << 20,
                  "stage2_keyframes");
      const auto kf_t0 = Clock::now();
      enc2.keyframes = codecs.encode_keyframes(s.keyframes, s.geometry, model.arena, stream);
      out.encode_ms += since_ms(kf_t0);
    }
    if (!drop_kf && !opts.guide_clips.empty())
      encode_guide_clips(opts, model, codecs, s, stream, out);
    if (!opts.controlnet.empty())
      encode_controls(opts, model, codecs, s, stream, out);
  }

  const int steps2 = std::max(1, int(s.eff_pack.knots.size()) - 1);
  engine::Geometry g_fit = s.geometry;
  if (opts.latent_upscaler.has_tiling()) {
    g_fit.width = std::min(g_fit.width, opts.latent_upscaler.tile_width);
    g_fit.height = std::min(g_fit.height, opts.latent_upscaler.tile_height);
  }
  const model::Options s2_opts = stage2_window_options(opts);
  s.wplan = plan_h3_windows(s2_opts, model, g_fit, s.refmod_blocks, s.eff_attn, steps2, s.eff.cfg_scale,
                            !opts.dwd_adapter.empty());
  if (opts.latent_upscaler.has_tiling() && s.wplan.is_windowed())
    throw engine::ValidationError(
        "latent-upscaler: :tile=<WxH> requires Stage 2 to fit temporally without context windows; reduce tile size or clip length",
        "latent-upscaler");
  const std::size_t eff_budget = effective_budget_bytes(model, opts.device, opts.vram_budget_bytes);
  pack_request_from_encoded(opts, model, codecs, enc2, s.stage2_has_guide, s.stage2_is_pcrg,
                            s.stage2_gazes ? &*s.stage2_gazes : nullptr, s.stage2_gaze_ms, eff_budget, stream, s, out);
  apply_split_audio_carry(opts.latent_upscaler.mode, s.eff_pack.audio_mode, s1_stop, stage1_res.audio_state,
                          stage1_step_noise_audio, s.wplan.is_windowed() ? s.wpacked.base_request : s.request,
                          s.eff_pack.audio_window);
  if (!s.wplan.is_windowed()) {
    s.request.dwd_adapter = opts.dwd_adapter;
    s.request.stop_after_step = 0;
    if (opts.latent_upscaler.has_tiling()) {
      s.request.tile_width_lat = opts.latent_upscaler.tile_width / 16;
      s.request.tile_height_lat = opts.latent_upscaler.tile_height / 16;
      s.request.tile_overlap_lat = opts.latent_upscaler.tile_overlap / 16;
    }
  } else {
    s.wpacked.base_request.dwd_adapter = opts.dwd_adapter;
    s.wpacked.base_request.stop_after_step = 0;
  }
  return true;
}

}
