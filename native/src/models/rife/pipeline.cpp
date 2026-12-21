#include "models/rife/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/rife/config.h"
#include "models/rife/ifnet.h"
#include "models/rife/options.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::rife {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

class RifePipeline final : public engine::Pipeline {
 public:
  RifePipeline() = default;
  ~RifePipeline() noexcept override { release_vram_impl(nullptr); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec ms{};
    ms.family = "rife";
    ms.total_blocks = cfg_.num_blocks;
    ms.spatial_multiple = 2;
    ms.latent_channels = 3;
    ms.default_fps = 0.f;
    ms.supports_video = true;
    ms.supports_audio = false;
    ms.requires_prompt = false;
    ms.is_upscaler = false;
    ms.is_interpolator = true;
    ms.supports_image = false;
    ms.supports_streaming_source = true;
    ms.supports_streaming_sink = true;
    ms.min_vram_bytes = static_cast<std::size_t>(512) << 20;
    return ms;
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "rife";
    m.model = ckpt_path_.empty() ? "rife" : ckpt_path_.filename().string();
    m.quant = weight_dtype_;
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;
    if (base.checkpoint.empty()) {
      throw parse::ValidationError("rife: checkpoint path is empty", "interpolate");
    }
    const Options next_opts = parse(base);
    const Safetensors st(base.checkpoint);
    const auto cfg_opt = probe_config(st);
    if (!cfg_opt) {
      throw parse::ValidationError(base.checkpoint.string() + ": not a RIFE checkpoint", "interpolate");
    }
    const Config next_cfg = *cfg_opt;

    gpu::DeviceGuard dg(base.device);
    const bool same = configured_ && base.device == device_ && base.checkpoint == ckpt_path_ && next_cfg == cfg_;
    if (same) {
      opts_ = next_opts;
      cc_ = profile.facts.cc;
      return;
    }

    release_vram_impl(stream);
    configured_ = false;
    device_ = base.device;
    ifnet_.set_device(device_);
    ifnet_.load(st, next_cfg, stream);

    const auto& meta_map = st.metadata();
    if (auto it = meta_map.find("weight_dtype"); it != meta_map.end()) weight_dtype_ = parse::ascii_lower(it->second);
    else weight_dtype_ = "fp16";

    ckpt_path_ = base.checkpoint;
    gpu_name_ = gpu::device_name(device_);
    cc_ = profile.facts.cc;
    cfg_ = next_cfg;
    opts_ = next_opts;
    configured_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    return interpolate(in, {}, stream, fn, ctx);
  }

  engine::RenderResult render_stream(const tela_inputs& in, const engine::RenderIO& io, cudaStream_t stream,
                                     tela_progress_fn fn, void* ctx) override {
    return interpolate(in, io, stream, fn, ctx);
  }

  void free_vram(cudaStream_t stream) override {
    gpu::DeviceGuard dg(device_);
    if (stream) gpu::sync_setup(stream);
    ifnet_.free_scratch();
  }

  void release_vram(cudaStream_t stream) noexcept override { release_vram_impl(stream); }

  std::size_t vram_mapped_bytes() const noexcept override { return ifnet_.vram_mapped_bytes(); }

 private:
  engine::RenderResult interpolate(const tela_inputs& in, const engine::RenderIO& io, cudaStream_t stream,
                                   tela_progress_fn fn, void* ctx) {
    if (!configured_) throw std::runtime_error("rife: pipeline is not configured");
    gpu::DeviceGuard dg(device_);
    throw_if_cancelled(cancel_flag_);

    const auto t0 = Clock::now();
    const int mult = opts_.multiplier;
    const MaskMode mask_mode = opts_.mask_mode_override.value_or(cfg_.mask_mode);

    const std::uint8_t* src_rgb = nullptr;
    int t_in = 0;
    int h_in = 0;
    int w_in = 0;
    float in_fps = 0.f;
    int in_fps_num = 0;
    int in_fps_den = 0;

    if (io.source != nullptr) {
      h_in = io.source->height();
      w_in = io.source->width();
      t_in = io.source->frame_count();
      in_fps = static_cast<float>(io.source->fps());
      in_fps_num = io.source->fps_num();
      in_fps_den = io.source->fps_den();
      if (h_in <= 0 || w_in <= 0) {
        throw parse::ValidationError("rife: invalid streaming source dimensions", "interpolate");
      }
    } else {
      const engine::MediaInputView media = engine::require_media_input(in, "rife");
      src_rgb = media.rgb;
      t_in = media.frames;
      h_in = media.height;
      w_in = media.width;
      in_fps = media.fps;
      if (t_in < 2) {
        throw parse::ValidationError("rife: frame interpolation requires video input with at least 2 frames",
                                     "interpolate");
      }
    }

    const float base_fps = (in_fps > 0.f) ? in_fps : 24.0f;
    const auto [out_fps_num, out_fps_den] = scale_rational_fps(in_fps_num, in_fps_den, mult);
    const double out_fps = (out_fps_num > 0 && out_fps_den > 0)
                               ? (double(out_fps_num) / double(out_fps_den))
                               : (double(base_fps) * double(mult));

    const std::size_t frame_bytes = os::checked_rgb_bytes(1, h_in, w_in);
    ifnet_.prepare(h_in, w_in, opts_.scale, opts_.ensemble);

    engine::RenderResult res{};
    const int expected_out_frames = (t_in > 0) ? (t_in * mult) : 0;
    if (io.sink != nullptr) {
      engine::VideoAudioSource audio{};
      if (in.audio && in.audio_samples > 0 && in.audio_channels == 2 && in.audio_rate > 0) {
        audio.kind = engine::AudioSourceKind::pcm_f32;
        audio.pcm = {in.audio, in.audio_samples, in.audio_rate};
      }
      io.sink->open(w_in, h_in, expected_out_frames, out_fps, audio, out_fps_num, out_fps_den);
    } else if (t_in > 0) {
      const std::size_t total_out_bytes = os::checked_rgb_bytes(expected_out_frames, h_in, w_in);
      os::require_host_ram(total_out_bytes, "rife interpolated output buffer");
      res.frames.reserve(total_out_bytes);
    }

    auto emit_frame = [&](const std::uint8_t* rgb) {
      if (io.sink != nullptr) {
        io.sink->write_frame(rgb);
      } else {
        res.frames.insert(res.frames.end(), rgb, rgb + frame_bytes);
      }
    };

    engine::ProgressMeta pm{};
    pm.gpu_name = gpu_name_.c_str();
    pm.quant = weight_dtype_.c_str();
    pm.cc = cc_;
    pm.total_blocks = cfg_.num_blocks;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 0, std::max(1, t_in), 0, cfg_.num_blocks, w_in, h_in,
                  expected_out_frames, pm);

    std::vector<std::uint8_t> prev_rgb(frame_bytes);
    std::vector<std::uint8_t> curr_rgb(frame_bytes);
    std::vector<std::uint8_t> mid_rgb(frame_bytes);

    auto read_next = [&](int idx, std::uint8_t* dst) -> bool {
      if (io.source != nullptr) return io.source->read_frame(dst);
      if (idx >= t_in) return false;
      std::memcpy(dst, src_rgb + std::size_t(idx) * frame_bytes, frame_bytes);
      return true;
    };

    if (!read_next(0, prev_rgb.data())) {
      throw parse::ValidationError("rife: input video contains no frames", "interpolate");
    }
    ifnet_.upload_and_encode(0, prev_rgb.data(), stream);

    int in_frames = 1;
    int out_frames = 0;
    while (read_next(in_frames, curr_rgb.data())) {
      throw_if_cancelled(cancel_flag_);
      ifnet_.upload_and_encode(1, curr_rgb.data(), stream);

      emit_frame(prev_rgb.data());
      ++out_frames;

      const bool scene_cut = (opts_.scene_thresh > 0.f) && (ifnet_.compute_pair_mad(stream) >= opts_.scene_thresh);
      for (int j = 1; j < mult; ++j) {
        throw_if_cancelled(cancel_flag_);
        if (scene_cut) {
          emit_frame(prev_rgb.data());
        } else {
          const float timestep = float(j) / float(mult);
          ifnet_.interpolate_pair(timestep, opts_.scale, opts_.ensemble, mask_mode, mid_rgb.data(), stream);
          emit_frame(mid_rgb.data());
        }
        ++out_frames;
      }

      emit_progress(fn, ctx, TELA_STAGE_BLOCK, in_frames, std::max(in_frames + 1, t_in), cfg_.num_blocks,
                    cfg_.num_blocks, w_in, h_in, expected_out_frames, pm);
      std::swap(prev_rgb, curr_rgb);
      ifnet_.swap_slots();
      ++in_frames;
    }

    if (in_frames < 2) {
      throw parse::ValidationError("rife: frame interpolation requires video input with at least 2 frames",
                                   "interpolate");
    }

    for (int j = 0; j < mult; ++j) {
      emit_frame(prev_rgb.data());
      ++out_frames;
    }

    if (io.source != nullptr) io.source->close();
    if (io.sink != nullptr) {
      io.sink->finish();
      res.streamed_output = true;
    }

    const std::size_t peak_vram = engine::current_vram_used_bytes(device_);
    res.frame_count = out_frames;
    res.width = w_in;
    res.height = h_in;
    res.fps = static_cast<float>(out_fps);
    res.fps_num = out_fps_num;
    res.fps_den = out_fps_den;
    res.decode_ms = elapsed_ms(t0);
    res.peak_bytes = peak_vram;

    pm.decode_ms = res.decode_ms;
    pm.stage_ms = res.decode_ms;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, in_frames, in_frames, cfg_.num_blocks, cfg_.num_blocks, w_in, h_in,
                  out_frames, pm);
    emit_progress(fn, ctx, TELA_STAGE_DONE, in_frames, in_frames, cfg_.num_blocks, cfg_.num_blocks, w_in, h_in,
                  out_frames, pm);
    perf::state().emit({
        .total_blocks = cfg_.num_blocks,
        .cc = cc_,
        .vae_ms = res.decode_ms,
        .total_ms = res.decode_ms,
        .peak_vram_bytes = peak_vram,
    });
    return res;
  }

  void release_vram_impl(cudaStream_t stream) noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    ifnet_.release_vram();
  }

  int device_ = 0;
  int cc_ = 0;
  std::string gpu_name_;
  std::string weight_dtype_ = "fp16";
  bool configured_ = false;
  fs::path ckpt_path_;
  Config cfg_{};
  Options opts_{};
  const std::atomic<bool>* cancel_flag_ = nullptr;
  IfNet ifnet_;
};

}

engine::Family family() {
  engine::Family f{};
  f.name = "rife";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<RifePipeline>(); };
  f.quantize = nullptr;
  f.resolve_alias = &resolve_alias;
  return f;
}

}
