#include "engine/engine_internal.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/spill_file.h"
#include "engine/media.h"
#include "gpu/profile.h"
#include "models/common/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

Options parse_c_options(const char* const* pairs, int count, const Options& base, bool allow_auto_preset) {
  if (count < 0 || (count > 0 && !pairs))
    throw std::runtime_error("options: a negative count or a missing list");
  std::vector<std::string_view> views;
  views.reserve(std::size_t(count));
  for (int i = 0; i < count; ++i) {
    if (!pairs[i]) throw std::runtime_error("options: null entry at " + std::to_string(i));
    views.emplace_back(pairs[i]);
  }
  return parse_with_auto_preset(views, base, allow_auto_preset);
}

fs::path resolve_checkpoint(const Options& opts, const Family* prefer_family, bool emit_log = false) {
  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  if (!opts.checkpoint.empty()) {
    return parse::resolve_model(opts.checkpoint, "diffusion_models", roots, "checkpoint", true, emit_log);
  }
  const bool fp4 = gpu::has_fp4_device(opts.device);
  if (prefer_family && prefer_family->find_default_ckpt) {
    if (const fs::path p = prefer_family->find_default_ckpt(roots, fp4); !p.empty()) return p;
  }
  for (const Family& f : families()) {
    if (&f == prefer_family || !f.find_default_ckpt) continue;
    if (const fs::path p = f.find_default_ckpt(roots, fp4); !p.empty()) return p;
  }
  throw std::runtime_error("the checkpoint is not set (--checkpoint, or a preset that names it)");
}

void sync_resolved_checkpoint(Options& opts, const fs::path& raw_ckpt) {
  if (opts.checkpoint.empty() || opts.checkpoint == raw_ckpt) return;
  const std::string resolved = "checkpoint=" + opts.checkpoint.string();
  if (raw_ckpt.empty()) { opts.history.push_back({OptionEvent::Kind::pair, resolved}); return; }
  const std::string raw = "checkpoint=" + raw_ckpt.string();
  for (std::size_t i = opts.history.size(); i-- > 0 && opts.history[i].kind != OptionEvent::Kind::call_break;)
    if (opts.history[i].kind == OptionEvent::Kind::pair && opts.history[i].text == raw) opts.history[i].text = resolved;
}

void select_device(int device) {
  verify_device_select(cudaSetDevice(device), device, "cudaSetDevice", __FILE__, __LINE__);
}

struct RamBudgetGuard {
  bool active = false;
  bool had_explicit = false;
  std::size_t prev_bytes = 0;

  explicit RamBudgetGuard(const Options& opts, const Options* before = nullptr, bool is_fresh = false) noexcept {
    if (!opts.has_explicit_ram_budget && !opts.has_reset && !is_fresh) return;
    active = true;
    had_explicit = before && before->has_explicit_ram_budget;
    prev_bytes = before ? before->ram_budget_bytes : 0;
    if (opts.has_explicit_ram_budget) os::set_host_ram_budget_bytes(opts.ram_budget_bytes);
    else os::clear_host_ram_budget_bytes();
  }
  void commit() noexcept { active = false; }
  ~RamBudgetGuard() noexcept {
    if (!active) return;
    if (had_explicit) os::set_host_ram_budget_bytes(prev_bytes);
    else os::clear_host_ram_budget_bytes();
  }
  RamBudgetGuard(const RamBudgetGuard&) = delete;
  RamBudgetGuard& operator=(const RamBudgetGuard&) = delete;
};

void recreate_stream_on_device(tela_engine& e, int to_device) {
  if (e.stream) {
    (void)cudaSetDevice(e.options.device);
    (void)cudaStreamDestroy(e.stream);
    e.stream = nullptr;
  }
  select_device(to_device);
  e.gpu_name = gpu::device_name(to_device);
  CUDA_CHECK(cudaStreamCreate(&e.stream));
}

void teardown_pipeline(Pipeline* pipe, cudaStream_t stream) noexcept {
  if (!pipe || !stream) return;
  pipe->release_vram(stream);
  gpu::drain_teardown(stream);
}

void publish_residency_status(tela_engine& e) noexcept {
  const ResidencyStatus st = (e.is_ready && e.pipeline) ? e.pipeline->residency_status() : ResidencyStatus{};
  std::lock_guard<std::mutex> lk(e.status_mu);
  e.cached_status = st;
}

struct CancelScope {
  tela_engine& eng;
  Pipeline* pipe;
  CancelScope(tela_engine& e, Pipeline* p) noexcept : eng(e), pipe(p) {
    eng.cancelled.store(false, std::memory_order_release);
    if (pipe) pipe->set_cancel_flag(&eng.cancelled);
  }
  ~CancelScope() noexcept {
    if (pipe) pipe->set_cancel_flag(nullptr);
    eng.cancelled.store(false, std::memory_order_release);
  }
  CancelScope(const CancelScope&) = delete;
  CancelScope& operator=(const CancelScope&) = delete;
};

void commit_engine_state(tela_engine& e, const Family* fam, std::unique_ptr<Pipeline> pipe, Options next,
                         const gpu::Profile& profile, const Family* up_fam, ModelSpec up_spec, Options up_opts,
                         std::uint64_t up_ckpt_bytes, const Family* interp_fam, ModelSpec interp_spec,
                         Options interp_opts, std::uint64_t interp_ckpt_bytes, bool standalone_up,
                         bool standalone_interp) {
  if (pipe) e.pipeline = std::move(pipe);
  e.family = fam;
  e.options = std::move(next);
  e.profile = profile;
  e.upscaler_family = up_fam;
  e.upscaler_spec = up_spec;
  e.upscaler_options = std::move(up_opts);
  e.upscaler_ckpt_bytes = up_ckpt_bytes;
  e.interpolator_family = interp_fam;
  e.interpolator_spec = interp_spec;
  e.interpolator_options = std::move(interp_opts);
  e.interpolator_ckpt_bytes = interp_ckpt_bytes;
  e.last_meta = e.pipeline->meta();
  const ModelSpec ms = e.pipeline->spec();
  e.last_spec = {ms.default_fps, ms.latent_channels, 0, 0, 0, ms.family ? ms.family : ""};
  e.is_ready = true;
  e.needs_reconfigure = false;
  e.standalone_upscaler = standalone_up;
  e.standalone_interpolator = standalone_interp;
}

struct ResolvedAuxStage {
  const Family* family = nullptr;
  ModelSpec spec{};
  Options options;
  std::uint64_t total_bytes = 0;
};

Options make_aux_options(const Options& base, const fs::path& ckpt) {
  Options aux_opts;
  aux_opts.checkpoint = ckpt;
  aux_opts.models = base.models;
  aux_opts.has_explicit_models = base.has_explicit_models;
  aux_opts.device = base.device;
  aux_opts.vram_budget_bytes = base.vram_budget_bytes;
  aux_opts.has_explicit_vram_budget = base.has_explicit_vram_budget;
  aux_opts.ram_budget_bytes = base.ram_budget_bytes;
  aux_opts.has_explicit_ram_budget = base.has_explicit_ram_budget;
  aux_opts.spill_dir = base.spill_dir;
  aux_opts.has_explicit_spill_dir = base.has_explicit_spill_dir;
  aux_opts.gpu_limit = base.gpu_limit;
  aux_opts.has_explicit_gpu_limit = base.has_explicit_gpu_limit;
  aux_opts.is_strict_fastpath = base.is_strict_fastpath;
  aux_opts.has_explicit_strict_fastpath = base.has_explicit_strict_fastpath;
  aux_opts.is_oneshot = true;
  aux_opts.cuda_graph = base.cuda_graph;
  aux_opts.upscaler = base.upscaler;
  aux_opts.interpolator = base.interpolator;
  return aux_opts;
}

ResolvedAuxStage resolve_and_validate_upscaler(const Options& base, const ModelSpec& primary_spec) {
  ResolvedAuxStage out;
  if (!base.upscaler) return out;
  if (primary_spec.is_upscaler)
    throw parse::ValidationError("upscaler: cannot combine --upscaler with a primary upscaler checkpoint", "upscaler");
  if (primary_spec.is_interpolator)
    throw parse::ValidationError("upscaler: cannot combine --upscaler with a primary interpolator checkpoint",
                                 "upscaler");

  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  const fs::path ckpt = resolve_upscaler_path(base.upscaler->checkpoint, roots);
  check_file(ckpt, "upscaler");
  const auto probed = probe_model(ckpt);
  if (!probed || !probed->family)
    throw parse::ValidationError(ckpt.string() + ": unrecognized --upscaler checkpoint", "upscaler");
  if (!probed->spec.is_upscaler)
    throw parse::ValidationError(ckpt.string() + ": checkpoint is not an upscaler model", "upscaler");

  Options up_opts = make_aux_options(base, ckpt);
  if (probed->family->validate) probed->family->validate(up_opts);
  out.family = probed->family;
  out.spec = probed->spec;
  out.options = std::move(up_opts);
  out.total_bytes = probed->total_bytes;
  return out;
}

ResolvedAuxStage resolve_and_validate_interpolator(const Options& base, const ModelSpec& primary_spec) {
  ResolvedAuxStage out;
  if (!base.interpolator) return out;
  if (primary_spec.is_interpolator)
    throw parse::ValidationError("interpolate: cannot combine --interpolate with a primary interpolator checkpoint",
                                 "interpolate");
  if (!primary_spec.supports_video)
    throw parse::ValidationError("interpolate: cannot interpolate output from an image-only model", "interpolate");

  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  const fs::path ckpt = resolve_interpolator_path(base.interpolator->checkpoint, roots);
  check_file(ckpt, "interpolate");
  const auto probed = probe_model(ckpt);
  if (!probed || !probed->family)
    throw parse::ValidationError(ckpt.string() + ": unrecognized --interpolate checkpoint", "interpolate");
  if (!probed->spec.is_interpolator)
    throw parse::ValidationError(ckpt.string() + ": checkpoint is not a frame interpolation model", "interpolate");

  Options interp_opts = make_aux_options(base, ckpt);
  if (probed->family->validate) probed->family->validate(interp_opts);
  out.family = probed->family;
  out.spec = probed->spec;
  out.options = std::move(interp_opts);
  out.total_bytes = probed->total_bytes;
  return out;
}

struct StageTransfer {
  std::vector<std::uint8_t> frames;
  std::shared_ptr<SpillSession> spill_session;
  SpillRange spilled_frames;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
  int fps_num = 0;
  int fps_den = 0;
  std::vector<float> audio;
  int audio_rate = 0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double restore_ms = 0.0;
  std::vector<double> step_ms;
  std::size_t peak_bytes = 0;

  void materialize_frames() {
    if (!frames.empty() || spilled_frames.bytes == 0 || !spilled_frames.file) return;
    os::require_host_ram(spilled_frames.bytes, "post-process stage transfer materialize");
    frames.resize(spilled_frames.bytes);
    spilled_frames.file->read_cached(spilled_frames.file_offset, frames.data(), spilled_frames.bytes);
    spilled_frames = {};
    spill_session.reset();
  }
};

class SpillFrameSource final : public FrameSource {
 public:
  SpillFrameSource(const SpillRange& range, int frames, int width, int height, double fps, int fps_num = 0,
                   int fps_den = 0)
      : range_(range), frames_(frames), width_(width), height_(height), fps_(fps), fps_num_(fps_num),
        fps_den_(fps_den), frame_bytes_(os::checked_rgb_bytes(1, height, width)) {}

  int width() const noexcept override { return width_; }
  int height() const noexcept override { return height_; }
  int frame_count() const noexcept override { return frames_; }
  double fps() const noexcept override { return fps_; }
  int fps_num() const noexcept override { return fps_num_; }
  int fps_den() const noexcept override { return fps_den_; }
  bool read_frame(std::uint8_t* dst_rgb) override {
    if (cursor_ >= frames_) return false;
    range_.file->read_cached(range_.file_offset + std::size_t(cursor_) * frame_bytes_, dst_rgb, frame_bytes_);
    ++cursor_;
    return true;
  }
  void reset() override { cursor_ = 0; }

 private:
  SpillRange range_;
  int frames_ = 0;
  int width_ = 0;
  int height_ = 0;
  double fps_ = 24.0;
  int fps_num_ = 0;
  int fps_den_ = 0;
  std::size_t frame_bytes_ = 0;
  int cursor_ = 0;
};

class AudioAttachSink final : public FrameSink {
 public:
  AudioAttachSink(FrameSink& inner, AudioSpan audio) noexcept : inner_(inner), audio_(audio) {}

  void open(int width, int height, int expected_frames, double fps, const VideoAudioSource& audio,
            int fps_num, int fps_den) override {
    VideoAudioSource eff = audio;
    if (eff.kind == AudioSourceKind::none && audio_.pcm && audio_.samples > 0 && audio_.rate > 0) {
      eff.kind = AudioSourceKind::pcm_f32;
      eff.pcm = audio_;
    }
    inner_.open(width, height, expected_frames, fps, eff, fps_num, fps_den);
  }
  void write_frame(const std::uint8_t* rgb) override { inner_.write_frame(rgb); }
  void finish() override { inner_.finish(); }

 private:
  FrameSink& inner_;
  AudioSpan audio_{};
};

void validate_upscaler_dimensionality(int frames, const ModelSpec& up_spec) {
  if (frames <= 1 && !up_spec.supports_image)
    throw parse::ValidationError("upscaler: 3D video upscaler requires multi-frame video output (frames > 1)",
                                 "upscaler");
  if (frames > 1 && !up_spec.supports_video)
    throw parse::ValidationError("upscaler: 2D image upscaler requires single-frame image output (frames == 1)",
                                 "upscaler");
}

void validate_interpolator_dimensionality(int frames) {
  if (frames <= 1)
    throw parse::ValidationError("interpolate: frame interpolation requires multi-frame video output (frames > 1)",
                                 "interpolate");
}

fs::path resolve_aux_path(const fs::path& spec, std::span<const parse::ModelRoot> roots, const char* role,
                          std::span<const char* const> folders, bool emit_log) {
  if (spec.empty()) throw parse::ValidationError(std::string(role) + ": checkpoint is empty", role);
  const char* default_folder = folders.empty() ? "diffusion_models" : folders[0];
  if (fetch::is_url(parse::utf8_from_path(spec)) || !parse::is_bare_filename(spec))
    return parse::resolve_model(spec, default_folder, roots, role, true, emit_log);
  std::error_code ec;
  for (const char* folder : folders) {
    for (const parse::ModelRoot& rt : roots) {
      if (rt.dir.empty()) continue;
      const fs::path cand = rt.dir / folder / spec;
      if (fs::exists(cand, ec) && !ec) {
        if (emit_log) log("model", std::string(role) + "=" + cand.string() + " [" + (rt.source ? rt.source : "") + "]");
        return cand;
      }
      if (!spec.has_extension()) {
        const fs::path with_ext = rt.dir / folder / (spec.string() + ".safetensors");
        if (fs::exists(with_ext, ec) && !ec) {
          if (emit_log)
            log("model", std::string(role) + "=" + with_ext.string() + " [" + (rt.source ? rt.source : "") + "]");
          return with_ext;
        }
      }
    }
  }
  const std::string alias = spec.string();
  for (const Family& f : families()) {
    if (!f.resolve_alias) continue;
    if (const fs::path hit = f.resolve_alias(alias, roots); !hit.empty()) {
      if (emit_log) log("model", std::string(role) + "=" + hit.string() + " [alias:" + alias + "]");
      return hit;
    }
  }
  return parse::resolve_model(spec, default_folder, roots, role, true, emit_log);
}

void rethrow_if_extra_invalid(const Options& next) {
  if (next.extra.empty() || families().empty()) return;
  std::exception_ptr first_err;
  for (const Family& f : families()) {
    if (!f.validate) continue;
    try {
      f.validate(next);
      return;
    } catch (...) {
      if (!first_err) first_err = std::current_exception();
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

void populate_outputs(const RenderResult& r, tela_outputs& out) noexcept {
  out = {};
  out.frames = r.frames.empty() ? nullptr : r.frames.data();
  out.frame_count = r.frame_count;
  out.width = r.width;
  out.height = r.height;
  out.audio = r.audio.empty() ? nullptr : r.audio.data();
  out.audio_samples = int(r.audio.size() / 2);
  out.audio_rate = r.audio_rate;
  out.latent = r.latent.empty() ? nullptr : r.latent.data();
  out.latent_floats = r.latent.size();
  out.is_cache_hit = r.is_cache_hit;
  out.encode_ms = r.encode_ms;
  out.pack_ms = r.pack_ms;
  out.sample_ms = r.sample_ms;
  out.decode_ms = r.decode_ms;
  out.restore_ms = r.restore_ms;
  out.step_ms = r.step_ms.empty() ? nullptr : r.step_ms.data();
  out.steps = int(r.step_ms.size());
  out.peak_bytes = r.peak_bytes;
}

std::optional<ProbedModel> probe_all_families(const Safetensors& st, std::exception_ptr* captured_err) noexcept {
  for (const Family& f : families()) {
    if (!f.probe) continue;
    try {
      if (std::optional<ModelSpec> spec = f.probe(st)) {
        if (!spec->family || !*spec->family) spec->family = f.name;
        return ProbedModel{&f, *spec, static_cast<std::uint64_t>(st.total_bytes())};
      }
    } catch (const parse::ValidationError&) {
      if (captured_err && !*captured_err) *captured_err = std::current_exception();
    } catch (...) {}
  }
  return std::nullopt;
}

const Family* probe_family_or_throw(const fs::path& path) {
  if (path.empty()) return nullptr;
  std::optional<Safetensors> st;
  try {
    st.emplace(path);
  } catch (...) {
    return nullptr;
  }
  std::exception_ptr err;
  if (const auto probed = probe_all_families(*st, &err)) return probed->family;
  if (err) std::rethrow_exception(err);
  return nullptr;
}

fs::path resolve_quantize_input(const Options& opts) {
  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  if (opts.checkpoint.empty()) return resolve_checkpoint(opts, nullptr);
  static constexpr std::string_view k_folders[2] = {"diffusion_models", "text_encoders"};
  return parse::resolve_model(opts.checkpoint, k_folders, roots, "checkpoint");
}

}

std::span<const Family> families() { return detail::builtin_families(); }

std::optional<ProbedModel> probe_model(const fs::path& path) {
  if (path.empty()) return std::nullopt;
  try {
    const Safetensors st(path);
    return probe_all_families(st, nullptr);
  } catch (...) {
    return std::nullopt;
  }
}

const Family* probe_family_path(const fs::path& path) {
  const auto probed = probe_model(path);
  return probed ? probed->family : nullptr;
}

fs::path resolve_upscaler_path(const fs::path& spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  static constexpr const char* k_folders[] = {"diffusion_models", "upscale_models"};
  return resolve_aux_path(spec, roots, "upscaler", k_folders, emit_log);
}

fs::path resolve_interpolator_path(const fs::path& spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  static constexpr const char* k_folders[] = {"frame_interpolation", "diffusion_models", "upscale_models"};
  return resolve_aux_path(spec, roots, "interpolate", k_folders, emit_log);
}

RenderMeta render_meta(const tela_engine* e) {
  if (!e) return {};
  return e->last_meta;
}

ResidencyStatus residency_status(const tela_engine* e) noexcept {
  if (!e) return {};
  std::lock_guard<std::mutex> lk(e->status_mu);
  return e->cached_status;
}

fs::path resolved_checkpoint(const tela_engine* e) {
  return e ? e->options.checkpoint : fs::path{};
}

std::string resolved_preset_label(const tela_engine* e) {
  return e ? preset_label(e->options) : std::string{};
}

AudioStateView last_audio_state(const tela_engine* e) noexcept {
  if (!e || e->last_result.audio_state.empty() || e->last_result.audio_latent_ndim <= 0 ||
      e->last_result.audio_latent_ndim > int(e->last_result.audio_latent_shape.size()))
    return {};
  return {e->last_result.audio_state, e->last_result.audio_latent_shape, e->last_result.audio_latent_ndim};
}

bool render_stream(tela_engine* engine, const tela_inputs& inputs, const RenderIO& io, tela_outputs& outputs) {
  if (!engine) throw std::runtime_error("engine::render_stream: null engine");
  engine->error.clear();
  try {
    detail::render_stream(*engine, inputs, io, outputs);
    return engine->last_result.streamed_output;
  } catch (const std::exception& failure) {
    engine->error = failure.what();
    throw;
  }
}

const std::atomic<bool>* cancel_flag(const tela_engine* engine) noexcept {
  return engine ? &engine->cancelled : nullptr;
}

ModelSpec active_model_spec(const tela_engine* engine) noexcept {
  return (engine && engine->pipeline) ? engine->pipeline->spec() : ModelSpec{};
}

std::optional<ModelSpec> active_upscaler_spec(const tela_engine* engine) noexcept {
  if (!engine || !engine->upscaler_family) return std::nullopt;
  return engine->upscaler_spec;
}

std::optional<ModelSpec> active_interpolator_spec(const tela_engine* engine) noexcept {
  if (!engine || !engine->interpolator_family) return std::nullopt;
  return engine->interpolator_spec;
}

namespace detail {

tela_engine* open(const char* const* options, int count, tela_progress_fn fn, void* ctx) {
  auto e = std::make_unique<tela_engine>();
  e->progress_fn = fn;
  e->progress_ctx = ctx;
  set(*e, options, count);
  return e.release();
}

void set(tela_engine& e, const char* const* options, int count) {
  ScopeGuard sync_status([&] { publish_residency_status(e); });
  Options next = parse_c_options(options, count, e.options, true);
  if (!next.preset.empty() &&
      (!e.is_ready || next.preset != e.options.preset || next.is_auto_preset != e.options.is_auto_preset))
    log("model", "preset=" + parse::utf8_from_path(next.preset) + (next.is_auto_preset ? " (auto)" : ""));
  RamBudgetGuard ram_guard(next, &e.options, !e.is_ready);
  bool ckpt_passed = false;
  for (int i = 0; i < count; ++i) {
    const std::string k = parse::split_pair(options[i], true).key;
    if (k == "reset") ckpt_passed = false;
    else if (k == "checkpoint" || k == "preset") ckpt_passed = true;
  }
  if (e.standalone_upscaler && !ckpt_passed && !next.has_reset && next.upscaler.has_value()) next.checkpoint.clear();
  if (e.standalone_interpolator && !ckpt_passed && !next.has_reset && !next.upscaler.has_value() &&
      next.interpolator.has_value())
    next.checkpoint.clear();
  const bool explicit_checkpoint = !next.checkpoint.empty();
  const bool standalone_upscaler = !explicit_checkpoint && next.upscaler.has_value();
  const bool standalone_interpolator = !explicit_checkpoint && !next.upscaler.has_value() && next.interpolator.has_value();

  const Family* target = nullptr;
  ModelSpec primary_spec{};
  ResolvedAuxStage resolved_up;
  ResolvedAuxStage resolved_interp;

  if (standalone_upscaler) {
    const auto roots = parse::model_search_roots(next.has_explicit_models ? next.models : fs::path{});
    const fs::path ckpt = resolve_upscaler_path(next.upscaler->checkpoint, roots);
    check_file(ckpt, "upscaler");
    const auto probed = probe_model(ckpt);
    if (!probed || !probed->family)
      throw parse::ValidationError(ckpt.string() + ": unrecognized --upscaler checkpoint", "upscaler");
    if (!probed->spec.is_upscaler)
      throw parse::ValidationError(ckpt.string() + ": checkpoint is not an upscaler model", "upscaler");
    next.checkpoint = ckpt;
    target = probed->family;
    primary_spec = probed->spec;
    validate_control(next, primary_spec, true);
    validate_dials(next, primary_spec);
    validate_prompt_refs(next, primary_spec);
    validate_spectral_trace(next, primary_spec);
    if (target->validate) target->validate(next);
    resolved_interp = resolve_and_validate_interpolator(next, primary_spec);
  } else if (standalone_interpolator) {
    const auto roots = parse::model_search_roots(next.has_explicit_models ? next.models : fs::path{});
    const fs::path ckpt = resolve_interpolator_path(next.interpolator->checkpoint, roots);
    check_file(ckpt, "interpolate");
    const auto probed = probe_model(ckpt);
    if (!probed || !probed->family)
      throw parse::ValidationError(ckpt.string() + ": unrecognized --interpolate checkpoint", "interpolate");
    if (!probed->spec.is_interpolator)
      throw parse::ValidationError(ckpt.string() + ": checkpoint is not a frame interpolation model", "interpolate");
    next.checkpoint = ckpt;
    target = probed->family;
    primary_spec = probed->spec;
    validate_control(next, primary_spec, true);
    validate_dials(next, primary_spec);
    validate_prompt_refs(next, primary_spec);
    validate_spectral_trace(next, primary_spec);
    if (target->validate) target->validate(next);
  } else {
    try {
      const fs::path raw_ckpt = next.checkpoint;
      next.checkpoint = resolve_checkpoint(next, e.family);
      sync_resolved_checkpoint(next, raw_ckpt);
      check_file(next.checkpoint, "checkpoint");
    } catch (...) {
      if (!e.family) rethrow_if_extra_invalid(next);
      throw;
    }

    const auto primary_probed = probe_model(next.checkpoint);
    target = primary_probed ? primary_probed->family : probe_family_or_throw(next.checkpoint);
    if (!target)
      throw std::runtime_error(next.checkpoint.string() +
                               ": unrecognized model checkpoint (no registered family matched)");
    primary_spec = primary_probed ? primary_probed->spec : ModelSpec{};
    if (explicit_checkpoint && primary_spec.is_upscaler) {
      const std::string stem = next.checkpoint.stem().string();
      throw parse::ValidationError(
          next.checkpoint.filename().string() + " is an upscaler — use --upscaler " + stem + ":x2 --ref <input>",
          "checkpoint");
    }
    if (explicit_checkpoint && primary_spec.is_interpolator) {
      const std::string stem = next.checkpoint.stem().string();
      throw parse::ValidationError(
          next.checkpoint.filename().string() + " is a frame interpolator — use --interpolate " + stem +
              ":x2 -i <video>",
          "checkpoint");
    }
    validate_control(next, primary_spec, true);
    validate_dials(next, primary_spec);
    validate_prompt_refs(next, primary_spec);
    validate_spectral_trace(next, primary_spec);
    if (target->validate) target->validate(next);
    resolved_up = resolve_and_validate_upscaler(next, primary_spec);
    resolved_interp = resolve_and_validate_interpolator(next, primary_spec);
  }

  const bool device_changed = !e.stream || (next.device != e.options.device);
  const std::uint64_t min_free_mib =
      next.vram_budget_bytes > 0 ? std::clamp<std::uint64_t>(next.vram_budget_bytes >> 20, 1024, 4096) : 4096;
  if (device_changed) require_free_vram(next.device, min_free_mib);
  select_device(next.device);
  const gpu::Profile profile = pick_profile(gpu::read(next.device), next);

  const bool same_family =
      e.family != nullptr && (target == e.family || std::string_view(target->name) == std::string_view(e.family->name));
  if (same_family && e.pipeline) {
    if (device_changed) {
      select_device(e.options.device);
      teardown_pipeline(e.pipeline.get(), e.stream);
      recreate_stream_on_device(e, next.device);
      e.options.device = next.device;
    }
    try {
      const CancelScope cancel_scope(e, e.pipeline.get());
      e.pipeline->configure(next, profile, e.stream, e.progress_fn, e.progress_ctx);
    } catch (...) {
      if (device_changed) e.is_ready = false;
      throw;
    }
    commit_engine_state(e, target, nullptr, std::move(next), profile, resolved_up.family, resolved_up.spec,
                        std::move(resolved_up.options), resolved_up.total_bytes, resolved_interp.family,
                        resolved_interp.spec, std::move(resolved_interp.options), resolved_interp.total_bytes,
                        standalone_upscaler, standalone_interpolator);
    ram_guard.commit();
    return;
  }

  if (e.pipeline) {
    select_device(e.options.device);
    teardown_pipeline(e.pipeline.get(), e.stream);
    e.pipeline.reset();
    e.family = nullptr;
    e.upscaler_family = nullptr;
    e.upscaler_spec = {};
    e.upscaler_options = {};
    e.upscaler_ckpt_bytes = 0;
    e.interpolator_family = nullptr;
    e.interpolator_spec = {};
    e.interpolator_options = {};
    e.interpolator_ckpt_bytes = 0;
    e.last_result = {};
    e.last_meta = {};
    e.last_spec = {};
    e.is_ready = false;
    e.needs_reconfigure = false;
    e.standalone_upscaler = false;
    e.standalone_interpolator = false;
  }

  if (device_changed) {
    recreate_stream_on_device(e, next.device);
    e.options.device = next.device;
  } else {
    select_device(next.device);
  }

  auto next_pipe = target->create();
  try {
    const CancelScope cancel_scope(e, next_pipe.get());
    next_pipe->configure(next, profile, e.stream, e.progress_fn, e.progress_ctx);
  } catch (...) {
    teardown_pipeline(next_pipe.get(), e.stream);
    e.pipeline.reset();
    e.family = nullptr;
    e.is_ready = false;
    throw;
  }
  commit_engine_state(e, target, std::move(next_pipe), std::move(next), profile, resolved_up.family, resolved_up.spec,
                      std::move(resolved_up.options), resolved_up.total_bytes, resolved_interp.family,
                      resolved_interp.spec, std::move(resolved_interp.options), resolved_interp.total_bytes,
                      standalone_upscaler, standalone_interpolator);
  ram_guard.commit();
}

void render(tela_engine& e, const tela_inputs& in, tela_outputs& out) {
  render_stream(e, in, {}, out);
}

void render_stream(tela_engine& e, const tela_inputs& in, const RenderIO& io, tela_outputs& out) {
  ScopeGuard sync_status([&] { publish_residency_status(e); });
  if (!e.is_ready || !e.pipeline)
    throw std::runtime_error("the engine has no weights loaded: the last tela_set failed, set valid options again");
  CUDA_CHECK(cudaSetDevice(e.options.device));
  out = {};
  if (e.upscaler_family && in.frames > 0) {
    validate_upscaler_dimensionality(in.frames, e.upscaler_spec);
  }
  if (e.interpolator_family && in.frames > 0) {
    validate_interpolator_dimensionality(in.frames);
  }
  const CancelScope cancel_scope(e, e.pipeline.get());
  e.progress_bands.reset();
  e.pipeline->set_progress_tracker(&e.progress_bands);
  ScopeGuard detach_progress_tracker([&] {
    if (e.pipeline) e.pipeline->set_progress_tracker(nullptr);
    e.progress_bands.reset();
  });
  if (e.needs_reconfigure) {
    e.pipeline->configure(e.options, e.profile, e.stream, e.progress_fn, e.progress_ctx);
    e.needs_reconfigure = false;
  }
  gpu::DutyScope duty_scope(e.options.gpu_limit);
  perf::StrictFastpathScope strict_scope(e.options.is_strict_fastpath,
                                         e.options.has_explicit_strict_fastpath || e.options.is_strict_fastpath);

  const bool has_up = e.upscaler_family != nullptr;
  const bool has_interp = e.interpolator_family != nullptr;
  std::vector<double> band_weights;
  if (has_up || has_interp) {
    band_weights.push_back(3.0);
    if (has_up) band_weights.push_back(1.0);
    if (has_interp) band_weights.push_back(0.5);
  }
  const std::vector<ProgressBand> chain_bands =
      band_weights.empty() ? std::vector<ProgressBand>{} : compute_progress_bands(band_weights);
  struct SuppressDoneCtx {
    tela_progress_fn fn = nullptr;
    void* ctx = nullptr;
  } suppress_done{e.progress_fn, e.progress_ctx};
  auto suppress_done_fn = [](void* raw, const tela_progress_event* ev) {
    auto* c = static_cast<SuppressDoneCtx*>(raw);
    if (c && c->fn && ev && ev->stage != TELA_STAGE_DONE) c->fn(c->ctx, ev);
  };
  const tela_progress_fn suppress_fn = e.progress_fn ? +suppress_done_fn : nullptr;
  void* suppress_ctx = e.progress_fn ? static_cast<void*>(&suppress_done) : e.progress_ctx;

  const bool has_post = has_up || has_interp;
  const tela_progress_fn stage1_fn = has_post ? suppress_fn : e.progress_fn;
  void* stage1_ctx = has_post ? suppress_ctx : e.progress_ctx;
  const RenderIO stage1_io = has_post ? RenderIO{io.source, nullptr} : io;

  RenderResult base;
  RenderMeta base_meta;
  ModelSpec ms;
  {
    std::optional<ScopedProgressBand> stage1_band;
    if (!chain_bands.empty()) stage1_band.emplace(&e.progress_bands, chain_bands[0]);
    perf::RunScope perf_stage1;
    base = e.pipeline->render(in, stage1_io, e.stream, stage1_fn, stage1_ctx);
    base_meta = e.pipeline->meta();
    ms = e.pipeline->spec();
  }
  if (ms.is_upscaler || ms.is_interpolator) {
    if (base.audio.empty() && in.audio && in.audio_samples > 0 && in.audio_channels == 2 && in.audio_rate > 0) {
      base.audio.assign(in.audio, in.audio + std::size_t(in.audio_samples) * 2);
      base.audio_rate = in.audio_rate;
    }
    if (base.fps <= 0.f) {
      if (io.source && io.source->fps() > 0.0) base.fps = float(io.source->fps());
      else if (in.guide_fps > 0.f) base.fps = in.guide_fps;
    }
    if (ms.is_upscaler && base.fps_num <= 0 && io.source && io.source->fps_num() > 0 && io.source->fps_den() > 0) {
      base.fps_num = io.source->fps_num();
      base.fps_den = io.source->fps_den();
    }
  }

  auto run_post_stage = [&](RenderResult cur, const Family* stage_fam, const ModelSpec& stage_spec,
                            const Options& stage_opts, std::uint64_t stage_ckpt_bytes, const ProgressBand& band,
                            bool is_final_stage, bool prefer_keep_primary, const char* tag) -> RenderResult {
    if (stage_spec.is_interpolator) validate_interpolator_dimensionality(cur.frame_count);
    else validate_upscaler_dimensionality(cur.frame_count, stage_spec);

    StageTransfer xfer;
    xfer.frames = std::move(cur.frames);
    xfer.frame_count = cur.frame_count;
    xfer.width = cur.width;
    xfer.height = cur.height;
    xfer.fps = cur.fps;
    xfer.fps_num = cur.fps_num;
    xfer.fps_den = cur.fps_den;
    xfer.audio = std::move(cur.audio);
    xfer.audio_rate = cur.audio_rate;
    xfer.encode_ms = cur.encode_ms;
    xfer.pack_ms = cur.pack_ms;
    xfer.sample_ms = cur.sample_ms;
    xfer.decode_ms = cur.decode_ms;
    xfer.restore_ms = cur.restore_ms;
    xfer.step_ms = std::move(cur.step_ms);
    xfer.peak_bytes = cur.peak_bytes;
    cur = {};

    const std::size_t headroom_host = os::host_alloc_headroom_bytes(os::host_mem_info());
    if (!xfer.frames.empty() && headroom_host < std::numeric_limits<std::size_t>::max() &&
        xfer.frames.size() > headroom_host / 4) {
      const fs::path spill_root =
          e.options.has_explicit_spill_dir ? e.options.spill_dir : parse::default_spill_dir();
      xfer.spill_session = SpillSession::open(spill_root, xfer.frames.size() + (std::size_t(64) << 20));
      xfer.spilled_frames = xfer.spill_session->write_host(
          reinterpret_cast<const std::byte*>(xfer.frames.data()), xfer.frames.size());
      std::vector<std::uint8_t>().swap(xfer.frames);
    }

    const int dev = e.options.device;
    std::size_t free_before = 0, total_vram = 0;
    const bool has_before = (cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess);
    const bool skip_deload =
        prefer_keep_primary && stage_spec.min_vram_bytes > 0 &&
        vram::usable_bytes_or_fallback(dev, 0, e.options.vram_budget_bytes) >= stage_spec.min_vram_bytes;

    if (!skip_deload) {
      const std::size_t base_bytes = e.pipeline->vram_mapped_bytes();
      const std::size_t post_park_vram = vram::usable_bytes_or_fallback(dev, base_bytes, e.options.vram_budget_bytes);
      const std::size_t stage_host_need =
          vram::sat_sub(static_cast<std::size_t>(stage_ckpt_bytes), post_park_vram);
      const os::HostBudget budget = vram::probe_host_budget(dev);
      bool hard_deload =
          !prefer_keep_primary &&
          (e.options.is_oneshot ||
           os::plan_host_tier(vram::sat_add(base_bytes, stage_host_need), 0, budget) == os::HostTier::disk);
      if (!hard_deload) {
        e.pipeline->free_vram(e.stream);
        gpu::sync_setup(e.stream);
        if (stage_spec.min_vram_bytes > 0 &&
            vram::usable_bytes_or_fallback(dev, 0, e.options.vram_budget_bytes) < stage_spec.min_vram_bytes) {
          hard_deload = true;
        }
      }
      if (hard_deload) {
        e.pipeline->release_vram(e.stream);
        e.needs_reconfigure = true;
        gpu::sync_setup(e.stream);
      }

      std::size_t free_after = 0;
      if (has_before && cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess) {
        const std::size_t freed_mib = (free_after > free_before) ? ((free_after - free_before) >> 20) : 0;
        log(tag, std::format("deloaded base generator ({}): deload_base_mib={} free_vram_mib={}",
                             hard_deload ? "release_vram" : "free_vram", freed_mib, free_after >> 20));
      }
    }

    if (e.cancelled.load(std::memory_order_acquire)) throw std::runtime_error("cancelled");

    RenderResult hr;
    {
      perf::RunScope perf_stage;
      if (xfer.spilled_frames.bytes > 0) {
        const std::string spill_tag = std::string(tag) + "_stage_spilled";
        perf::state().note(spill_tag.c_str(),
                           "StageTransfer frames spilled to disk to stay under host RAM cap");
      }

      auto stage = stage_fam->create();
      stage->set_cancel_flag(&e.cancelled);
      stage->set_progress_tracker(&e.progress_bands);
      ScopeGuard stage_guard([&] {
        gpu::NothrowDeviceGuard dg(dev);
        stage->set_progress_tracker(nullptr);
        stage->set_cancel_flag(nullptr);
        stage->release_vram(e.stream);
        gpu::drain_teardown(e.stream);
      });
      ScopedProgressBand stage_band(&e.progress_bands, band);
      const tela_progress_fn stage_fn = is_final_stage ? e.progress_fn : suppress_fn;
      void* stage_ctx = is_final_stage ? e.progress_ctx : suppress_ctx;
      stage->configure(stage_opts, e.profile, e.stream, stage_fn, stage_ctx);

      tela_inputs stage_in{};
      stage_in.width = 0;
      stage_in.height = 0;
      stage_in.seed = in.seed;

      const bool stream_src = stage_spec.supports_streaming_source && xfer.frame_count > 0;
      const bool stream_sink = is_final_stage && stage_spec.supports_streaming_sink && io.sink != nullptr;
      std::optional<SpillFrameSource> spill_src;
      std::optional<MemoryFrameSource> mem_src;
      std::optional<AudioAttachSink> audio_sink;
      RenderIO stage_io{};

      if (stream_src) {
        const double stage_fps = xfer.fps > 0.f ? double(xfer.fps) : 24.0;
        if (xfer.spilled_frames.bytes > 0 && xfer.spilled_frames.file) {
          spill_src.emplace(xfer.spilled_frames, xfer.frame_count, xfer.width, xfer.height, stage_fps, xfer.fps_num,
                            xfer.fps_den);
          stage_io.source = &*spill_src;
        } else {
          mem_src.emplace(xfer.frames.data(), xfer.frame_count, xfer.width, xfer.height, stage_fps, xfer.fps_num,
                          xfer.fps_den);
          stage_io.source = &*mem_src;
        }
      } else {
        xfer.materialize_frames();
        if (xfer.frame_count <= 1) {
          stage_in.sheet = xfer.frames.data();
          stage_in.sheet_width = xfer.width;
          stage_in.sheet_height = xfer.height;
        } else {
          stage_in.guide = xfer.frames.data();
          stage_in.guide_frames = xfer.frame_count;
          stage_in.guide_width = xfer.width;
          stage_in.guide_height = xfer.height;
          stage_in.guide_fps = xfer.fps;
        }
      }

      if (stream_sink) {
        AudioSpan span{};
        if (!xfer.audio.empty() && xfer.audio_rate > 0) {
          span = {xfer.audio.data(), int(xfer.audio.size() / 2), xfer.audio_rate};
        }
        audio_sink.emplace(*io.sink, span);
        stage_io.sink = &*audio_sink;
      }

      hr = stage->render(stage_in, stage_io, e.stream, stage_fn, stage_ctx);
    }
    hr.audio = std::move(xfer.audio);
    hr.audio_rate = xfer.audio_rate;
    if (hr.fps <= 0.f) hr.fps = xfer.fps;
    if (hr.fps_num <= 0) {
      hr.fps_num = xfer.fps_num;
      hr.fps_den = xfer.fps_den;
    }
    hr.latent.clear();
    hr.latent_c = 0;
    hr.latent_t = 0;
    hr.latent_h = 0;
    hr.latent_w = 0;
    hr.audio_latent.clear();
    hr.audio_state.clear();
    hr.audio_latent_shape = {};
    hr.audio_latent_ndim = 0;
    hr.encode_ms += xfer.encode_ms;
    hr.pack_ms += xfer.pack_ms;
    hr.sample_ms += xfer.sample_ms;
    hr.decode_ms += xfer.decode_ms;
    hr.restore_ms += xfer.restore_ms;
    hr.peak_bytes = std::max(xfer.peak_bytes, hr.peak_bytes);
    if (!xfer.step_ms.empty()) {
      xfer.step_ms.insert(xfer.step_ms.end(), hr.step_ms.begin(), hr.step_ms.end());
      hr.step_ms = std::move(xfer.step_ms);
    }
    return hr;
  };

  RenderResult current = std::move(base);
  std::size_t band_idx = 1;
  if (has_up) {
    current = run_post_stage(std::move(current), e.upscaler_family, e.upscaler_spec, e.upscaler_options,
                             e.upscaler_ckpt_bytes, chain_bands[band_idx++], !has_interp, false, "upscaler");
  }
  if (has_interp) {
    current = run_post_stage(std::move(current), e.interpolator_family, e.interpolator_spec, e.interpolator_options,
                             e.interpolator_ckpt_bytes, chain_bands[band_idx++], true, true, "interpolate");
  }
  e.last_result = std::move(current);

  e.last_meta = base_meta;
  e.last_spec = {
      e.last_result.fps > 0.f ? e.last_result.fps : ms.default_fps,
      e.last_result.latent_c > 0 ? e.last_result.latent_c : ms.latent_channels,
      e.last_result.latent_t,
      e.last_result.latent_h,
      e.last_result.latent_w,
      ms.family ? ms.family : "",
  };
  populate_outputs(e.last_result, out);
}

void free_vram(tela_engine& e) {
  ScopeGuard sync_status([&] { publish_residency_status(e); });
  CUDA_CHECK(cudaSetDevice(e.options.device));
  if (e.stream) gpu::sync_setup(e.stream);
  if (e.pipeline) e.pipeline->free_vram(e.stream);
  e.last_result = {};
  if (e.stream) gpu::sync_setup(e.stream);
}

void quantize_checkpoint(const char* const* options, int count, const char* out_path, tela_progress_fn fn, void* ctx) {
  if (!out_path || !*out_path)
    throw std::runtime_error("tela_quantize_checkpoint: out_path must not be empty");
  Options opts = parse_c_options(options, count, {}, false);
  if (!opts.preset.empty())
    log("model", "preset=" + parse::utf8_from_path(opts.preset) + (opts.is_auto_preset ? " (auto)" : ""));
  RamBudgetGuard ram_guard(opts, nullptr, true);
  opts.checkpoint = resolve_quantize_input(opts);
  check_file(opts.checkpoint, "checkpoint");

  require_free_vram(opts.device);
  select_device(opts.device);
  gpu::Stream stream = gpu::Stream::create(false);

  const fs::path out_file = parse::path_from_utf8(out_path);
  if (try_quantize_encoder(opts, out_file, stream, fn, ctx)) {
    gpu::sync_download(stream);
    return;
  }

  const Family* target = probe_family_path(opts.checkpoint);
  if (!target || !target->quantize)
    throw std::runtime_error(opts.checkpoint.string() + ": checkpoint family does not support quantize");
  target->quantize(opts, out_file, stream, fn, ctx);
  gpu::sync_download(stream);
}

}
}
