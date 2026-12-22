#include "models/rife/options.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

namespace tela::models::rife {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::number;

std::vector<int> parse_csv_ints(std::string_view text) {
  std::vector<int> out;
  std::size_t from = 0;
  while (from <= text.size()) {
    const std::size_t comma = text.find(',', from);
    const std::string_view tok = parse::trim(text.substr(from, comma == std::string_view::npos ? comma : comma - from));
    if (!tok.empty()) {
      int v = 0;
      const auto [stop, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), v);
      if (ec != std::errc{} || stop != tok.data() + tok.size() || v <= 0) return {};
      out.push_back(v);
    }
    if (comma == std::string_view::npos) break;
    from = comma + 1;
  }
  return out;
}

bool match_head_shapes(const Safetensors& st) {
  if (!st.has("encode.cnn0.weight") || !st.has("encode.cnn0.bias") || !st.has("encode.cnn1.weight") ||
      !st.has("encode.cnn1.bias") || !st.has("encode.cnn2.weight") || !st.has("encode.cnn2.bias") ||
      !st.has("encode.cnn3.weight") || !st.has("encode.cnn3.bias")) {
    return false;
  }
  const auto& c0 = st.at("encode.cnn0.weight");
  const auto& c3 = st.at("encode.cnn3.weight");
  return c0.shape == std::vector<std::int64_t>{16, 3, 3, 3} &&
         c3.shape == std::vector<std::int64_t>{16, 4, 4, 4};
}

}

std::optional<Config> probe_config(const Safetensors& st) {
  if (!match_head_shapes(st) || !st.has("block0.conv0.0.0.weight")) return std::nullopt;

  Config cfg;
  const auto& meta = st.metadata();
  if (auto it = meta.find("format"); it != meta.end() && it->second != "tela_rife_v1") {
    return std::nullopt;
  }
  if (auto it = meta.find("arch_version"); it != meta.end()) cfg.arch_version = it->second;
  if (auto it = meta.find("mask_mode"); it != meta.end()) {
    const std::string low = ascii_lower(it->second);
    if (low == "accum") cfg.mask_mode = MaskMode::accum;
    else cfg.mask_mode = MaskMode::replace;
  }
  if (auto it = meta.find("pad_multiple"); it != meta.end()) {
    const auto vals = parse_csv_ints(it->second);
    if (vals.size() == 1 && vals[0] >= 32 && vals[0] <= 1024) cfg.pad_multiple = vals[0];
  }

  int num_blocks = 0;
  while (st.has("block" + std::to_string(num_blocks) + ".conv0.0.0.weight")) ++num_blocks;
  if (num_blocks != 4 && num_blocks != 5) {
    throw parse::ValidationError(st.path().string() + ": unsupported RIFE block count " +
                                     std::to_string(num_blocks) + " (expected 4 or 5)",
                                 "interpolate");
  }
  cfg.num_blocks = num_blocks;

  std::vector<int> scales;
  if (auto it = meta.find("scale_list"); it != meta.end()) scales = parse_csv_ints(it->second);
  if (int(scales.size()) != num_blocks) {
    scales = (num_blocks == 5) ? std::vector<int>{16, 8, 4, 2, 1} : std::vector<int>{8, 4, 2, 1};
  }

  cfg.has_beta = st.has("block0.convblock.0.beta");
  cfg.has_prelu = st.has("block0.conv0.0.1.weight");
  cfg.blocks.reserve(std::size_t(num_blocks));

  for (int b = 0; b < num_blocks; ++b) {
    const std::string pfx = "block" + std::to_string(b) + ".";
    if (!st.has(pfx + "conv0.1.0.weight") || !st.has(pfx + "conv0.0.0.bias") || !st.has(pfx + "conv0.1.0.bias") ||
        !st.has(pfx + "lastconv.0.weight") || !st.has(pfx + "lastconv.0.bias")) {
      throw parse::ValidationError(st.path().string() + ": missing required tensors in block" + std::to_string(b),
                                   "interpolate");
    }
    const auto& c0w = st.at(pfx + "conv0.0.0.weight");
    const auto& c1w = st.at(pfx + "conv0.1.0.weight");
    const auto& lw = st.at(pfx + "lastconv.0.weight");
    if (c0w.shape.size() != 4 || c1w.shape.size() != 4 || lw.shape.size() != 4) {
      throw parse::ValidationError(st.path().string() + ": invalid conv weight rank in block" + std::to_string(b),
                                   "interpolate");
    }
    const int in_planes = static_cast<int>(c0w.shape[1]);
    const int mid_ch = static_cast<int>(c0w.shape[0]);
    const int ch = static_cast<int>(c1w.shape[0]);
    const int expected_in = (b == 0) ? 15 : 28;
    if (in_planes != expected_in || c1w.shape[1] != mid_ch || lw.shape[0] != ch ||
        lw.shape[1] != k_lastconv_out_channels || lw.shape[2] != 4 || lw.shape[3] != 4) {
      throw parse::ValidationError(st.path().string() + ": incompatible shapes in block" + std::to_string(b),
                                   "interpolate");
    }
    int rcount = 0;
    while (st.has(pfx + "convblock." + std::to_string(rcount) + ".conv.weight")) {
      if (cfg.has_beta && !st.has(pfx + "convblock." + std::to_string(rcount) + ".beta")) {
        throw parse::ValidationError(
            st.path().string() + ": missing beta in block" + std::to_string(b) + ".convblock." + std::to_string(rcount),
            "interpolate");
      }
      ++rcount;
    }
    if (rcount <= 0) {
      throw parse::ValidationError(st.path().string() + ": block" + std::to_string(b) + " has no ResConv layers",
                                   "interpolate");
    }
    if (cfg.has_prelu && (!st.has(pfx + "conv0.0.1.weight") || !st.has(pfx + "conv0.1.1.weight"))) {
      throw parse::ValidationError(st.path().string() + ": missing PReLU weights in block" + std::to_string(b),
                                   "interpolate");
    }
    cfg.blocks.push_back({in_planes, ch, rcount, scales[std::size_t(b)]});
  }
  return cfg;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto cfg = probe_config(st);
  if (!cfg) return std::nullopt;
  engine::ModelSpec spec{};
  spec.family = "rife";
  spec.total_blocks = cfg->num_blocks;
  spec.spatial_multiple = 2;
  spec.latent_channels = 3;
  spec.default_fps = 0.f;
  spec.supports_video = true;
  spec.supports_audio = false;
  spec.requires_prompt = false;
  spec.is_upscaler = false;
  spec.is_interpolator = true;
  spec.supports_image = false;
  spec.supports_streaming_source = true;
  spec.supports_streaming_sink = true;
  spec.min_vram_bytes = k_min_vram_bytes;
  return spec;
}

std::span<const engine::OptionDef> option_defs() noexcept { return {}; }

Options parse(const engine::Options& base) {
  Options out;
  if (!base.interpolator) return out;
  const auto& spec = *base.interpolator;
  if (spec.scale) {
    const float raw = *spec.scale;
    const float rounded = std::round(raw);
    if (!std::isfinite(raw) || std::fabs(raw - rounded) > 1e-4f || rounded < float(k_min_multiplier) ||
        rounded > float(k_max_multiplier)) {
      fail("interpolate", std::to_string(raw),
           "multiplier must be an integer in " + std::to_string(k_min_multiplier) + ".." +
               std::to_string(k_max_multiplier) + " (e.g. :x2 or :x4)");
    }
    out.multiplier = static_cast<int>(rounded);
  }
  for (const auto& [k, v] : spec.params) {
    if (k == "scale") {
      const float s = number<float>("interpolate:scale", v, v);
      if (!std::isfinite(s) || s < 0.25f || s > 2.0f) {
        fail("interpolate:scale", v, "must be in [0.25, 2.0]");
      }
      out.scale = s;
    } else if (k == "scene-thresh") {
      const float t = number<float>("interpolate:scene-thresh", v, v);
      if (!std::isfinite(t) || t < 0.f || t > 1.f) {
        fail("interpolate:scene-thresh", v, "must be in [0.0, 1.0]");
      }
      out.scene_thresh = t;
    } else if (k == "ensemble") {
      out.ensemble = parse::toggle("interpolate:ensemble", v);
    } else if (k == "mask-mode") {
      const std::string low = ascii_lower(v);
      if (low == "replace") out.mask_mode_override = MaskMode::replace;
      else if (low == "accum") out.mask_mode_override = MaskMode::accum;
      else fail("interpolate:mask-mode", v, "must be 'replace' or 'accum'");
    } else {
      fail("interpolate", k,
           "unknown modifier (supported: :x<2..16>, :scale=<f>, :scene-thresh=<f>, :ensemble, :mask-mode=replace|accum)");
    }
  }
  return out;
}

void validate(const engine::Options& base) {
  if (!base.loras.empty())
    throw parse::ValidationError("rife: --lora is not supported", "lora");
  if (!base.extra.empty())
    throw parse::ValidationError("rife: unsupported extra option '" + base.extra.front() + "'");
  (void)parse(base);
  if (base.checkpoint.empty()) return;
  const Safetensors st(base.checkpoint);
  if (!probe_config(st)) {
    throw parse::ValidationError(base.checkpoint.string() + ": not a valid RIFE checkpoint", "interpolate");
  }
}

fs::path resolve_alias(std::string_view alias, std::span<const parse::ModelRoot> roots) {
  const std::string low = ascii_lower(alias);
  if (low != "rife" && low != "rife-v4.26" && low != "rife-v4.25" && low != "rife426" && low != "rife425") {
    return {};
  }
  static constexpr const char* k_v426_names[] = {
      "rife_v4.26_fp16.safetensors",
      "rife_v4.26.safetensors",
      "rife426_fp16.safetensors",
      "rife426.safetensors",
      "rife_v426.safetensors",
  };
  static constexpr const char* k_v425_names[] = {
      "rife_v4.25_fp16.safetensors",
      "rife_v4.25.safetensors",
      "rife425_fp16.safetensors",
      "rife425.safetensors",
      "rife_v425.safetensors",
  };
  std::vector<const char*> candidates;
  if (low == "rife-v4.25" || low == "rife425") {
    candidates.assign(std::begin(k_v425_names), std::end(k_v425_names));
  } else if (low == "rife-v4.26" || low == "rife426") {
    candidates.assign(std::begin(k_v426_names), std::end(k_v426_names));
  } else {
    candidates.insert(candidates.end(), std::begin(k_v426_names), std::end(k_v426_names));
    candidates.insert(candidates.end(), std::begin(k_v425_names), std::end(k_v425_names));
  }
  std::error_code ec;
  for (const char* folder : {"frame_interpolation", "diffusion_models", "upscale_models"}) {
    for (const parse::ModelRoot& rt : roots) {
      if (rt.dir.empty()) continue;
      for (const char* fname : candidates) {
        const fs::path cand = rt.dir / folder / fname;
        if (fs::exists(cand, ec) && !ec) return cand;
      }
    }
  }
  return {};
}

}
