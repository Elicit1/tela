#pragma once

#include "core/safetensors.h"
#include "engine/pipeline.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::rife {

inline constexpr int k_min_multiplier = 2;
inline constexpr int k_max_multiplier = 16;
inline constexpr int k_default_multiplier = 2;
inline constexpr int k_base_pad_multiple = 64;
inline constexpr float k_leaky_slope = 0.2f;
inline constexpr int k_lastconv_out_channels = 52;
inline constexpr int k_tmp_channels = 13;
inline constexpr int k_head_mid_channels = 16;
inline constexpr int k_head_out_channels = 4;
inline constexpr std::size_t k_min_vram_bytes = static_cast<std::size_t>(1536) << 20;

enum class MaskMode : std::uint8_t { replace, accum };

struct BlockConfig {
  int in_planes = 0;
  int channels = 0;
  int resconv_count = 0;
  int scale = 1;

  bool operator==(const BlockConfig&) const = default;
};

struct Config {
  std::string arch_version;
  int num_blocks = 0;
  int pad_multiple = k_base_pad_multiple;
  bool has_beta = true;
  bool has_prelu = false;
  MaskMode mask_mode = MaskMode::replace;
  std::vector<BlockConfig> blocks;

  bool operator==(const Config&) const = default;
};

struct Options {
  int multiplier = k_default_multiplier;
  float scale = 1.0f;
  float scene_thresh = 0.0f;
  bool ensemble = false;
  std::optional<MaskMode> mask_mode_override;
};

inline int pad_multiple_for_scale(float scale) noexcept {
  if (!std::isfinite(scale) || scale <= 0.f) return k_base_pad_multiple;
  const double raw = double(k_base_pad_multiple) / double(scale);
  int mult = k_base_pad_multiple;
  while (double(mult) < raw && mult < 1024) mult *= 2;
  return mult;
}

inline int padded_dim(int dim, int mult) noexcept {
  if (dim <= 0) return mult;
  const int rem = dim % mult;
  return rem == 0 ? dim : dim + (mult - rem);
}

inline std::pair<int, int> scale_rational_fps(int fps_num, int fps_den, int multiplier) noexcept {
  if (fps_num <= 0 || fps_den <= 0 || multiplier <= 0) return {0, 0};
  const std::int64_t num = std::int64_t(fps_num) * std::int64_t(multiplier);
  const std::int64_t den = std::int64_t(fps_den);
  const std::int64_t g = std::gcd(num, den);
  return {static_cast<int>(num / g), static_cast<int>(den / g)};
}

std::optional<Config> probe_config(const Safetensors& st);
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

}
