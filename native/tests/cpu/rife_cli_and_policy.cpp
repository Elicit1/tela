#include "check.h"

#include "render_spec.h"
#include "engine/options.h"
#include "models/rife/config.h"
#include "models/rife/options.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() /
          (std::string("tela_test_") + name + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void test_parse_interpolator_spec() {
  {
    const auto s = engine::parse_interpolator_spec(
        "interpolate", "/mnt/models/rife_v4.26_fp16.safetensors:x4:scale=0.5:scene-thresh=0.15:ensemble:mask-mode=accum");
    require(s.checkpoint == fs::path("/mnt/models/rife_v4.26_fp16.safetensors"), "linux abs rife path");
    require(s.scale && *s.scale == 4.0f, "multiplier x4");
    require(s.params.size() == 4, "4 modifier params");
    engine::Options opts;
    opts.interpolator = s;
    const auto ro = models::rife::parse(opts);
    require(ro.multiplier == 4, "parsed multiplier 4");
    require(ro.scale == 0.5f, "parsed scale 0.5");
    require(ro.scene_thresh == 0.15f, "parsed scene-thresh 0.15");
    require(ro.ensemble, "parsed ensemble flag");
    require(ro.mask_mode_override && *ro.mask_mode_override == models::rife::MaskMode::accum, "parsed mask-mode accum");
  }

  {
    const auto s = engine::parse_interpolator_spec("interpolate", R"(D:\models\rife.safetensors:x2)");
    require(s.checkpoint.string() == R"(D:\models\rife.safetensors)", "win drive path");
    require(s.scale && *s.scale == 2.0f, "win multiplier x2");
  }

  require(!error_of([] { (void)engine::parse_interpolator_spec("interpolate", "rife:x2:x4"); }).empty(), "dup mult");
  require(!error_of([] { (void)engine::parse_interpolator_spec("interpolate", "rife:ensemble:ensemble"); }).empty(),
          "dup flag");
  require(!error_of([] { (void)engine::parse_interpolator_spec("interpolate", "rife:x0"); }).empty(), "non-pos mult");

  for (std::string_view bad : {
           "rife:x2.5",
           "rife:x1",
           "rife:x32",
           "rife:x2:scale=0.1",
           "rife:x2:scene-thresh=1.5",
           "rife:x2:mask-mode=bogus",
           "rife:x2:unknown=1",
       }) {
    engine::Options opts;
    opts.interpolator = engine::parse_interpolator_spec("interpolate", bad);
    require(!error_of([&] { (void)models::rife::parse(opts); }).empty(),
            "rife parse rejects " + std::string(bad));
  }
}

void test_geometry_and_rational_fps() {
  require(models::rife::pad_multiple_for_scale(1.0f) == 64, "pad 64 at scale 1.0");
  require(models::rife::pad_multiple_for_scale(0.5f) == 128, "pad 128 at scale 0.5");
  require(models::rife::pad_multiple_for_scale(0.25f) == 256, "pad 256 at scale 0.25");
  require(models::rife::padded_dim(720, 64) == 768, "720 -> 768");
  require(models::rife::padded_dim(1080, 64) == 1088, "1080 -> 1088");
  require(models::rife::padded_dim(1920, 64) == 1920, "1920 -> 1920");

  const auto [n1, d1] = models::rife::scale_rational_fps(24000, 1001, 2);
  require(n1 == 48000 && d1 == 1001, "23.976 x2 -> 48000/1001");
  const auto [n2, d2] = models::rife::scale_rational_fps(30, 1, 4);
  require(n2 == 120 && d2 == 1, "30 x4 -> 120/1");
  const auto [n3, d3] = models::rife::scale_rational_fps(24, 2, 2);
  require(n3 == 24 && d3 == 1, "gcd reduced");
  require(models::rife::k_min_vram_bytes >= (static_cast<std::size_t>(1536) << 20),
          "rife min_vram_bytes covers 1080p ensemble scratch");
}

void test_http_security_and_auto_preset_suppression() {
  cli::RenderSpec spec;
  cli::apply_spec_field(spec, "interpolate", "rife_v4.26_fp16.safetensors:x2:ensemble", cli::SpecPolicy::http_upload);
  require(!spec.options.empty(), "bare interpolator accepted over HTTP");

  for (std::string_view bad : {
           "../evil.safetensors:x2",
           "/abs/evil.safetensors:x2",
           R"(C:evil.safetensors:x2)",
       }) {
    cli::RenderSpec s2;
    require(!error_of([&] { cli::apply_spec_field(s2, "interpolate", bad, cli::SpecPolicy::http_upload); }).empty(),
            "HTTP traversal rejected: " + std::string(bad));
  }

  TempDir td("rife_preset");
  const fs::path fake_preset = td.dir / "default.txt";
  {
    std::FILE* fp = os::open_file_write(fake_preset);
    const char* txt = "checkpoint=h3_default.safetensors\nsteps=8\n";
    std::fwrite(txt, 1, std::strlen(txt), fp);
    std::fclose(fp);
  }

  const std::string_view pair = "interpolate=rife:x2";
  const engine::Options parsed = engine::parse_with_auto_preset(std::span(&pair, 1), {}, true, fake_preset);
  require(parsed.preset.empty(), "standalone interpolate suppresses auto preset");
  require(parsed.checkpoint.empty(), "standalone interpolate leaves checkpoint empty");
  require(parsed.interpolator.has_value(), "interpolator option retained");

  cli::ServeOptionPolicy pol;
  const std::vector<std::string> interp_opts = {"interpolate=rife:x2"};
  cli::partition_startup_options(interp_opts, pol, fake_preset);
  require(pol.default_preset_options.empty(), "standalone interpolate suppresses serve default_preset");

  pol.startup_checkpoint = "/models/rife_v4.26_fp16.safetensors";
  pol.startup_family = "rife";
  pol.startup_is_interpolator = true;
  const auto eff = cli::build_effective_options(pol, pol.startup_checkpoint, "rife", {});
  for (const std::string& o : eff) {
    require(!o.starts_with("checkpoint="), "must not re-emit checkpoint=<rife>");
  }
}

}

int main() {
  test_parse_interpolator_spec();
  test_geometry_and_rational_fps();
  test_http_security_and_auto_preset_suppression();
  std::printf("rife_cli_and_policy: PASS\n");
  return 0;
}
