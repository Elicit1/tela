#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/media.h"
#include "output_name.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

int count_open_fds() {
#if defined(__linux__)
  int n = 0;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/proc/self/fd", ec)) {
    (void)entry;
    ++n;
  }
  return ec ? -1 : n;
#else
  return -1;
#endif
}

std::vector<std::uint8_t> make_pattern_frames(int frames, int w, int h) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t off = ((std::size_t(f) * h + y) * w + x) * 3;
        rgb[off + 0] = static_cast<std::uint8_t>((x * 5 + f * 17 + 11) & 0xFF);
        rgb[off + 1] = static_cast<std::uint8_t>((y * 7 + f * 9 + 23) & 0xFF);
        rgb[off + 2] = static_cast<std::uint8_t>(((x + y) * 3 + f * 13 + 37) & 0xFF);
      }
    }
  }
  return rgb;
}

std::vector<float> make_stereo_sine(int samples, int rate) {
  std::vector<float> pcm(std::size_t(samples) * 2);
  for (int i = 0; i < samples; ++i) {
    const float v = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(rate));
    pcm[2 * std::size_t(i)] = v;
    pcm[2 * std::size_t(i) + 1] = -v;
  }
  return pcm;
}

double rms_audio(const std::vector<float>& pcm) {
  if (pcm.empty()) return 0.0;
  double sum = 0.0;
  for (float v : pcm) sum += double(v) * double(v);
  return std::sqrt(sum / double(pcm.size()));
}

void run_ffmpeg_ok(const std::vector<std::string>& args) {
  os::Process proc(args, false, true, false, true);
  (void)proc.read_all();
  const int rc = proc.finish();
  require(rc == 0, "ffmpeg fixture command failed (rc=" + std::to_string(rc) + "): " + proc.stderr_tail());
}

void check_no_leftover_temps(const fs::path& dir, const char* label) {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    const std::string name = parse::utf8_from_path(entry.path().filename());
    require(name.find(".tela.tmp.") == std::string::npos && name.find(".f32") == std::string::npos,
            std::string(label) + ": leftover temp file " + name);
  }
}

void test_reader_writer_parity_and_audio(const fs::path& dir) {
  constexpr int w = 64, h = 48;
  const engine::VideoEncodeOptions lossless{0, "yuv444p", "libx264", "ultrafast"};

  for (int t : {1, 15, 16, 17, 33}) {
    const std::vector<std::uint8_t> src_rgb = make_pattern_frames(t, w, h);
    const fs::path src_mp4 = dir / ("src_t" + std::to_string(t) + ".mp4");
    tela_outputs src_out{};
    src_out.frames = src_rgb.data();
    src_out.frame_count = t;
    src_out.width = w;
    src_out.height = h;
    engine::write_clip(src_out, src_mp4, lossless, 24.0);

    const engine::Clip mat_clip = engine::read_clip(src_mp4, 0, 0.0);
    require(mat_clip.count == t && mat_clip.width == w && mat_clip.height == h,
            "materialized read_clip shape for t=" + std::to_string(t));

    const fs::path mat_mp4 = dir / ("mat_t" + std::to_string(t) + ".mp4");
    tela_outputs mat_out{};
    mat_out.frames = mat_clip.frames.data();
    mat_out.frame_count = mat_clip.count;
    mat_out.width = mat_clip.width;
    mat_out.height = mat_clip.height;
    engine::write_clip(mat_out, mat_mp4, lossless, 24.0);

    const fs::path stream_mp4 = dir / ("stream_t" + std::to_string(t) + ".mp4");
    const fs::path last_png = dir / ("last_t" + std::to_string(t) + ".png");
    engine::VideoReader reader(src_mp4);
    require(reader.width() == w && reader.height() == h, "VideoReader dims");

    const std::size_t fbytes = os::checked_rgb_bytes(1, h, w);
    std::vector<std::uint8_t> pass1_rgb;
    std::vector<std::uint8_t> frame(fbytes);
    int p1_count = 0;
    while (reader.read_frame(frame.data())) {
      pass1_rgb.insert(pass1_rgb.end(), frame.begin(), frame.end());
      ++p1_count;
    }
    require(p1_count == t && pass1_rgb == mat_clip.frames,
            "Pass-1 VideoReader bit-exact RGB parity for t=" + std::to_string(t));

    reader.reset();
    engine::VideoWriterOptions wopts;
    wopts.encode = lossless;
    wopts.save_last_frame_png = last_png;
    engine::VideoWriter writer(stream_mp4, std::move(wopts));
    writer.open(w, h, t, reader.fps(), {}, reader.fps_num(), reader.fps_den());
    int p2_count = 0;
    std::vector<std::uint8_t> pass2_rgb;
    while (reader.read_frame(frame.data())) {
      pass2_rgb.insert(pass2_rgb.end(), frame.begin(), frame.end());
      writer.write_frame(frame.data());
      ++p2_count;
    }
    reader.close();
    writer.finish();
    require(p2_count == t && pass2_rgb == pass1_rgb,
            "Pass-2 reset() VideoReader bit-exact RGB parity for t=" + std::to_string(t));

    const engine::Clip mat_back = engine::read_clip(mat_mp4, 0, 0.0);
    const engine::Clip stream_back = engine::read_clip(stream_mp4, 0, 0.0);
    require(stream_back.count == t && stream_back.frames == mat_back.frames,
            "VideoReader->VideoWriter bit-exact RGB parity vs read_clip->write_clip for t=" + std::to_string(t));

    const engine::Picture last_pic = engine::read_picture(last_png);
    require(last_pic.width == w && last_pic.height == h &&
                std::memcmp(last_pic.rgb.data(), pass2_rgb.data() + std::size_t(t - 1) * fbytes, fbytes) == 0,
            "save_last_frame_png bit-exact parity for t=" + std::to_string(t));
  }

  const fs::path ntsc_mp4 = dir / "ntsc_30000_1001.mp4";
  const std::vector<std::uint8_t> ntsc_rgb = make_pattern_frames(12, w, h);
  const std::vector<float> pcm = make_stereo_sine(24000, 48000);
  {
    engine::VideoWriter writer(ntsc_mp4, {lossless});
    engine::VideoAudioSource aud{engine::AudioSourceKind::pcm_f32, {}, {}, {pcm.data(), 24000, 48000}};
    writer.open(w, h, 12, 30000.0 / 1001.0, aud, 30000, 1001);
    const std::size_t fbytes = os::checked_rgb_bytes(1, h, w);
    for (int f = 0; f < 12; ++f) writer.write_frame(ntsc_rgb.data() + std::size_t(f) * fbytes);
    writer.finish();
  }
  const engine::ClipProbe ntsc_probe = engine::probe_clip(ntsc_mp4);
  require(ntsc_probe.has_audio && ntsc_probe.audio_codec == "aac", "NTSC fixture probed with AAC audio");
  require(ntsc_probe.fps_num > 0 && ntsc_probe.fps_den > 0 &&
              std::abs(double(ntsc_probe.fps_num) / double(ntsc_probe.fps_den) - 30000.0 / 1001.0) < 0.05,
          "NTSC rational fps preserved");

  const fs::path copied_mp4 = dir / "ntsc_audio_copy.mp4";
  {
    engine::VideoReader reader(ntsc_mp4);
    engine::VideoWriterOptions wopts;
    wopts.encode = lossless;
    wopts.default_audio = {engine::AudioSourceKind::copy_from_file, ntsc_mp4, reader.probe().audio_codec, {}};
    engine::VideoWriter writer(copied_mp4, std::move(wopts));
    writer.open(w, h, 12, reader.fps(), {}, reader.fps_num(), reader.fps_den());
    std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
    while (reader.read_frame(frame.data())) writer.write_frame(frame.data());
    reader.close();
    writer.finish();
  }
  const engine::Clip copied_back = engine::read_clip(copied_mp4, 0, 0.0);
  require(copied_back.count == 12 && copied_back.audio_samples > 0 && rms_audio(copied_back.audio) > 0.05,
          "audio copy_from_file preserved AAC audio in MP4");
  const engine::ClipProbe copied_probe = engine::probe_clip(copied_mp4);
  require(std::abs(copied_probe.fps - 30000.0 / 1001.0) < 0.05, "copied NTSC clip preserved 30000/1001 fps");

  const fs::path pcm_mkv = dir / "pcm_audio.mkv";
  const std::string ffmpeg_bin = engine::require_media_tool("ffmpeg", "streaming_video_io");
  run_ffmpeg_ok({ffmpeg_bin, "-v", "error", "-y", "-i", parse::utf8_from_path(ntsc_mp4), "-c:v", "copy", "-c:a",
                 "pcm_s16le", parse::utf8_from_path(pcm_mkv)});
  const engine::ClipProbe mkv_probe = engine::probe_clip(pcm_mkv);
  require(mkv_probe.has_audio && mkv_probe.audio_codec == "pcm_s16le", "MKV fixture has pcm_s16le audio");

  const fs::path transcoded_mp4 = dir / "pcm_transcoded.mp4";
  {
    engine::VideoReader reader(pcm_mkv);
    engine::VideoWriterOptions wopts;
    wopts.encode = lossless;
    wopts.default_audio = {engine::AudioSourceKind::copy_from_file, pcm_mkv, reader.probe().audio_codec, {}};
    engine::VideoWriter writer(transcoded_mp4, std::move(wopts));
    writer.open(w, h, 12, reader.fps(), {}, reader.fps_num(), reader.fps_den());
    std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
    while (reader.read_frame(frame.data())) writer.write_frame(frame.data());
    reader.close();
    writer.finish();
  }
  const engine::ClipProbe tr_probe = engine::probe_clip(transcoded_mp4);
  const engine::Clip tr_back = engine::read_clip(transcoded_mp4, 0, 0.0);
  require(tr_probe.has_audio && tr_probe.audio_codec == "aac" && tr_back.count == 12 &&
              rms_audio(tr_back.audio) > 0.05,
          "incompatible pcm_s16le audio transcoded cleanly to AAC in MP4");

  check_no_leftover_temps(dir, "parity_and_audio");
}

void test_binary_pipe_control_bytes_and_truncation(const fs::path& dir) {
  if constexpr (os::k_is_windows) return;

  constexpr std::size_t k_total = (std::size_t(192) << 10) + 137;
  std::vector<std::uint8_t> payload(k_total);
  static constexpr std::uint8_t k_ctrl[5] = {0x0A, 0x0D, 0x1A, 0x00, 0xFF};
  for (std::size_t i = 0; i < k_total; ++i) {
    payload[i] = (i % 7 == 0) ? k_ctrl[i % 5] : static_cast<std::uint8_t>((i * 131 + 19) & 0xFF);
  }

  const fs::path bin_file = dir / "binary_pipe_payload.bin";
  {
    std::FILE* fp = os::open_file_write(bin_file);
    require(fp != nullptr && std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size() &&
                std::fclose(fp) == 0,
            "write binary fixture");
  }

  {
    os::Process proc({"/bin/cat", parse::utf8_from_path(bin_file)}, false, true, false, true);
    std::vector<std::uint8_t> got(k_total);
    require(proc.read_exact(got.data(), k_total), "read_exact read full >128 KiB control-byte payload");
    require(got == payload, "binary pipe preserved {0x0A,0x0D,0x1A,0x00,0xFF} bit-exact");
    std::uint8_t extra = 0;
    require(!proc.read_exact(&extra, 1), "read_exact returns false on clean EOF at byte 0");
    require(proc.finish() == 0, "cat exited 0");
  }

  {
    const fs::path echo_out = dir / "binary_pipe_echo.bin";
    os::Process proc({"/bin/sh", "-c", "cat > \"$1\"", "sh", parse::utf8_from_path(echo_out)}, true, false, false,
                     true);
    proc.write_all(payload.data(), payload.size());
    require(proc.finish() == 0, "write_all cat sink exited 0");
    std::ifstream in(echo_out, std::ios::binary);
    std::vector<std::uint8_t> got((std::istreambuf_iterator<char>(in)), {});
    require(got == payload, "write_all preserved binary control bytes bit-exact");
  }

  {
    os::Process proc({"/bin/sh", "-c", "head -c 100 \"$1\"", "sh", parse::utf8_from_path(bin_file)}, false, true, false,
                     true);
    std::vector<std::uint8_t> buf(256);
    const std::string err = error_of([&] { (void)proc.read_exact(buf.data(), buf.size()); });
    require(err.find("truncated") != std::string::npos, "partial EOF throws truncated error: " + err);
    proc.terminate();
  }
}

void test_abort_fd_leaks_and_stderr_deadlock_stress(const fs::path& dir) {
  if constexpr (os::k_is_windows) return;

  const int fd_before = count_open_fds();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 8; ++i) {
    os::Process proc({"/bin/sh", "-c", "while true; do head -c 65536 /dev/zero; done"}, false, true, false, true);
    std::vector<std::uint8_t> blk(4096);
    require(proc.read_exact(blk.data(), blk.size()), "streaming producer emitted first block");
    proc.terminate();
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
  require(elapsed_ms < 2000, "mid-stream abort completed in <2s (got " + std::to_string(elapsed_ms) + " ms)");
  const int fd_after = count_open_fds();
  if (fd_before >= 0 && fd_after >= 0) {
    require(fd_after == fd_before,
            "0 FD leaks across 8 aborted processes (before=" + std::to_string(fd_before) +
                ", after=" + std::to_string(fd_after) + ")");
  }

  {
    os::Process proc({"/bin/sh", "-c", "dd if=/dev/zero bs=4096 count=72 2>/dev/null | tr '\\0' 'E' >&2; printf 'OK'"},
                     false, true, false, true);
    char ok[2]{};
    require(proc.read_exact(ok, 2) && ok[0] == 'O' && ok[1] == 'K', "reader completed despite >256 KiB stderr");
    require(proc.finish() == 0, "stderr stress reader exited 0");
    const std::string tail = proc.stderr_tail();
    require(tail.size() == os::Process::k_max_stderr_bytes && tail.find_first_not_of('E') == std::string::npos,
            "stderr tail bounded at 64 KiB");
  }

  {
    os::Process proc({"/bin/sh", "-c",
                      "dd if=/dev/zero bs=4096 count=72 2>/dev/null | tr '\\0' 'W' >&2; cat > /dev/null"},
                     true, false, false, true);
    std::vector<std::uint8_t> data(std::size_t(128) << 10, 0x42);
    proc.write_all(data.data(), data.size());
    require(proc.finish() == 0, "writer completed despite >256 KiB stderr");
    const std::string tail = proc.stderr_tail();
    require(tail.size() == os::Process::k_max_stderr_bytes && tail.find_first_not_of('W') == std::string::npos,
            "writer stderr tail bounded at 64 KiB");
  }

  {
    const fs::path sentinel_mp4 = dir / "existing_overwrite.mp4";
    check::write_text(sentinel_mp4, "ORIGINAL_GOOD_MP4_BYTES");
    const cli::output_name::Spec ow_spec{sentinel_mp4, {}, {}, false, true};
    {
      cli::output_name::ReservedPath res = cli::output_name::reserve(ow_spec, {});
      engine::VideoWriter writer(res.path(), {{16, "yuv420p", "libx264", "ultrafast"}});
      writer.open(64, 48, 4, 24.0);
      std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, 48, 64), 0x77);
      writer.write_frame(frame.data());
    }
    std::ifstream in(sentinel_mp4, std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(in)), {});
    require(got == "ORIGINAL_GOOD_MP4_BYTES", "aborted VideoWriter left pre-existing --overwrite target intact");

    const fs::path fresh_mp4 = dir / "aborted_fresh.mp4";
    const cli::output_name::Spec fresh_spec{fresh_mp4, {}, {}, false, false};
    {
      cli::output_name::ReservedPath res = cli::output_name::reserve(fresh_spec, {});
      engine::VideoWriter writer(res.path(), {{16, "yuv420p", "libx264", "ultrafast"}});
      writer.open(64, 48, 4, 24.0);
      std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, 48, 64), 0x77);
      writer.write_frame(frame.data());
    }
    std::error_code ec;
    require(!fs::exists(fresh_mp4, ec), "aborted fresh ReservedPath + VideoWriter left no corrupt MP4");
    check_no_leftover_temps(dir, "abort_safety");
  }
}

void test_nvenc_auto_probe_and_cache(const fs::path& dir) {
  if constexpr (os::k_is_windows) return;

  const fs::path log_file = dir / "nvenc_probe.log";
  const fs::path mock_ff = dir / "mock_nvenc_ffmpeg.sh";
  check::write_text(
      mock_ff,
      "#!/bin/sh\n"
      "for a in \"$@\"; do\n"
      "  if [ \"$a\" = \"-encoders\" ]; then\n"
      "    printf ' V....D libx264\\n V....D h264_nvenc\\n'\n"
      "    exit 0\n"
      "  fi\n"
      "done\n"
      "printf '%s\\n' \"$*\" >> \"" +
          parse::utf8_from_path(log_file) +
          "\"\n"
          "is_nvenc=0\n"
          "is_lossless=0\n"
          "is_slow=0\n"
          "for a in \"$@\"; do\n"
          "  if [ \"$a\" = \"h264_nvenc\" ]; then is_nvenc=1; fi\n"
          "  if [ \"$a\" = \"lossless\" ]; then is_lossless=1; fi\n"
          "  if [ \"$a\" = \"112x64\" ]; then is_slow=1; fi\n"
          "done\n"
          "cat > /dev/null\n"
          "if [ \"$is_slow\" = \"1\" ] && [ ! -f \"" +
          parse::utf8_from_path(dir / "slow_done.flag") +
          "\" ]; then\n"
          "  : > \"" +
          parse::utf8_from_path(dir / "slow_done.flag") +
          "\"\n"
          "  sleep 2\n"
          "fi\n"
          "if [ \"$is_nvenc\" = \"1\" ] && [ \"$is_lossless\" = \"1\" ]; then\n"
          "  echo 'nvenc lossless unsupported' >&2\n"
          "  exit 1\n"
          "fi\n"
          "last=\"\"\n"
          "for a in \"$@\"; do last=\"$a\"; done\n"
          "if [ -n \"$last\" ] && [ \"$last\" != \"-\" ]; then : > \"$last\"; fi\n"
          "exit 0\n");
  std::error_code ec;
  fs::permissions(mock_ff, fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec,
                  fs::perm_options::replace, ec);
  check::EnvGuard ff_guard("TELA_FFMPEG", parse::utf8_from_path(mock_ff));

  {
    perf::RunScope scope;
    engine::VideoWriter writer(dir / "gt4096.mp4", {{16, "yuv420p", "auto", "p4"}});
    writer.open(4098, 64, 1, 24.0);
    require(writer.resolved_codec() == "libx264", "width > 4096 fast-path rejects h264_nvenc to libx264");
    const perf::Snapshot snap = perf::state().snapshot();
    require(snap.note_count("nvenc_fallback") == 1, "nvenc_fallback perf note latched on >4096 fallback");
    writer.abort();
  }

  {
    perf::RunScope scope;
    engine::VideoWriter w1(dir / "vbr_ok.mp4", {{16, "yuv420p", "auto", "p4"}});
    w1.open(64, 48, 1, 24.0);
    require(w1.resolved_codec() == "h264_nvenc", "VBR auto probe selects h264_nvenc");
    w1.abort();

    engine::VideoWriter w2(dir / "lossless_fb.mp4", {{0, "yuv444p", "auto", "p4"}});
    w2.open(64, 48, 1, 24.0);
    require(w2.resolved_codec() == "libx264",
            "lossless/yuv444p auto probe uses isolated cache key and falls back to libx264");
    const perf::Snapshot snap = perf::state().snapshot();
    require(snap.note_count("nvenc_fallback") == 1, "nvenc_fallback perf note emitted on probe failure");
    w2.abort();
  }

  {
    perf::RunScope scope;
    std::atomic<bool> cancel{true};
    engine::VideoWriterOptions cancel_opts;
    cancel_opts.encode = {16, "yuv420p", "auto", "p4"};
    cancel_opts.cancel = &cancel;
    engine::VideoWriter w_cancel(dir / "nvenc_cancel.mp4", std::move(cancel_opts));
    const std::string cerr = error_of([&] { w_cancel.open(96, 64, 1, 24.0); });
    require(cerr.find("cancel") != std::string::npos, "cancelled NVENC probe throws cancellation: " + cerr);
    require(perf::state().snapshot().note_count("nvenc_fallback") == 0,
            "cancelled NVENC probe must not emit nvenc_fallback");

    engine::VideoWriter w_after(dir / "nvenc_after_cancel.mp4", {{16, "yuv420p", "auto", "p4"}});
    w_after.open(96, 64, 1, 24.0);
    require(w_after.resolved_codec() == "h264_nvenc",
            "cancelled NVENC probe must not poison cache for subsequent renders");
    w_after.abort();

    std::atomic<bool> mid_cancel{false};
    std::thread canceller([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(80));
      mid_cancel.store(true, std::memory_order_release);
    });
    engine::VideoWriterOptions mid_opts;
    mid_opts.encode = {16, "yuv420p", "auto", "p4"};
    mid_opts.cancel = &mid_cancel;
    engine::VideoWriter w_mid(dir / "nvenc_mid_cancel.mp4", std::move(mid_opts));
    const std::string merr = error_of([&] { w_mid.open(112, 64, 1, 24.0); });
    canceller.join();
    require(merr.find("cancel") != std::string::npos, "mid-probe cancelled NVENC throws cancellation: " + merr);
    require(perf::state().snapshot().note_count("nvenc_fallback") == 0,
            "mid-probe cancelled NVENC must not emit nvenc_fallback");

    engine::VideoWriter w_after_mid(dir / "nvenc_after_mid_cancel.mp4", {{16, "yuv420p", "auto", "p4"}});
    w_after_mid.open(112, 64, 1, 24.0);
    require(w_after_mid.resolved_codec() == "h264_nvenc",
            "mid-probe cancelled NVENC must not poison cache for subsequent renders");
    w_after_mid.abort();
  }

  {
    engine::VideoWriter w_exp(dir / "explicit_nvenc.mp4", {{0, "yuv444p", "h264_nvenc", "p4"}});
    w_exp.open(64, 48, 1, 24.0);
    require(w_exp.resolved_codec() == "h264_nvenc", "explicit h264_nvenc never silently falls back");
    std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, 48, 64), 0x11);
    const std::string err = error_of([&] {
      w_exp.write_frame(frame.data());
      w_exp.finish();
    });
    require(!err.empty(), "explicit h264_nvenc surfaces ffmpeg failure loudly");
  }
}

}

int main() {
  return check::run("streaming_video_io", [] {
    check::ScratchDir scratch("streaming_video_io");
    test_reader_writer_parity_and_audio(scratch.dir);
    test_binary_pipe_control_bytes_and_truncation(scratch.dir);
    test_abort_fd_leaks_and_stderr_deadlock_stress(scratch.dir);
    test_nvenc_auto_probe_and_cache(scratch.dir);
  });
}
