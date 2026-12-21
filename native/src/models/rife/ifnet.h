#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/rife/config.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::rife {

struct HeadWeights {
  const __half* cnn_w[4]{};
  const float* cnn_b[4]{};
};

struct ResConvWeights {
  const __half* w = nullptr;
  const float* b = nullptr;
  const float* beta = nullptr;
};

struct BlockWeights {
  const __half* conv0_w[2]{};
  const float* conv0_b[2]{};
  const float* conv0_prelu[2]{};
  std::vector<ResConvWeights> res;
  const __half* last_sub_w[4]{};
  const float* last_b = nullptr;
};

class IfNet {
 public:
  IfNet() = default;
  ~IfNet() noexcept;
  IfNet(const IfNet&) = delete;
  IfNet& operator=(const IfNet&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void load(const Safetensors& st, const Config& cfg, cudaStream_t stream);
  void prepare(int h_in, int w_in, float scale, bool ensemble);
  void release_vram() noexcept;
  void free_scratch() noexcept;

  bool is_loaded() const noexcept { return loaded_; }
  const Config& config() const noexcept { return cfg_; }
  std::size_t vram_mapped_bytes() const noexcept { return weights_arena_.capacity() + scratch_arena_.capacity(); }
  int padded_h() const noexcept { return h_pad_; }
  int padded_w() const noexcept { return w_pad_; }

  void upload_and_encode(int slot, const std::uint8_t* rgb_host, cudaStream_t stream);
  float compute_pair_mad(cudaStream_t stream);
  void swap_slots() noexcept;
  void interpolate_pair(float timestep, float scale, bool ensemble, MaskMode mask_mode, std::uint8_t* dst_rgb_host,
                        cudaStream_t stream);

 private:
  void run_block(int block_idx, int h_s, int w_s, const float* img0, const float* img1, const float* f0,
                 const float* f1, const float* t_plane, const float* mask_in, const float* feat_in,
                 const float* flow_in, float* tmp_out, cudaStream_t stream);
  void run_conv3x3_f16(const __half* src, const __half* w, const float* b, const float* prelu_or_beta,
                       const __half* skip, __half* dst, int c_in, int c_out, int h_in, int w_in, int stride,
                       bool is_resconv, cudaStream_t stream);

  int device_ = 0;
  bool loaded_ = false;
  Config cfg_{};
  HeadWeights head_{};
  std::vector<BlockWeights> blocks_;

  Arena weights_arena_;
  Arena scratch_arena_;

  int h_in_ = 0;
  int w_in_ = 0;
  int h_pad_ = 0;
  int w_pad_ = 0;
  float prep_scale_ = 1.0f;
  bool prep_ensemble_ = false;
  int slot_idx_[2] = {0, 1};

  std::uint8_t* u8_in_ = nullptr;
  std::uint8_t* u8_out_ = nullptr;
  float* mad_dev_ = nullptr;
  float* img_[2]{};
  float* f_[2]{};
  float* head_tmp_ = nullptr;
  float* t_fwd_ = nullptr;
  float* t_rev_ = nullptr;
  float* flow_ = nullptr;
  float* mask_ = nullptr;
  float* feat_ = nullptr;
  float* warped_img0_ = nullptr;
  float* warped_img1_ = nullptr;
  float* wf0_ = nullptr;
  float* wf1_ = nullptr;
  float* out_f32_ = nullptr;
  float* tmp_fwd_ = nullptr;
  float* tmp_rev_ = nullptr;
  float* tmp_s_ = nullptr;
  float* flow_swap_ = nullptr;
  float* mask_neg_ = nullptr;
  __half* blk_in_f16_ = nullptr;
  __half* act_a_ = nullptr;
  __half* act_b_ = nullptr;
  __half* col_buf_ = nullptr;
  __half* gemm_buf_ = nullptr;
  __half* sub_buf_[4]{};
  void* gemm_ws_ = nullptr;
  std::size_t col_cap_elems_ = 0;
  std::size_t gemm_cap_elems_ = 0;
  std::size_t sub_cap_elems_ = 0;
};

}
