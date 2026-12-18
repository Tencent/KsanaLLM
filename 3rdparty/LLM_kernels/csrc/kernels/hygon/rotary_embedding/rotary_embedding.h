/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU rotary embedding — Phase-2 scaffolding. Only RotaryEmbeddingType::DEFAULT
is supported (Qwen2 uses it). Other variants abort at SetConfig-time.

API mirrors llm_kernels::nvidia::RotaryEmbeddingCuda so attention_layer.h can
keep its existing member shape under an ENABLE_DCU branch.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace hygon {

enum RotaryEmbeddingType {
  DEFAULT,
  LINEAR_SCALING,
  DYNAMIC_NTK_SCALING,
  DYNAMIC_NTK_ALPHA,
  MULTIFREQ_SCALING,
  YARN_SCALING,
  MROPE,
  MROPE_INTERLEAVED,
  XDROPE,
  INTERNLM2_DYNAMIC_NTK_SCALING
};

struct RotaryEmbeddingParam {
  int rotary_dim = 0;
  int max_position_embeddings = 0;
  int query_head_size = 0;
  int key_head_size = 0;
  int num_heads = 0;
  int num_kv_heads = 0;
  int64_t query_stride = 0;
  int64_t key_stride = 0;
  float base = 10000.0f;
  bool is_neox = true;
  bool is_reverse = false;
  hipStream_t stream = nullptr;

  const int64_t* positions = nullptr;
  const int64_t* mask = nullptr;
  int num_tokens_ = 0;

  RotaryEmbeddingType rotary_embedding_type = RotaryEmbeddingType::DEFAULT;
  float scaling_factor = 1.0f;
  float low_freq_factor = 1.0f;
  float high_freq_factor = 4.0f;
  int original_max_position_embeddings = 8192;
  float scaling_alpha = 1.0f;
  const int* mrope_section = nullptr;
  const int* xdrope_section = nullptr;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;
  float mscale = 1.0f;
  float mscale_all_dim = 1.0f;
};

class RotaryEmbeddingHip {
 public:
  template <typename T>
  void SetConfig(void* cos_sin_cache, const int rotary_dim, const int max_position_embeddings, const float base,
                 const int query_head_size, const int key_head_size, const int num_heads, const int num_kv_heads,
                 const int stride_size, const bool is_neox, hipStream_t& stream,
                 const RotaryEmbeddingType rotary_embedding_type = RotaryEmbeddingType::DEFAULT,
                 const float scaling_factor = 1.0f, const float low_freq_factor = 1.0f,
                 const float high_freq_factor = 4.0f, const int original_max_position_embeddings = 8192,
                 const float scaling_alpha = 1.0f, const int* mrope_section = nullptr,
                 const int* xdrope_section = nullptr, const float beta_fast = 32.0f, const float beta_slow = 1.0f,
                 const float mscale = 1.0f, const float mscale_all_dim = 1.0f, const bool use_deepseek_rope = false);

  void SetInput(const int64_t* positions, const int64_t* mask, void* query, void* key, int num_tokens,
                hipStream_t& stream, int64_t query_stride = 0, int64_t key_stride = 0, int query_head_size = 0,
                int key_head_size = 0, bool is_reverse = false);

  template <typename T>
  void Forward();

  // DFlash decode applies per-head Q/K RMSNorm immediately before NeoX RoPE.
  // Fuse both operations into one launch while preserving the BF16 rounding
  // point of the original normalize-then-rotate sequence. Returns false when
  // the configured rotary geometry is not supported by the fused kernel.
  template <typename T>
  bool ForwardQKRmsNorm(const void* query_gamma, const void* key_gamma, float eps);

 private:
  RotaryEmbeddingParam params_;
  void* cos_sin_cache_ = nullptr;
  void* query_ = nullptr;
  void* key_ = nullptr;
};

}  // namespace hygon
}  // namespace llm_kernels
