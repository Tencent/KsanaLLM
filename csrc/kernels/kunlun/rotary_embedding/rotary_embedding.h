/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <vector>

#include "device/device_utils.h"
#include "utils/status.h"

namespace xpytorch {
namespace xpu {
namespace api {
class Context;
}  // namespace api
}  // namespace xpu
}  // namespace xpytorch

namespace ksana_llm {
namespace kunlun {

enum class RotaryEmbeddingType { kDefault, kYarnScaling };

enum class CosSinCacheLayout {
  // [max_position_embeddings, rotary_dim], each row [cos_half | sin_half].
  kCosSin,
  // [2, max_position_embeddings, rotary_dim], cos plane followed by sin plane;
  // each plane repeats its half-dimensional values across the full rotary_dim.
  kNeox,
};

// DeepSeek's specialized MLA/compressor kernels consume the compact layout.
inline CosSinCacheLayout GetCosSinCacheLayout(bool use_qk_norm, bool use_deepseek_rope) {
  return use_qk_norm && !use_deepseek_rope ? CosSinCacheLayout::kNeox : CosSinCacheLayout::kCosSin;
}

struct RotaryEmbeddingParam {
  int rotary_dim{0};
  int max_position_embeddings{0};
  float base{10000.0f};
  RotaryEmbeddingType rotary_embedding_type{RotaryEmbeddingType::kDefault};
  float scaling_factor{1.0f};
  int original_max_position_embeddings{8192};
  float beta_fast{32.0f};
  float beta_slow{1.0f};
  float mscale{1.0f};
  bool is_neox{true};
  CosSinCacheLayout cache_layout{CosSinCacheLayout::kCosSin};
};

// Kunlun cos/sin cache initialization, following the NVIDIA SetConfig interface.
// SetConfig binds the caller-owned device buffer and computes its frequencies.
// The configuration selects the compact or fused NeoX cache layout.
class RotaryEmbedding {
 public:
  void SetConfig(void* cos_sin_cache, const RotaryEmbeddingParam& params);

  void* GetCosSinCache() const { return cos_sin_cache_; }
  CosSinCacheLayout GetCosSinCacheLayout() const { return params_.cache_layout; }
  int GetRotaryDim() const { return params_.rotary_dim; }
  bool GetIsNeox() const { return params_.is_neox; }

  size_t GetCacheSize(DataType dtype) const;

  // Initialize and synchronize the cache on stream. Without cast_context,
  // FP16/BF16 use the existing attention host truncation; with cast_context,
  // conversion uses XpuCast, preserving the compressor's device rounding.
  // cast_context must be bound to the same stream.
  Status InitCosSinCache(DataType dtype, Stream& stream, xpytorch::xpu::api::Context* cast_context = nullptr) const;

  // Device memory remains owned by ModelBuffers / the caller.
  void* cos_sin_cache_{nullptr};

 private:
  RotaryEmbeddingParam params_;
  std::vector<float> inv_freqs_;
};

}  // namespace kunlun
}  // namespace ksana_llm
