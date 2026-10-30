/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/rotary_embedding/rotary_embedding.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace kunlun {

void RotaryEmbedding::SetConfig(void* cos_sin_cache, const RotaryEmbeddingParam& params) {
  KLLM_CHECK(params.rotary_dim > 0 && params.rotary_dim % 2 == 0 && params.max_position_embeddings > 0);
  KLLM_CHECK(params.base > 0.0f);
  cos_sin_cache_ = cos_sin_cache;
  params_ = params;
  const int half_dim = params.rotary_dim / 2;
  inv_freqs_.resize(half_dim);
  const bool is_yarn = params.rotary_embedding_type == RotaryEmbeddingType::kYarnScaling;
  float low = 0.0f;
  float high = 0.0f;
  if (is_yarn) {
    KLLM_CHECK(params.base > 1.0f && params.scaling_factor > 0.0f);
    KLLM_CHECK(params.original_max_position_embeddings > 0 && params.beta_fast > 0.0f && params.beta_slow > 0.0f);
    constexpr double kTwoPi = 6.2831853071795864769;
    auto correction_dim = [&](float beta) {
      return static_cast<float>(
          params.rotary_dim * std::log(static_cast<float>(params.original_max_position_embeddings) / (beta * kTwoPi)) /
          (2.0f * std::log(params.base)));
    };
    low = std::max(std::floor(correction_dim(params.beta_fast)), 0.0f);
    high = std::min(std::ceil(correction_dim(params.beta_slow)), static_cast<float>(params.rotary_dim) - 1.0f);
  }
  const float ramp_width = low == high ? high + 0.001f - low : high - low;
  for (int i = 0; i < half_dim; ++i) {
    const float pos_freq = std::pow(params.base, static_cast<float>(2 * i) / params.rotary_dim);
    const float extrapolated = 1.0f / pos_freq;
    if (is_yarn) {
      const float interpolated = 1.0f / (params.scaling_factor * pos_freq);
      const float ramp = std::clamp((static_cast<float>(i) - low) / ramp_width, 0.0f, 1.0f);
      const float mask = 1.0f - ramp;
      inv_freqs_[i] = interpolated * (1.0f - mask) + extrapolated * mask;
    } else {
      inv_freqs_[i] = extrapolated;
    }
  }
}

size_t RotaryEmbedding::GetCacheSize(DataType dtype) const {
  KLLM_CHECK(!inv_freqs_.empty());
  KLLM_CHECK(dtype == TYPE_FP32 || dtype == TYPE_FP16 || dtype == TYPE_BF16);
  const size_t num_planes = params_.cache_layout == CosSinCacheLayout::kNeox ? 2 : 1;
  const size_t element_bytes = dtype == TYPE_FP32 ? sizeof(float) : sizeof(uint16_t);
  return num_planes * static_cast<size_t>(params_.max_position_embeddings) * params_.rotary_dim * element_bytes;
}

Status RotaryEmbedding::InitCosSinCache(DataType dtype, Stream& stream,
                                        xpytorch::xpu::api::Context* cast_context) const {
  void* cache = cos_sin_cache_;
  KLLM_CHECK(cache != nullptr && !inv_freqs_.empty());
  if (dtype != TYPE_FP32 && dtype != TYPE_FP16 && dtype != TYPE_BF16) {
    return Status(RET_RUNTIME_FAILED, "Kunlun rotary embedding: unsupported cos/sin cache dtype");
  }
  const size_t num_elements = GetCacheSize(TYPE_FP32) / sizeof(float);
  // Host-converted attention caches need only the destination-sized buffer.
  // Keep FP32 staging for FP32 caches and compressor's device conversion.
  const bool use_fp32_staging = dtype == TYPE_FP32 || cast_context != nullptr;
  std::vector<float> cache_host(use_fp32_staging ? num_elements : 0);
  std::vector<uint16_t> cache_half(use_fp32_staging ? 0 : num_elements);
  auto store_value = [&](size_t index, float value) {
    if (use_fp32_staging) {
      cache_host[index] = value;
    } else {
      cache_half[index] =
          dtype == TYPE_BF16 ? kunlun_host::Fp32ToHalf<bfloat16>(value) : kunlun_host::Fp32ToHalf<float16>(value);
    }
  };
  const int rotary_dim = params_.rotary_dim;
  const int half_dim = rotary_dim / 2;
  const size_t plane_elements = static_cast<size_t>(params_.max_position_embeddings) * rotary_dim;
  for (int pos = 0; pos < params_.max_position_embeddings; ++pos) {
    const size_t row = static_cast<size_t>(pos) * rotary_dim;
    for (int i = 0; i < half_dim; ++i) {
      const float angle = pos * inv_freqs_[i];
      const float cos_val = std::cos(angle) * params_.mscale;
      const float sin_val = std::sin(angle) * params_.mscale;
      if (params_.cache_layout == CosSinCacheLayout::kNeox) {
        store_value(row + i, cos_val);
        store_value(row + half_dim + i, cos_val);
        store_value(plane_elements + row + i, sin_val);
        store_value(plane_elements + row + half_dim + i, sin_val);
      } else {
        store_value(row + i, cos_val);
        store_value(row + half_dim + i, sin_val);
      }
    }
  }

  if (dtype == TYPE_FP32) {
    MemcpyAsync(cache, cache_host.data(), num_elements * sizeof(float), MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);
    return Status();
  }
  if (cast_context != nullptr) {
    Tensor cache_fp32(LOCATION_DEVICE, TYPE_FP32, std::vector<size_t>{num_elements});
    MemcpyAsync(cache_fp32.GetPtr<void>(), cache_host.data(), num_elements * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                stream);
    const int ret = dtype == TYPE_BF16 ? XpuCast<float, bfloat16>(cast_context, cache_fp32.GetPtr<float>(),
                                                                  static_cast<bfloat16*>(cache), num_elements)
                                       : XpuCast<float, float16>(cast_context, cache_fp32.GetPtr<float>(),
                                                                 static_cast<float16*>(cache), num_elements);
    // Complete the upload/cast before releasing the host and temporary device buffers.
    StreamSynchronize(stream);
    if (ret != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun rotary embedding: cos/sin cache cast failed");
    }
    return Status();
  }

  MemcpyAsync(cache, cache_half.data(), num_elements * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE, stream);
  StreamSynchronize(stream);
  return Status();
}

}  // namespace kunlun
}  // namespace ksana_llm
