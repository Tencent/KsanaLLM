/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include "kernels/hygon/aiter_norm_wrapper.h"

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <torch/torch.h>

#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "fmt/format.h"
#include "norm.h"

namespace ksana_llm {
namespace {

at::Tensor FromBlob(const void* ptr, at::IntArrayRef sizes, int device_rank) {
  const auto options = at::TensorOptions().dtype(at::kHalf).device(torch::kCUDA, device_rank);
  return torch::from_blob(const_cast<void*>(ptr), sizes, options);
}

// AITER's CK LayerNorm always reads beta. Ksana's LayerNorm contract permits a
// null bias, so keep one stable zero vector per device/hidden size. Its address
// must remain stable because it can be captured by a HIP graph.
at::Tensor GetZeroBias(int device_rank, int n, hipStream_t stream) {
  using CacheKey = std::pair<int, int>;
  static std::mutex cache_mutex;
  static std::map<CacheKey, at::Tensor> zero_bias_cache;

  std::lock_guard<std::mutex> lock(cache_mutex);
  const CacheKey key{device_rank, n};
  auto it = zero_bias_cache.find(key);
  if (it != zero_bias_cache.end()) return it->second;

  const auto options = at::TensorOptions().dtype(at::kHalf).device(torch::kCUDA, device_rank);
  at::Tensor zero_bias = torch::zeros({n}, options);
  const hipError_t sync_status = hipStreamSynchronize(stream);
  if (sync_status != hipSuccess) {
    throw std::runtime_error(
        fmt::format("failed to initialize AITER LayerNorm zero bias: {}", hipGetErrorString(sync_status)));
  }
  return zero_bias_cache.emplace(key, std::move(zero_bias)).first->second;
}

}  // namespace

bool InvokeAiterLayerNormFp16(const void* input, const void* weight, const void* bias, float epsilon, int m, int n,
                              void* output, hipStream_t stream, std::string* error) {
  try {
    if (m == 0) return true;
    if (input == nullptr || weight == nullptr || output == nullptr || m < 0 || n <= 0) {
      if (error != nullptr) *error = "invalid AITER LayerNorm pointer or shape";
      return false;
    }

    int device_rank = 0;
    const hipError_t device_status = hipGetDevice(&device_rank);
    if (device_status != hipSuccess) {
      if (error != nullptr) {
        *error = fmt::format("hipGetDevice failed: {}", hipGetErrorString(device_status));
      }
      return false;
    }

    auto torch_stream =
        c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const at::NoGradGuard no_grad;

    at::Tensor input_tensor = FromBlob(input, {m, n}, device_rank);
    at::Tensor weight_tensor = FromBlob(weight, {n}, device_rank);
    at::Tensor output_tensor = FromBlob(output, {m, n}, device_rank);
    at::Tensor bias_tensor = bias == nullptr ? GetZeroBias(device_rank, n, stream) : FromBlob(bias, {n}, device_rank);
    std::optional<torch::Tensor> no_x_bias;

    layernorm2d_out(output_tensor, input_tensor, weight_tensor, bias_tensor, epsilon, no_x_bias);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

}  // namespace ksana_llm
