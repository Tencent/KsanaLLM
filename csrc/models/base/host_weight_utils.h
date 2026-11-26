/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Keep temporary slices on host when device allocations must follow the XPU stack order.
inline MemoryLocation GetWeightStagingLocation() {
#ifdef ENABLE_KUNLUN
  return MemoryLocation::LOCATION_HOST;
#else
  return MemoryLocation::LOCATION_DEVICE;
#endif
}

// Treat each element as bytes so layout changes also support packed/quantized weights.
inline torch::Tensor HostWeightBytes(const Tensor& input) {
  KLLM_CHECK_WITH_INFO(input.location == MemoryLocation::LOCATION_HOST, "Weight must be on host");
  std::vector<int64_t> shape(input.shape.begin(), input.shape.end());
  shape.push_back(GetTypeSize(input.dtype));
  return torch::from_blob(
      input.GetPtr<void>(), shape, [input](void*) {}, torch::kUInt8);
}

inline Tensor OwnHostWeight(torch::Tensor data, DataType dtype, const std::vector<size_t>& shape) {
  auto owner = std::make_shared<torch::Tensor>(data.contiguous());
  return Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, dtype, shape, owner->data_ptr(), owner);
}

inline Tensor PermuteHostWeight(const Tensor& input, const std::vector<size_t>& permutation) {
  KLLM_CHECK_WITH_INFO(permutation.size() == input.shape.size(), "Invalid weight permutation");
  std::vector<int64_t> axes(permutation.begin(), permutation.end());
  std::vector<size_t> shape;
  for (size_t axis : permutation) {
    shape.push_back(input.shape.at(axis));
  }
  axes.push_back(permutation.size());
  return OwnHostWeight(HostWeightBytes(input).permute(axes), input.dtype, shape);
}

inline Tensor SliceHostWeight2D(const Tensor& input, int rank, size_t para_size, size_t axis, bool transpose = false) {
  KLLM_CHECK_WITH_INFO(input.shape.size() == 2 && axis < 2 && rank >= 0 && para_size > 0, "Invalid weight slice");
  const size_t width = DivRoundUp(input.shape[axis], para_size);
  const size_t offset = (rank % para_size) * width;
  const size_t count = offset < input.shape[axis] ? std::min(width, input.shape[axis] - offset) : 0;
  auto data = HostWeightBytes(input);
  auto slice = data.narrow(axis, std::min(offset, input.shape[axis]), count);
  if (count != width) {
    auto shape = data.sizes().vec();
    shape[axis] = width;
    auto padded = torch::zeros(shape, data.options());
    padded.narrow(axis, 0, count).copy_(slice);
    slice = padded;
  }
  std::vector<size_t> shape = input.shape;
  shape[axis] = width;
  if (transpose) {
    slice = slice.transpose(0, 1);
    std::swap(shape[0], shape[1]);
  }
  return OwnHostWeight(slice, input.dtype, shape);
}

inline Tensor CastHostWeight(const Tensor& input, DataType dtype) {
  if (input.dtype == dtype) {
    return input;
  }
  KLLM_CHECK_WITH_INFO(input.location == MemoryLocation::LOCATION_HOST, "Weight must be on host");
  std::vector<int64_t> shape(input.shape.begin(), input.shape.end());
  auto data = torch::from_blob(
      input.GetPtr<void>(), shape, [input](void*) {}, GetTorchTypeFromDataType(input.dtype));
  return OwnHostWeight(data.to(GetTorchTypeFromDataType(dtype)), dtype, input.shape);
}

inline Status LoadHostWeight(const Tensor& input, Tensor& output, Stream& stream) {
  if (input.location != MemoryLocation::LOCATION_HOST) {
    return Status(RET_INVALID_ARGUMENT, "Loading a host weight requires a host input.");
  }
  Tensor device(MemoryLocation::LOCATION_DEVICE, input.dtype, input.shape, nullptr, &stream);
  MemcpyAsync(device.GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  // Generated host buffers must outlive their asynchronous H2D copy.
  StreamSynchronize(stream);
  output = device;
  return Status();
}

inline Status PermuteDeviceWeightViaHost(const Tensor& input, Tensor& output, const std::vector<size_t>& permutation,
                                         Stream& stream) {
  if (input.location != MemoryLocation::LOCATION_DEVICE) {
    return Status(RET_INVALID_ARGUMENT, "Weight permutation requires a device input.");
  }
  Tensor host(MemoryLocation::LOCATION_HOST, input.dtype, input.shape);
  MemcpyAsync(host.GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronize(stream);
  host = PermuteHostWeight(host, permutation);
  return LoadHostWeight(host, output, stream);
}

}  // namespace ksana_llm
