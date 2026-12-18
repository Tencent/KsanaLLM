/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU port of csrc/kernels/nvidia/basic_kernel_wrapper.cpp free-function entry
points that are referenced unconditionally from the core runtime (cast, permute,
trans_layout). Permute runs during weight loading so needs a real implementation;
cast is only ever same-dtype for Qwen2 greedy inference.

==============================================================================*/

#include "kernels/hygon/basic_kernel_wrapper.h"

#include <fmt/format.h>
#include <hip/hip_runtime.h>

#include <cstring>
#include <vector>

#include "device/hygon/hip_utils.h"
#include "kernels/cast.h"
#include "kernels/permute.h"
#include "kernels/trans_layout.h"
#include "utils/logger.h"

namespace ksana_llm {

// TransLayout is a no-op on row-major GPUs (matches nvidia/trans_layout.cpp:7).
Status TransLayout(Tensor& tensor, Stream& stream, void* /*device_ctx*/) { return Status(); }

// Qwen2 inference only ever asks for CastInplace when source == target (the
// sampler tee'd conversion runs through a dedicated CastLayer instead).
Status CastInplace(Tensor& tensor, const DataType target_dtype, Stream& stream, void* device_ctx, void* workspace_ptr) {
  if (tensor.dtype == target_dtype) {
    return Status();
  }
  KLLM_THROW(fmt::format("DCU CastInplace from {} to {} not supported in Phase-2.", GetTypeString(tensor.dtype),
                         GetTypeString(target_dtype)));
}

namespace {

// Host-side N-D permute that copies `elem_size` bytes per element. Weight
// loading uses Permute once per tensor at startup so an extra device↔host
// round-trip is acceptable here.
void HostPermuteBytes(const uint8_t* in, uint8_t* out, const std::vector<size_t>& in_shape,
                      const std::vector<size_t>& permutation, size_t elem_size) {
  const size_t nd = in_shape.size();
  std::vector<size_t> out_shape(nd);
  for (size_t i = 0; i < nd; ++i) out_shape[i] = in_shape[permutation[i]];

  std::vector<size_t> in_strides(nd, 1), out_strides(nd, 1);
  for (int i = static_cast<int>(nd) - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * in_shape[i + 1];
    out_strides[i] = out_strides[i + 1] * out_shape[i + 1];
  }

  size_t total = 1;
  for (size_t d : in_shape) total *= d;

  std::vector<size_t> out_idx(nd, 0);
  for (size_t linear = 0; linear < total; ++linear) {
    size_t in_linear = 0;
    for (size_t d = 0; d < nd; ++d) {
      in_linear += out_idx[d] * in_strides[permutation[d]];
    }
    std::memcpy(out + linear * elem_size, in + in_linear * elem_size, elem_size);
    for (int d = static_cast<int>(nd) - 1; d >= 0; --d) {
      if (++out_idx[d] < out_shape[d]) break;
      out_idx[d] = 0;
    }
  }
}

}  // namespace

Status Permute(Tensor& input_tensor, Tensor& output_tensor, const std::vector<size_t>& permutation, Stream& stream,
               void* /*device_ctx*/, void* workspace_ptr) {
  const size_t elem_size = GetTypeSize(input_tensor.dtype);
  if (elem_size == 0) {
    KLLM_THROW(fmt::format("DCU Permute: unsupported dtype {}.", GetTypeString(input_tensor.dtype)));
  }
  if (permutation.size() != input_tensor.shape.size()) {
    KLLM_THROW(fmt::format("DCU Permute: permutation rank {} != tensor rank {}.", permutation.size(),
                           input_tensor.shape.size()));
  }

  size_t num_elems = 1;
  for (size_t d : input_tensor.shape) num_elems *= d;
  const size_t bytes = num_elems * elem_size;
  if (bytes == 0) return Status();

  std::vector<uint8_t> host_in(bytes), host_out(bytes);
  hipStream_t s = stream.Get();
  HIP_CHECK(hipMemcpyAsync(host_in.data(), input_tensor.GetPtr<void>(), bytes, hipMemcpyDeviceToHost, s));
  HIP_CHECK(hipStreamSynchronize(s));

  HostPermuteBytes(host_in.data(), host_out.data(), input_tensor.shape, permutation, elem_size);

  HIP_CHECK(hipMemcpyAsync(output_tensor.GetPtr<void>(), host_out.data(), bytes, hipMemcpyHostToDevice, s));
  HIP_CHECK(hipStreamSynchronize(s));
  return Status();
}

}  // namespace ksana_llm
