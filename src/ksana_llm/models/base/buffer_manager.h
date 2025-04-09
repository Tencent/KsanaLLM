/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/tensor.h"

namespace ksana_llm {

// TODO(robertyuan): in the future, BufferManager handle all buffers usage, other than just creating buffers.
class BufferManager {
 public:
  // Disable a default constructor
  BufferManager() {}

  ~BufferManager() = default;

  void SetRank(int rank) { rank_ = rank; }

  // Create Buffer tensor
  Status CreateBufferTensor(Tensor& buf_tensor, const std::vector<size_t> shape, const DataType dtype,
                            const MemoryLocation location = MemoryLocation::LOCATION_DEVICE);

  // Release all buffer tensors
  Status ReleaseBufferTensors();

  // Log total buffer tensors memory used
  const size_t GetBufferTensorsMemoryUsed() { return total_buffer_size_; }

 private:
  int rank_;
  size_t total_buffer_size_{0ul};

  // Record all buffer used
  std::vector<Tensor> buffer_tensor_heap_;
};

}  // namespace ksana_llm
