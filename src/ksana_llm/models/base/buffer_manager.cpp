/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/base/buffer_manager.h"

namespace ksana_llm {

Status BufferManager::CreateBufferTensor(Tensor& buf_tensor, const std::vector<size_t> shape, const DataType dtype,
                                         const MemoryLocation location) {
  buf_tensor = Tensor(location, dtype, shape, rank_);
  buffer_tensor_heap_.push_back(buf_tensor);
  total_buffer_size_ += buf_tensor.GetTotalBytes();
  return Status();
}

Status BufferManager::ReleaseBufferTensors() {
  buffer_tensor_heap_.clear();
  total_buffer_size_ = 0ul;
  return Status();
}
}  // namespace ksana_llm
