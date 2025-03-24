/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/base/buffer_manager.h"

namespace ksana_llm {

Status BufferManager::CreateBufferTensor(Tensor& buf_tensor, const std::vector<size_t> shape, const DataType dtype,
                                         const MemoryDevice memory_device) {
  STATUS_CHECK_FAILURE(CreateTensor(buf_tensor, shape, dtype, rank_, memory_device));
  buffer_tensor_heap_.push_back(buf_tensor);
  total_buffer_size_ += buf_tensor.GetTotalBytes();
  return Status();
}

Status BufferManager::ReleaseBufferTensors() {
  for (Tensor& buf_tensor_ptr : buffer_tensor_heap_) {
    if (buf_tensor_ptr.GetElementNumber() > 0) {
      STATUS_CHECK_FAILURE(DestroyTensor(buf_tensor_ptr, rank_));
    }
  }
  buffer_tensor_heap_.clear();
  total_buffer_size_ = 0ul;
  return Status();
}
}  // namespace ksana_llm
