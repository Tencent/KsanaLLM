/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/buffer_manager.h"

#include <functional>
#include <numeric>

#include "utils/logger.h"

namespace ksana_llm {

TensorBuffer* BufferManager::CreateBufferTensor(const std::string& name, const std::vector<size_t> shape,
                                                const DataType dtype, const MemoryLocation location, Stream* stream) {
  // Create a tensor with the specified parameters
  Tensor tensor(location, dtype, shape, nullptr, stream, name);

  // Create a TensorBuffer to manage the tensor
  auto buffer = std::make_unique<TensorBuffer>(name, tensor);

  // Update the total buffer size
  total_buffer_size_ += tensor.GetTotalBytes();

  // Add the buffer to the heap and return a pointer to it
  TensorBuffer* buffer_ptr = buffer.get();
  buffer_tensor_heap_.push_back(std::move(buffer));

  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Create Buffer[{}]: {:p} {}MB", rank_, name, tensor.GetPtr<void>(),
                                tensor.GetTotalBytes() / 1024 / 1024);
  return buffer_ptr;
}

TensorBuffer* BufferManager::CreateAliasedBufferTensor(const std::string& name, const std::vector<size_t>& shape,
                                                       const DataType dtype, TensorBuffer* source,
                                                       size_t byte_offset) {
  const Tensor& source_tensor = source->PeekTensor();
  // Total bytes the requested shape+dtype needs, computed without constructing a Tensor (shape's
  // element count times dtype's byte size -- the same arithmetic Tensor::GetTotalBytes() itself
  // performs).
  const size_t alias_bytes = std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<>()) *
                             GetTypeSize(dtype);
  KLLM_CHECK_WITH_INFO(
      byte_offset + alias_bytes <= source_tensor.GetTotalBytes(),
      fmt::format("CreateAliasedBufferTensor[{}]: alias of {} bytes at offset {} does not fit within source[{}]'s "
                  "{} total bytes",
                  name, alias_bytes, byte_offset, source->GetName(), source_tensor.GetTotalBytes()));

  // data_ptr != nullptr makes Tensor's constructor treat this as a view into caller-owned memory
  // (is_shared_buffer_ = true): it neither allocates nor, on destruction, frees anything here --
  // `source`'s own Tensor remains the sole owner of the underlying device allocation.
  void* alias_ptr = reinterpret_cast<uint8_t*>(source_tensor.GetPtr<void>(/*check_empty=*/false)) + byte_offset;
  Tensor alias_tensor(source_tensor.location, dtype, shape, alias_ptr, nullptr, name);

  auto buffer = std::make_unique<TensorBuffer>(name, alias_tensor);
  // Not added to total_buffer_size_: this is a view into memory `source` already accounted for,
  // not a new allocation.
  TensorBuffer* buffer_ptr = buffer.get();
  buffer_tensor_heap_.push_back(std::move(buffer));

  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Create Aliased Buffer[{}]: {:p} (offset {} into [{}]), {}MB", rank_, name,
                                alias_ptr, byte_offset, source->GetName(), alias_bytes / 1024 / 1024);
  return buffer_ptr;
}

Status BufferManager::ReleaseBufferTensors() {
  buffer_tensor_heap_.clear();
  total_buffer_size_ = 0ul;
  return Status();
}

}  // namespace ksana_llm
