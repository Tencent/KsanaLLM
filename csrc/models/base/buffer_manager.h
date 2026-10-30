/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once
#include <atomic>
#include <mutex>

#include "device/device_types.h"
#include "utils/tensor.h"

namespace ksana_llm {

/**
 * @brief TensorBuffer class manages tensors created by BufferManager::CreateBufferTensor.
 */
class TensorBuffer {
 public:
  TensorBuffer() = default;
  TensorBuffer(const std::string& name, const Tensor& tensor) : name_(name), in_use_(false) { tensors_[0] = tensor; }

  // Get Tensors for layer output, values in tensor will be changed
  std::vector<Tensor>& GetTensors() {
    bool expected = false;
    if (!in_use_.compare_exchange_strong(expected, true)) {
      throw std::runtime_error(name_ + " is in use");
    }
    return tensors_;
  }

  void FreeTensors() {
    bool expected = true;
    if (!in_use_.compare_exchange_strong(expected, false)) {
      throw std::runtime_error(name_ + " is not in use");
    }
  }

  bool IsInUse() const { return in_use_.load(); }
  const std::string& GetName() { return name_; }

  // Read-only, lock-free access to the underlying Tensor for CONSTRUCTION-TIME introspection only
  // (e.g. BufferManager::CreateAliasedBufferTensor reading this buffer's base pointer/capacity to
  // carve a smaller, independent TensorBuffer out of its memory). Deliberately bypasses the
  // in_use_ guard GetTensors()/FreeTensors() enforce for Forward()-time access -- callers must
  // only use this before the model starts serving requests (e.g. from CreateBuffers()), never
  // from inside a layer's Forward(), or they silently race with whoever legitimately holds the
  // lock via CREATE_BUFFER_SCOPE.
  const Tensor& PeekTensor() const { return tensors_[0]; }

 private:
  std::string name_;
  std::vector<Tensor> tensors_{1};   // The managed tensor
  std::atomic<bool> in_use_{false};  // Flag indicating if the tensor is currently in use (atomic for thread safety)
};

class TensorBufferScope {
 public:
  TensorBufferScope(TensorBuffer* buf, const std::string& info) : buf_(buf), tensors_(buf->GetTensors()), info_(info) {}
  ~TensorBufferScope() { buf_->FreeTensors(); }

  std::vector<Tensor>& GetTensors() { return tensors_; }

 private:
  TensorBuffer* buf_;
  std::vector<Tensor>& tensors_;
  std::string info_;
};

#define CREATE_BUFFER_SCOPE(buffer_name, tensor_buffer_name)                                                         \
  TensorBufferScope buffer_name##_scope(tensor_buffer_name, std::string(__FILE__) + ":" + std::to_string(__LINE__)); \
  auto& buffer_name = buffer_name##_scope.GetTensors();

// TODO(robertyuan): in the future, BufferManager handle all buffers usage, other than just creating buffers.
class BufferManager {
 public:
  // Disable a default constructor
  BufferManager() {}

  ~BufferManager() = default;

  void SetRank(int rank) { rank_ = rank; }

  /**
   * @brief Create a TensorBuffer object
   *
   * @param shape The shape of the tensor
   * @param dtype The data type of the tensor
   * @param location The memory location of the tensor
   * @return TensorBuffer* Pointer to the created TensorBuffer, nullptr if creation failed
   */
  TensorBuffer* CreateBufferTensor(const std::string& name, const std::vector<size_t> shape, const DataType dtype,
                                   const MemoryLocation location = MemoryLocation::LOCATION_DEVICE,
                                   Stream* stream = nullptr);

  /**
   * @brief Create a TensorBuffer that ALIASES an existing buffer's device memory at a byte offset,
   * instead of allocating new memory. Only safe when `source` and the returned alias are provably
   * never live (read or written) at the same point in a single Forward() call -- that non-overlap
   * argument is the CALLER's responsibility to establish and document; this method can only check
   * that the alias fits within `source`'s existing capacity, not that the two are never used
   * concurrently.
   *
   * The returned TensorBuffer has its own independent in_use_ lock, separate from `source`'s --
   * CREATE_BUFFER_SCOPE on the alias and on `source` do not block each other. This also means
   * reusing `source` again (through its own name) while an alias is conceptually still "in flight"
   * on the GPU would NOT trip the "already in use" safety net that catches two same-named uses --
   * callers should scope `source`'s own CREATE_BUFFER_SCOPE narrowly, ending right after its last
   * real read/write, so any future code that extends its use past that point fails to compile
   * (undeclared identifier) rather than silently racing with the alias.
   *
   * @param byte_offset Offset into `source`'s memory, in bytes. Must leave enough room for `shape`
   *   (in `dtype`) before `source`'s own capacity ends; checked with KLLM_CHECK_WITH_INFO.
   */
  TensorBuffer* CreateAliasedBufferTensor(const std::string& name, const std::vector<size_t>& shape,
                                          const DataType dtype, TensorBuffer* source, size_t byte_offset);

  /**
   * @brief Release all buffer tensors
   *
   * @return Status Operation status
   */
  Status ReleaseBufferTensors();

  /**
   * @brief Get the total memory used by buffer tensors
   *
   * @return size_t Total memory in bytes
   */
  const size_t GetBufferTensorsMemoryUsed() { return total_buffer_size_; }

 private:
  int rank_;
  size_t total_buffer_size_{0ul};

  // Record all buffer tensors
  std::vector<std::unique_ptr<TensorBuffer>> buffer_tensor_heap_;
};

}  // namespace ksana_llm
