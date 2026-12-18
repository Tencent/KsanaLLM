/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

#include "device/device_utils.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Owns persistent host/device storage. Reserve views in bucket order, then upload
// each bucket with one H2D copy through the hardware-independent device API.
// Reset only after the previous forward has finished using
// the storage (including its asynchronous H2D copies), as for the original metas.
class BatchMetaUpload {
 public:
  struct Capacity {
    Tensor* tensor;
    DataType dtype;
    size_t elements;
  };

  struct Field {
    const Tensor& device;
    const Tensor& host;
  };

  // The caller supplies a byte bound for padding between naturally aligned views.
  void Init(std::initializer_list<Capacity> fields, size_t padding_bytes = 0) {
    size_t bytes = padding_bytes;
    for (const auto& field : fields) bytes += field.elements * GetTypeSize(field.dtype);
    host_ = Tensor(LOCATION_HOST, TYPE_BYTES, {bytes});
    device_ = Tensor(LOCATION_DEVICE, TYPE_BYTES, {bytes});
    std::memset(host_.GetPtr<void>(), 0, bytes);
    // These views retain the existing per-field capacity/cursor bookkeeping.
    // Batch views themselves are reserved contiguously by GetView below.
    for (const auto& field : fields) {
      *field.tensor = Tensor(LOCATION_DEVICE, field.dtype, {field.elements}, device_.GetPtr<void>());
    }
    Reset();
  }

  void Reset(std::initializer_list<Tensor*> tensor_cursors = {}) {
    cursor_ = 0;
    for (Tensor* tensor : tensor_cursors) tensor->shape = {0};
  }

  Tensor GetView(const Tensor& backing, const std::vector<size_t>& shape, Tensor& host) {
    size_t elements = 1;
    for (size_t dim : shape) elements *= dim;
    const size_t alignment = backing.GetDTypeSize();
    // Empty views consume neither data nor padding, including in empty buckets.
    const size_t offset = elements == 0 ? 0 : (cursor_ + alignment - 1) / alignment * alignment;
    KLLM_CHECK_WITH_INFO(offset <= device_.GetTotalBytes(), "BatchMetaUpload cursor exceeds its backing capacity");
    Tensor view = device_.GetView({0}, offset);
    view.dtype = backing.dtype;
    view.shape = shape;
    KLLM_CHECK_WITH_INFO(offset <= device_.GetTotalBytes() && view.GetTotalBytes() <= device_.GetTotalBytes() - offset,
                         "BatchMetaUpload view exceeds its backing capacity");
    if (elements > 0) cursor_ = offset + view.GetTotalBytes();
    host = host_.GetView(view.shape, offset);
    host.dtype = view.dtype;
    return view;
  }

  void Upload(std::initializer_list<Field> fields, Stream& stream) {
    size_t begin = std::numeric_limits<size_t>::max();
    size_t end = 0;
    for (const auto& field : fields) {
      const size_t bytes = field.host.GetTotalBytes();
      if (bytes == 0) continue;
      const size_t offset = field.device.GetPtr<uint8_t>() - device_.GetPtr<uint8_t>();
      KLLM_CHECK_WITH_INFO(field.host.location == LOCATION_HOST && field.device.location == LOCATION_DEVICE &&
                               field.host.dtype == field.device.dtype && bytes <= field.device.GetTotalBytes() &&
                               offset <= cursor_ && bytes <= cursor_ - offset,
                           "BatchMetaUpload field exceeds its reserved view");
      KLLM_CHECK_WITH_INFO(field.host.GetPtr<void>() == host_.GetPtr<uint8_t>() + offset,
                           "Host metadata must be generated directly in its upload slice");
      begin = std::min(begin, offset);
      end = std::max(end, offset + bytes);
    }
    if (end > 0) {
      MemcpyAsync(device_.GetPtr<uint8_t>() + begin, host_.GetPtr<uint8_t>() + begin, end - begin,
                  MEMCPY_HOST_TO_DEVICE, stream);
    }
  }

 private:
  Tensor host_;
  Tensor device_;
  size_t cursor_ = 0;
};

}  // namespace ksana_llm
