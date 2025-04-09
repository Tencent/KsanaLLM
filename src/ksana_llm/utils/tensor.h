/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "c10/core/ScalarType.h"
#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/string_utils.h"

namespace ksana_llm {

// The tensor define, only support contigous memory layout.
class Tensor {
 public:
  // Initialize a empty tensor.
  Tensor() {}

  // Initialize the tensor, if data_ptr is not null, it will be used as data buffer.
  Tensor(MemoryLocation location, DataType dtype, const std::vector<size_t>& shape, int device_id = -1,
         void* data_ptr = nullptr);

  ~Tensor();

 public:
  // Deep clone a new tensor, new memory will be allocated.
  Status Clone(Tensor& new_tensor);

  // Assign other tensor to current,
  Status Assign(const Tensor& src_tensor);

  // Assign from buffer, from either host or device.
  Status Assign(void* buf, MemoryLocation from_location = MemoryLocation::LOCATION_HOST);

  // Free current tensor memory, make it a empty tensor.
  Status Reset();

  // Whether two tensor is equal.
  bool Equal(const Tensor& other) const;

  // Get the element number of this tensor.
  size_t GetElementNumber() const;

  // Get the total bytes of this tensor.
  size_t GetTotalBytes() const;

  // Get pointer of block
  template <typename T>
  inline T* GetPtr() const {
    return reinterpret_cast<T*>(data_ptr);
  }

  // Get tensor meta in string.
  std::string ToString() const;

  // Save to npy format file
  void SaveToNpyFile(const std::string& file_path);

  // Load tensor from npy file.
  void LoadFromNpyFile(const std::string& file_path);

 public:
  // The memory location, host or device.
  MemoryLocation location = MemoryLocation::LOCATION_UNKNOWN;

  // The rank of device, meaningless for host memory.
  int device_id = -1;

  // The data type of current tensor.
  DataType dtype = DataType::TYPE_INVALID;

  // The shape of current tensor.
  std::vector<size_t> shape;

  // The underlying memory address.
  void* data_ptr = nullptr;

  // The data format, for ascend only now.
  DataFormat data_format = DataFormat::FORMAT_DEFAULT;

 private:
  // Free tensor memory.
  void FreeMemory();

  // Allocate tensor memory.
  void AllocateMemory();

  // Get location in string.
  std::string GetLocationString() const;

 private:
  // Whether the data buffer is shared with others, the shared buffer will not be free.
  bool shared_buffer_ = false;

  std::shared_ptr<int> reference_ = nullptr;

 public:
  // TODO(yancyliu): The following number should be removed later.
  // ////////////////////////////////////////////////////////////////
  Tensor* scales = nullptr;
  Tensor* zeros = nullptr;

  // g_idx indicates the scales row number corresponding to each row of weight
  Tensor* g_idx = nullptr;
  // perm is converted from g_idx, perm=torch.argsort(g_idx), perm is used in marlin backend to support gptq-desc
  Tensor* perm = nullptr;

  Tensor* input_scales = nullptr;
  Tensor* weight_scales = nullptr;

  void Fill(float f);

  void AssignFromVector(const std::vector<float>& f_vector);

  void Print(const std::string& name = "") const;
};

c10::ScalarType GetTorchTypeFromDataType(const DataType& data_type);

}  // namespace ksana_llm
