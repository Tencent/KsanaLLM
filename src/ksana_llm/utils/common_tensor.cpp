/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/utils/common_tensor.h"

#include <numeric>
#include <string>

#include "3rdparty/LLM_kernels/csrc/utils/common.h"
#include "ksana_llm/utils/device_utils.h"
#ifdef ENABLE_ACL
#  include "3rdparty/LLM_kernels/csrc/utils/ascend/common.h"
#endif
#include <torch/torch.h>

namespace ksana_llm {

template <int T>
TensorT<T>::TensorT() : device(MEMORY_HOST), dtype(TYPE_INVALID), shape({}) {}

template <int T>
TensorT<T>::TensorT(const MemoryDevice device, const DataType dtype, const std::vector<size_t> shape, int block_id,
                    const std::vector<int64_t>& strides, DataFormat data_format)
    : device(device), dtype(dtype), shape(shape), block_id(block_id), strides(strides), data_format(data_format) {
  InitializeDeviceTensor();
}

template <int T>
TensorT<T>::TensorT(const MemoryDevice device, const DataType dtype, const std::vector<size_t> shape, void* refer_ptr,
                    const std::vector<int64_t>& strides, DataFormat data_format)
    : device(device), dtype(dtype), shape(shape), refer_ptr(refer_ptr), strides(strides), data_format(data_format) {}

template <int T>
size_t TensorT<T>::GetElementNumber() const {
  return std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<size_t>());
}

template <int T>
size_t TensorT<T>::GetTotalBytes() const {
  return GetElementNumber() * GetTypeSize(dtype);
}

template <int T>
std::string TensorT<T>::DeviceToString() const {
  static const std::unordered_map<MemoryDevice, std::string> mem_to_string{{MEMORY_HOST, "host"},
                                                                           {MEMORY_DEVICE, "device"}};
  return mem_to_string.at(device);
}

template <int T>
std::string TensorT<T>::ToString() const {
  std::string memtype_str = DeviceToString();

  static const std::unordered_map<DataType, std::string> type_to_string{
      {TYPE_BOOL, "BOOL"},     {TYPE_UINT8, "UINT8"},     {TYPE_UINT16, "UINT16"},   {TYPE_UINT32, "UINT32"},
      {TYPE_UINT64, "UINT64"}, {TYPE_INT8, "INT8"},       {TYPE_INT16, "INT16"},     {TYPE_INT32, "INT32"},
      {TYPE_INT64, "INT64"},   {TYPE_BF16, "BF16"},       {TYPE_FP16, "FP16"},       {TYPE_FP32, "FP32"},
      {TYPE_FP64, "FP64"},     {TYPE_BYTES, "BYTES"},     {TYPE_INVALID, "INVALID"}, {TYPE_FP8_E4M3, "E4M3"},
      {TYPE_VOID, "VOID"},     {TYPE_POINTER, "POINTER"}, {TYPE_FP8_E5M2, "E5M2"},
  };

  DataType tensor_dtype = GetDeviceTensorDataType();
  if (tensor_dtype == TYPE_INVALID) {
    tensor_dtype = dtype;
  }

  return FormatStr("Tensor[where=%s, dtype=%s, shape=%s, block=%s]", memtype_str.c_str(),
                   type_to_string.at(tensor_dtype).c_str(), Vector2Str(shape).c_str(),
                   std::to_string(block_id).c_str());
}

template <int T>
std::string TensorT<T>::GetNumpyType() const {
  static const std::unordered_map<DataType, std::string> type_map{
      {TYPE_INVALID, "x"}, {TYPE_BOOL, "?"},      {TYPE_BYTES, "b"},    {TYPE_UINT8, "u1"}, {TYPE_UINT16, "u2"},
      {TYPE_UINT32, "u4"}, {TYPE_UINT64, "u8"},   {TYPE_POINTER, "u8"}, {TYPE_INT8, "i1"},  {TYPE_INT16, "i2"},
      {TYPE_INT32, "i4"},  {TYPE_INT64, "i8"},    {TYPE_FP16, "f2"},    {TYPE_BF16, "f4"},  {TYPE_FP32, "f4"},
      {TYPE_FP64, "f8"},   {TYPE_FP8_E4M3, "f4"}, {TYPE_FP8_E5M2, "f4"}};
  return type_map.count(dtype) ? type_map.at(dtype) : "x";
}

c10::ScalarType GetTorchTypeFromDataType(const DataType& data_type) {
  c10::ScalarType torch_type = torch::kFloat32;
  switch (data_type) {
    case TYPE_BF16:
      torch_type = c10::kBFloat16;
      break;
    case TYPE_FP16:
      torch_type = torch::kFloat16;
      break;
    case TYPE_FP32:
      torch_type = torch::kFloat32;
      break;
    case TYPE_INT32:
      torch_type = torch::kInt32;
      break;
#if defined(ENABLE_CUDA)
    case TYPE_INT8:
      torch_type = torch::kInt8;
      break;
    case TYPE_UINT8:
      torch_type = torch::kUInt8;
      break;
#  ifdef ENABLE_FP8_TORCH
    case TYPE_FP8_E4M3:
      torch_type = torch::kFloat8_e4m3fn;
      break;
    case TYPE_FP8_E5M2:
      torch_type = torch::kFloat8_e5m2;
      break;
#  endif
#endif
    default:
      break;
  }
  return torch_type;
}

void CastToFloat32Cpu(void* input, size_t len, const DataType& data_type, const MemoryDevice& memcpy_type,
                      void* output) {
  torch::Tensor cast_tensor;
  if (memcpy_type == MEMORY_HOST) {
    auto options = torch::TensorOptions().dtype(GetTorchTypeFromDataType(data_type));
    cast_tensor = torch::from_blob(input, {len}, options).to(torch::kFloat32);
  } else {
    int device_rank;
    GetDeviceT<DEVICE_TYPE_NVIDIA>(&device_rank);
    auto options = torch::TensorOptions().device(torch::kCUDA, device_rank).dtype(GetTorchTypeFromDataType(data_type));
    cast_tensor = torch::from_blob(input, {len}, options).to(torch::kFloat32).cpu();
  }
  memcpy(output, cast_tensor.data_ptr(), len * sizeof(float));
}

template <int T>
void TensorT<T>::Fill(float f) {
  DeviceSynchronize();
  int device_rank;
  GetDeviceT<DEVICE_TYPE_NVIDIA>(&device_rank);
  auto options = torch::TensorOptions().device(torch::kCUDA, device_rank).dtype(GetTorchTypeFromDataType(dtype));
  void* tensor_data_ptr = GetPtr<void>();
  torch::Tensor cast_tensor = torch::from_blob(tensor_data_ptr, {GetElementNumber()}, options);
  cast_tensor.fill_(f);
  DeviceSynchronize();
}

template <int T>
void TensorT<T>::AssignFromVector(const std::vector<float>& f_vector) {
  DeviceSynchronize();
  int device_rank;
  GetDeviceT<DEVICE_TYPE_NVIDIA>(&device_rank);

  // 检查向量长度与Tensor元素数量是否匹配
  if (f_vector.size() != GetElementNumber()) {
    KLLM_LOG_ERROR << "Vector size does not match tensor element count";
    return;
  }

  // 创建CPU端的Tensor并拷贝数据
  torch::Tensor cpu_tensor =
      torch::from_blob(const_cast<float*>(f_vector.data()), {static_cast<int64_t>(f_vector.size())}, torch::kFloat32);

  // 创建目标GPU Tensor的options
  auto options = torch::TensorOptions().device(torch::kCUDA, device_rank).dtype(GetTorchTypeFromDataType(dtype));

  // 将数据拷贝到GPU Tensor
  void* tensor_data_ptr = GetPtr<void>();
  torch::Tensor gpu_tensor = torch::from_blob(tensor_data_ptr, {GetElementNumber()}, options);
  gpu_tensor.copy_(cpu_tensor.to(options.device()));

  DeviceSynchronize();
}

template <int T>
void TensorT<T>::CastToVector(std::vector<float>& f_vector) {
  f_vector.resize(GetElementNumber());
  DeviceSynchronize();
  CastToFloat32Cpu(GetPtr<void>(), GetElementNumber(), dtype, device, reinterpret_cast<void*>(f_vector.data()));
}

template <int T>
void TensorT<T>::Print(const std::string& name) const {
  std::vector<float> cpu_fp32_data(GetElementNumber());
  DeviceSynchronize();
  CastToFloat32Cpu(GetPtr<void>(), GetElementNumber(), dtype, device, reinterpret_cast<void*>(cpu_fp32_data.data()));
  if (shape.size() != 2) {
    KLLM_LOG_DEBUG << "Tensor::Print shape(" << shape << ") not support now";
    return;
  }
  const size_t row = shape[0], col = shape[1];
  bool row_skip = false, col_skip = false;
  std::string result = ToString();
  result += ", name = <" + name + "> data: \n";
  constexpr size_t kShowNum = 3;
  for (size_t i = 0; i < row; ++i) {
    if (i >= kShowNum && i < row - kShowNum) {
      if (!row_skip) {
        row_skip = true;
        result += "...\n";
      }
      continue;
    }

    for (size_t j = 0; j < col; ++j) {
      if (j >= kShowNum && j < col - kShowNum) {
        if (!col_skip) {
          col_skip = true;
          result += " ... ";
        }
        continue;
      }
      result += std::to_string(cpu_fp32_data[i * col + j]) + ", ";
    }
    col_skip = false;
    result += "\n";
  }
  KLLM_LOG_DEBUG << result;
}

template <int T>
void TensorT<T>::SaveToFile(const std::string& file_path) {
  std::string full_file_path = file_path;
  full_file_path = "/tmp/" + full_file_path;
  KLLM_LOG_DEBUG << fmt::format("Save {} To File {}", ToString(), full_file_path);

  size_t total_size = GetTotalBytes();
  void* cpu_data = malloc(total_size);
  void* cpu_fp32_data = nullptr;
  void* tensor_data_ptr = GetPtr<void>();
  auto memcpy_type = (device == MEMORY_DEVICE) ? MEMCPY_DEVICE_TO_HOST : MEMCPY_HOST_TO_HOST;
  DeviceSynchronize();
  Memcpy(cpu_data, tensor_data_ptr, total_size, memcpy_type);
  if (dtype == TYPE_BF16 || dtype == TYPE_FP8_E4M3 || dtype == TYPE_FP8_E5M2) {
    total_size = GetElementNumber() * sizeof(float);
    cpu_fp32_data = malloc(total_size);

    CastToFloat32Cpu(tensor_data_ptr, GetElementNumber(), dtype, device, cpu_fp32_data);
    free(cpu_data);
    cpu_data = cpu_fp32_data;
  }

  std::filesystem::path dir_path = std::filesystem::path(full_file_path).parent_path();
  if (!std::filesystem::exists(dir_path)) {
    KLLM_LOG_WARNING << fmt::format("Do not exists the saved path {}", dir_path.string());
    std::filesystem::create_directories(dir_path);
  }

  std::ofstream file(full_file_path, std::ios::binary);
  if (!file.is_open()) {
    KLLM_LOG_ERROR << fmt::format("Could not open file {}", full_file_path);
    return;
  }
  // Header of numpy file
  file << "\x93NUMPY";
  uint8_t major_version = 1;
  uint8_t minor_version = 0;
  file.write(reinterpret_cast<const char*>(&major_version), sizeof(uint8_t));
  file.write(reinterpret_cast<const char*>(&minor_version), sizeof(uint8_t));
  std::stringstream header_stream;
  header_stream << "{'descr': '" << GetNumpyType() << "', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < shape.size(); ++i) {
    header_stream << shape[i];
    if (shape.size() == 1 || i < shape.size() - 1) {
      header_stream << ",";
    }
  }
  // header_stream << "1600,";
  header_stream << ")}";
  int base_length = 6 + 4 + header_stream.str().size();
  int pad_length = 16 * ((base_length + 1 + 15) / 16);
  for (int i = 0; i < pad_length - base_length; ++i) {
    header_stream << ((i == pad_length - base_length - 1) ? "\n" : "\x20");
  }
  std::string header = header_stream.str();
  const uint16_t header_len = header.size();
  file.write(reinterpret_cast<const char*>(&header_len), sizeof(uint16_t));
  file << header;

  // Tensor Data
  file.write(reinterpret_cast<const char*>(cpu_data), total_size);
  file.close();
  if (dtype == TYPE_BF16 || dtype == TYPE_FP8_E4M3 || dtype == TYPE_FP8_E5M2) {
    free(cpu_fp32_data);
  } else {
    free(cpu_data);
  }
}

template <int T>
void TensorT<T>::LoadFromFile(const std::string& file_path) {
  KLLM_LOG_DEBUG << fmt::format("Load {} To Tensor {}", file_path, ToString());

  std::vector<size_t> file_data_shape;
  FILE* f_ptr = fopen(file_path.c_str(), "rb");
  if (f_ptr == nullptr) {
    throw std::runtime_error("Could not open file " + file_path);
  }
  uint32_t header_len, start_data;
  llm_kernels::utils::ParseNpyIntro(f_ptr, header_len, start_data);
  llm_kernels::utils::ParseNpyHeader(f_ptr, header_len, file_data_shape);

  const size_t file_elems_num =
      std::accumulate(file_data_shape.begin(), file_data_shape.end(), 1, std::multiplies<size_t>());

  size_t data_size = file_elems_num * GetTypeSize(dtype);

  if (data_size > GetTotalBytes()) {
    KLLM_THROW(fmt::format("LoadFromFile {} {} Bytes is more than tensor's total {} Bytes.", file_path, data_size,
                           GetTotalBytes()));
  }

  void* file_host_data_ptr = malloc(data_size);
  size_t n_elems = fread(file_host_data_ptr, GetTypeSize(dtype), file_elems_num, f_ptr);
  if (n_elems != file_elems_num) {
    KLLM_THROW(fmt::format("LoadFromFile {} to tensor failed.", file_path));
  }
  void* tensor_data_ptr = GetPtr<void>();
  auto memcpy_type = (device == MEMORY_DEVICE) ? MEMCPY_HOST_TO_DEVICE : MEMCPY_HOST_TO_HOST;
  DeviceSynchronize();
  Memcpy(tensor_data_ptr, file_host_data_ptr, data_size, memcpy_type);
  DeviceSynchronize();

  free(file_host_data_ptr);
  fclose(f_ptr);
}

template <int T>
bool TensorT<T>::Equal(const TensorT<T>& other) const {
  if (dtype != other.dtype) {
    return false;
  }
  if (GetTotalBytes() != other.GetTotalBytes()) {
    return false;
  }
  if (device != other.device) {
    return false;
  }
  size_t tensor_size = GetTotalBytes();
  void* host_data_a;
  void* host_data_b;
  bool need_free = false;
  if (device == MEMORY_HOST) {
    host_data_a = GetPtr<void>();
    host_data_b = other.GetPtr<void>();
  } else {
    host_data_a = malloc(tensor_size);
    host_data_b = malloc(tensor_size);
    if (!host_data_a || !host_data_b) {
      free(host_data_a);
      free(host_data_b);
      KLLM_THROW("Failed to allocate memory on host to compare");
    }
    Memcpy(host_data_a, GetPtr<void>(), tensor_size, MEMCPY_DEVICE_TO_HOST);
    Memcpy(host_data_b, other.GetPtr<void>(), tensor_size, MEMCPY_DEVICE_TO_HOST);
    need_free = true;
  }

  bool is_equal = (memcmp(host_data_a, host_data_b, tensor_size) == 0);
  if (need_free) {
    free(host_data_a);
    free(host_data_b);
  }

  return is_equal;
}

template class TensorT<ACTIVE_DEVICE_TYPE>;

template float* TensorT<ACTIVE_DEVICE_TYPE>::GetPtr<float>() const;
template int* TensorT<ACTIVE_DEVICE_TYPE>::GetPtr<int>() const;
template int8_t* TensorT<ACTIVE_DEVICE_TYPE>::GetPtr<int8_t>() const;
template char* TensorT<ACTIVE_DEVICE_TYPE>::GetPtr<char>() const;
template void* TensorT<ACTIVE_DEVICE_TYPE>::GetPtr<void>() const;
template void** TensorT<ACTIVE_DEVICE_TYPE>::GetPtr<void*>() const;

}  // namespace ksana_llm
