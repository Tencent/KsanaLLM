/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/utils/tensor.h"

#include <torch/torch.h>

#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>

#include "3rdparty/LLM_kernels/csrc/utils/common.h"
#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/device_utils.h"
#include "ksana_llm/utils/ret_code.h"
#include "ksana_llm/utils/status.h"

namespace ksana_llm {

Tensor::Tensor(MemoryLocation location, DataType dtype, const std::vector<size_t>& shape, int device_id, void* data_ptr)
    : location(location), device_id(device_id), dtype(dtype), shape(shape), data_ptr(data_ptr) {
  if (shape.empty()) {
    KLLM_THROW("Tensor could not be created with empty shape ");
  }

  if (data_ptr != nullptr) {
    shared_buffer_ = true;
  } else {
    AllocateMemory();
  }

  reference_ = std::make_shared<int>(0);
}

Tensor::~Tensor() {
  // Free underlying memory until no more tensor instances referenced.
  if (reference_.use_count() == 1) {
    Reset();
  }
}

void Tensor::FreeMemory() {
  if (data_ptr != nullptr && !shared_buffer_) {
    if (location == MemoryLocation::LOCATION_HOST) {
      HostFree(data_ptr);
    } else if (location == MemoryLocation::LOCATION_DEVICE) {
      SetDevice(device_id);
      Free(data_ptr);
    }
    data_ptr = nullptr;
  }
}

void Tensor::AllocateMemory() {
  if (data_ptr == nullptr && !shared_buffer_) {
    size_t total_bytes = GetTotalBytes();
    if (location == MemoryLocation::LOCATION_HOST) {
      HostAlloc(&data_ptr, total_bytes);
    } else if (location == MemoryLocation::LOCATION_DEVICE) {
      SetDevice(device_id);
      Malloc(&data_ptr, total_bytes);
    }
  }
}

Status Tensor::Reset() {
  FreeMemory();

  location = MemoryLocation::LOCATION_UNKNOWN;
  device_id = -1;
  dtype = DataType::TYPE_INVALID;
  shape.clear();

  return Status();
}

Status Tensor::Clone(Tensor& new_tensor) {
  if (data_ptr == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Could not clone an empty tensor.");
  }

  if (new_tensor.data_ptr != nullptr) {
    new_tensor.Reset();
  }

  new_tensor.location = location;
  new_tensor.device_id = device_id;
  new_tensor.dtype = dtype;
  new_tensor.shape = shape;

  new_tensor.AllocateMemory();

  size_t total_bytes = GetTotalBytes();
  if (location == MemoryLocation::LOCATION_HOST) {
    memcpy(new_tensor.data_ptr, data_ptr, total_bytes);
  } else if (location == MemoryLocation::LOCATION_DEVICE) {
    SetDevice(device_id);
    Memcpy(&new_tensor.data_ptr, data_ptr, total_bytes, MEMCPY_DEVICE_TO_DEVICE);
  }

  return Status();
}

Status Tensor::Assign(void* buf, MemoryLocation from_location) {
  static std::unordered_map<MemoryLocation, std::unordered_map<MemoryLocation, MemcpyKind>> memcpy_kinds = {
      {MemoryLocation::LOCATION_HOST,
       std::unordered_map<MemoryLocation, MemcpyKind>{
           {MemoryLocation::LOCATION_HOST, MemcpyKind::MEMCPY_HOST_TO_HOST},
           {MemoryLocation::LOCATION_DEVICE, MemcpyKind::MEMCPY_HOST_TO_DEVICE}}},
      {MemoryLocation::LOCATION_DEVICE, std::unordered_map<MemoryLocation, MemcpyKind>{
                                            {MemoryLocation::LOCATION_HOST, MemcpyKind::MEMCPY_DEVICE_TO_HOST},
                                            {MemoryLocation::LOCATION_DEVICE, MemcpyKind::MEMCPY_DEVICE_TO_DEVICE},
                                        }}};

  if (location == MemoryLocation::LOCATION_DEVICE) {
    SetDevice(device_id);
  }

  Memcpy(data_ptr, buf, GetTotalBytes(), memcpy_kinds[from_location][location]);
  return Status();
}

Status Tensor::Assign(const Tensor& src_tensor) {
  if (src_tensor.data_ptr == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Could not assign from an empty tensor.");
  }

  // Free memory if memory size not matched, free memory only if not shared buffer.
  if (data_ptr != nullptr && !shared_buffer_ &&
      (location != src_tensor.location || GetTotalBytes() != src_tensor.GetTotalBytes())) {
    FreeMemory();
  }

  location = src_tensor.location;
  device_id = src_tensor.device_id;
  dtype = src_tensor.dtype;
  shape = src_tensor.shape;

  if (data_ptr == nullptr && !shared_buffer_) {
    AllocateMemory();
  }

  return Assign(src_tensor.data_ptr, src_tensor.location);
}

size_t Tensor::GetElementNumber() const {
  if (shape.empty()) {
    return 0;
  }

  return std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<size_t>());
}

size_t Tensor::GetTotalBytes() const { return GetElementNumber() * GetTypeSize(dtype); }

std::string Tensor::GetLocationString() const {
  static const std::unordered_map<MemoryLocation, std::string> loc_to_string{
      {MemoryLocation::LOCATION_HOST, "host"}, {MemoryLocation::LOCATION_DEVICE, "device"}};
  return loc_to_string.at(location);
}

std::string Tensor::ToString() const {
  static const std::unordered_map<DataType, std::string> dtype_to_string{
      {TYPE_BOOL, "BOOL"},     {TYPE_UINT8, "UINT8"},     {TYPE_UINT16, "UINT16"},   {TYPE_UINT32, "UINT32"},
      {TYPE_UINT64, "UINT64"}, {TYPE_INT8, "INT8"},       {TYPE_INT16, "INT16"},     {TYPE_INT32, "INT32"},
      {TYPE_INT64, "INT64"},   {TYPE_BF16, "BF16"},       {TYPE_FP16, "FP16"},       {TYPE_FP32, "FP32"},
      {TYPE_FP64, "FP64"},     {TYPE_BYTES, "BYTES"},     {TYPE_INVALID, "INVALID"}, {TYPE_FP8_E4M3, "E4M3"},
      {TYPE_VOID, "VOID"},     {TYPE_POINTER, "POINTER"}, {TYPE_FP8_E5M2, "E5M2"},
  };

  std::string loc_str = GetLocationString();
  return FormatStr("Tensor[where=%s, dtype=%s, shape=%s]", loc_str.c_str(), dtype_to_string.at(dtype).c_str(),
                   Vector2Str(shape).c_str());
}

std::string GetNumpyType(DataType dtype) {
  static const std::unordered_map<DataType, std::string> type_map{
      {TYPE_INVALID, "x"}, {TYPE_BOOL, "?"},      {TYPE_BYTES, "b"},    {TYPE_UINT8, "u1"}, {TYPE_UINT16, "u2"},
      {TYPE_UINT32, "u4"}, {TYPE_UINT64, "u8"},   {TYPE_POINTER, "u8"}, {TYPE_INT8, "i1"},  {TYPE_INT16, "i2"},
      {TYPE_INT32, "i4"},  {TYPE_INT64, "i8"},    {TYPE_FP16, "f2"},    {TYPE_BF16, "f4"},  {TYPE_FP32, "f4"},
      {TYPE_FP64, "f8"},   {TYPE_FP8_E4M3, "f4"}, {TYPE_FP8_E5M2, "f4"}};
  return type_map.count(dtype) ? type_map.at(dtype) : "x";
}

bool Tensor::Equal(const Tensor& other) const {
  if (dtype != other.dtype) {
    return false;
  }

  if (GetTotalBytes() != other.GetTotalBytes()) {
    return false;
  }

  if (location != other.location) {
    return false;
  }

  void* host_data_a = nullptr;
  void* host_data_b = nullptr;

  bool need_free = false;
  size_t total_bytes = GetTotalBytes();
  if (location == MemoryLocation::LOCATION_HOST) {
    host_data_a = data_ptr;
    host_data_b = other.data_ptr;
  } else if (location == MemoryLocation::LOCATION_DEVICE) {
    host_data_a = malloc(total_bytes);
    host_data_b = malloc(total_bytes);

    SetDevice(device_id);
    Memcpy(host_data_a, data_ptr, total_bytes, MEMCPY_DEVICE_TO_HOST);
    SetDevice(other.device_id);
    Memcpy(host_data_b, other.data_ptr, total_bytes, MEMCPY_DEVICE_TO_HOST);
    need_free = true;
  }

  bool is_equal = (memcmp(host_data_a, host_data_b, total_bytes) == 0);
  if (need_free) {
    free(host_data_a);
    free(host_data_b);
  }

  return is_equal;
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

void CastToFloat32Cpu(void* input, size_t len, DataType data_type, MemoryLocation location, void* output) {
  torch::Tensor cast_tensor;
  if (location == MemoryLocation::LOCATION_HOST) {
    auto options = torch::TensorOptions().dtype(GetTorchTypeFromDataType(data_type));
    cast_tensor = torch::from_blob(input, {static_cast<int64_t>(len)}, options).to(torch::kFloat32);
  } else {
    int device_rank;
    GetDeviceT<DEVICE_TYPE_NVIDIA>(&device_rank);
    auto options = torch::TensorOptions().device(torch::kCUDA, device_rank).dtype(GetTorchTypeFromDataType(data_type));
    cast_tensor = torch::from_blob(input, {static_cast<int64_t>(len)}, options).to(torch::kFloat32).cpu();
  }
  memcpy(output, cast_tensor.data_ptr(), len * sizeof(float));
}

void Tensor::Fill(float f) {
  DeviceSynchronize();
  int device_rank;
  GetDeviceT<DEVICE_TYPE_NVIDIA>(&device_rank);
  auto options = torch::TensorOptions().device(torch::kCUDA, device_rank).dtype(GetTorchTypeFromDataType(dtype));
  void* tensor_data_ptr = GetPtr<void>();
  torch::Tensor cast_tensor = torch::from_blob(tensor_data_ptr, {static_cast<int64_t>(GetElementNumber())}, options);
  cast_tensor.fill_(f);
  DeviceSynchronize();
}

void Tensor::AssignFromVector(const std::vector<float>& f_vector) {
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
  torch::Tensor gpu_tensor = torch::from_blob(tensor_data_ptr, {static_cast<int64_t>(GetElementNumber())}, options);
  gpu_tensor.copy_(cpu_tensor.to(options.device()));

  DeviceSynchronize();
}

void Tensor::Print(const std::string& name) const {
  std::vector<float> cpu_fp32_data(GetElementNumber());
  DeviceSynchronize();
  CastToFloat32Cpu(GetPtr<void>(), GetElementNumber(), dtype, location, reinterpret_cast<void*>(cpu_fp32_data.data()));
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

void Tensor::SaveToNpyFile(const std::string& file_path) {
  std::string full_file_path = file_path;
  KLLM_LOG_DEBUG << fmt::format("Save {} To File {}", ToString(), full_file_path);

  size_t total_size = GetTotalBytes();
  void* cpu_data = malloc(total_size);
  void* cpu_fp32_data = nullptr;
  void* tensor_data_ptr = GetPtr<void>();
  auto memcpy_type = (location == MemoryLocation::LOCATION_DEVICE) ? MEMCPY_DEVICE_TO_HOST : MEMCPY_HOST_TO_HOST;

  if (location == MemoryLocation::LOCATION_DEVICE) {
    SetDevice(device_id);
  }
  DeviceSynchronize();
  Memcpy(cpu_data, tensor_data_ptr, total_size, memcpy_type);
  if (dtype == TYPE_BF16 || dtype == TYPE_FP8_E4M3 || dtype == TYPE_FP8_E5M2) {
    total_size = GetElementNumber() * sizeof(float);
    cpu_fp32_data = malloc(total_size);

    CastToFloat32Cpu(tensor_data_ptr, GetElementNumber(), dtype, location, cpu_fp32_data);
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
  header_stream << "{'descr': '" << GetNumpyType(dtype) << "', 'fortran_order': False, 'shape': (";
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

void Tensor::LoadFromNpyFile(const std::string& file_path) {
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
  auto memcpy_type = (location == MemoryLocation::LOCATION_DEVICE) ? MEMCPY_HOST_TO_DEVICE : MEMCPY_HOST_TO_HOST;

  SetDevice(device_id);
  DeviceSynchronize();
  Memcpy(data_ptr, file_host_data_ptr, data_size, memcpy_type);
  DeviceSynchronize();

  free(file_host_data_ptr);
  fclose(f_ptr);
}

}  // namespace ksana_llm
