/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/model_perf_tensor_saver.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "device/device_types.h"
#include "utils/memory_utils.h"

namespace ksana_llm {
namespace {

std::string Sanitize(const std::string& value) {
  std::string result = value;
  for (char& ch : result) {
    if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' || ch == '-' || ch == '_')) ch = '_';
  }
  return result.empty() ? "unnamed" : result;
}

float HalfToFloat(uint16_t bits) {
  const uint32_t sign = (bits & 0x8000u) << 16;
  const uint32_t exponent = bits & 0x7c00u;
  const uint32_t mantissa = bits & 0x03ffu;
  uint32_t result;
  if (exponent == 0) {
    if (mantissa == 0) {
      result = sign;
    } else {
      uint32_t mant = mantissa;
      int exp = -1;
      do {
        ++exp;
        mant <<= 1;
      } while ((mant & 0x0400u) == 0);
      mant &= 0x03ffu;
      result = sign | static_cast<uint32_t>(127 - 15 - exp) << 23 | (mant << 13);
    }
  } else if (exponent == 0x7c00u) {
    result = sign | 0x7f800000u | (mantissa << 13);
  } else {
    result = sign | ((exponent >> 10) + 112u) << 23 | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &result, sizeof(value));
  return value;
}

double ReadValue(const uint8_t* data, DataType dtype, size_t index) {
  const size_t offset = index * GetTypeSize(dtype);
  switch (dtype) {
    case TYPE_FP32: {
      float value;
      std::memcpy(&value, data + offset, sizeof(value));
      return static_cast<double>(value);
    }
    case TYPE_FP64: {
      double value;
      std::memcpy(&value, data + offset, sizeof(value));
      return value;
    }
    case TYPE_BF16: {
      uint16_t bits;
      std::memcpy(&bits, data + offset, sizeof(bits));
      uint32_t fp32_bits = static_cast<uint32_t>(bits) << 16;
      float value;
      std::memcpy(&value, &fp32_bits, sizeof(value));
      return value;
    }
    case TYPE_FP16: {
      uint16_t bits;
      std::memcpy(&bits, data + offset, sizeof(bits));
      return HalfToFloat(bits);
    }
    case TYPE_INT8:
      return static_cast<double>(static_cast<int8_t>(data[offset]));
    case TYPE_UINT8:
      return static_cast<double>(data[offset]);
    case TYPE_INT16: {
      int16_t value;
      std::memcpy(&value, data + offset, sizeof(value));
      return value;
    }
    case TYPE_UINT16: {
      uint16_t value;
      std::memcpy(&value, data + offset, sizeof(value));
      return value;
    }
    case TYPE_INT32: {
      int32_t value;
      std::memcpy(&value, data + offset, sizeof(value));
      return value;
    }
    case TYPE_UINT32: {
      uint32_t value;
      std::memcpy(&value, data + offset, sizeof(value));
      return value;
    }
    case TYPE_INT64: {
      int64_t value;
      std::memcpy(&value, data + offset, sizeof(value));
      return static_cast<double>(value);
    }
    case TYPE_UINT64: {
      uint64_t value;
      std::memcpy(&value, data + offset, sizeof(value));
      return static_cast<double>(value);
    }
    case TYPE_BOOL: {
      bool value;
      std::memcpy(&value, data + offset, sizeof(value));
      return value ? 1.0 : 0.0;
    }
    default:
      throw std::runtime_error("txt tensor saving does not support dtype " + GetTypeString(dtype));
  }
}

std::string ShapeString(const std::vector<size_t>& shape) {
  std::ostringstream out;
  out << "<";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out << ",";
    out << shape[i];
  }
  out << ">";
  return out.str();
}

void WriteU64(std::ofstream& file, uint64_t value) {
  uint8_t bytes[8];
  for (size_t i = 0; i < 8; ++i) bytes[i] = static_cast<uint8_t>((value >> (i * 8)) & 0xffu);
  file.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

}  // namespace

ModelPerfTensorSaver::ModelPerfTensorSaver(ModelPerfTensorSaveContext context) : context_(std::move(context)) {
  if (!context_.enabled) return;
  if (context_.output_dir.empty()) throw std::runtime_error("ModelPerf tensor output directory is empty");
  if (context_.format != "txt" && context_.format != "safetensors") {
    throw std::runtime_error("Unsupported ModelPerf tensor format: " + context_.format);
  }
  if (context_.txt_elemt_size == 0) throw std::runtime_error("saved_tensor_txt_elemt_size must be positive");
  std::filesystem::create_directories(std::filesystem::path(context_.output_dir));
}

std::string ModelPerfTensorSaver::BuildPath(const std::string& layer_name, const std::string& tensor_name,
                                            const std::string& extension) const {
  const std::filesystem::path rank_dir =
      std::filesystem::path(context_.output_dir) / ("rank" + std::to_string(context_.rank));
  std::filesystem::create_directories(rank_dir);
  const std::string filename = Sanitize(context_.batch_id) + "_" + std::to_string(context_.round) + "_" +
                               Sanitize(layer_name) + "_" + Sanitize(tensor_name) + extension;
  return (rank_dir / filename).string();
}

void ModelPerfTensorSaver::Save(const Tensor& tensor, const std::string& layer_name, const std::string& tensor_name) {
  if (!context_.enabled) return;
  if (tensor_name == "topk_expert_ids" || tensor_name == "topk_expert_weights") {
    SaveTopKComponent(tensor, layer_name, tensor_name);
    return;
  }
  ValidateCanonicalTensor(tensor, tensor_name);
  const std::string key = context_.batch_id + ":" + std::to_string(context_.round) + ":" +
                          std::to_string(context_.rank) + ":" + layer_name + ":" + tensor_name;
  if (!written_keys_.insert(key).second) {
    throw std::runtime_error("Duplicate ModelPerf tensor output key: " + key);
  }
  // Ensure asynchronous device work producing the tensor is complete before copying it.
  DeviceSynchronize();
  const std::string extension = context_.format == "txt" ? ".txt" : ".safetensors";
  const std::string path = BuildPath(layer_name, tensor_name, extension);
  if (context_.format == "txt") {
    SaveTxt(tensor, path);
  } else {
    SaveSafeTensors(tensor, path, layer_name, tensor_name);
  }
}

void ModelPerfTensorSaver::SaveTopKComponent(const Tensor& tensor, const std::string& layer_name,
                                             const std::string& tensor_name) {
  DeviceSynchronize();
  if (tensor.shape.size() != 2) {
    throw std::runtime_error("Invalid shape for top-k tensor: " + tensor_name + ": " + ShapeString(tensor.shape));
  }
  if ((!pending_topk_.shape.empty() && pending_topk_.shape != tensor.shape) ||
      (!pending_topk_.layer_name.empty() && pending_topk_.layer_name != layer_name)) {
    throw std::runtime_error("Mismatched top-k diagnostic tensors for " + layer_name);
  }
  pending_topk_.shape = tensor.shape;
  pending_topk_.layer_name = layer_name;
  const size_t bytes = tensor.GetTotalBytes();
  std::vector<uint8_t>* destination = tensor_name == "topk_expert_ids" ? &pending_topk_.ids : &pending_topk_.weights;
  destination->resize(bytes);
  const auto memcpy_type =
      tensor.location == MemoryLocation::LOCATION_DEVICE ? MEMCPY_DEVICE_TO_HOST : MEMCPY_HOST_TO_HOST;
  Memcpy(destination->data(), tensor.GetPtr<void>(), bytes, memcpy_type);
  if (tensor_name == "topk_expert_ids") {
    pending_topk_.has_ids = true;
    pending_topk_.ids_dtype = tensor.dtype;
  } else {
    pending_topk_.has_weights = true;
    pending_topk_.weights_dtype = tensor.dtype;
  }
  if (pending_topk_.has_ids && pending_topk_.has_weights) FlushTopK(layer_name);
}

void ModelPerfTensorSaver::FlushTopK(const std::string& layer_name) {
  if (pending_topk_.shape.size() != 2 || pending_topk_.ids_dtype != TYPE_INT32 ||
      pending_topk_.weights_dtype != TYPE_FP32) {
    throw std::runtime_error("Unsupported top-k diagnostic dtype or shape");
  }
  const size_t rows = pending_topk_.shape[0];
  const size_t cols = pending_topk_.shape[1];
  auto* ids = reinterpret_cast<int32_t*>(pending_topk_.ids.data());
  auto* weights = reinterpret_cast<float*>(pending_topk_.weights.data());
  for (size_t row = 0; row < rows; ++row) {
    std::vector<size_t> order(cols);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t lhs, size_t rhs) { return ids[row * cols + lhs] < ids[row * cols + rhs]; });
    std::vector<int32_t> sorted_ids(cols);
    std::vector<float> sorted_weights(cols);
    for (size_t col = 0; col < cols; ++col) {
      sorted_ids[col] = ids[row * cols + order[col]];
      sorted_weights[col] = weights[row * cols + order[col]];
    }
    std::copy(sorted_ids.begin(), sorted_ids.end(), ids + row * cols);
    std::copy(sorted_weights.begin(), sorted_weights.end(), weights + row * cols);
  }
  Tensor ids_tensor(MemoryLocation::LOCATION_HOST, pending_topk_.ids_dtype, pending_topk_.shape,
                    pending_topk_.ids.data(), nullptr);
  Tensor weights_tensor(MemoryLocation::LOCATION_HOST, pending_topk_.weights_dtype, pending_topk_.shape,
                        pending_topk_.weights.data(), nullptr);
  for (const auto& name : {std::string("topk_expert_ids"), std::string("topk_expert_weights")}) {
    const std::string key = context_.batch_id + ":" + std::to_string(context_.round) + ":" +
                            std::to_string(context_.rank) + ":" + layer_name + ":" + name;
    if (!written_keys_.insert(key).second) throw std::runtime_error("Duplicate ModelPerf tensor output key: " + key);
  }
  const std::string extension = context_.format == "txt" ? ".txt" : ".safetensors";
  if (context_.format == "safetensors") {
    SaveSafeTensors(ids_tensor, BuildPath(layer_name, "topk_expert_ids", extension), layer_name, "topk_expert_ids");
    SaveSafeTensors(weights_tensor, BuildPath(layer_name, "topk_expert_weights", extension), layer_name,
                    "topk_expert_weights");
  } else {
    SaveTxt(ids_tensor, BuildPath(layer_name, "topk_expert_ids", extension));
    SaveTxt(weights_tensor, BuildPath(layer_name, "topk_expert_weights", extension));
  }
  pending_topk_ = PendingTopK();
}

void ModelPerfTensorSaver::ValidateCanonicalTensor(const Tensor& tensor, const std::string& tensor_name) const {
  const bool hidden_tensor = tensor_name == "attention_output_pre_tp_reduce" ||
                             tensor_name == "routed_expert_output_pre_tp_reduce" ||
                             tensor_name == "shared_expert_output" || tensor_name == "moe_output_pre_tp_reduce" ||
                             tensor_name == "layer_output_post_residual";
  if (!hidden_tensor) return;
  if (tensor.shape.size() != 2 ||
      (context_.expected_hidden_size != 0 && tensor.shape[1] != context_.expected_hidden_size)) {
    throw std::runtime_error("Invalid shape for canonical tensor " + tensor_name + ": " + ShapeString(tensor.shape));
  }
}

void ModelPerfTensorSaver::SaveTxt(const Tensor& tensor, const std::string& path) {
  const size_t bytes = tensor.GetTotalBytes();
  std::vector<uint8_t> host(bytes);
  const auto memcpy_type =
      tensor.location == MemoryLocation::LOCATION_DEVICE ? MEMCPY_DEVICE_TO_HOST : MEMCPY_HOST_TO_HOST;
  Memcpy(host.data(), tensor.GetPtr<void>(), bytes, memcpy_type);

  std::ofstream file(path);
  if (!file.is_open()) throw std::runtime_error("Could not open tensor file " + path);
  file << "shape=" << ShapeString(tensor.shape) << "\n";
  file << "dtype=" << GetTypeString(tensor.dtype) << "\n";
  file << std::setprecision(8);
  const size_t rows = tensor.shape.empty() ? 0 : (tensor.shape.size() == 1 ? 1 : tensor.shape[tensor.shape.size() - 2]);
  const size_t cols = tensor.shape.empty() ? 0 : tensor.shape.back();
  const size_t k = context_.txt_elemt_size;
  const size_t matrix_rows = std::max<size_t>(rows, 1);
  const size_t matrix_cols = std::max<size_t>(cols, tensor.GetElementNumber());
  auto write_corner = [&](const char* name, size_t row_begin, size_t col_begin, size_t row_step, size_t col_step) {
    file << name << "\n";
    for (size_t r = 0; r < std::min(k, matrix_rows); ++r) {
      for (size_t c = 0; c < std::min(k, matrix_cols); ++c) {
        const size_t row = row_begin + r * row_step;
        const size_t col = col_begin + c * col_step;
        const size_t index = rows == 0 ? 0 : row * cols + col;
        if (index >= tensor.GetElementNumber()) continue;
        if (c != 0) file << ' ';
        file << ReadValue(host.data(), tensor.dtype, index);
      }
      file << "\n";
    }
  };
  if (rows == 0 || cols == 0) {
    file << "top_left\n";
  } else {
    write_corner("top_left", 0, 0, 1, 1);
    write_corner("top_right", 0, cols - std::min(k, cols), 1, 1);
    write_corner("bottom_left", rows - std::min(k, rows), 0, 1, 1);
    write_corner("bottom_right", rows - std::min(k, rows), cols - std::min(k, cols), 1, 1);
  }
  if (!file.good()) throw std::runtime_error("Failed writing tensor file " + path);
}

void ModelPerfTensorSaver::SaveSafeTensors(const Tensor& tensor, const std::string& path, const std::string& layer_name,
                                           const std::string& tensor_name) {
  const size_t bytes = tensor.GetTotalBytes();
  std::vector<uint8_t> host(bytes);
  const auto memcpy_type =
      tensor.location == MemoryLocation::LOCATION_DEVICE ? MEMCPY_DEVICE_TO_HOST : MEMCPY_HOST_TO_HOST;
  Memcpy(host.data(), tensor.GetPtr<void>(), bytes, memcpy_type);

  std::string dtype;
  if (tensor.dtype == TYPE_FP32)
    dtype = "F32";
  else if (tensor.dtype == TYPE_FP64)
    dtype = "F64";
  else if (tensor.dtype == TYPE_FP16)
    dtype = "F16";
  else if (tensor.dtype == TYPE_BF16)
    dtype = "BF16";
  else if (tensor.dtype == TYPE_INT8)
    dtype = "I8";
  else if (tensor.dtype == TYPE_INT16)
    dtype = "I16";
  else if (tensor.dtype == TYPE_INT32)
    dtype = "I32";
  else if (tensor.dtype == TYPE_INT64)
    dtype = "I64";
  else if (tensor.dtype == TYPE_UINT8)
    dtype = "U8";
  else if (tensor.dtype == TYPE_UINT16)
    dtype = "U16";
  else if (tensor.dtype == TYPE_UINT32)
    dtype = "U32";
  else if (tensor.dtype == TYPE_UINT64)
    dtype = "U64";
  else
    throw std::runtime_error("Unsupported SafeTensors dtype " + GetTypeString(tensor.dtype));

  std::ostringstream header;
  const std::string reduction_stage = tensor_name.find("pre_tp_reduce") != std::string::npos
                                          ? "pre_tp_reduce"
                                          : (tensor_name == "layer_output_post_residual" ? "post_residual" : "none");
  const bool is_expert_id_tensor = tensor_name == "topk_expert_ids";
  header << "{\"__metadata__\":{\"tp_rank\":\"" << context_.rank << "\",\"ep_rank\":\"unknown\",\"layer_id\":\""
         << Sanitize(layer_name) << "\",\"tensor_name\":\"" << Sanitize(layer_name) << "/" << Sanitize(tensor_name)
         << "\",\"reduction_stage\":\"" << reduction_stage << "\",\"expert_id_space\":\""
         << (is_expert_id_tensor ? "global" : "not_applicable") << "\",\"topk_order\":\""
         << (tensor_name == "topk_expert_ids" || tensor_name == "topk_expert_weights" ? "ascending_expert_id" : "none")
         << "\",\"tensor_boundary\":\"" << reduction_stage << "\",\"source_symbol\":\"" << Sanitize(tensor_name)
         << "\",\"tensor_format\":\"model_perf\"},\"tensor\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
  for (size_t i = 0; i < tensor.shape.size(); ++i) {
    if (i != 0) header << ",";
    header << tensor.shape[i];
  }
  header << "],\"data_offsets\":[0," << bytes << "]}}";
  std::string header_json = header.str();
  const size_t padded_size = (header_json.size() + 7) & ~size_t(7);
  header_json.append(padded_size - header_json.size(), ' ');

  std::ofstream file(path, std::ios::binary);
  if (!file.is_open()) throw std::runtime_error("Could not open tensor file " + path);
  WriteU64(file, header_json.size());
  file.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  file.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(host.size()));
  if (!file.good()) throw std::runtime_error("Failed writing tensor file " + path);
}

}  // namespace ksana_llm
