/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/common_model_weight_loader.h"

#include <cstring>

#include "kernels/permute.h"
#include "models/base/host_weight_utils.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/basic_kernel_wrapper.h"
#endif
#ifdef ENABLE_DCU
#  include "kernels/hygon/basic_kernel_wrapper.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "device/device_context.h"
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

namespace ksana_llm {

CommonModelWeightLoader::CommonModelWeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                                 std::shared_ptr<Environment> env, std::shared_ptr<Context> context,
                                                 bool host_weight_processing)
    : model_config_(model_config),
      env_(env),
      context_(context),
      host_weight_processing_(host_weight_processing && GetWeightStagingLocation() == MemoryLocation::LOCATION_HOST) {
  permute_buffers_.resize(context_->global->GetTensorParallelSize());
  tensor_buffers_.resize(context_->global->GetTensorParallelSize());
}

Status CommonModelWeightLoader::LoadMhaWeights(const std::string& host_weight_name, const Tensor& host_weight_tensor,
                                               std::unordered_map<std::string, Tensor>& device_model_weights,
                                               int dev_rank, size_t num_heads, size_t num_kv_heads,
                                               size_t size_per_head) {
  Tensor dev_tensor;
  SplitOptTrans(host_weight_tensor, dev_tensor, dev_rank, context_->global->GetTensorParallelSize(), false);
  const std::string query_key_value_name =
      host_weight_name.substr(0, host_weight_name.find(".self_attn.")) + ".self_attn.query_key_value.weight";
  if (device_model_weights.find(query_key_value_name) == device_model_weights.end()) {
    size_t query_key_value_shape_0 = num_heads * size_per_head + num_kv_heads * size_per_head * 2;
    query_key_value_shape_0 = DivRoundUp(query_key_value_shape_0, context_->global->GetTensorParallelSize());
    Tensor query_key_value =
        Tensor(MemoryLocation::LOCATION_DEVICE, dev_tensor.dtype, {query_key_value_shape_0, dev_tensor.shape[1]});
    device_model_weights[query_key_value_name] = query_key_value;
  }

  Tensor& query_key_value_tensor = device_model_weights.at(query_key_value_name);
  if (host_weight_name.find(".q_proj.") != std::string::npos) {
    MemcpyAsync(query_key_value_tensor.GetPtr<void>(), dev_tensor.GetPtr<void>(), dev_tensor.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  } else if (host_weight_name.find(".k_proj.") != std::string::npos) {
    size_t offset = num_heads * size_per_head * dev_tensor.shape[1];
    offset = DivRoundUp(offset, context_->global->GetTensorParallelSize());
    offset *= GetTypeSize(dev_tensor.dtype);
    MemcpyAsync(static_cast<char*>(query_key_value_tensor.GetPtr<void>()) + offset, dev_tensor.GetPtr<void>(),
                dev_tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  } else if (host_weight_name.find(".v_proj.") != std::string::npos) {
    size_t offset = (num_heads * size_per_head + num_kv_heads * size_per_head) * dev_tensor.shape[1];
    offset = DivRoundUp(offset, context_->global->GetTensorParallelSize());
    offset *= GetTypeSize(dev_tensor.dtype);
    MemcpyAsync(static_cast<char*>(query_key_value_tensor.GetPtr<void>()) + offset, dev_tensor.GetPtr<void>(),
                dev_tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  }

  return Status();
}

Tensor& CommonModelWeightLoader::GetTempTensor(const std::vector<size_t>& shape, DataType data_type, int dev_rank) {
  const size_t key = std::accumulate(shape.begin(), shape.end(), GetTypeSize(data_type), std::multiplies<size_t>());
  if (tensor_buffers_[dev_rank].find(key) == tensor_buffers_[dev_rank].end()) {
    tensor_buffers_[dev_rank][key] = Tensor(MemoryLocation::LOCATION_DEVICE, data_type, shape);
  }
  Tensor& temp_tensor = tensor_buffers_[dev_rank].at(key);
  temp_tensor.dtype = data_type;
  temp_tensor.shape = shape;
  return temp_tensor;
}

Status CommonModelWeightLoader::PermuteWeight(Tensor& input_tensor, const std::vector<size_t>& permutation,
                                              int dev_rank) {
  if (input_tensor.shape.size() != permutation.size()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Permutation size must be equal to input tensor rank.");
  }
  if (host_weight_processing_) {
    Tensor permuted;
    STATUS_CHECK_RETURN(
        PermuteDeviceWeightViaHost(input_tensor, permuted, permutation, context_->device->GetMemoryManageStream()));
    std::swap(input_tensor, permuted);
    // Retain the old storage for borrowed views, matching the device permutation path.
    permute_buffers_[dev_rank][permuted.GetTotalBytes()] = permuted;
    return Status();
  }
  const size_t key = input_tensor.GetTotalBytes();
  if (permute_buffers_[dev_rank].find(key) == permute_buffers_[dev_rank].end()) {
    permute_buffers_[dev_rank][key] = Tensor(MemoryLocation::LOCATION_DEVICE, input_tensor.dtype, input_tensor.shape);
  }
  Tensor& permute_tensor = permute_buffers_[dev_rank].at(key);
  permute_tensor.dtype = input_tensor.dtype;
  permute_tensor.shape = input_tensor.shape;
  auto& stream = context_->device->GetMemoryManageStream();
  Permute(input_tensor, permute_tensor, permutation, stream, GetDeviceCtxPtr(context_->device.get(), stream));
  for (size_t i = 0; i < permutation.size(); i++) {
    permute_tensor.shape[i] = input_tensor.shape[permutation[i]];
  }
  std::swap(input_tensor, permute_tensor);
  return Status();
}

Status CommonModelWeightLoader::Permute2D(Tensor& input_tensor, int dev_rank) {
  if (input_tensor.shape.size() == 2) {
    return PermuteWeight(input_tensor, {1, 0}, dev_rank);
  } else {
    KLLM_THROW("PermuteWeight without explicit permutation only supports 2D tensors");
  }
}

Status CommonModelWeightLoader::SplitOptTrans(const Tensor& weight_tensor, Tensor& output_tensor, int dev_rank,
                                              size_t para_size, bool transpose, MemoryLocation output_location) {
  if (output_location != MemoryLocation::LOCATION_HOST && output_location != MemoryLocation::LOCATION_DEVICE) {
    return Status(RET_INVALID_ARGUMENT, "Weight slice output must be on host or device.");
  }
  if (output_location == MemoryLocation::LOCATION_HOST && weight_tensor.location != MemoryLocation::LOCATION_HOST) {
    return Status(RET_INVALID_ARGUMENT, "Host weight slicing requires a host input.");
  }
  if (weight_tensor.location == MemoryLocation::LOCATION_HOST &&
      (output_location == MemoryLocation::LOCATION_HOST || host_weight_processing_)) {
    Tensor host_slice = SliceHostWeight2D(weight_tensor, dev_rank, para_size, 0, transpose);
    if (output_location == MemoryLocation::LOCATION_DEVICE) {
      return LoadHostWeight(host_slice, output_tensor, context_->device->GetMemoryManageStream());
    }
    output_tensor = host_slice;
    return Status();
  }
  std::vector<size_t> slice_shape = {static_cast<size_t>(DivRoundUp(weight_tensor.shape[0], para_size)),
                                     weight_tensor.shape[1]};
  Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, weight_tensor.dtype, slice_shape);

  size_t slice_offset = dev_tensor.GetTotalBytes() * (dev_rank % para_size);
  size_t slice_bytes = dev_tensor.GetTotalBytes();
  if (static_cast<size_t>(dev_rank) == para_size - 1) {
    slice_bytes = weight_tensor.GetTotalBytes() - slice_offset;
  }

  MemcpyKind memcpy_kind =
      weight_tensor.location == MemoryLocation::LOCATION_HOST ? MEMCPY_HOST_TO_DEVICE : MEMCPY_DEVICE_TO_DEVICE;
  MemcpyAsync(dev_tensor.GetPtr<void>(), static_cast<char*>(weight_tensor.GetPtr<void>()) + slice_offset, slice_bytes,
              memcpy_kind, context_->device->GetMemoryManageStream());
  if (transpose) {
    PermuteWeight(dev_tensor, {1, 0}, dev_rank);
  }
  output_tensor = dev_tensor;

  return Status();
}

Status CommonModelWeightLoader::TransSplitOptTrans(const Tensor& weight_tensor, Tensor& output_tensor, int dev_rank,
                                                   size_t para_size, bool transpose) {
  if (host_weight_processing_) {
    if (weight_tensor.location != MemoryLocation::LOCATION_HOST) {
      return Status(RET_INVALID_ARGUMENT, "Host weight slicing requires a host input.");
    }
    Tensor host_slice = SliceHostWeight2D(weight_tensor, dev_rank, para_size, 1, !transpose);
    return LoadHostWeight(host_slice, output_tensor, context_->device->GetMemoryManageStream());
  }
  Tensor& full_dev_tensor = GetTempTensor(weight_tensor.shape, weight_tensor.dtype, dev_rank);

  MemcpyAsync(full_dev_tensor.GetPtr<void>(), weight_tensor.GetPtr<void>(), weight_tensor.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  PermuteWeight(full_dev_tensor, {1, 0}, dev_rank);

  SplitOptTrans(full_dev_tensor, output_tensor, dev_rank, para_size, transpose);

  return Status();
}

Status CommonModelWeightLoader::ConcatWeightSlice(const Tensor& slice, Tensor& output, size_t axis, size_t index,
                                                  size_t parts) {
  if (slice.shape.size() != 2 || axis > 1 || index >= parts) {
    return Status(RET_INVALID_ARGUMENT, "Invalid weight concatenation slot.");
  }
  auto shape = slice.shape;
  shape[axis] *= parts;
  auto& stream = context_->device->GetMemoryManageStream();
  if (output.dtype == TYPE_INVALID) {
    output = Tensor(MemoryLocation::LOCATION_DEVICE, slice.dtype, shape, nullptr, &stream);
  }
  if (output.location != MemoryLocation::LOCATION_DEVICE || output.dtype != slice.dtype || output.shape != shape) {
    return Status(RET_INVALID_ARGUMENT, "Incompatible weight concatenation destination.");
  }
  const auto kind = GetMemcpyKind(slice, output);
  if (axis == 0) {
    MemcpyAsync(output.GetPtr<uint8_t>() + index * slice.GetTotalBytes(), slice.GetPtr<void>(), slice.GetTotalBytes(),
                kind, stream);
  } else {
    const size_t pitch = slice.shape[1] * GetTypeSize(slice.dtype);
    Memcpy2DAsync(output.GetPtr<uint8_t>() + index * pitch, pitch * parts, slice.GetPtr<void>(), pitch, pitch,
                  slice.shape[0], kind, stream);
  }
  if (slice.location == MemoryLocation::LOCATION_HOST) {
    // Keep the host slice alive until the H2D copy completes.
    StreamSynchronize(stream);
  }
  return Status();
}

MemcpyKind CommonModelWeightLoader::GetMemcpyKind(const Tensor& from_tensor, const Tensor& to_tensor) {
  // 根据 from_tensor 和 to_tensor 的 location 自动判断 memcpy_kind
  if (from_tensor.location == MemoryLocation::LOCATION_HOST && to_tensor.location == MemoryLocation::LOCATION_HOST) {
    return MEMCPY_HOST_TO_HOST;
  } else if (from_tensor.location == MemoryLocation::LOCATION_HOST &&
             to_tensor.location == MemoryLocation::LOCATION_DEVICE) {
    return MEMCPY_HOST_TO_DEVICE;
  } else if (from_tensor.location == MemoryLocation::LOCATION_DEVICE &&
             to_tensor.location == MemoryLocation::LOCATION_HOST) {
    return MEMCPY_DEVICE_TO_HOST;
  } else if (from_tensor.location == MemoryLocation::LOCATION_DEVICE &&
             to_tensor.location == MemoryLocation::LOCATION_DEVICE) {
    return MEMCPY_DEVICE_TO_DEVICE;
  } else {
    KLLM_THROW(fmt::format("Unsupported memory copy kind: from_location={}, to_location={}", from_tensor.location,
                           to_tensor.location));
  }
}

Tensor CommonModelWeightLoader::TensorParallelSplit1D(const Tensor& input_tensor, int dev_rank, size_t para_size) {
  KLLM_CHECK_WITH_INFO(input_tensor.shape[0] % para_size == 0, "Tensor shape[0] must be divisible by para_size");
  const size_t slice_size = input_tensor.shape[0] / para_size;
  Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, input_tensor.dtype, {slice_size});
  const size_t slice_offset = dev_tensor.GetTotalBytes() * (dev_rank % para_size);
  MemcpyAsync(dev_tensor.GetPtr<void>(), static_cast<char*>(input_tensor.GetPtr<void>()) + slice_offset,
              dev_tensor.GetTotalBytes(), GetMemcpyKind(input_tensor, dev_tensor),
              context_->device->GetMemoryManageStream());
  return dev_tensor;
}

#ifdef ENABLE_KUNLUN
Tensor CommonModelWeightLoader::HostTensorParallelSlice2D(const Tensor& input_tensor, int dev_rank, size_t para_size,
                                                          TensorParallelMode tp_mode) {
  KLLM_CHECK_WITH_INFO(input_tensor.shape.size() == 2, "HostTensorParallelSlice2D only supports 2D tensors");
  KLLM_CHECK_WITH_INFO(input_tensor.location == MemoryLocation::LOCATION_HOST,
                       "HostTensorParallelSlice2D requires host tensor");

  const size_t type_size = GetTypeSize(input_tensor.dtype);
  const size_t rank_offset = dev_rank % para_size;
  const bool is_row_para = (tp_mode == TensorParallelMode::RowPara);
  const size_t split_dim = is_row_para ? 0 : 1;

  KLLM_CHECK_WITH_INFO(input_tensor.shape[split_dim] % para_size == 0,
                       fmt::format("Tensor shape[{}] must be divisible by para_size", split_dim));

  const size_t split_size = input_tensor.shape[split_dim] / para_size;
  std::vector<size_t> slice_shape = input_tensor.shape;
  slice_shape[split_dim] = split_size;

  if (is_row_para) {
    // RowPara: 按行切分，数据在内存中已经连续，直接用指针偏移（零拷贝shared buffer）
    const size_t row_bytes = input_tensor.shape[1] * type_size;
    const size_t offset = split_size * rank_offset * row_bytes;
    Tensor slice_tensor(MemoryLocation::LOCATION_HOST, input_tensor.dtype, slice_shape,
                        static_cast<void*>(input_tensor.GetPtr<uint8_t>() + offset));
    return slice_tensor;
  } else {
    // ColPara: 按列切分，数据不连续，需要gather到连续buffer
    const size_t rows = input_tensor.shape[0];
    const size_t src_cols = input_tensor.shape[1];
    const size_t dst_cols = split_size;
    const size_t col_offset = split_size * rank_offset;

    // 分配host连续buffer（Tensor RAII管理生命周期）
    Tensor slice_tensor(MemoryLocation::LOCATION_HOST, input_tensor.dtype, slice_shape);

    // Host侧逐行memcpy gather到连续内存（CPU cache友好，远快于XPU逐行API调用）
    const uint8_t* src_base = input_tensor.GetPtr<uint8_t>() + col_offset * type_size;
    uint8_t* dst_base = slice_tensor.GetPtr<uint8_t>();
    const size_t src_row_bytes = src_cols * type_size;
    const size_t dst_row_bytes = dst_cols * type_size;
    for (size_t row = 0; row < rows; ++row) {
      std::memcpy(dst_base + row * dst_row_bytes, src_base + row * src_row_bytes, dst_row_bytes);
    }
    return slice_tensor;
  }
}
#endif

Tensor CommonModelWeightLoader::TensorParallelSplit2D(const Tensor& input_tensor, int dev_rank, size_t para_size,
                                                      TensorParallelMode tp_mode) {
  const size_t type_size = GetTypeSize(input_tensor.dtype);
  const size_t rank_offset = dev_rank % para_size;
  // 根据并行模式确定切分维度和参数
  const bool is_row_para = (tp_mode == TensorParallelMode::RowPara);
  const size_t split_dim = is_row_para ? 0 : 1;
  KLLM_CHECK_WITH_INFO(input_tensor.shape[split_dim] % para_size == 0,
                       fmt::format("Tensor shape[{}] must be divisible by para_size", split_dim));
  // 计算切分后的shape
  const size_t split_size = input_tensor.shape[split_dim] / para_size;
  std::vector<size_t> slice_shape = input_tensor.shape;
  slice_shape[split_dim] = split_size;

#ifdef ENABLE_KUNLUN
  // Kunlun优化路径: 当源tensor在host上时，先在host侧完成切分得到连续内存，再整块H2D。
  // 目的: 规避昆仑XPU Runtime无原生2D memcpy导致的逐行xpu_memcpy_async调用开销。
  if (input_tensor.location == MemoryLocation::LOCATION_HOST) {
    Tensor host_slice = HostTensorParallelSlice2D(input_tensor, dev_rank, para_size, tp_mode);
    Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, input_tensor.dtype, slice_shape);
    MemcpyAsync(dev_tensor.GetPtr<void>(), host_slice.GetPtr<void>(), host_slice.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    return dev_tensor;
  }
#endif

  // 默认路径: 使用Memcpy2D实现二维切片拷贝（CUDA/Ascend有原生2D memcpy，性能正常）
  const size_t rows = is_row_para ? split_size : input_tensor.shape[0];
  const size_t cols = is_row_para ? input_tensor.shape[1] : split_size;
  const size_t src_pitch = input_tensor.shape[1] * type_size;
  const size_t dst_pitch = cols * type_size;
  const size_t width = cols * type_size;
  const size_t height = rows;
  // 计算源数据起始位置
  const size_t offset = is_row_para ? (split_size * rank_offset * src_pitch) : (split_size * rank_offset * type_size);
  const void* src_ptr = input_tensor.GetPtr<uint8_t>() + offset;
  // 创建目标tensor并执行拷贝
  Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, input_tensor.dtype, slice_shape);
  MemcpyKind memcpy_kind = GetMemcpyKind(input_tensor, dev_tensor);
  Memcpy2DAsync(dev_tensor.GetPtr<void>(), dst_pitch, src_ptr, src_pitch, width, height, memcpy_kind,
                context_->device->GetMemoryManageStream());
  return dev_tensor;
}

Tensor CommonModelWeightLoader::TensorParallelSplit(const Tensor& input_tensor, int dev_rank, size_t para_size,
                                                    TensorParallelMode tp_mode) {
  if (input_tensor.shape.size() == 1) {
    return TensorParallelSplit1D(input_tensor, dev_rank, para_size);
  } else if (input_tensor.shape.size() == 2) {
    return TensorParallelSplit2D(input_tensor, dev_rank, para_size, tp_mode);
  } else {
    KLLM_THROW("Only 1D and 2D tensors are supported");
  }
}

Tensor CommonModelWeightLoader::LmHeadTensorParallelSplit(const Tensor& input_tensor, int dev_rank, size_t para_size,
                                                          TensorParallelMode tp_mode) {
  KLLM_CHECK_WITH_INFO(input_tensor.shape.size() == 2, "lm_head.weight should be a 2D tensor.");
  KLLM_CHECK_WITH_INFO(tp_mode == TensorParallelMode::RowPara, "lm_head.weight should split on dim 0.");

  const size_t type_size = GetTypeSize(input_tensor.dtype);
  const size_t rank_offset = dev_rank % para_size;

  const size_t vocab_size = input_tensor.shape[0];
  const size_t hidden_size = input_tensor.shape[1];

  // 计算切分后的shape，支持不能整除的情况
  const size_t vocab_size_per_tp = DivRoundUp(vocab_size, para_size);
  std::vector<size_t> lm_head_shape = {vocab_size_per_tp, hidden_size};

  // 最后一张卡需要计算实际可用大小，防止越界
  size_t split_vocab_size = vocab_size_per_tp;
  if (rank_offset == para_size - 1) {
    split_vocab_size = vocab_size - rank_offset * vocab_size_per_tp;
  }

  // 计算源数据起始位置和Memcpy参数
  const size_t offset = vocab_size_per_tp * rank_offset * hidden_size * type_size;
  const void* src_ptr = input_tensor.GetPtr<uint8_t>() + offset;
  const size_t slice_bytes = split_vocab_size * hidden_size * type_size;

  // 创建目标tensor并执行拷贝
  Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, input_tensor.dtype, lm_head_shape);
  MemcpyKind memcpy_kind = GetMemcpyKind(input_tensor, dev_tensor);
  MemcpyAsync(dev_tensor.GetPtr<void>(), src_ptr, slice_bytes, memcpy_kind, context_->device->GetMemoryManageStream());
  return dev_tensor;
}

Status CommonModelWeightLoader::Concat(const std::vector<Tensor>& inputs_tensor, Tensor& output, int dev_rank,
                                       int dim) {
  if (dim == 0) {
    // 计算shape
    std::vector<size_t> shape = {0};
    if (inputs_tensor[0].shape.size() == 2) {
      shape.push_back(inputs_tensor[0].shape[1]);
    }
    for (size_t i = 0; i < inputs_tensor.size(); i++) {
      shape[0] += inputs_tensor[i].shape[0];
    }
    // 创建tensor（目标tensor始终在device上）
    Tensor concat = Tensor(MemoryLocation::LOCATION_DEVICE, inputs_tensor[0].dtype, shape);
    // 逐个拷贝，根据源tensor的location自动判断拷贝方向
    size_t offset = 0;
    for (size_t i = 0; i < inputs_tensor.size(); i++) {
      MemcpyKind memcpy_kind = GetMemcpyKind(inputs_tensor[i], concat);
      MemcpyAsync(concat.GetPtr<uint8_t>() + offset, inputs_tensor[i].GetPtr<void>(), inputs_tensor[i].GetTotalBytes(),
                  memcpy_kind, context_->device->GetMemoryManageStream());
      offset += inputs_tensor[i].GetTotalBytes();
    }
    output = concat;
    return Status();
  } else if (dim == 1) {
    // 计算shape
    if (inputs_tensor[0].shape.size() != 2) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Concat on dim=1 requires 2D tensors");
    }
    std::vector<size_t> shape = {inputs_tensor[0].shape[0], 0};
    for (size_t i = 0; i < inputs_tensor.size(); i++) {
      shape[1] += inputs_tensor[i].shape[1];
    }
    // 创建tensor（目标tensor始终在device上）
    Tensor concat = Tensor(MemoryLocation::LOCATION_DEVICE, inputs_tensor[0].dtype, shape);
    // 逐个拷贝
    const size_t type_size = GetTypeSize(inputs_tensor[0].dtype);
    const size_t dst_pitch = shape[1] * type_size;
    size_t col_offset = 0;
    for (size_t i = 0; i < inputs_tensor.size(); i++) {
      const size_t src_pitch = inputs_tensor[i].shape[1] * type_size;
      const size_t width = inputs_tensor[i].shape[1] * type_size;
      const size_t height = inputs_tensor[i].shape[0];
      MemcpyKind memcpy_kind = GetMemcpyKind(inputs_tensor[i], concat);
      Memcpy2DAsync(concat.GetPtr<uint8_t>() + col_offset, dst_pitch, inputs_tensor[i].GetPtr<void>(), src_pitch, width,
                    height, memcpy_kind, context_->device->GetMemoryManageStream());
      col_offset += width;
    }
    output = concat;
    return Status();
  } else {
    return Status(RetCode::RET_INVALID_ARGUMENT, fmt::format("Unsupported concat dim: {}", dim));
  }
}

Tensor CommonModelWeightLoader::MoveToDevice(const Tensor& host_tensor, int dev_rank) {
  Tensor output_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, host_tensor.dtype, host_tensor.shape);
  MemcpyAsync(output_tensor.GetPtr<void>(), host_tensor.GetPtr<void>(), host_tensor.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  return output_tensor;
}

Status CommonModelWeightLoader::AutoMergeWeight(const std::vector<std::string>& inputs_weight_name,
                                                const std::string& merge_weight_name,
                                                std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank,
                                                int dim) {
  std::vector<Tensor> input_tensors;
  for (const auto& name : inputs_weight_name) {
    if (dev_weights_map.find(name) == dev_weights_map.end()) {
      return Status(RetCode::RET_INVALID_ARGUMENT, fmt::format("Weight {} not found in dev_weights_map", name));
    }
    input_tensors.push_back(dev_weights_map.at(name));
  }

  Tensor merge_weight_tensor;
  STATUS_CHECK_RETURN(Concat(input_tensors, merge_weight_tensor, dev_rank, dim));
  dev_weights_map[merge_weight_name] = merge_weight_tensor;

  for (const auto& name : inputs_weight_name) {
    dev_weights_map.erase(name);
  }
  return Status();
}

Status CommonModelWeightLoader::CastDeviceTensorType(Tensor& input_tensor, DataType new_dtype, int dev_rank) {
// Temporarily not support cast for Ascend and tops device
#ifdef ENABLE_ACL
  KLLM_THROW(fmt::format("Unsupported tensor cast for Ascend device"));
#elif ENABLE_TOPS
  KLLM_THROW(fmt::format("Unsupported tensor cast for Tops device"));
#endif
  if (input_tensor.dtype == new_dtype) {
    return Status();
  }
#ifdef ENABLE_DCU
  Tensor new_tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
  auto& stream = context_->device->GetMemoryManageStream();
  STATUS_CHECK_RETURN(CastWeightType(input_tensor.GetPtr<void>(), input_tensor.dtype, new_tensor.GetPtr<void>(),
                                     new_dtype, input_tensor.GetElementNumber(), stream.Get()));
  // The conversion must finish before replacing and releasing the source storage.
  StreamSynchronize(stream);
  input_tensor = new_tensor;
#endif
#ifdef ENABLE_CUDA
  if (input_tensor.dtype == DataType::TYPE_FP32 && new_dtype == DataType::TYPE_FP16) {
    Tensor new_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::FloatToHalf(
        input_tensor.GetPtr<float>(), input_tensor.GetElementNumber(), new_tensor.GetPtr<float16>(),
        context_->device->GetMemoryManageStream().Get()));
    input_tensor = new_tensor;
  } else if (input_tensor.dtype == DataType::TYPE_FP32 && new_dtype == DataType::TYPE_BF16) {
    Tensor new_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::FloatToBFloat16(
        input_tensor.GetPtr<float>(), input_tensor.GetElementNumber(), new_tensor.GetPtr<bfloat16>(),
        context_->device->GetMemoryManageStream().Get()));
    input_tensor = new_tensor;
  } else if (input_tensor.dtype == DataType::TYPE_FP16 && new_dtype == DataType::TYPE_FP32) {
    Tensor new_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::HalfToFloat(input_tensor.GetPtr<float16>(),
                                                           input_tensor.GetElementNumber(), new_tensor.GetPtr<float>(),
                                                           context_->device->GetMemoryManageStream().Get()));
    input_tensor = new_tensor;
  } else if (input_tensor.dtype == DataType::TYPE_BF16 && new_dtype == DataType::TYPE_FP32) {
    Tensor new_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::BFloat16ToFloat(
        input_tensor.GetPtr<bfloat16>(), input_tensor.GetElementNumber(), new_tensor.GetPtr<float>(),
        context_->device->GetMemoryManageStream().Get()));
    input_tensor = new_tensor;
  } else if (input_tensor.dtype == DataType::TYPE_BF16 && new_dtype == DataType::TYPE_FP16) {
    input_tensor.dtype = new_dtype;
    // Inplace cast
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::BFloat16ToHalf(
        input_tensor.GetPtr<void>(), input_tensor.GetElementNumber(), context_->device->GetMemoryManageStream().Get()));
  } else if (input_tensor.dtype == DataType::TYPE_FP16 && new_dtype == DataType::TYPE_BF16) {
    input_tensor.dtype = new_dtype;
    // Inplace cast
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::HalfToBFloat16(
        input_tensor.GetPtr<void>(), input_tensor.GetElementNumber(), context_->device->GetMemoryManageStream().Get()));
  } else {
    KLLM_THROW(fmt::format("Unsupported tensor cast from type {} to {}", input_tensor.dtype, new_dtype));
  }
#endif
#ifdef ENABLE_KUNLUN
  auto* ctx = static_cast<xpytorch::xpu::api::Context*>(
      GetXpuKernelCtxPtr(context_->device.get(), context_->device->GetMemoryManageStream()));
  if ((input_tensor.dtype == DataType::TYPE_BF16 && new_dtype == DataType::TYPE_FP16) ||
      (input_tensor.dtype == DataType::TYPE_FP16 && new_dtype == DataType::TYPE_BF16)) {
    // Equal-width (2-byte) bf16<->fp16 cast: in-place with the SAME pointer.
    XPU_CHECK(XpuCastDeviceTensor(ctx, input_tensor.GetPtr<void>(), input_tensor.dtype, input_tensor.GetPtr<void>(),
                                  new_dtype, input_tensor.GetElementNumber()));
    input_tensor.dtype = new_dtype;
  } else if ((input_tensor.dtype == DataType::TYPE_FP32 && new_dtype == DataType::TYPE_FP16) ||
             (input_tensor.dtype == DataType::TYPE_FP16 && new_dtype == DataType::TYPE_FP32) ||
             (input_tensor.dtype == DataType::TYPE_FP32 && new_dtype == DataType::TYPE_BF16) ||
             (input_tensor.dtype == DataType::TYPE_BF16 && new_dtype == DataType::TYPE_FP32)) {
    // Width-changing fp32 <-> fp16/bf16: out-of-place into a new tensor.
    Tensor new_tensor(MemoryLocation::LOCATION_DEVICE, new_dtype, input_tensor.shape);
    XPU_CHECK(XpuCastDeviceTensor(ctx, input_tensor.GetPtr<void>(), input_tensor.dtype, new_tensor.GetPtr<void>(),
                                  new_dtype, input_tensor.GetElementNumber()));
    input_tensor = new_tensor;
  } else {
    KLLM_THROW(fmt::format("Unsupported tensor cast from type {} to {}", input_tensor.dtype, new_dtype));
  }
#endif
  return Status();
}

torch::Tensor CommonModelWeightLoader::GetTorchTensorFromTensor(const Tensor& tensor) {
  // 根据tensor的location确定device类型
  torch::Device device =
      (tensor.location == MemoryLocation::LOCATION_HOST) ? torch::Device(torch::kCPU) : torch::Device(torch::kCUDA);

  // 创建TensorOptions，设置device和dtype
  auto options = torch::TensorOptions().device(device).dtype(GetTorchTypeFromDataType(tensor.dtype));

  // 将shape从vector<size_t>转换为vector<int64_t>
  std::vector<int64_t> tensor_shape(tensor.shape.begin(), tensor.shape.end());

  // 使用from_blob创建torch::Tensor
  return torch::from_blob(tensor.GetPtr<void>(), tensor_shape, options);
}

Tensor CommonModelWeightLoader::GetTensorFromTorchTensor(const torch::Tensor& torch_tensor) {
  KLLM_CHECK_WITH_INFO(torch_tensor.is_contiguous(), "torch::Tensor must be contiguous");

  // 确定内存位置和设备ID
  MemoryLocation location =
      (torch_tensor.device().type() == torch::kCPU) ? MemoryLocation::LOCATION_HOST : MemoryLocation::LOCATION_DEVICE;
  int device_id = (torch_tensor.device().type() == torch::kCUDA) ? torch_tensor.device().index() : 0;

  // 转换数据类型和shape
  DataType dtype = GetDataTypeFromTorchType(torch_tensor.scalar_type());
  std::vector<size_t> shape(torch_tensor.sizes().begin(), torch_tensor.sizes().end());

  // 创建Tensor并拷贝数据
  Tensor tensor(location, dtype, shape);
  MemcpyKind memcpy_kind = (location == MemoryLocation::LOCATION_HOST) ? MEMCPY_HOST_TO_HOST : MEMCPY_DEVICE_TO_DEVICE;
  MemcpyAsync(tensor.GetPtr<void>(), torch_tensor.data_ptr(), tensor.GetTotalBytes(), memcpy_kind,
              context_->device->GetMemoryManageStream());
  return tensor;
}

}  // namespace ksana_llm
