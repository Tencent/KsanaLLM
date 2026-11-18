/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/weight_method/w8a8_klx_method.h"

#include <cstring>
#include <limits>
#include <vector>
#include "device/device_utils.h"
#include "fmt/core.h"

#include "models/base/utils.h"

namespace ksana_llm {

namespace {

// Checkpoint scales are stored as absmax / 127; the Kunlun INT8 kernels take the max-abs
// scale, so the conversion is applied exactly once, here, when the scale is loaded.
constexpr float kInt8ScaleFactor = 127.0f;

// Convert per-channel checkpoint scales to the kernel max-abs convention before sharding.
Tensor MakeKernelScaleTensor(const Tensor& scale_tensor) {
  // Normalize both channel layouts before TP splitting and scale concatenation.
  Tensor host_scale(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {scale_tensor.GetElementNumber()});
  const size_t total_bytes = scale_tensor.GetTotalBytes();
  if (scale_tensor.location == MemoryLocation::LOCATION_HOST) {
    std::memcpy(host_scale.GetPtr<void>(), scale_tensor.GetPtr<void>(), total_bytes);
  } else {
    Memcpy(host_scale.GetPtr<void>(), scale_tensor.GetPtr<void>(), total_bytes, MEMCPY_DEVICE_TO_HOST);
  }

  float* scale = host_scale.GetPtr<float>();
  const size_t numel = scale_tensor.GetElementNumber();
  for (size_t i = 0; i < numel; ++i) {
    scale[i] *= kInt8ScaleFactor;
  }
  return host_scale;
}

// Keep weight and scale ordering identical for every fused projection.
Status MergeWeightAndScale(CommonModelWeightLoader& loader, const std::vector<std::string>& weight_names,
                           const std::string& merged_weight_name,
                           std::unordered_map<std::string, Tensor>& device_model_weights, int dev_rank) {
  STATUS_CHECK_RETURN(loader.AutoMergeWeight(weight_names, merged_weight_name, device_model_weights, dev_rank));
  std::vector<std::string> scale_names;
  scale_names.reserve(weight_names.size());
  for (const auto& name : weight_names) {
    scale_names.push_back(W8A8KlxMethod::GetScaleName(name));
  }
  return loader.AutoMergeWeight(scale_names, W8A8KlxMethod::GetScaleName(merged_weight_name), device_model_weights,
                                dev_rank);
}

}  // namespace

W8A8KlxMethod::W8A8KlxMethod(std::shared_ptr<CommonModelWeightLoader> common_weight_loader, int tp)
    : common_weight_loader_(common_weight_loader), tp_(tp) {}

bool W8A8KlxMethod::IsWeightScale(const std::string& weight_name) {
  return CheckWeightNameEndMatched(weight_name, {".weight_scale"});
}

std::string W8A8KlxMethod::GetScaleName(const std::string& weight_name) { return weight_name + "_scale"; }

Status W8A8KlxMethod::LoadW8Weight(std::unordered_map<std::string, Tensor>& device_model_weights,
                                 const std::string& weight_name, const Tensor& weight_tensor, int dev_rank,
                                 TensorParallelMode tp_mode, size_t para_size, size_t para_rank) {
  if (dev_rank < 0 || para_size == 0 || para_rank >= para_size ||
      para_rank > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return Status(RET_MODEL_LOAD_FAILED, "w8a8_int8: invalid tensor-parallel size or rank");
  }
  if (IsWeightScale(weight_name)) {
    if (weight_tensor.dtype != TYPE_FP32) {
      return Status(RET_MODEL_LOAD_FAILED, fmt::format("w8a8_int8: scale {} must be float32", weight_name));
    }
    // Convert to the kernel's max-abs convention before splitting: the conversion is a plain
    // scale, so split-then-scale and scale-then-split are equivalent.
    const Tensor kernel_scale = MakeKernelScaleTensor(weight_tensor);
    if (tp_mode == TensorParallelMode::RowPara) {
      // The scale is indexed by output channel, so it is split together with the rows.
      device_model_weights[weight_name] = common_weight_loader_->TensorParallelSplit(
          kernel_scale, static_cast<int>(para_rank), para_size, TensorParallelMode::RowPara);
    } else {
      // Column-parallel split is on the input dimension; the per-output-channel scale is
      // replicated on every rank.
      device_model_weights[weight_name] = common_weight_loader_->MoveToDevice(kernel_scale, dev_rank);
    }
    // The converted host scale must outlive its asynchronous H2D copy.
    StreamSynchronize(common_weight_loader_->GetContext()->device->GetMemoryManageStream());
    return Status();
  }

  if (CheckWeightNameEndMatched(weight_name, {".weight"})) {
    if (weight_tensor.dtype != TYPE_INT8) {
      return Status(RET_MODEL_LOAD_FAILED, fmt::format("w8a8_int8: weight {} must be int8", weight_name));
    }
    device_model_weights[weight_name] =
        common_weight_loader_->TensorParallelSplit(weight_tensor, static_cast<int>(para_rank), para_size, tp_mode);
    return Status();
  }
  return Status(RET_MODEL_LOAD_FAILED, fmt::format("w8a8_int8: unexpected weight suffix for {}", weight_name));
}

Status W8A8KlxMethod::load_attn_q_k_v_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                            const std::string& weight_name, const Tensor& weight_tensor, int dev_rank) {
  return LoadW8Weight(device_model_weights, weight_name, weight_tensor, dev_rank, TensorParallelMode::RowPara,
                      static_cast<size_t>(tp_), static_cast<size_t>(dev_rank));
}

Status W8A8KlxMethod::load_attn_o_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                        const std::string& weight_name, const Tensor& weight_tensor, int dev_rank) {
  return LoadW8Weight(device_model_weights, weight_name, weight_tensor, dev_rank, TensorParallelMode::ColPara,
                      static_cast<size_t>(tp_), static_cast<size_t>(dev_rank));
}

Status W8A8KlxMethod::load_mlp_gate_up_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                             const std::string& weight_name, const Tensor& weight_tensor,
                                             int dev_rank) {
  return LoadW8Weight(device_model_weights, weight_name, weight_tensor, dev_rank, TensorParallelMode::RowPara,
                      static_cast<size_t>(tp_), static_cast<size_t>(dev_rank));
}

Status W8A8KlxMethod::load_mlp_down_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                          const std::string& weight_name, const Tensor& weight_tensor, int dev_rank) {
  return LoadW8Weight(device_model_weights, weight_name, weight_tensor, dev_rank, TensorParallelMode::ColPara,
                      static_cast<size_t>(tp_), static_cast<size_t>(dev_rank));
}

Status W8A8KlxMethod::BindWeightScale(std::unordered_map<std::string, Tensor>& device_model_weights,
                                       const std::string& weight_name, const std::string& scale_name,
                                       int /*dev_rank*/) {
  auto weight_it = device_model_weights.find(weight_name);
  if (weight_it == device_model_weights.end()) {
    return Status(RET_MODEL_LOAD_FAILED,
                  fmt::format("w8a8_int8: weight {} not found when binding scale {}", weight_name, scale_name));
  }
  auto scale_it = device_model_weights.find(scale_name);
  if (scale_it == device_model_weights.end()) {
    return Status(RET_MODEL_LOAD_FAILED,
                  fmt::format("w8a8_int8: scale {} not found for weight {}", scale_name, weight_name));
  }

  // Expected scale: one value per output channel, i.e. the leading dimensions of the weight.
  const std::vector<size_t>& weight_shape = weight_it->second.shape;
  if (weight_shape.size() != 2 && weight_shape.size() != 3) {
    return Status(RET_MODEL_LOAD_FAILED,
                  fmt::format("w8a8_int8: unexpected weight rank {} for {}", weight_shape.size(), weight_name));
  }
  const size_t expected_numel = weight_shape[0] * (weight_shape.size() == 3 ? weight_shape[1] : 1);
  if (scale_it->second.GetElementNumber() != expected_numel) {
    return Status(RET_MODEL_LOAD_FAILED,
                  fmt::format("w8a8_int8: scale {} has {} elements, expected {} for {} (weight rank {})", scale_name,
                              scale_it->second.GetElementNumber(), expected_numel, weight_name, weight_shape.size()));
  }

  // The scale was already converted to the kernel's max-abs convention when it was loaded
  // (LoadW8Weight), and the merges only concatenate values, so binding is just aliasing.
  // Stable: erasing/inserting other keys never invalidates the reference to this node.
  weight_it->second.weight_scales = &scale_it->second;
  return Status();
}

Status W8A8KlxMethod::process_attn_qkv_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                             const std::string& weight_prefix_name, int dev_rank) {
  const std::string q_proj_name = weight_prefix_name;
  const std::string k_proj_name = WeightNameReplace(weight_prefix_name, "q_proj", "k_proj");
  const std::string v_proj_name = WeightNameReplace(weight_prefix_name, "q_proj", "v_proj");
  const std::string qkv_name = WeightNameReplace(weight_prefix_name, "q_proj", "query_key_value");
  const std::string qkv_weight_name = qkv_name + "weight";
  const std::string qkv_scale_name = GetScaleName(qkv_weight_name);

  STATUS_CHECK_RETURN(MergeWeightAndScale(*common_weight_loader_,
                                          {q_proj_name + "weight", k_proj_name + "weight", v_proj_name + "weight"},
                                          qkv_weight_name, device_model_weights, dev_rank));

  return BindWeightScale(device_model_weights, qkv_weight_name, qkv_scale_name, dev_rank);
}

Status W8A8KlxMethod::process_attn_o_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                           const std::string& weight_prefix_name, int dev_rank) {
  const std::string weight_name = weight_prefix_name + "weight";
  return BindWeightScale(device_model_weights, weight_name, GetScaleName(weight_name), dev_rank);
}

Status W8A8KlxMethod::process_mlp_gate_up_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                                const std::string& weight_prefix_name, int dev_rank) {
  const std::string gate_proj_name = weight_prefix_name;
  const std::string up_proj_name = WeightNameReplace(weight_prefix_name, "gate_proj", "up_proj");
  const std::string gate_up_proj_name = WeightNameReplace(weight_prefix_name, "gate_proj", "gate_up_proj");
  const std::string weight_name = gate_up_proj_name + "weight";
  const std::string scale_name = GetScaleName(weight_name);

  STATUS_CHECK_RETURN(MergeWeightAndScale(*common_weight_loader_, {gate_proj_name + "weight", up_proj_name + "weight"},
                                          weight_name, device_model_weights, dev_rank));

  return BindWeightScale(device_model_weights, weight_name, scale_name, dev_rank);
}

Status W8A8KlxMethod::process_mlp_down_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                             const std::string& weight_prefix_name, int dev_rank) {
  const std::string weight_name = weight_prefix_name + "weight";
  return BindWeightScale(device_model_weights, weight_name, GetScaleName(weight_name), dev_rank);
}

Status W8A8KlxMethod::ProcessW8ExpertStackedWeight(std::unordered_map<std::string, Tensor>& device_model_weights,
                                                const std::string& weight_name, int dev_rank) {
  const auto weight = device_model_weights.find(weight_name);
  if (weight == device_model_weights.end() || weight->second.dtype != TYPE_INT8 || weight->second.shape.size() != 3) {
    return Status(RET_MODEL_LOAD_FAILED, fmt::format("w8a8_int8: invalid stacked INT8 weight {}", weight_name));
  }
  const std::string scale_name = GetScaleName(weight_name);
  const auto scale = device_model_weights.find(scale_name);
  if (scale == device_model_weights.end() || scale->second.dtype != TYPE_FP32) {
    return Status(RET_MODEL_LOAD_FAILED, fmt::format("w8a8_int8: invalid stacked FP32 scale {}", scale_name));
  }
  return BindWeightScale(device_model_weights, weight_name, scale_name, dev_rank);
}

}  // namespace ksana_llm
