/*
 * Adapted from
 * https://github.com/NVIDIA/TensorRT-LLM
 * Copyright (c) 2024, Tencent Inc.  All rights reserved.
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ksana_llm/models/quant/quant_weight.h"

#include <Python.h>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <torch/nn/functional/normalization.h>

#include <regex>

#include "nlohmann/json.hpp"

#include "ksana_llm/utils/common_device.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/gptq_marlin/awq_marlin_repack.h"
#  include "csrc/kernels/nvidia/gptq_marlin/gptq_marlin_repack.h"
#  include "csrc/kernels/nvidia/gptq_marlin/marlin_params.h"
#  include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#endif

#include "ksana_llm/kernels/cast.h"
#include "ksana_llm/kernels/permute.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/optional_file.h"
#include "ksana_llm/utils/singleton.h"

namespace ksana_llm {

template <typename T>
QuantWeight<T>::QuantWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context,
                            std::unordered_map<std::string, Tensor>& weights_map,
                            std::unordered_map<std::string, DataType>& weights_data_type_map)
    : weights_map_(weights_map),
      weights_data_type_map_(weights_data_type_map),
      rank_(rank),
      context_(context),
      model_config_(model_config) {
  enable_ = CheckQuantModel();
  tensor_manager_ = std::make_shared<TensorManager>(rank, weights_map_);
  tensor_para_size_ = model_config.tensor_para_size;
  expert_world_size_ = model_config.expert_world_size;
  expert_para_size_ = model_config.expert_para_size;
  weight_data_type_ = model_config.weight_data_type;

  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);

  // extract required layer idx
  for (auto idx = pipeline_config_.lower_layer_idx; idx <= pipeline_config_.upper_layer_idx; ++idx) {
    required_layer_idx_.all.emplace(idx);
  }
  KLLM_LOG_INFO << "QuantWeight IsChief:" << context_->IsChief() << ", layer:[" << pipeline_config_.lower_layer_idx
                << ", " << pipeline_config_.upper_layer_idx << "].";

  // add nextn predict layers
  if (static_cast<int>(pipeline_config_.lower_nextn_layer_idx) >= static_cast<int>(model_config_.num_layer)) {
    for (auto idx = pipeline_config_.lower_nextn_layer_idx; idx <= pipeline_config_.upper_nextn_layer_idx; ++idx) {
      required_layer_idx_.all.emplace(idx);
    }
    KLLM_LOG_INFO << "QuantWeight IsChief:" << context_->IsChief() << ", nextn layer:["
                  << pipeline_config_.lower_nextn_layer_idx << ", " << pipeline_config_.upper_nextn_layer_idx << "].";
  }

  // extract dense and moe layer idx
  for (const auto idx : required_layer_idx_.all) {
    if (!model_config_.is_moe || idx < model_config_.moe_config.first_k_dense_replace) {
      required_layer_idx_.dense.emplace(idx);
    } else {
      required_layer_idx_.moe.emplace(idx);
    }
  }

  // init expert map
  // TODO(zezhao) 与 common_moe_weight.cpp 复用一份
  ExpertParallelConfig expert_parallel_config;
  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(expert_parallel_config);
  size_t expert_node_rank = expert_parallel_config.expert_node_rank;
  size_t num_experts = model_config_.moe_config.num_experts;
  size_t expert_rank_count = expert_para_size_ * expert_world_size_;
  size_t num_experts_per_rank = (num_experts + expert_rank_count - 1) / expert_rank_count;
  expert_map_ = std::vector<int>(num_experts, num_experts_per_rank + 1);
  size_t node_expert_offset = expert_node_rank * expert_para_size_;
  size_t expert_offset =
      (expert_rank_count > 1) ? ((rank % expert_para_size_) * num_experts_per_rank) : 0;
  size_t expert_start_id = node_expert_offset + expert_offset;
  size_t expert_end_id = std::min(num_experts, expert_start_id+ num_experts_per_rank);
  for (size_t i = expert_start_id; i < expert_end_id; ++i) {
    expert_map_[i] = i - expert_start_id;
  }
}

template <typename T>
QuantWeight<T>::~QuantWeight() {}

template <typename T>
bool QuantWeight<T>::IsEnable() {
  return enable_;
}

template <typename T>
bool QuantWeight<T>::FilterOutQuantWeight(const std::string& tensor_name) {
  if (!enable_) {
    return false;
  }

  std::vector<std::string> skip_lists = {".o_proj.bias", ".gate_proj.bias", ".up_proj.bias", ".down_proj.bias"};
  if (model_config_.quant_config.method == QUANT_GPTQ) {
    skip_lists.push_back(".qzeros");
  }
  if (model_config_.quant_config.desc_act != true || model_config_.quant_config.method == QUANT_AWQ) {
    skip_lists.push_back(".g_idx");
  }
  for (const std::string& skip : skip_lists) {
    if (tensor_name.find(skip) != std::string::npos) {
      return true;
    }
  }
  return false;
}

template <typename T>
bool QuantWeight<T>::CheckQuantModel() {
  // TODO(jinxcwu): make a struct to store different quant type: gptq, awq, ...
  if (model_config_.is_quant) {
    if (model_config_.quant_config.method == QUANT_GPTQ) {
      return true;
    }
    if (model_config_.quant_config.method == QUANT_AWQ) {
      return true;
    }
    if (model_config_.quant_config.method == QUANT_FP8_E4M3) {
      if (context_->IsGemmFp8Supported()) {
        KLLM_LOG_INFO << "Device is sufficient to support FP8 GEMM.";
      } else {
        KLLM_THROW("Device is insufficient to support FP8 GEMM.");
      }
    }
  }
  return false;
}

// Only for fuse_moe_gptq_awq triton op
template <typename T>
void QuantWeight<T>::LoadMoeIntQuantWeight(const std::string& tensor_name, std::vector<size_t>& weight_shape,
                                           DataType& weight_data_type, void* weight_ptr) {
  SetDevice(rank_);
  // TODO(winminkong): support awq moe
  if (tensor_name.find(".qweight") != std::string::npos || tensor_name.find(".scales") != std::string::npos) {
    bool is_qweight = false;
    size_t moe_inter_size = model_config_.moe_config.moe_inter_size;
    size_t moe_inter_size_per_rank = DivRoundUp(moe_inter_size, tensor_para_size_);
    size_t num_experts = model_config_.moe_config.num_experts;
    size_t hidden_units = model_config_.hidden_units;
    size_t pack_factor = 32 / model_config_.quant_config.bits;
    size_t group_size = model_config_.quant_config.group_size;

#ifdef ENABLE_CUDA
    if (weight_ptr == nullptr) {
      KLLM_LOG_ERROR << fmt::format("The {}'s weight_ptr is null", tensor_name);
    }
    // Preprocess, transpose and cast qweight tensor type from int32 to uint8
    auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
    torch::Tensor tensor =
        torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);

    tensor = tensor.t().contiguous();
    if (tensor_name.find(".qweight") != std::string::npos) {
      is_qweight = true;
      tensor = tensor.view(torch::kUInt8);
    }

    DataType processed_tensor_type = GetDataTypeFromTorchType(tensor.scalar_type());
    int layer_idx = -1, expert_idx = -1;
    GetExpertsScaleIdx(tensor_name, layer_idx, expert_idx);
    // Postprocess, split tensor for TP and copy to cuda device
    if (tensor_name.find(".gate_proj.") != std::string::npos || tensor_name.find(".up_proj.") != std::string::npos) {
      if (tensor.sizes()[0] != moe_inter_size || tensor.strides()[1] != 1) {
        KLLM_THROW(fmt::format("The weight named {} transpose failed.", tensor_name));
      }
      if (is_qweight &&
          (tensor.sizes()[1] != (hidden_units / pack_factor * 4) || processed_tensor_type != TYPE_UINT8)) {
        KLLM_THROW(fmt::format("The weight named {} cast data type failed.", tensor_name));
      }
      std::vector<size_t> up_gate_experts_shape = {num_experts, moe_inter_size_per_rank * 2,
                                                   static_cast<size_t>(tensor.sizes()[1])};
      std::string up_gate_experts_name = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.up_gate_proj." +
                                         (is_qweight ? "weight" : "scales");
      if (weights_map_.find(up_gate_experts_name) == weights_map_.end()) {
        tensor_manager_->AddWeightTensor(up_gate_experts_name, up_gate_experts_shape, processed_tensor_type);
        weights_data_type_map_[up_gate_experts_name] = processed_tensor_type;
      }

      size_t expert_pitch =
          moe_inter_size_per_rank * static_cast<size_t>(tensor.sizes()[1]) * GetTypeSize(processed_tensor_type);
      size_t double_expert_pitch = expert_pitch * 2;
      size_t src_upgate_offset = rank_;
      src_upgate_offset *= expert_pitch;
      Tensor& up_gate_experts_tensor = weights_map_[up_gate_experts_name];
      if (tensor_name.find(".gate_proj.") != std::string::npos) {
        MemcpyAsync(up_gate_experts_tensor.GetPtr<void>() + expert_idx * double_expert_pitch,
                    tensor.data_ptr() + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                    context_->GetMemoryManageStreams()[rank_]);
      } else if (tensor_name.find(".up_proj.") != std::string::npos) {
        MemcpyAsync(up_gate_experts_tensor.GetPtr<void>() + expert_idx * double_expert_pitch + expert_pitch,
                    tensor.data_ptr() + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                    context_->GetMemoryManageStreams()[rank_]);
      }
    }

    if (tensor_name.find(".down_proj.") != std::string::npos) {
      if (tensor.sizes()[0] != hidden_units || tensor.strides()[1] != 1) {
        KLLM_THROW(fmt::format("The weight named {} transpose failed.", tensor_name));
      }
      if (is_qweight && (tensor.sizes()[1] != (moe_inter_size / pack_factor * 4))) {
        KLLM_THROW(fmt::format("The weight named {} cast data type failed.", tensor_name));
      }

      size_t down_inter_size_per_rank = DivRoundUp(static_cast<size_t>(tensor.sizes()[1]), tensor_para_size_);
      std::vector<size_t> down_experts_shape = {num_experts, hidden_units, down_inter_size_per_rank};
      std::string down_experts_name =
          "model.layers." + std::to_string(layer_idx) + ".mlp.experts.down_proj." + (is_qweight ? "weight" : "scales");
      if (weights_map_.find(down_experts_name) == weights_map_.end()) {
        tensor_manager_->AddWeightTensor(down_experts_name, down_experts_shape, processed_tensor_type);
        weights_data_type_map_[down_experts_name] = processed_tensor_type;
      }

      size_t src_down_offset = rank_;
      size_t dst_pitch = down_inter_size_per_rank * GetTypeSize(processed_tensor_type);
      size_t src_pitch = static_cast<size_t>(tensor.sizes()[1]) * GetTypeSize(processed_tensor_type);
      size_t expert_pitch = down_inter_size_per_rank * hidden_units * GetTypeSize(processed_tensor_type);
      src_down_offset *= dst_pitch;
      Tensor& down_experts_tensor = weights_map_[down_experts_name];
      Memcpy2DAsync(down_experts_tensor.GetPtr<void>() + expert_idx * expert_pitch, dst_pitch,
                    tensor.data_ptr() + src_down_offset, src_pitch, dst_pitch, hidden_units, MEMCPY_HOST_TO_DEVICE,
                    context_->GetMemoryManageStreams()[rank_]);
    }
    KLLM_LOG_DEBUG << "Success load weight:" << tensor_name << " on rank " << rank_;
#else
    KLLM_LOG_DEBUG << "Not support load moe weight:" << tensor_name;
#endif
  }
}

template <typename T>
bool QuantWeight<T>::LoadQuantWeight(const std::string& tensor_name, std::vector<size_t>& weight_shape,
                                     DataType& weight_data_type, void* weight_ptr) {
  if (!enable_) {
    return false;
  }

#ifdef ENABLE_CUDA
  int tp = tensor_para_size_;
  int slice_pos = rank_;
  if (model_config_.quant_config.desc_act == true && tensor_name.find(".scales") != std::string::npos) {
    tp = 1;
    slice_pos = 0;
  }
  if (tensor_name.find(".g_idx") != std::string::npos) {
    auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
    torch::Tensor tensor =
        torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);
    if (tensor_name.find("W_pack") != std::string::npos) {
      std::string q_proj_name = std::regex_replace(tensor_name, std::regex("W_pack"), "q_proj");
      std::string k_proj_name = std::regex_replace(tensor_name, std::regex("W_pack"), "k_proj");
      std::string v_proj_name = std::regex_replace(tensor_name, std::regex("W_pack"), "v_proj");
      AddWeightFromTorchTensor(q_proj_name, tensor);
      AddWeightFromTorchTensor(k_proj_name, tensor);
      AddWeightFromTorchTensor(v_proj_name, tensor);
    } else if (model_config_.type == "chatglm" && tensor_name.find("gate_proj") != std::string::npos) {
      const std::string gate_name = tensor_name;
      const std::string up_name = std::regex_replace(gate_name, std::regex("gate"), "up");
      AddWeightFromTorchTensor(gate_name, tensor);
      AddWeightFromTorchTensor(up_name, tensor);
    } else if (tensor_name.find("o_proj") != std::string::npos || tensor_name.find("down_proj") != std::string::npos) {
      size_t single_size = tensor.size(0) / tensor_para_size_;
      tensor = tensor.slice(0, rank_ * single_size, (rank_ + 1) * single_size).contiguous();
      AddWeightFromTorchTensor(tensor_name, tensor);
    } else {
      AddWeightFromTorchTensor(tensor_name, tensor);
    }
    return true;
  } else if (tensor_name.find(".qweight") != std::string::npos || tensor_name.find(".scales") != std::string::npos ||
             tensor_name.find(".qzeros") != std::string::npos) {
    if (tensor_name.find("W_pack") != std::string::npos) {
      size_t q_proj_size = model_config_.size_per_head * model_config_.head_num;
      size_t kv_proj_size = model_config_.size_per_head * model_config_.num_key_value_heads;
      if (q_proj_size % tensor_para_size_ != 0 || kv_proj_size % tensor_para_size_ != 0) {
        KLLM_THROW(
            fmt::format("Model can't run with tensor_para_size == {}. "
                        "The size of q_proj_size {} or kv_proj_size {} cannot be evenly divided by the size of "
                        "tensor_parallel_size_.",
                        tensor_para_size_, q_proj_size, kv_proj_size));
      }
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      torch::Tensor tensor =
          torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);

      std::string q_proj_name = std::regex_replace(tensor_name, std::regex("W_pack"), "q_proj");
      std::string k_proj_name = std::regex_replace(tensor_name, std::regex("W_pack"), "k_proj");
      std::string v_proj_name = std::regex_replace(tensor_name, std::regex("W_pack"), "v_proj");

      tensor = CutlassAutoUnpack(tensor_name, tensor);
      size_t s = (q_proj_size + kv_proj_size + kv_proj_size) / tensor.size(1);
      q_proj_size /= s;
      kv_proj_size /= s;
      auto tensors = torch::split(
          tensor,
          {static_cast<int64_t>(q_proj_size), static_cast<int64_t>(kv_proj_size), static_cast<int64_t>(kv_proj_size)},
          1);

      q_proj_size /= tensor_para_size_;
      kv_proj_size /= tensor_para_size_;
      tensors[0] = tensors[0].slice(1, rank_ * q_proj_size, (rank_ + 1) * q_proj_size).contiguous();
      tensors[1] = tensors[1].slice(1, rank_ * kv_proj_size, (rank_ + 1) * kv_proj_size).contiguous();
      tensors[2] = tensors[2].slice(1, rank_ * kv_proj_size, (rank_ + 1) * kv_proj_size).contiguous();

      AddWeightFromTorchTensor(q_proj_name, tensors[0]);
      weights_data_type_map_[q_proj_name] = weight_data_type;
      AddWeightFromTorchTensor(k_proj_name, tensors[1]);
      weights_data_type_map_[k_proj_name] = weight_data_type;
      AddWeightFromTorchTensor(v_proj_name, tensors[2]);
      weights_data_type_map_[v_proj_name] = weight_data_type;
    } else if (tensor_name.find(".experts.") != std::string::npos) {
      LoadMoeIntQuantWeight(tensor_name, weight_shape, weight_data_type, weight_ptr);
    } else if (tensor_name.find("o_proj") != std::string::npos || tensor_name.find("down_proj") != std::string::npos) {
      if (weight_shape[0] % tp != 0) {
        KLLM_THROW(
            fmt::format("Model can't run with tensor_para_size == {}."
                        "The size of weight_shape[0] {} cannot be evenly divided by the size of tensor_para_size_",
                        tp, weight_shape[0]));
      }
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      torch::Tensor tensor =
          torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);

      tensor = CutlassAutoUnpack(tensor_name, tensor);

      size_t single_size = tensor.size(0) / tp;
      tensor = tensor.slice(0, slice_pos * single_size, (slice_pos + 1) * single_size).contiguous();
      AddWeightFromTorchTensor(tensor_name, tensor);
      weights_data_type_map_[tensor_name] = weight_data_type;
    } else if (tensor_name.find("kv_a_proj_with_mqa") != std::string::npos) {
      // For DeepSeek, Replicate to TP, and split to kv_a_lora_proj and kv_a_rope_proj
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      torch::Tensor tensor =
          torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);
      tensor = CutlassAutoUnpack(tensor_name, tensor);

      size_t kv_lora_rank = model_config_.mla_config.kv_lora_rank;
      size_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
      if (tensor_name.find(".qzeros") != std::string::npos) {
        size_t pack_factor = 32 / model_config_.quant_config.bits;
        kv_lora_rank /= pack_factor;
        qk_rope_head_dim /= pack_factor;
      }
      auto tensors =
          torch::split(tensor, {static_cast<int64_t>(kv_lora_rank), static_cast<int64_t>(qk_rope_head_dim)}, -1);
      torch::Tensor kv_a_lora_tensor = tensors[0].contiguous();
      torch::Tensor kv_a_rope_tensor = tensors[1].contiguous();

      const std::string kv_a_lora_name =
          std::regex_replace(tensor_name, std::regex("kv_a_proj_with_mqa"), "kv_a_lora_proj");
      const std::string kv_a_rope_name =
          std::regex_replace(tensor_name, std::regex("kv_a_proj_with_mqa"), "kv_a_rope_proj");

      AddWeightFromTorchTensor(kv_a_lora_name, kv_a_lora_tensor);
      weights_data_type_map_[kv_a_lora_name] = weight_data_type;
      AddWeightFromTorchTensor(kv_a_rope_name, kv_a_rope_tensor);
      weights_data_type_map_[kv_a_rope_name] = weight_data_type;
    } else if (tensor_name.find("q_a_proj") != std::string::npos) {
      // For DeepSeek, Replicate to TP
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      torch::Tensor tensor =
          torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);
      tensor = CutlassAutoUnpack(tensor_name, tensor);

      AddWeightFromTorchTensor(tensor_name, tensor);
      weights_data_type_map_[tensor_name] = weight_data_type;
    } else if (tensor_name.find("kv_b_proj") != std::string::npos) {
      // For DeepSeek, Column slice to TP, and split to kv_b_nope_proj and v_head_proj
      size_t head_num = model_config_.head_num;
      size_t qk_nope_head_dim = model_config_.mla_config.qk_nope_head_dim;
      size_t v_head_dim = model_config_.mla_config.v_head_dim;
      if (tensor_name.find(".qzeros") != std::string::npos) {
        size_t pack_factor = 32 / model_config_.quant_config.bits;
        qk_nope_head_dim /= pack_factor;
        v_head_dim /= pack_factor;
      }
      if (head_num * (qk_nope_head_dim + v_head_dim) != weight_shape[1]) {
        KLLM_THROW(
            fmt::format("The shape of the 1th dim of the weight named '{}' is not equal to (num_head {} * "
                        "(qk_nope_head_dim {} + v_head_dim {})).",
                        tensor_name, head_num, qk_nope_head_dim, v_head_dim));
      }
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      std::vector<int64_t> tensor_shape = {static_cast<int64_t>(weight_shape[0]), static_cast<int64_t>(head_num),
                                           static_cast<int64_t>(qk_nope_head_dim + v_head_dim)};
      torch::Tensor tensor = torch::from_blob(weight_ptr, tensor_shape, options);
      tensor = CutlassAutoUnpack(tensor_name, tensor);

      auto tensors =
          torch::split(tensor, {static_cast<int64_t>(qk_nope_head_dim), static_cast<int64_t>(v_head_dim)}, -1);
      torch::Tensor kv_b_nope_tensor = tensors[0].contiguous();
      torch::Tensor v_head_tensor = tensors[1].contiguous();

      size_t single_size = head_num / tensor_para_size_;
      kv_b_nope_tensor =
          kv_b_nope_tensor.slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous().flatten(1);
      v_head_tensor = v_head_tensor.slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous().flatten(1);
      const std::string kv_b_nope_name = std::regex_replace(tensor_name, std::regex("kv_b_proj"), "kv_b_nope_proj");
      const std::string v_head_name = std::regex_replace(tensor_name, std::regex("kv_b_proj"), "v_head_proj");
      AddWeightFromTorchTensor(kv_b_nope_name, kv_b_nope_tensor);
      weights_data_type_map_[kv_b_nope_name] = weight_data_type;
      AddWeightFromTorchTensor(v_head_name, v_head_tensor);
      weights_data_type_map_[v_head_name] = weight_data_type;
    } else if (tensor_name.find("q_b_proj") != std::string::npos) {
      // For DeepSeek, Column slice to TP, and split to q_b_nope_proj and q_b_rope_proj
      size_t head_num = model_config_.head_num;
      size_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
      size_t qk_nope_head_dim = model_config_.mla_config.qk_nope_head_dim;
      if (tensor_name.find(".qzeros") != std::string::npos) {
        size_t pack_factor = 32 / model_config_.quant_config.bits;
        qk_rope_head_dim /= pack_factor;
        qk_nope_head_dim /= pack_factor;
      }
      // TODO(winminkong): support deepseek v2 q_b_proj
      if ((qk_nope_head_dim + qk_rope_head_dim) * head_num != weight_shape[1]) {
        KLLM_THROW(fmt::format(
            "The shape of the 1th dim of the weight named '{} ({})' is not equal to the sum of qk_nope_head_dim {} "
            "and qk_rope_head_dim {}.",
            tensor_name, weight_shape[1], qk_nope_head_dim, qk_rope_head_dim));
      }
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      std::vector<int64_t> tensor_shape = {static_cast<int64_t>(weight_shape[0]), static_cast<int64_t>(head_num),
                                           static_cast<int64_t>(qk_nope_head_dim + qk_rope_head_dim)};
      torch::Tensor tensor = torch::from_blob(weight_ptr, tensor_shape, options);
      tensor = CutlassAutoUnpack(tensor_name, tensor);

      auto tensors =
          torch::split(tensor, {static_cast<int64_t>(qk_nope_head_dim), static_cast<int64_t>(qk_rope_head_dim)}, -1);
      torch::Tensor q_b_nope_tensor = tensors[0].contiguous();
      torch::Tensor q_b_rope_tensor = tensors[1].contiguous();

      size_t single_size = head_num / tensor_para_size_;
      q_b_nope_tensor =
          q_b_nope_tensor.slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous().flatten(1);
      q_b_rope_tensor =
          q_b_rope_tensor.slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous().flatten(1);
      const std::string q_b_nope_name = std::regex_replace(tensor_name, std::regex("q_b_proj"), "q_b_nope_proj");
      const std::string q_b_rope_name = std::regex_replace(tensor_name, std::regex("q_b_proj"), "q_b_rope_proj");
      AddWeightFromTorchTensor(q_b_nope_name, q_b_nope_tensor);
      weights_data_type_map_[q_b_nope_name] = weight_data_type;
      AddWeightFromTorchTensor(q_b_rope_name, q_b_rope_tensor);
      weights_data_type_map_[q_b_rope_name] = weight_data_type;
    } else {
      if (weight_shape[1] % tensor_para_size_ != 0) {
        KLLM_THROW(
            fmt::format("Model can't run with tensor_para_size == {}."
                        "The size of weight_shape[1] {} cannot be evenly divided by the size of tensor_para_size_",
                        tensor_para_size_, weight_shape[1]));
      }
      auto options = torch::TensorOptions().device(torch::kCPU).dtype(GetTorchTypeFromDataType(weight_data_type));
      torch::Tensor tensor =
          torch::from_blob(weight_ptr, std::vector<int64_t>(weight_shape.begin(), weight_shape.end()), options);

      tensor = CutlassAutoUnpack(tensor_name, tensor);

      if (model_config_.type == "chatglm" && tensor_name.find("gate_proj") != std::string::npos) {
        const std::string gate_name = tensor_name;
        const std::string up_name = std::regex_replace(gate_name, std::regex("gate"), "up");

        auto tensors = torch::chunk(tensor, 2, -1);

        const size_t single_size = tensors[0].size(1) / tensor_para_size_;
        torch::Tensor gate_tensor = tensors[0].slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous();
        torch::Tensor up_tensor = tensors[1].slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous();

        AddWeightFromTorchTensor(gate_name, gate_tensor);
        weights_data_type_map_[gate_name] = weight_data_type;
        AddWeightFromTorchTensor(up_name, up_tensor);
        weights_data_type_map_[up_name] = weight_data_type;
      } else {
        size_t single_size = tensor.size(1) / tensor_para_size_;
        tensor = tensor.slice(1, rank_ * single_size, (rank_ + 1) * single_size).contiguous();
        AddWeightFromTorchTensor(tensor_name, tensor);
        weights_data_type_map_[tensor_name] = weight_data_type;
      }
      KLLM_LOG_INFO << "success load mlp weight : " << tensor_name;
    }
    return true;
  }
#endif
  return false;
}

#ifdef ENABLE_CUDA
template <typename T>
torch::Tensor QuantWeight<T>::CutlassAutoUnpack(const std::string& tensor_name, torch::Tensor& tensor) {
  if (model_config_.quant_config.backend != CUTLASS_BACKEND) {
    return tensor;
  }
  if (tensor_name.find(".qweight") != std::string::npos) {
    if (model_config_.quant_config.method == QUANT_GPTQ) {
      tensor = CutlassUnpackGPTQ(tensor);
    } else if (model_config_.quant_config.method == QUANT_AWQ) {
      tensor = CutlassUnpackAWQ(tensor, model_config_.quant_config.bits, model_config_.quant_config.group_size);
    }
    int8_t zero = std::pow(2, model_config_.quant_config.bits - 1);
    tensor = (tensor - zero).contiguous();
    tensor = CutlassPackInt8ToPackedInt4(tensor);
  }
  if (tensor_name.find(".qzeros") != std::string::npos && model_config_.quant_config.method == QUANT_AWQ) {
    tensor = CutlassUnpackAWQ(tensor, model_config_.quant_config.bits, model_config_.quant_config.group_size);
    tensor = tensor.to(torch::kHalf);
  }
  return tensor;
}

// Follow the logic from https://github.com/casper-hansen/AutoAWQ/blob/v0.2.6/awq/utils/packing_utils.py
template <typename T>
torch::Tensor QuantWeight<T>::CutlassUnpackAWQ(const torch::Tensor& qweight, int bits, int group_size) {
  torch::Tensor iweight = CutlassUnpackQWeight(qweight, bits);
  torch::Tensor reverse_order_tensor = CutlassGetReverseOrder(iweight, bits);
  iweight = iweight.index_select(1, reverse_order_tensor).contiguous();
  auto mask = (1 << bits) - 1;
  iweight = torch::bitwise_and(iweight, mask);
  return iweight.contiguous();
}

template <typename T>
torch::Tensor QuantWeight<T>::CutlassGetReverseOrder(const torch::Tensor& iweights, int bits) {
  torch::Tensor reverse_order_tensor = torch::arange(iweights.size(-1), torch::kInt64);
  reverse_order_tensor = reverse_order_tensor.view({-1, 32 / bits});
  reverse_order_tensor =
      reverse_order_tensor.index_select(1, torch::tensor({0, 4, 1, 5, 2, 6, 3, 7}, torch::kInt64)).contiguous();
  reverse_order_tensor = reverse_order_tensor.view({-1});
  return reverse_order_tensor;
}

template <typename T>
torch::Tensor QuantWeight<T>::CutlassUnpackQWeight(const torch::Tensor& qtensor, int bits) {
  torch::Tensor shifts = torch::arange(0, 32, bits).unsqueeze(0).unsqueeze(0);
  torch::Tensor itensor = torch::bitwise_right_shift(qtensor.unsqueeze(-1), shifts).to(torch::kInt8);
  itensor = itensor.view({itensor.size(0), -1});
  return itensor;
}

// Unpack [k/groupsize,n]int32 to [k,n]int4
template <typename T>
torch::Tensor QuantWeight<T>::CutlassUnpackGPTQ(const torch::Tensor& w_packed) {
  auto w_packed_contiguous = w_packed.t().contiguous();
  auto w_packed_int4x2 = w_packed_contiguous.view(torch::kUInt8);
  auto w_unpacked = torch::zeros({w_packed_int4x2.size(0), w_packed_int4x2.size(1) * 2}, torch::kInt8);
  w_unpacked.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, torch::indexing::None, 2)},
                        w_packed_int4x2 % 16);
  w_unpacked.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None, 2)},
                        w_packed_int4x2 / 16);
  return w_unpacked.t().contiguous();
}

// Pack [k,n]int4 to [k,n/2]int8, each byte save 2 int4 weight
template <typename T>
torch::Tensor QuantWeight<T>::CutlassPackInt8ToPackedInt4(torch::Tensor weight) {
  std::vector<int64_t> packed_tensor_size(weight.dim());
  for (int i = 0; i < weight.dim(); ++i) {
    packed_tensor_size[i] = weight.size(i);
  }
  packed_tensor_size[weight.dim() - 1] = (packed_tensor_size[weight.dim() - 1] + 1) / 2;

  torch::Tensor packed_weight =
      torch::zeros(packed_tensor_size, torch::dtype(torch::kInt8).device(torch::kCPU).requires_grad(false));

  int8_t* unpacked_ptr = reinterpret_cast<int8_t*>(weight.data_ptr());
  int8_t* packed_ptr = reinterpret_cast<int8_t*>(packed_weight.data_ptr());

  for (int64_t packed_idx = 0; packed_idx < packed_weight.numel(); ++packed_idx) {
    int8_t packed_int4s = 0;
    int8_t elt_0 = unpacked_ptr[2 * packed_idx + 0];
    int8_t elt_1 = unpacked_ptr[2 * packed_idx + 1];

    packed_int4s |= ((elt_0 & 0x0F));
    packed_int4s |= int8_t(elt_1 << 4);

    packed_ptr[packed_idx] = packed_int4s;
  }
  return packed_weight;
}

template <typename T>
torch::Tensor QuantWeight<T>::CutlassPreprocessWeightsForMixedGemmWarpper(torch::Tensor row_major_quantized_weight,
                                                                          llm_kernels::nvidia::QuantType quant_type) {
  const size_t bits_in_quant_type = get_weight_quant_bits(quant_type);

  const size_t num_experts = row_major_quantized_weight.dim() == 2 ? 1 : row_major_quantized_weight.size(0);
  const size_t num_rows = row_major_quantized_weight.size(-2);
  const size_t num_cols = (8 / bits_in_quant_type) * row_major_quantized_weight.size(-1);

  torch::Tensor processed_tensor = torch::zeros_like(row_major_quantized_weight);
  int8_t* input_byte_ptr = reinterpret_cast<int8_t*>(row_major_quantized_weight.data_ptr());
  int8_t* output_byte_ptr = reinterpret_cast<int8_t*>(processed_tensor.data_ptr());

  preprocess_weights_for_mixed_gemm(output_byte_ptr, input_byte_ptr, {num_experts, num_rows, num_cols}, quant_type);

  return processed_tensor;
}

// https://github.com/vllm-project/vllm/blob/v0.5.3/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L162
template <typename T>
torch::Tensor QuantWeight<T>::MarlinPermuteScales(torch::Tensor s, int size_k, int size_n, int group_size) {
  std::vector<int64_t> scale_perm_vec;
  for (int i = 0; i < 8; i++) {
    for (int j = 0; j < 8; j++) {
      scale_perm_vec.push_back(i + 8 * j);
    }
  }
  torch::Tensor scale_perm = torch::tensor(scale_perm_vec, torch::kInt64).to(torch::kCUDA);

  std::vector<int64_t> scale_perm_single_vec;
  for (int i = 0; i < 4; i++) {
    for (int j : {0, 1, 8, 9, 16, 17, 24, 25}) {
      scale_perm_single_vec.push_back(2 * i + j);
    }
  }
  torch::Tensor scale_perm_single = torch::tensor(scale_perm_single_vec, torch::kInt64).to(torch::kCUDA);

  if (group_size < size_k && group_size != -1) {
    s = s.reshape({-1, static_cast<int64_t>(scale_perm_vec.size())});
    s = s.index_select(1, scale_perm);
  } else {
    s = s.reshape({-1, static_cast<int64_t>(scale_perm_single_vec.size())});
    s = s.index_select(1, scale_perm_single);
  }
  return s = s.reshape({-1, size_n}).contiguous();
}

template <typename T>
torch::Tensor QuantWeight<T>::MarlinUnpackCols(const torch::Tensor& packed_q_w, int num_bits, int size_k, int size_n) {
  int pack_factor = 32 / num_bits;
  torch::Tensor q_res = torch::zeros({size_k, size_n}, torch::kInt32);
  torch::Tensor packed_w = packed_q_w.clone();
  int mask = (1 << num_bits) - 1;
  for (int i = 0; i < pack_factor; ++i) {
    torch::Tensor vals = packed_w.bitwise_and(mask);
    packed_w = packed_w.bitwise_right_shift(num_bits);
    q_res.index_put_({torch::indexing::Slice(), torch::indexing::Slice(i, torch::indexing::None, pack_factor)}, vals);
  }
  return q_res.contiguous();
}

template <typename T>
torch::Tensor QuantWeight<T>::MarlinPackCols(const torch::Tensor& q_w, int num_bits, int size_k, int size_n) {
  int pack_factor = 32 / num_bits;
  torch::Tensor q_res = torch::zeros({size_k, size_n / pack_factor}, torch::kInt32);
  for (int i = 0; i < pack_factor; ++i) {
    torch::Tensor val =
        q_w.index({torch::indexing::Slice(), torch::indexing::Slice(i, torch::indexing::None, pack_factor)});
    val = val.bitwise_left_shift(num_bits * i);
    q_res = q_res.bitwise_or(val);
  }
  return q_res.contiguous();
}

// https://github.com/vllm-project/vllm/blob/v0.5.3/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L188
template <typename T>
torch::Tensor QuantWeight<T>::MarlinZeroPoints(const torch::Tensor& zp_, int size_k, int size_n, int num_bits) {
  std::vector<int64_t> scale_perm_vec;
  for (int i = 0; i < 8; i++) {
    for (int j = 0; j < 8; j++) {
      scale_perm_vec.push_back(i + 8 * j);
    }
  }
  torch::Tensor scale_perm = torch::tensor(scale_perm_vec, torch::kInt64);

  torch::Tensor zp = zp_.clone();
  zp = zp.reshape({-1, scale_perm.size(0)});
  zp = zp.index_select(1, scale_perm);

  torch::Tensor interleave;
  if (num_bits == 4) {
    interleave = torch::tensor({0, 2, 4, 6, 1, 3, 5, 7}, torch::kInt64);
  } else if (num_bits == 8) {
    interleave = torch::tensor({0, 2, 1, 3}, torch::kInt64);
  }

  zp = zp.reshape({-1, interleave.size(0)});
  zp = zp.index_select(1, interleave);
  zp = zp.reshape({-1, size_n}).contiguous();

  zp = MarlinPackCols(zp, num_bits, size_k, size_n);

  return zp;
}

// https://github.com/vllm-project/vllm/blob/v0.5.3/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L201
template <typename T>
torch::Tensor QuantWeight<T>::MarlinAwqToMarlinZeroPoints(const torch::Tensor& q_zp_packed, int size_k, int size_n,
                                                          int num_bits) {
  torch::Tensor q_zp = MarlinUnpackCols(q_zp_packed, num_bits, size_k, size_n);
  torch::Tensor undo_interleave;
  if (num_bits == 4) {
    undo_interleave = torch::argsort(torch::tensor({0, 2, 4, 6, 1, 3, 5, 7}));
  } else if (num_bits == 8) {
    undo_interleave = torch::argsort(torch::tensor({0, 2, 1, 3}));
  }
  q_zp = q_zp.reshape({-1, undo_interleave.size(0)});
  q_zp = q_zp.index_select(1, undo_interleave);
  q_zp = q_zp.reshape({-1, size_n}).contiguous();

  torch::Tensor marlin_zp = MarlinZeroPoints(q_zp, size_k, size_n, num_bits);
  return marlin_zp;
}

template <typename T>
torch::Tensor QuantWeight<T>::MarlinSortGIdx(torch::Tensor& g_idx) {
  torch::Tensor g_idx_sort_indices = torch::argsort(g_idx, true, 0, false);
  g_idx = g_idx.index_select(0, g_idx_sort_indices).contiguous();
  return g_idx_sort_indices.to(torch::kInt32);
}
#endif

template <typename T>
Status QuantWeight<T>::PackAndBindGroupTensor(int layer_idx, const std::string& needed_slove_weight_name) {
  std::string qweight_name = fmt::format("model.layers.{}.{}.qweight", layer_idx, needed_slove_weight_name);
  std::string scales_name = fmt::format("model.layers.{}.{}.scales", layer_idx, needed_slove_weight_name);
  std::string zeros_name = fmt::format("model.layers.{}.{}.zeros", layer_idx, needed_slove_weight_name);
  std::string gidx_name = fmt::format("model.layers.{}.{}.g_idx", layer_idx, needed_slove_weight_name);
  std::string perm_name = fmt::format("model.layers.{}.{}.perm", layer_idx, needed_slove_weight_name);
  std::string weight_name = fmt::format("model.layers.{}.{}.weight", layer_idx, needed_slove_weight_name);
#ifdef ENABLE_CUDA
  SetDevice(rank_);
  KLLM_LOG_DEBUG << "Starting bind quant weight " << qweight_name << " on rank: " << rank_;
  if (needed_slove_weight_name.find("mlp.experts") == std::string::npos) {
    if (model_config_.quant_config.desc_act == true) {
      torch::Tensor gidx_cpu = GetTorchTensorFromWeight(gidx_name).to(torch::kCPU);
      torch::Tensor perm_cpu = MarlinSortGIdx(gidx_cpu);
      weights_map_.erase(gidx_name);
      AddWeightFromTorchTensor(gidx_name, gidx_cpu);
      AddWeightFromTorchTensor(perm_name, perm_cpu);
    }

    torch::Tensor qweight_gpu = GetTorchTensorFromWeight(qweight_name);
    torch::Tensor processed_tensor_cpu;
    if (model_config_.quant_config.backend == CUTLASS_BACKEND) {
      torch::Tensor qweight_cpu = qweight_gpu.to(torch::kCPU);
      processed_tensor_cpu =
          CutlassPreprocessWeightsForMixedGemmWarpper(qweight_cpu, llm_kernels::nvidia::QuantType::W4_A16);
      AddWeightFromTorchTensor(weight_name, processed_tensor_cpu);
    } else if (model_config_.quant_config.backend == MARLIN_BACKEND ||
               needed_slove_weight_name.find("kv_a_rope_proj") != std::string::npos) {
      int pack_factor = 32 / model_config_.quant_config.bits;
      int tile_size = llm_kernels::nvidia::marlin::tile_size;
      if (model_config_.quant_config.method == QUANT_GPTQ) {
        int k = qweight_gpu.size(0) * pack_factor;
        int n = qweight_gpu.size(1);
        auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        torch::Tensor processed_tensor_gpu = torch::empty({k / tile_size, n * tile_size / pack_factor}, options);
        void* perm_ptr = nullptr;
        if (model_config_.quant_config.desc_act == true) {
          torch::Tensor perm_gpu = GetTorchTensorFromWeight(perm_name);
          perm_ptr = perm_gpu.data_ptr();
        }
        InvokeMarlinGptqRepack(
            reinterpret_cast<const uint32_t*>(qweight_gpu.data_ptr()), reinterpret_cast<const uint32_t*>(perm_ptr),
            reinterpret_cast<uint32_t*>(processed_tensor_gpu.data_ptr()), k, n, model_config_.quant_config.bits,
            perm_ptr != nullptr, rank_, context_->GetComputeStreams()[rank_].Get());
        StreamSynchronize(context_->GetComputeStreams()[rank_]);
        processed_tensor_cpu = processed_tensor_gpu.to(torch::kCPU);
      } else if (model_config_.quant_config.method == QUANT_AWQ) {
        int k = qweight_gpu.size(0);
        int n = qweight_gpu.size(1) * pack_factor;
        auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        torch::Tensor processed_tensor_gpu = torch::empty({k / tile_size, n * tile_size / pack_factor}, options);
        InvokeMarlinAwqRepack(reinterpret_cast<const uint32_t*>(qweight_gpu.data_ptr()),
                              reinterpret_cast<uint32_t*>(processed_tensor_gpu.data_ptr()), k, n,
                              model_config_.quant_config.bits, rank_, context_->GetComputeStreams()[rank_].Get());
        StreamSynchronize(context_->GetComputeStreams()[rank_]);
        processed_tensor_cpu = processed_tensor_gpu.to(torch::kCPU);
      } else {
        KLLM_THROW("Unsupported group quant method, only support GPTQ and AWQ.");
      }
      AddWeightFromTorchTensor(weight_name, processed_tensor_cpu);
    } else if (model_config_.quant_config.backend == MACHETE_BACKEND) {
      tensor_manager_->CreateTensorWithSameShape(qweight_name, weight_name);
      Tensor& origin_qweight_tensor = weights_map_[qweight_name];
      Tensor& transpose_weight_tensor = weights_map_[weight_name];
      Permute(origin_qweight_tensor, transpose_weight_tensor, {1, 0}, context_->GetMemoryManageStreams()[rank_]);
      Tensor prepack_weight_tensor = origin_qweight_tensor;

      llm_kernels::nvidia::machete::ScalarType weight_type = (model_config_.quant_config.method == QUANT_GPTQ)
                                                                 ? llm_kernels::nvidia::machete::kU4B8
                                                                 : llm_kernels::nvidia::machete::kU4;
      InvokeMachetePrepackWeight(transpose_weight_tensor.GetPtr<void>(), prepack_weight_tensor.shape,
                                 prepack_weight_tensor.GetPtr<void>(), GetMacheteDataType<T>(), weight_type,
                                 GetMacheteDataType<T>(), context_->GetMemoryManageStreams()[rank_].Get());
      origin_qweight_tensor = transpose_weight_tensor;
      weights_map_[weight_name] = prepack_weight_tensor;
    } else {
      KLLM_THROW("Unsupported backend for group quant, only support CUTLASS, MARLIN and MACHETE(sm 90).");
    }

    weights_map_.erase(qweight_name);

    // In Marlin, GPTQ and AWQ share the same scale layout
    if (model_config_.quant_config.backend == MARLIN_BACKEND ||
        needed_slove_weight_name.find("kv_a_rope_proj") != std::string::npos) {
      torch::Tensor scales_gpu = GetTorchTensorFromWeight(scales_name);
      scales_gpu = MarlinPermuteScales(scales_gpu, model_config_.quant_config.group_size * scales_gpu.size(0),
                                       scales_gpu.size(1), model_config_.quant_config.group_size);
      torch::Tensor scales_cpu = scales_gpu.to(torch::kCPU);
      weights_map_.erase(scales_name);
      AddWeightFromTorchTensor(scales_name, scales_cpu);
    }
  }
  // binding scales
  weights_map_[weight_name].scales = &weights_map_[scales_name];
  // binding zeros
  if (model_config_.quant_config.method == QUANT_AWQ) {
    weights_map_[weight_name].zeros = &weights_map_[zeros_name];
  }

  // binding g_idx and perm
  if (model_config_.quant_config.desc_act == true) {
    weights_map_[weight_name].g_idx = &weights_map_[gidx_name];
    weights_map_[weight_name].perm = &weights_map_[perm_name];
  }
  KLLM_LOG_DEBUG << "Successfully process quant weight name: " << weight_name << " on rank: " << rank_;
  return Status();
#endif
  return Status(RetCode::RET_MODEL_QUANT_FAILED, "Not supported Ascend.");
}

template <typename T>
Status QuantWeight<T>::ConvertGroupTensor() {
  if (!enable_) {
    return Status();
  }

#ifdef ENABLE_CUDA
  SetDevice(rank_);

  bool use_mla = model_config_.use_mla;
  // pack q, k, v to qkv
  std::vector<std::string> needed_slove_weights_name = {"qweight", "scales"};
  if (model_config_.quant_config.method == QUANT_AWQ) {
    needed_slove_weights_name.push_back("qzeros");
  }
  if (model_config_.quant_config.desc_act == true) {
    needed_slove_weights_name.push_back("g_idx");
  }
  if (!use_mla) {
    for (std::string& needed_slove_weight_name : needed_slove_weights_name) {
      for (const auto layer_idx : required_layer_idx_.all) {
        std::string q_name = fmt::format("model.layers.{}.self_attn.q_proj.{}", layer_idx, needed_slove_weight_name);
        std::string k_name = fmt::format("model.layers.{}.self_attn.k_proj.{}", layer_idx, needed_slove_weight_name);
        std::string v_name = fmt::format("model.layers.{}.self_attn.v_proj.{}", layer_idx, needed_slove_weight_name);
        std::string qkv_name =
            fmt::format("model.layers.{}.self_attn.query_key_value.{}", layer_idx, needed_slove_weight_name);

        std::vector<size_t> q_shape = std::vector<size_t>(weights_map_[q_name].shape);
        std::vector<size_t> k_shape = std::vector<size_t>(weights_map_[k_name].shape);
        std::vector<size_t> v_shape = std::vector<size_t>(weights_map_[v_name].shape);

        auto options =
            torch::TensorOptions().device(torch::kCUDA).dtype(GetTorchTypeFromDataType(weights_map_[q_name].dtype));
        torch::Tensor q_tensor_gpu = torch::from_blob(weights_map_[q_name].GetPtr<void>(),
                                                      std::vector<int64_t>(q_shape.begin(), q_shape.end()), options);
        torch::Tensor k_tensor_gpu = torch::from_blob(weights_map_[k_name].GetPtr<void>(),
                                                      std::vector<int64_t>(k_shape.begin(), k_shape.end()), options);
        torch::Tensor v_tensor_gpu = torch::from_blob(weights_map_[v_name].GetPtr<void>(),
                                                      std::vector<int64_t>(v_shape.begin(), v_shape.end()), options);
        torch::Tensor qkv_tensor_gpu = torch::cat({q_tensor_gpu, k_tensor_gpu, v_tensor_gpu}, -1);
        if (model_config_.quant_config.desc_act == true && needed_slove_weight_name == "g_idx") {
          qkv_tensor_gpu = q_tensor_gpu;
        }
        torch::Tensor qkv_tensor = qkv_tensor_gpu.to(torch::kCPU);

        AddWeightFromTorchTensor(qkv_name, qkv_tensor);

        weights_map_.erase(q_name);
        weights_map_.erase(k_name);
        weights_map_.erase(v_name);
      }
    }
  }

  // convert qzeros
  if (model_config_.quant_config.method == QUANT_AWQ) {
    // TODO(winminkong) : MLA does not currently support AWQ, will be added.
    needed_slove_weights_name = {"self_attn.query_key_value", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                                 "mlp.down_proj"};
    for (std::string& needed_slove_weight_name : needed_slove_weights_name) {
      for (const auto layer_idx : required_layer_idx_.all) {
        std::string scales_name = fmt::format("model.layers.{}.{}.scales", layer_idx, needed_slove_weight_name);
        std::string qzeros_name = fmt::format("model.layers.{}.{}.qzeros", layer_idx, needed_slove_weight_name);
        std::string zeros_name = fmt::format("model.layers.{}.{}.zeros", layer_idx, needed_slove_weight_name);

        torch::Tensor scales_gpu = GetTorchTensorFromWeight(scales_name);
        torch::Tensor qzeros_gpu = GetTorchTensorFromWeight(qzeros_name);

        torch::Tensor zeros_cpu;
        if (model_config_.quant_config.backend == CUTLASS_BACKEND) {
          // In AWQ: weight@fp16 = scale@fp16 * (qweight@uint4 - zeros@uint4)
          // In cutlass kernel: weight@fp16 = scale@fp16 * qweight@int4 + zeros@fp16
          // So: weight = scale * (qweight - zeros)
          //            = scale * (qweight - 8 + 8 - zeros)
          //            = scale * (qweight - 8) + scale * (8 - zeros)
          int8_t zero = std::pow(2, model_config_.quant_config.bits - 1);
          zeros_cpu = (scales_gpu * (zero - qzeros_gpu)).to(torch::kCPU).contiguous();
        } else if (model_config_.quant_config.backend == MARLIN_BACKEND) {
          torch::Tensor qzeros_cpu = qzeros_gpu.to(torch::kCPU);
          zeros_cpu = MarlinAwqToMarlinZeroPoints(qzeros_cpu, scales_gpu.size(0), scales_gpu.size(1),
                                                  model_config_.quant_config.bits);
        } else {
          KLLM_THROW("Unsupported backend for group quant, only support CUTLASS and MARLIN.");
        }

        AddWeightFromTorchTensor(zeros_name, zeros_cpu);
        weights_map_.erase(qzeros_name);
      }
    }
  }

  // convert qweight layout and binding scales
  needed_slove_weights_name = {"self_attn.o_proj"};
  if (use_mla) {
    std::vector<std::string> mla_needed_slove_weights_name = {
        "self_attn.q_a_proj",       "self_attn.q_b_nope_proj",  "self_attn.q_b_rope_proj", "self_attn.kv_a_lora_proj",
        "self_attn.kv_a_rope_proj", "self_attn.kv_b_nope_proj", "self_attn.v_head_proj"};
    needed_slove_weights_name.insert(needed_slove_weights_name.end(), mla_needed_slove_weights_name.begin(),
                                     mla_needed_slove_weights_name.end());
  } else {
    needed_slove_weights_name.push_back("self_attn.query_key_value");
  }
  if (model_config_.is_moe) {
    needed_slove_weights_name.push_back("mlp.experts.down_proj");
    needed_slove_weights_name.push_back("mlp.experts.up_gate_proj");
  }
  if (!model_config_.is_moe || model_config_.moe_config.first_k_dense_replace > 0) {
    std::vector<std::string> mlp_needed_slove_weights_name = {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    needed_slove_weights_name.insert(needed_slove_weights_name.end(), mlp_needed_slove_weights_name.begin(),
                                     mlp_needed_slove_weights_name.end());
  }
  if (model_config_.has_shared_experts) {
    std::vector<std::string> share_mlp_needed_slove_weights_name = {
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"};
    needed_slove_weights_name.insert(needed_slove_weights_name.end(), share_mlp_needed_slove_weights_name.begin(),
                                     share_mlp_needed_slove_weights_name.end());
  }
  for (std::string& needed_slove_weight_name : needed_slove_weights_name) {
    int max_layer_idx = pipeline_config_.upper_layer_idx;
    int min_layer_idx = pipeline_config_.lower_layer_idx;
    if (needed_slove_weight_name.find("mlp.") != std::string::npos &&
        needed_slove_weight_name.find("expert") == std::string::npos &&
        model_config_.moe_config.first_k_dense_replace != 0) {
      if ((model_config_.moe_config.first_k_dense_replace - 1) >= pipeline_config_.lower_layer_idx &&
          (model_config_.moe_config.first_k_dense_replace - 1) <= pipeline_config_.upper_layer_idx) {
        max_layer_idx = (model_config_.moe_config.first_k_dense_replace - 1);
      }
      if ((model_config_.moe_config.first_k_dense_replace - 1) < pipeline_config_.lower_layer_idx) {
        continue;
      }
    }
    if (needed_slove_weight_name.find("expert") != std::string::npos &&
        model_config_.moe_config.first_k_dense_replace != 0) {
      if (model_config_.moe_config.first_k_dense_replace >= pipeline_config_.lower_layer_idx &&
          model_config_.moe_config.first_k_dense_replace <= pipeline_config_.upper_layer_idx) {
        min_layer_idx = model_config_.moe_config.first_k_dense_replace;
      }
      if ((model_config_.moe_config.first_k_dense_replace - 1) > pipeline_config_.upper_layer_idx) {
        continue;
      }
    }
    // TODO(winminkong) : 后期改为required_layer_idx_并解耦三个int4后端以及mla和moe权重的处理
    for (int layer_idx = min_layer_idx; layer_idx <= max_layer_idx; ++layer_idx) {
      PackAndBindGroupTensor(layer_idx, needed_slove_weight_name);
    }
    if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer)) {
      if (needed_slove_weight_name.find("mlp.") != std::string::npos &&
          needed_slove_weight_name.find("expert") == std::string::npos &&
          model_config_.moe_config.first_k_dense_replace != 0) {
        continue;
      }
      for (int layer_idx = pipeline_config_.lower_nextn_layer_idx; layer_idx <= pipeline_config_.upper_nextn_layer_idx;
           ++layer_idx) {
        PackAndBindGroupTensor(layer_idx, needed_slove_weight_name);
      }
    }
  }

  // permute lm_head: permute(1, 0)
  if (weights_map_.find("lm_head.weight") != weights_map_.end()) {
    tensor_manager_->CreateTensorWithSameShape("lm_head.weight", "empty_lm_head_tensor");
    Tensor& lm_head_tensor = weights_map_["lm_head.weight"];
    Tensor& lm_head_transpose_tensor = weights_map_["empty_lm_head_tensor"];
    Permute(lm_head_tensor, lm_head_transpose_tensor, {1, 0}, context_->GetMemoryManageStreams()[rank_]);
    Tensor t = lm_head_transpose_tensor;
    lm_head_transpose_tensor = lm_head_tensor;
    t.shape = {size_t(lm_head_tensor.shape[1]), size_t(lm_head_tensor.shape[0])};
    weights_map_["lm_head.weight"] = t;
    weights_map_.erase("empty_lm_head_tensor");
  } else {
    KLLM_LOG_ERROR << "Process quant weight failed, lm_head.weight not found.";
  }

  return Status();
#endif
  return Status(RetCode::RET_MODEL_QUANT_FAILED, "Not supported Ascend.");
}

#ifdef ENABLE_FP8
template <typename T>
Status QuantWeight<T>::ConvertFp8E4m3() {
  if (!context_->IsGemmFp8Supported()) {
    KLLM_THROW("Cublas is insufficient to support FP8.");
  }
  DataType quant_type = TYPE_FP8_E4M3;
  KLLM_LOG_DEBUG << "Converting weight to fp8_e4m3";
  SetDevice(rank_);
  std::vector<std::string> names = {".mlp.gate_proj.weight",    ".mlp.up_proj.weight",
                                    ".mlp.gate_up_proj.weight", ".mlp.down_proj.weight",
                                    ".self_attn.o_proj.weight", ".self_attn.query_key_value.weight"};
  for (const auto layer_idx : required_layer_idx_.all) {
    for (auto name : names) {
      std::string weight_name = "model.layers." + std::to_string(layer_idx) + name;
      STATUS_CHECK_RETURN(ConvertFp8E4m3Tensor(weight_name, quant_type));
    }
  }
  return Status();
}

template <typename T>
Status QuantWeight<T>::ConvertFp8E4m3Tensor(const std::string& weight_name, DataType quant_type) {
  // replace weight tensor with quantized tensor in weights_map_
  // and add scale tensor to weights_map_
  if (weights_map_.find(weight_name) == weights_map_.end()) {  // some weight is optional
    return Status();
  }

  std::string trans_name = weight_name + "_trans";
  std::string quant_name = weight_name + "_quant";
  std::string scale_name = weight_name + "_scale";

  Tensor& weight_tensor = weights_map_[weight_name];
  auto weight_shape = std::vector<size_t>(weight_tensor.shape);
  if (weight_shape.back() % 2 != 0) {
    KLLM_LOG_INFO << "The last dim of weight is " << weight_shape.back() << " % 2 != 0 "
                  << ", therefore the weight cannot be calculated after quantization. "
                  << "Tensor of weight will not be quantized.";
    return Status();
  }

  // transpose weight from [k, n] to [n, k]
  std::vector<size_t> trans_shape{weight_shape[1], weight_shape[0]};
  tensor_manager_->AddWeightTensor(trans_name, trans_shape, weight_tensor.dtype);
  Tensor& trans_tensor = weights_map_[trans_name];
  weight_tensor.shape.insert(weight_tensor.shape.begin(), 1);
  trans_tensor.shape.insert(trans_tensor.shape.begin(), 1);
  // Permute only support 3D trans
  Permute(weight_tensor, trans_tensor, {0, 2, 1}, context_->GetMemoryManageStreams()[rank_]);
  weight_tensor.shape.erase(weight_tensor.shape.begin());
  trans_tensor.shape.erase(trans_tensor.shape.begin());

  tensor_manager_->AddWeightTensor(quant_name, std::vector<size_t>(trans_tensor.shape), quant_type);
  tensor_manager_->AddWeightTensor(scale_name, {1}, TYPE_FP32);
  Tensor& quant_tensor = weights_map_[quant_name];
  Tensor& scale_tensor = weights_map_[scale_name];
  Fp8E4m3Quantize(1, size_t(trans_tensor.shape[0]) * size_t(trans_tensor.shape[1]),
                  static_cast<const T*>(trans_tensor.GetPtr<void>()), quant_tensor.GetPtr<void>(),
                  static_cast<float*>(scale_tensor.GetPtr<void>()), false,
                  context_->GetMemoryManageStreams()[rank_].Get());
  quant_tensor.weight_scales = &scale_tensor;
  weights_map_[weight_name] = weights_map_[quant_name];
  weights_map_.erase(quant_name);
  weights_map_.erase(trans_name);
  return Status();
}

template <typename T>
bool QuantWeight<T>::LoadFp8E4m3Scale(const std::string& tensor_name, std::vector<size_t>& weight_shape,
                                      DataType& weight_data_type, void* weight_ptr) {
  SetDevice(rank_);
  if (model_config_.quant_config.method != QUANT_FP8_E4M3 || model_config_.quant_config.is_fp8_blockwise) {
    return false;
  }
  if (tensor_name.find(".weight_scale") == std::string::npos && tensor_name.find(".input_scale") == std::string::npos) {
    return false;
  }
  // scale is float scalar
  if (weight_data_type != TYPE_FP32) {
    KLLM_THROW("Not support data type of scale:" + tensor_name);
  }
  // shape is empty or [1]
  if (!weight_shape.empty() || (weight_shape.size() == 1 && weight_shape[0] == 1)) {
    KLLM_THROW("Not support shape of scale:" + tensor_name);
  }
  weight_shape = {static_cast<size_t>(1)};
  // KLLM_LOG_DEBUG << "Start loading scale:" << tensor_name;
  std::string weight_name;
  if (tensor_name.find("self_attn.W_pack") != std::string::npos) {
    // .weight_scale or .input_scale
    std::string suffix = tensor_name.substr(tensor_name.find_last_of("."), tensor_name.length());
    weight_name = tensor_name.substr(0, tensor_name.rfind("W_pack")) + "query_key_value" + suffix;
    tensor_manager_->AddWeightTensor(weight_name, weight_shape, weight_data_type);
    MemcpyAsync(weights_map_[weight_name].GetPtr<void>(), weight_ptr, sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->GetMemoryManageStreams()[rank_]);
  } else if (tensor_name.find("_proj")) {
    weight_name = tensor_name;
    tensor_manager_->AddWeightTensor(weight_name, weight_shape, weight_data_type);
    MemcpyAsync(weights_map_[weight_name].GetPtr<void>(), weight_ptr, sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->GetMemoryManageStreams()[rank_]);
  } else {
    KLLM_THROW("Not support scale:" + tensor_name);
  }
  // KLLM_LOG_DEBUG << "Success loading scale:" << weight_name;
  return true;
}

template <typename T>
bool QuantWeight<T>::LoadMlaFp8E4m3BlockWiseScale(const std::string& tensor_name, std::vector<size_t>& weight_shape,
                                                  DataType& weight_data_type, void* weight_ptr) {
  SetDevice(rank_);
  if (model_config_.quant_config.method != QUANT_FP8_E4M3 && !model_config_.quant_config.is_fp8_blockwise) {
    return false;
  }
  if (tensor_name.find(".weight_scale") == std::string::npos && tensor_name.find(".input_scale") == std::string::npos) {
    return false;
  }
  // scale is float scalar
  if (weight_data_type != TYPE_FP32) {
    KLLM_THROW("Not support data type of scale:" + tensor_name);
  }
  // KLLM_LOG_INFO << "Start loading mla scale: " << tensor_name;
  // For q_a_proj scale
  // if (tensor_name.find(".q_a_proj.weight_scale") != std::string::npos) {
  //   tensor_manager_->AddWeightTensor(tensor_name, weight_shape, weight_data_type);
  //   MemcpyAsync(weights_map_[tensor_name].GetPtr<void>(), weight_ptr, weights_map_[tensor_name].GetTotalBytes(),
  //               MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);
  //   KLLM_LOG_DEBUG << "Success loading scale:" << tensor_name;
  // }
  // For q_b_proj scale
  if (tensor_name.find(".q_b_proj.weight_scale") != std::string::npos) {
    size_t tensor_para_offset = rank_;
    size_t para_pitch =
        DivRoundUp(weight_shape[0], tensor_para_size_) * weight_shape[1] * GetTypeSize(weight_data_type);
    tensor_para_offset *= para_pitch;

    tensor_manager_->AddWeightTensor(tensor_name, {DivRoundUp(weight_shape[0], tensor_para_size_), weight_shape[1]},
                                     weight_data_type);
    MemcpyAsync(weights_map_[tensor_name].GetPtr<void>(), weight_ptr + tensor_para_offset,
                weights_map_[tensor_name].GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->GetMemoryManageStreams()[rank_]);
    // KLLM_LOG_DEBUG << "Success loading scale:" << tensor_name;
  }
  // For kv_a_proj scale
  if (tensor_name.find(".kv_a_proj_with_mqa.weight_scale") != std::string::npos) {
    // For kv_a_lora_proj scale
    size_t kv_lora_rank = model_config_.mla_config.kv_lora_rank;
    if (kv_lora_rank % model_config_.quant_config.weight_block_size[0] != 0) {
      KLLM_THROW("Not support shape of scale:" + tensor_name);
    }
    std::string kv_a_lora_scale_name =
        tensor_name.substr(0, tensor_name.find_first_of('_')) + "_attn.kv_a_lora_proj.weight_scale_inv";
    size_t kv_a_lora_scale_shape_0 = kv_lora_rank / model_config_.quant_config.weight_block_size[0];
    std::vector<size_t> kv_a_lora_scale_shape = {kv_a_lora_scale_shape_0, weight_shape[1]};
    tensor_manager_->AddWeightTensor(kv_a_lora_scale_name, kv_a_lora_scale_shape, weight_data_type);
    size_t kv_a_lora_scale_size = kv_a_lora_scale_shape_0 * weight_shape[1] * GetTypeSize(weight_data_type);
    MemcpyAsync(weights_map_[kv_a_lora_scale_name].GetPtr<void>(), weight_ptr, kv_a_lora_scale_size,
                MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);

    // For kv_a_rope_proj scale
    std::string kv_a_rope_scale_name =
        tensor_name.substr(0, tensor_name.find_first_of('_')) + "_attn.kv_a_rope_proj.weight_scale_inv";
    size_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
    size_t kv_a_rope_scale_shape_0 = DivRoundUp(qk_rope_head_dim, model_config_.quant_config.weight_block_size[0]);
    if (kv_a_rope_scale_shape_0 + kv_a_lora_scale_shape_0 != weight_shape[0]) {
      KLLM_THROW("Not support shape of scale:" + tensor_name);
    }
    std::vector<size_t> kv_a_rope_scale_shape = {kv_a_rope_scale_shape_0, weight_shape[1]};
    tensor_manager_->AddWeightTensor(kv_a_rope_scale_name, kv_a_rope_scale_shape, weight_data_type);
    size_t kv_a_rope_scale_size = kv_a_rope_scale_shape_0 * weight_shape[1] * GetTypeSize(weight_data_type);
    MemcpyAsync(weights_map_[kv_a_rope_scale_name].GetPtr<void>(), weight_ptr + kv_a_lora_scale_size,
                kv_a_rope_scale_size, MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);
    // KLLM_LOG_DEBUG << "Success loading scale:" << tensor_name;
  }
  // For kv_b_proj scale
  if (tensor_name.find(".kv_b_proj.weight_scale") != std::string::npos) {
    size_t tensor_para_offset = rank_;
    size_t para_pitch =
        DivRoundUp(weight_shape[0], tensor_para_size_) * weight_shape[1] * GetTypeSize(weight_data_type);
    tensor_para_offset *= para_pitch;

    tensor_manager_->AddWeightTensor(tensor_name, {DivRoundUp(weight_shape[0], tensor_para_size_), weight_shape[1]},
                                     weight_data_type);
    MemcpyAsync(weights_map_[tensor_name].GetPtr<void>(), weight_ptr + tensor_para_offset,
                weights_map_[tensor_name].GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->GetMemoryManageStreams()[rank_]);
    // KLLM_LOG_DEBUG << "Success loading scale:" << tensor_name;
  }
  // For o_proj scale
  // TODO(winminkong): 增加o_proj权重(非scale)的shape[1]/4 /8不等于奇数的逻辑
  // if (tensor_name.find(".o_proj.weight_scale_inv") != std::string::npos) {
  //   size_t tensor_para_offset = rank_;
  //   size_t para_pitch =
  //       weight_shape[0] * DivRoundUp(weight_shape[1], tensor_para_size_) * GetTypeSize(weight_data_type);
  //   tensor_para_offset *= para_pitch;

  //   tensor_manager_->AddWeightTensor(tensor_name, {weight_shape[0], DivRoundUp(weight_shape[1], tensor_para_size_)},
  //                                    weight_data_type);
  //   Tensor& o_proj_scale_tensor = weights_map_[tensor_name];
  //   size_t scale_dst_pitch = DivRoundUp(weight_shape[1], tensor_para_size_) * GetTypeSize(weight_data_type);
  //   size_t scale_src_pitch = weight_shape[1] * GetTypeSize(weight_data_type);
  //   Memcpy2DAsync(o_proj_scale_tensor.GetPtr<void>(), scale_dst_pitch, weight_ptr + tensor_para_offset,
  //   scale_src_pitch,
  //                 scale_dst_pitch, weight_shape[0], MEMCPY_HOST_TO_DEVICE,
  //                 context_->GetMemoryManageStreams()[rank_]);
  //  KLLM_LOG_DEBUG << "Success loading scale:" << tensor_name;
  // }
  return true;
}

template <typename T>
bool QuantWeight<T>::LoadMoeFp8E4m3BlockWiseScale(const std::string& tensor_name, std::vector<size_t>& weight_shape,
                                                  DataType& weight_data_type, void* weight_ptr) {
  SetDevice(rank_);
  if (model_config_.quant_config.method != QUANT_FP8_E4M3 && !model_config_.quant_config.is_fp8_blockwise) {
    return false;
  }
  if (tensor_name.find(".weight_scale") == std::string::npos && tensor_name.find(".input_scale") == std::string::npos) {
    return false;
  }
  // scale is float scalar
  if (weight_data_type != TYPE_FP32) {
    KLLM_THROW("Not support data type of scale:" + tensor_name);
  }
  if (tensor_name.find(".experts.") != std::string::npos) {
    int layer_idx = -1, expert_idx = -1;
    GetExpertsScaleIdx(tensor_name, layer_idx, expert_idx);
    if (layer_idx == -1) {
      return false;
    }
    int num_experts_per_rank =
        model_config_.moe_config.num_experts / (model_config_.expert_para_size * model_config_.expert_world_size);
    if (expert_map_[expert_idx] >= num_experts_per_rank) {
      // Skip load weight when the expert_id will be not used in current rank.
      return false;
    }
    expert_idx = expert_map_[expert_idx];

    size_t block_n = model_config_.quant_config.weight_block_size[0];
    size_t block_k = model_config_.quant_config.weight_block_size[1];
    // KLLM_LOG_DEBUG << "block_n : " << block_n << " block_k : " << block_k;

    size_t moe_inter_size_per_rank =
        DivRoundUp(model_config_.moe_config.moe_inter_size, model_config_.moe_tensor_para_size);
    if (moe_inter_size_per_rank % block_n != 0) {
      KLLM_THROW(fmt::format(
          "The moe_inter_size_per_rank of gate's and up's weight = {}, is not divisible by weight quant block_n = {}",
          moe_inter_size_per_rank, block_n));
    }
    if (tensor_para_size_ > 1 && moe_inter_size_per_rank % block_k != 0) {
      KLLM_THROW(fmt::format(
          "The moe_inter_size_per_rank of down's weight = {}, is not divisible by weight quant block_k = {}",
          moe_inter_size_per_rank, block_k));
    }
    size_t hidden_units = model_config_.hidden_units;
    std::vector<size_t> up_gate_experts_scale_shape = {size_t(num_experts_per_rank),
                                                       DivRoundUp(moe_inter_size_per_rank, block_n) * 2,
                                                       DivRoundUp(hidden_units, block_k)};
    std::vector<size_t> down_experts_scale_shape = {size_t(num_experts_per_rank), DivRoundUp(hidden_units, block_n),
                                                    DivRoundUp(moe_inter_size_per_rank, block_k)};
    // For up_gate proj scale
    if (tensor_name.find(".up_proj.weight_scale") != std::string::npos ||
        tensor_name.find(".gate_proj.weight_scale") != std::string::npos) {
      if (weight_shape[0] != DivRoundUp(model_config_.moe_config.moe_inter_size, block_n)) {
        KLLM_THROW("Not support shape of scale:" + tensor_name);
      }
      // KLLM_LOG_DEBUG << "Start loading moe up-gate scale: " << tensor_name;
      std::string up_gate_experts_scale_name =
          "model.layers." + std::to_string(layer_idx) + ".mlp.experts.up_gate_proj.weight_scale_inv";
      if (weights_map_.find(up_gate_experts_scale_name) == weights_map_.end()) {
        tensor_manager_->AddWeightTensor(up_gate_experts_scale_name, up_gate_experts_scale_shape, weight_data_type);
      }
      size_t expert_scale_pitch =
          up_gate_experts_scale_shape[1] / 2 * up_gate_experts_scale_shape[2] * GetTypeSize(weight_data_type);
      size_t double_expert_scale_pitch = expert_scale_pitch * 2;
      size_t src_upgate_offset =
          model_config_.moe_tensor_para_size > 1 ? (rank_ / expert_para_size_) * expert_scale_pitch : 0;
      if (tensor_name.find(".gate_proj.") != std::string::npos) {
        MemcpyAsync(weights_map_[up_gate_experts_scale_name].GetPtr<void>() +
                        static_cast<size_t>(expert_idx) * double_expert_scale_pitch,
                    weight_ptr + src_upgate_offset, expert_scale_pitch, MEMCPY_HOST_TO_DEVICE,
                    context_->GetMemoryManageStreams()[rank_]);
      } else if (tensor_name.find(".up_proj.") != std::string::npos) {
        MemcpyAsync(weights_map_[up_gate_experts_scale_name].GetPtr<void>() +
                        static_cast<size_t>(expert_idx) * double_expert_scale_pitch + expert_scale_pitch,
                    weight_ptr + src_upgate_offset, expert_scale_pitch, MEMCPY_HOST_TO_DEVICE,
                    context_->GetMemoryManageStreams()[rank_]);
      }
      // KLLM_LOG_DEBUG << "Success loading moe up-gate scale: " << tensor_name;
    }
    // For down_proj scale
    if (tensor_name.find(".down_proj.weight_scale") != std::string::npos) {
      // KLLM_LOG_DEBUG << "Start loading moe down scale: " << tensor_name;
      std::string down_experts_scale_name =
          "model.layers." + std::to_string(layer_idx) + ".mlp.experts.down_proj.weight_scale_inv";
      if (weights_map_.find(down_experts_scale_name) == weights_map_.end()) {
        tensor_manager_->AddWeightTensor(down_experts_scale_name, down_experts_scale_shape, weight_data_type);
      }

      size_t dst_pitch = down_experts_scale_shape[2] * GetTypeSize(weight_data_type);
      size_t src_pitch =
          down_experts_scale_shape[2] * model_config_.moe_tensor_para_size * GetTypeSize(weight_data_type);
      size_t expert_scale_pitch =
          down_experts_scale_shape[2] * down_experts_scale_shape[1] * GetTypeSize(weight_data_type);
      size_t src_down_offset = expert_para_size_ > 1 ? 0 : rank_ * dst_pitch;
      Memcpy2DAsync(
          weights_map_[down_experts_scale_name].GetPtr<void>() + static_cast<size_t>(expert_idx) * expert_scale_pitch,
          dst_pitch, weight_ptr + src_down_offset, src_pitch, dst_pitch, down_experts_scale_shape[1],
          MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);
    }
  }
  return true;
}

#  ifdef ENABLE_FP8_TORCH
template <typename T>
Status QuantWeight<T>::ProcessMlaFp8E4m3BlockWiseScaleOfWeight() {
  SetDevice(rank_);
  // KLLM_LOG_DEBUG << "dequant output default weight data type: " << weight_data_type_;
  size_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
  size_t qk_nope_head_dim = model_config_.mla_config.qk_nope_head_dim;
  size_t v_head_dim = model_config_.mla_config.v_head_dim;
  size_t head_num_tp = DivRoundUp(model_config_.head_num, tensor_para_size_);
  for (const auto layer_idx : required_layer_idx_.all) {
    // Process q_b_proj
    std::string weight_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_proj.weight";
    std::string weight_scale_name =
        "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_proj.weight_scale_inv";
    if (weights_map_.find(weight_name) != weights_map_.end() &&
        weights_map_.find(weight_scale_name) != weights_map_.end()) {
      // KLLM_LOG_INFO << "Start process q_b_proj on layer: " << layer_idx << ", on rank: " << rank_ << "";
      // Dequant q_b_proj
      std::string dequant_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_proj.weight_dequant";
      tensor_manager_->AddWeightTensor(dequant_weight_name, std::vector<size_t>(weights_map_[weight_name].shape),
                                       weight_data_type_);
      DequantFp8E4m3BlockWise<T>(
          weights_map_[weight_name].GetPtr<void>(), weights_map_[weight_scale_name].GetPtr<void>(),
          weights_map_[dequant_weight_name].GetPtr<void>(), size_t(weights_map_[weight_name].shape[0]),
          size_t(weights_map_[weight_name].shape[1]), model_config_.quant_config.weight_block_size[1],
          context_->GetMemoryManageStreams()[rank_].Get());
      weights_map_.erase(weight_name);
      weights_map_.erase(weight_scale_name);

      // Split dequant q_b_proj
      if (size_t(weights_map_[dequant_weight_name].shape[0]) != (head_num_tp * (qk_nope_head_dim + qk_rope_head_dim))) {
        KLLM_THROW("Not support shape of dequant weight:" + dequant_weight_name);
      }
      std::string dequant_nope_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_nope_proj.weight_dequant";
      tensor_manager_->AddWeightTensor(
          dequant_nope_weight_name,
          {head_num_tp * qk_nope_head_dim, size_t(weights_map_[dequant_weight_name].shape[1])}, weight_data_type_);
      size_t nope_dst_pitch =
          qk_nope_head_dim * size_t(weights_map_[dequant_nope_weight_name].shape[1]) * GetTypeSize(weight_data_type_);
      size_t src_pitch = (qk_nope_head_dim + qk_rope_head_dim) * size_t(weights_map_[dequant_weight_name].shape[1]) *
                         GetTypeSize(weight_data_type_);
      Memcpy2DAsync(weights_map_[dequant_nope_weight_name].GetPtr<void>(), nope_dst_pitch,
                    weights_map_[dequant_weight_name].GetPtr<void>(), src_pitch, nope_dst_pitch, head_num_tp,
                    MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);

      std::string dequant_rope_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_rope_proj.weight_dequant";
      tensor_manager_->AddWeightTensor(
          dequant_rope_weight_name,
          {head_num_tp * qk_rope_head_dim, size_t(weights_map_[dequant_weight_name].shape[1])}, weight_data_type_);
      size_t rope_dst_pitch =
          qk_rope_head_dim * size_t(weights_map_[dequant_rope_weight_name].shape[1]) * GetTypeSize(weight_data_type_);
      Memcpy2DAsync(weights_map_[dequant_rope_weight_name].GetPtr<void>(), rope_dst_pitch,
                    weights_map_[dequant_weight_name].GetPtr<void>() + nope_dst_pitch, src_pitch, rope_dst_pitch,
                    head_num_tp, MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);

      weights_map_.erase(dequant_weight_name);

      // Quant q_b_nope_proj and q_b_rope_proj
      std::string quant_nope_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_nope_proj.weight";
      tensor_manager_->AddWeightTensor(
          quant_nope_weight_name, std::vector<size_t>(weights_map_[dequant_nope_weight_name].shape), TYPE_FP8_E4M3);
      std::string quant_nope_weight_scale_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_nope_proj.weight_scale_inv";
      size_t quant_nope_weight_scale_shape_0 = DivRoundUp(size_t(weights_map_[dequant_nope_weight_name].shape[0]),
                                                          model_config_.quant_config.weight_block_size[0]);
      size_t quant_nope_weight_scale_shape_1 = DivRoundUp(size_t(weights_map_[dequant_nope_weight_name].shape[1]),
                                                          model_config_.quant_config.weight_block_size[1]);
      tensor_manager_->AddWeightTensor(quant_nope_weight_scale_name,
                                       {quant_nope_weight_scale_shape_0, quant_nope_weight_scale_shape_1}, TYPE_FP32);
      ScaledQuantizeFp8E4m3(static_cast<T*>(weights_map_[dequant_nope_weight_name].GetPtr<void>()),
                            weights_map_[quant_nope_weight_name].GetPtr<void>(),
                            static_cast<float*>(weights_map_[quant_nope_weight_scale_name].GetPtr<void>()),
                            model_config_.quant_config.weight_block_size,
                            size_t(weights_map_[dequant_nope_weight_name].shape[0]),
                            size_t(weights_map_[dequant_nope_weight_name].shape[1]), rank_);
      weights_map_.erase(dequant_nope_weight_name);

      std::string quant_rope_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_rope_proj.weight";
      tensor_manager_->AddWeightTensor(
          quant_rope_weight_name, std::vector<size_t>(weights_map_[dequant_rope_weight_name].shape), TYPE_FP8_E4M3);
      std::string quant_rope_weight_scale_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.q_b_rope_proj.weight_scale_inv";
      size_t quant_rope_weight_scale_shape_0 = DivRoundUp(size_t(weights_map_[dequant_rope_weight_name].shape[0]),
                                                          model_config_.quant_config.weight_block_size[0]);
      size_t quant_rope_weight_scale_shape_1 = DivRoundUp(size_t(weights_map_[dequant_rope_weight_name].shape[1]),
                                                          model_config_.quant_config.weight_block_size[1]);
      tensor_manager_->AddWeightTensor(quant_rope_weight_scale_name,
                                       {quant_rope_weight_scale_shape_0, quant_rope_weight_scale_shape_1}, TYPE_FP32);
      ScaledQuantizeFp8E4m3(static_cast<T*>(weights_map_[dequant_rope_weight_name].GetPtr<void>()),
                            weights_map_[quant_rope_weight_name].GetPtr<void>(),
                            static_cast<float*>(weights_map_[quant_rope_weight_scale_name].GetPtr<void>()),
                            model_config_.quant_config.weight_block_size,
                            size_t(weights_map_[dequant_rope_weight_name].shape[0]),
                            size_t(weights_map_[dequant_rope_weight_name].shape[1]), rank_);
      weights_map_.erase(dequant_rope_weight_name);
    }  // end if
    // Process kv_b_proj
    weight_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.kv_b_proj.weight";
    weight_scale_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.kv_b_proj.weight_scale_inv";
    if (weights_map_.find(weight_name) != weights_map_.end() &&
        weights_map_.find(weight_scale_name) != weights_map_.end()) {
      // KLLM_LOG_INFO << "Start process kv_b_proj on layer: " << layer_idx << ", on rank: " << rank_ << "";
      // Dequant kv_b_proj
      std::string dequant_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.kv_b_proj.weight_dequant";
      tensor_manager_->AddWeightTensor(dequant_weight_name, std::vector<size_t>(weights_map_[weight_name].shape),
                                       weight_data_type_);
      DequantFp8E4m3BlockWise<T>(
          weights_map_[weight_name].GetPtr<void>(), weights_map_[weight_scale_name].GetPtr<void>(),
          weights_map_[dequant_weight_name].GetPtr<void>(), size_t(weights_map_[weight_name].shape[0]),
          size_t(weights_map_[weight_name].shape[1]), model_config_.quant_config.weight_block_size[1],
          context_->GetMemoryManageStreams()[rank_].Get());
      weights_map_.erase(weight_name);
      weights_map_.erase(weight_scale_name);

      // Split dequant kv_b_proj
      if (size_t(weights_map_[dequant_weight_name].shape[0]) != (head_num_tp * (qk_nope_head_dim + v_head_dim))) {
        KLLM_THROW("Not support shape of dequant weight:" + dequant_weight_name);
      }
      std::string dequant_nope_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.kv_b_nope_proj.weight_dequant";
      tensor_manager_->AddWeightTensor(
          dequant_nope_weight_name,
          {head_num_tp * qk_nope_head_dim, size_t(weights_map_[dequant_weight_name].shape[1])}, weight_data_type_);
      size_t nope_dst_pitch =
          qk_nope_head_dim * size_t(weights_map_[dequant_nope_weight_name].shape[1]) * GetTypeSize(weight_data_type_);
      size_t src_pitch = (qk_nope_head_dim + v_head_dim) * size_t(weights_map_[dequant_weight_name].shape[1]) *
                         GetTypeSize(weight_data_type_);
      Memcpy2DAsync(weights_map_[dequant_nope_weight_name].GetPtr<void>(), nope_dst_pitch,
                    weights_map_[dequant_weight_name].GetPtr<void>(), src_pitch, nope_dst_pitch, head_num_tp,
                    MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);

      std::string dequant_vhead_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.v_head_proj.weight_dequant";
      tensor_manager_->AddWeightTensor(dequant_vhead_weight_name,
                                       {head_num_tp * v_head_dim, size_t(weights_map_[dequant_weight_name].shape[1])},
                                       weight_data_type_);
      size_t vhead_dst_pitch =
          v_head_dim * size_t(weights_map_[dequant_vhead_weight_name].shape[1]) * GetTypeSize(weight_data_type_);
      Memcpy2DAsync(weights_map_[dequant_vhead_weight_name].GetPtr<void>(), vhead_dst_pitch,
                    weights_map_[dequant_weight_name].GetPtr<void>() + nope_dst_pitch, src_pitch, vhead_dst_pitch,
                    head_num_tp, MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);

      weights_map_.erase(dequant_weight_name);

      // For the latest weight absorption version process
      static const char* enable_compressed_kv = std::getenv("ENABLE_COMPRESSED_KV");
      if (enable_compressed_kv != nullptr && strcmp(enable_compressed_kv, "2") == 0) {
        // Copy dequant kv_b_nope_proj to w_uk_t
        Tensor w_uk_t_tensor = weights_map_[dequant_nope_weight_name];
        w_uk_t_tensor.shape = {head_num_tp, qk_nope_head_dim, weights_map_[dequant_nope_weight_name].shape[1]};
        std::string w_uk_t_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.w_uk_t.weight";
        weights_map_[w_uk_t_name] = w_uk_t_tensor;

        // Permute dequant_nope_weight_name to w_uv
        std::string w_uv_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.w_uv.weight";
        tensor_manager_->AddWeightTensor(
            w_uv_name, {head_num_tp, weights_map_[dequant_vhead_weight_name].shape[1], v_head_dim}, weight_data_type_);
        weights_map_[dequant_vhead_weight_name].shape = {head_num_tp, v_head_dim,
                                                         weights_map_[dequant_vhead_weight_name].shape[1]};
        Permute(weights_map_[dequant_vhead_weight_name], weights_map_[w_uv_name], {0, 2, 1},
                context_->GetMemoryManageStreams()[rank_]);
        weights_map_[dequant_vhead_weight_name].shape = {head_num_tp * v_head_dim,
                                                         weights_map_[dequant_vhead_weight_name].shape[2]};
      }
      // Quant kv_b_nope_proj and v_head_proj
      std::string quant_nope_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.kv_b_nope_proj.weight";
      tensor_manager_->AddWeightTensor(
          quant_nope_weight_name, std::vector<size_t>(weights_map_[dequant_nope_weight_name].shape), TYPE_FP8_E4M3);
      std::string quant_nope_weight_scale_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.kv_b_nope_proj.weight_scale_inv";
      size_t quant_nope_weight_scale_shape_0 = DivRoundUp(size_t(weights_map_[dequant_nope_weight_name].shape[0]),
                                                          model_config_.quant_config.weight_block_size[0]);
      size_t quant_nope_weight_scale_shape_1 = DivRoundUp(size_t(weights_map_[dequant_nope_weight_name].shape[1]),
                                                          model_config_.quant_config.weight_block_size[1]);
      tensor_manager_->AddWeightTensor(quant_nope_weight_scale_name,
                                       {quant_nope_weight_scale_shape_0, quant_nope_weight_scale_shape_1}, TYPE_FP32);
      ScaledQuantizeFp8E4m3(static_cast<T*>(weights_map_[dequant_nope_weight_name].GetPtr<void>()),
                            weights_map_[quant_nope_weight_name].GetPtr<void>(),
                            static_cast<float*>(weights_map_[quant_nope_weight_scale_name].GetPtr<void>()),
                            model_config_.quant_config.weight_block_size,
                            size_t(weights_map_[dequant_nope_weight_name].shape[0]),
                            size_t(weights_map_[dequant_nope_weight_name].shape[1]), rank_);
      weights_map_.erase(dequant_nope_weight_name);

      std::string quant_vhead_weight_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.v_head_proj.weight";
      tensor_manager_->AddWeightTensor(
          quant_vhead_weight_name, std::vector<size_t>(weights_map_[dequant_vhead_weight_name].shape), TYPE_FP8_E4M3);
      std::string quant_vhead_weight_scale_name =
          "model.layers." + std::to_string(layer_idx) + ".self_attn.v_head_proj.weight_scale_inv";
      size_t quant_vhead_weight_scale_shape_0 = DivRoundUp(size_t(weights_map_[dequant_vhead_weight_name].shape[0]),
                                                           model_config_.quant_config.weight_block_size[0]);
      size_t quant_vhead_weight_scale_shape_1 = DivRoundUp(size_t(weights_map_[dequant_vhead_weight_name].shape[1]),
                                                           model_config_.quant_config.weight_block_size[1]);
      tensor_manager_->AddWeightTensor(quant_vhead_weight_scale_name,
                                       {quant_vhead_weight_scale_shape_0, quant_vhead_weight_scale_shape_1}, TYPE_FP32);
      // QuantFP8BlockWiseWeight(weights_map_[dequant_vhead_weight_name].GetPtr<void>(),
      // weights_map_[quant_vhead_weight_name].GetPtr<void>(),
      // weights_map_[quant_vhead_weight_scale_name].GetPtr<void>());
      ScaledQuantizeFp8E4m3(static_cast<T*>(weights_map_[dequant_vhead_weight_name].GetPtr<void>()),
                            weights_map_[quant_vhead_weight_name].GetPtr<void>(),
                            static_cast<float*>(weights_map_[quant_vhead_weight_scale_name].GetPtr<void>()),
                            model_config_.quant_config.weight_block_size,
                            size_t(weights_map_[dequant_vhead_weight_name].shape[0]),
                            size_t(weights_map_[dequant_vhead_weight_name].shape[1]), rank_);
      weights_map_.erase(dequant_vhead_weight_name);
    }  // end if
  }  // end for loop
  return Status();
}
#  endif

template <typename T>
Status QuantWeight<T>::BindFp8E4m3Scale(const int num_heads, const int num_kv_heads) {
  // KLLM_LOG_INFO << "Start binding scale";
  SetDevice(rank_);
  std::vector<std::string> names = {".mlp.gate_proj.", ".mlp.up_proj.", ".mlp.down_proj.", ".self_attn.o_proj."};
  for (auto name : names) {
    BindFp8E4m3ScaleOfProjWeight(name);
  }

  std::string name = ".self_attn.query_key_value.";
  BindFp8E4m3ScaleOfQkvWeight(name, num_heads, num_kv_heads);

  // KLLM_LOG_INFO << "Success binding scale";
  return Status();
}

template <typename T>
Status QuantWeight<T>::BindFp8E4m3ScaleOfProjWeight(const std::string& name) {
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string weight_name = "model.layers." + std::to_string(layer_idx) + name + "weight";
    KLLM_LOG_DEBUG << "Try to bind scales to weight " << weight_name;
    if (weights_map_.find(weight_name) == weights_map_.end()) {
      KLLM_LOG_DEBUG << "weight " << weight_name << " not found, continue.";
      continue;
    }
    std::string weight_scale_name = "model.layers." + std::to_string(layer_idx) + name + "weight_scale";
    std::string input_scale_name = "model.layers." + std::to_string(layer_idx) + name + "input_scale";
    if (weights_map_.find(weight_scale_name) != weights_map_.end()) {
      // KLLM_LOG_DEBUG << "Binding " << weight_scale_name << " to " << weight_name;
      weights_map_[weight_name].weight_scales = &(weights_map_[weight_scale_name]);
    }
    if (weights_map_.find(input_scale_name) != weights_map_.end()) {
      // KLLM_LOG_DEBUG << "Binding " << input_scale_name << " to " << weight_name;
      weights_map_[weight_name].input_scales = &(weights_map_[input_scale_name]);
    }
    if ((name == ".mlp.up_proj.") && (weights_map_.find(weight_scale_name) == weights_map_.end())) {
      std::string gate_name = ".mlp.gate_proj.";
      std::string gate_weight_scale_name = "model.layers." + std::to_string(layer_idx) + gate_name + "weight_scale";
      std::string gate_input_scale_name = "model.layers." + std::to_string(layer_idx) + gate_name + "input_scale";
      if (weights_map_.find(gate_weight_scale_name) != weights_map_.end()) {
        // KLLM_LOG_DEBUG << "Binding " << gate_weight_scale_name << " to " << weight_name;
        weights_map_[weight_name].weight_scales = &(weights_map_[gate_weight_scale_name]);
      }
      if (weights_map_.find(gate_input_scale_name) != weights_map_.end()) {
        // KLLM_LOG_DEBUG << "Binding " << gate_input_scale_name << " to " << weight_name;
        weights_map_[weight_name].input_scales = &(weights_map_[gate_input_scale_name]);
      }
    }
  }
  return Status();
}

template <typename T>
Status QuantWeight<T>::BindMlaFp8E4m3BlockWiseScaleOfWeight() {
  SetDevice(rank_);
  // KLLM_LOG_INFO << "Start binding mla scale";
  const std::vector<std::string> names = {".self_attn.q_a_proj.",
                                          ".self_attn.q_b_nope_proj.",
                                          ".self_attn.q_b_rope_proj.",
                                          ".self_attn.kv_a_lora_proj.",
                                          ".self_attn.kv_a_rope_proj.",
                                          ".self_attn.kv_b_nope_proj.",
                                          ".self_attn.v_head_proj.",
                                          ".self_attn.o_proj.",
                                          ".mlp.gate_up_proj.",
                                          ".mlp.gate_proj.",
                                          ".mlp.up_proj.",
                                          ".mlp.down_proj."};
  const std::unordered_set<std::string> optional_names = {".mlp.gate_up_proj.", ".mlp.gate_proj.", ".mlp.up_proj."};
  for (auto name : names) {
    const auto& layer_range =
        name.find(".mlp.") == std::string::npos ? required_layer_idx_.all : required_layer_idx_.dense;
    for (const auto layer_idx : layer_range) {
      const std::string weight_name = "model.layers." + std::to_string(layer_idx) + name + "weight";
      const std::string weight_scale_name = "model.layers." + std::to_string(layer_idx) + name + "weight_scale_inv";
      if (weights_map_.find(weight_scale_name) != weights_map_.end()) {
        // KLLM_LOG_DEBUG << "Binding " << weight_scale_name << " to " << weight_name;
        weights_map_[weight_name].weight_scales = &(weights_map_[weight_scale_name]);
      } else if (optional_names.find(name) == optional_names.end()) {
        KLLM_THROW("Bind error: Not find scale: " + weight_scale_name);
      }
    }
  }
  return Status();
}

template <typename T>
Status QuantWeight<T>::BindMoeFp8E4m3BlockWiseScaleOfWeight() {
  SetDevice(rank_);
  const std::vector<std::string> names = {".mlp.shared_expert.gate_up_proj.", ".mlp.shared_expert.gate_proj.",
                                          ".mlp.shared_expert.up_proj.",      ".mlp.shared_expert.down_proj.",
                                          ".mlp.experts.down_proj.",          ".mlp.experts.up_gate_proj."};
  const std::unordered_set<std::string> optional_names = {
      ".mlp.shared_expert.gate_up_proj.", ".mlp.shared_expert.gate_proj.", ".mlp.shared_expert.up_proj."};
  for (auto name : names) {
    for (const auto layer_idx : required_layer_idx_.moe) {
      const std::string weight_name = "model.layers." + std::to_string(layer_idx) + name + "weight";
      const std::string weight_scale_name = "model.layers." + std::to_string(layer_idx) + name + "weight_scale_inv";
      if (weights_map_.find(weight_scale_name) != weights_map_.end()) {
        KLLM_LOG_DEBUG << "Binding " << weight_scale_name << " to " << weight_name;
        weights_map_[weight_name].weight_scales = &(weights_map_[weight_scale_name]);
      } else if (optional_names.find(name) == optional_names.end()) {
        KLLM_THROW("Bind error: Not find scale: " + weight_scale_name);
      }
    }
  }
  return Status();
}

template <typename T>
Status QuantWeight<T>::BindFp8E4m3ScaleOfQkvWeight(const std::string& name, const int num_heads,
                                                   const int num_kv_heads) {
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string weight_name = "model.layers." + std::to_string(layer_idx) + name + "weight";
    std::string weight_scale_name = "model.layers." + std::to_string(layer_idx) + name + "weight_scale";
    std::string input_scale_name = "model.layers." + std::to_string(layer_idx) + name + "input_scale";

    std::string q_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.q_proj.";
    std::string k_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.k_proj.";
    std::string v_name = "model.layers." + std::to_string(layer_idx) + ".self_attn.v_proj.";

    std::string q_input_scale_name = q_name + "input_scale";
    std::string k_input_scale_name = k_name + "input_scale";
    std::string v_input_scale_name = v_name + "input_scale";
    // If weights of q,k,v are saved independently,
    // input_scale of qkv is max of q/k/v's input_scale
    if (weights_map_.find(q_input_scale_name) != weights_map_.end() &&
        weights_map_.find(k_input_scale_name) != weights_map_.end() &&
        weights_map_.find(v_input_scale_name) != weights_map_.end() &&
        weights_map_.find(input_scale_name) == weights_map_.end()) {
      tensor_manager_->AddWeightTensor(input_scale_name, {1}, weights_map_[q_input_scale_name].dtype);
      float* q_scale = static_cast<float*>(weights_map_[q_input_scale_name].GetPtr<void>());
      float* k_scale = static_cast<float*>(weights_map_[k_input_scale_name].GetPtr<void>());
      float* v_scale = static_cast<float*>(weights_map_[v_input_scale_name].GetPtr<void>());
      float* qkv_scale = static_cast<float*>(weights_map_[input_scale_name].GetPtr<void>());
      GetMaxScaleOfQkv(q_scale, k_scale, v_scale, qkv_scale);
    }

    std::string q_weight_scale_name = q_name + "weight_scale";
    std::string k_weight_scale_name = k_name + "weight_scale";
    std::string v_weight_scale_name = v_name + "weight_scale";
    // If weights of q,k,v are saved independently,
    // weight_scale of qkv is max of q/k/v's weight_scale,
    // weight of qkv need to be Rescale.
    if (weights_map_.find(q_weight_scale_name) != weights_map_.end() &&
        weights_map_.find(k_weight_scale_name) != weights_map_.end() &&
        weights_map_.find(v_weight_scale_name) != weights_map_.end() &&
        weights_map_.find(weight_scale_name) == weights_map_.end()) {
      tensor_manager_->AddWeightTensor(weight_scale_name, {1}, weights_map_[q_weight_scale_name].dtype);
      float* q_scale = static_cast<float*>(weights_map_[q_weight_scale_name].GetPtr<void>());
      float* k_scale = static_cast<float*>(weights_map_[k_weight_scale_name].GetPtr<void>());
      float* v_scale = static_cast<float*>(weights_map_[v_weight_scale_name].GetPtr<void>());
      float* qkv_scale = static_cast<float*>(weights_map_[weight_scale_name].GetPtr<void>());
      GetMaxScaleOfQkv(q_scale, k_scale, v_scale, qkv_scale);

      // q,k,v_weight * (q,k,v_scale / qkv_scale)
      Tensor& weight = weights_map_[weight_name];
      size_t n = weight.GetElementNumber() / (num_heads / num_kv_heads + 2);
      size_t size = weight.GetTotalBytes() / (num_heads / num_kv_heads + 2);
      void* q_weight = weight.GetPtr<void>();
      void* k_weight = q_weight + size * num_heads / num_kv_heads;
      void* v_weight = k_weight + size;
      RescaleFp8E4m3(q_weight, q_weight, n * num_heads / num_kv_heads, q_scale, qkv_scale,
                     context_->GetMemoryManageStreams()[rank_].Get());
      RescaleFp8E4m3(k_weight, k_weight, n, k_scale, qkv_scale, context_->GetMemoryManageStreams()[rank_].Get());
      RescaleFp8E4m3(v_weight, v_weight, n, v_scale, qkv_scale, context_->GetMemoryManageStreams()[rank_].Get());
    }

    if (weights_map_.find(weight_scale_name) != weights_map_.end()) {
      // KLLM_LOG_DEBUG << "Binding " << weight_scale_name << " to " << weight_name;
      weights_map_[weight_name].weight_scales = &(weights_map_[weight_scale_name]);
    }
    if (weights_map_.find(input_scale_name) != weights_map_.end()) {
      // KLLM_LOG_DEBUG << "Binding " << input_scale_name << " to " << weight_name;
      weights_map_[weight_name].input_scales = &(weights_map_[input_scale_name]);
    }
  }
  return Status();
}

template <typename T>
Status QuantWeight<T>::GetMaxScaleOfQkv(float* q_scale, float* k_scale, float* v_scale, float* qkv_scale) {
  auto options = torch::TensorOptions().device(torch::kCUDA, rank_).dtype(torch::kFloat32);
  torch::Tensor q_scale_tensor = torch::from_blob(q_scale, {1}, options);
  torch::Tensor k_scale_tensor = torch::from_blob(k_scale, {1}, options);
  torch::Tensor v_scale_tensor = torch::from_blob(v_scale, {1}, options);
  torch::Tensor qkv_scale_tensor = torch::from_blob(qkv_scale, {1}, options);
  torch::max_out(qkv_scale_tensor, q_scale_tensor, k_scale_tensor);
  torch::max_out(qkv_scale_tensor, qkv_scale_tensor, v_scale_tensor);
  return Status();
}

// origin weight matrix @ identity matrix = dequantized weight matrix
// NOTE(winminkong): 目前只支持GPTQ量化和后端为Machete算子的反量化，如有其他需要可继续增加
template <typename T>
Tensor QuantWeight<T>::CommonDequantTensor(const std::string& weight_name, bool remove_weight) {
  SetDevice(rank_);
  torch::Tensor eye_matrix;
  auto options = torch::TensorOptions().device(torch::kCUDA, rank_).dtype(GetTorchTypeFromDataType(weight_data_type_));
  std::string dequant_weight_name = weight_name + "_dequant";
  size_t input_size_per_tp = weights_map_[weight_name].shape[0];
  size_t pack_factor = 32 / model_config_.quant_config.bits;

  if (model_config_.quant_config.method == QUANT_GPTQ) {
    eye_matrix = torch::eye(static_cast<int64_t>(input_size_per_tp * pack_factor), options);
    tensor_manager_->AddWeightTensor(
        dequant_weight_name, {input_size_per_tp * pack_factor, weights_map_[weight_name].shape[1]}, weight_data_type_);
  }
  if (model_config_.quant_config.backend == MACHETE_BACKEND && model_config_.quant_config.method == QUANT_GPTQ) {
    size_t m = input_size_per_tp * pack_factor;
    size_t n = weights_map_[weight_name].shape[1];
    // 获取 workspace
    int64_t current_workspace_size = -1;
    InvokeMacheteGemm(current_workspace_size, nullptr, context_->GetMemoryManageStreams()[rank_].Get(), m, n, m,
                      eye_matrix.data_ptr(), weights_map_[weight_name].GetPtr<void>(),
                      weights_map_[dequant_weight_name].GetPtr<void>(), GetMacheteDataType<T>(),
                      llm_kernels::nvidia::machete::kU4B8, weights_map_[weight_name].scales->GetPtr<void>(),
                      weights_map_[weight_name].scales->shape, GetMacheteDataType<T>(), std::nullopt, std::nullopt,
                      std::nullopt, model_config_.quant_config.group_size, std::nullopt);
    if (current_workspace_size > -1) {
      std::string dequant_ws = "temp_dequant_workspace";
      tensor_manager_->AddWeightTensor(dequant_ws, {current_workspace_size}, DataType::TYPE_INT8);
      InvokeMacheteGemm(current_workspace_size, weights_map_[dequant_ws].GetPtr<void>(),
                        context_->GetMemoryManageStreams()[rank_].Get(), m, n, m, eye_matrix.data_ptr(),
                        weights_map_[weight_name].GetPtr<void>(), weights_map_[dequant_weight_name].GetPtr<void>(),
                        GetMacheteDataType<T>(), llm_kernels::nvidia::machete::kU4B8,
                        weights_map_[weight_name].scales->GetPtr<void>(), weights_map_[weight_name].scales->shape,
                        GetMacheteDataType<T>(), std::nullopt, std::nullopt, std::nullopt,
                        model_config_.quant_config.group_size, std::nullopt);
      weights_map_.erase(dequant_ws);
    } else {
      KLLM_LOG_ERROR << "Machete GEMM failed for Dequant";
    }
  }
  return weights_map_[dequant_weight_name];
}

template <typename T>
Tensor QuantWeight<T>::DequantMlaFp8E4m3BlockWiseTensor(const std::string& weight_name, bool remove_weight) {
  SetDevice(rank_);

  // 创建dequant权重tensor
  std::string dequant_weight_name = weight_name + "_dequant";
  tensor_manager_->AddWeightTensor(dequant_weight_name, std::vector<size_t>(weights_map_[weight_name].shape),
                                   weight_data_type_);

  // 执行反量化
  DequantFp8E4m3BlockWise<T>(
      weights_map_[weight_name].GetPtr<void>(), weights_map_[weight_name + "_scale_inv"].GetPtr<void>(),
      weights_map_[dequant_weight_name].GetPtr<void>(), size_t(weights_map_[weight_name].shape[0]),
      size_t(weights_map_[weight_name].shape[1]), model_config_.quant_config.weight_block_size[1],
      context_->GetMemoryManageStreams()[rank_].Get());

  // 如果需要删除原始权重
  if (remove_weight) {
    weights_map_.erase(weight_name);
    weights_map_.erase(weight_name + "_scale_inv");
  }

  return weights_map_[dequant_weight_name];
}

template <typename T>
Tensor QuantWeight<T>::QuantMlaFp8E4m3BlockWiseTensor(const std::string& weight_name, bool remove_weight) {
  SetDevice(rank_);

  // 创建quant权重tensor和scale tensor
  std::string dequant_name = weight_name + "_dequant";  // 输入的权重带_dequant后缀
  std::string scale_name = weight_name + "_scale_inv";
  tensor_manager_->AddWeightTensor(weight_name, std::vector<size_t>(weights_map_[dequant_name].shape), TYPE_FP8_E4M3);

  size_t scale_shape_0 =
      DivRoundUp(size_t(weights_map_[dequant_name].shape[0]), model_config_.quant_config.weight_block_size[0]);
  size_t scale_shape_1 =
      DivRoundUp(size_t(weights_map_[dequant_name].shape[1]), model_config_.quant_config.weight_block_size[1]);
  tensor_manager_->AddWeightTensor(scale_name, {scale_shape_0, scale_shape_1}, TYPE_FP32);

  // 执行量化
#  ifdef ENABLE_FP8_TORCH
  ScaledQuantizeFp8E4m3(
      static_cast<T*>(weights_map_[dequant_name].GetPtr<void>()), weights_map_[weight_name].GetPtr<void>(),
      static_cast<float*>(weights_map_[scale_name].GetPtr<void>()), model_config_.quant_config.weight_block_size,
      size_t(weights_map_[dequant_name].shape[0]), size_t(weights_map_[dequant_name].shape[1]), rank_);
#  endif

  // 如果需要删除原始权重
  if (remove_weight) {
    weights_map_.erase(dequant_name);
  }

  // 绑定scale到量化后的权重
  weights_map_[weight_name].weight_scales = &weights_map_[scale_name];

  return weights_map_[weight_name];
}

template <typename T>
Status QuantWeight<T>::BindFp8E4m3ScaleOfMoeWeight(const int num_experts) {
  SetDevice(rank_);
  std::vector<std::string> names = {".self_attn.q_proj.", ".mlp.shared_expert.gate_proj.",
                                    ".mlp.shared_expert.up_proj.", ".mlp.shared_expert.down_proj."};
  for (int idx = 0; idx < num_experts; idx++) {
    names.push_back(".mlp.experts." + std::to_string(idx) + ".gate_proj.");
    names.push_back(".mlp.experts." + std::to_string(idx) + ".up_proj.");
    names.push_back(".mlp.experts." + std::to_string(idx) + ".down_proj.");
  }
  for (auto name : names) {
    BindFp8E4m3ScaleOfProjWeight(name);
  }
  KLLM_LOG_DEBUG << "BindFp8E4m3ScaleOfMoeWeight";
  // down_proj.input_scale = max([down_proj.idx.input_scale for idx in range(0, num_experts)])
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string prefix = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::string name = prefix + "down_proj.";
    std::string weight_name = name + "weight";
    std::string input_scale_name = name + "input_scale";
    float* down_input_scale = nullptr;
    for (int idx = 0; idx < num_experts; ++idx) {
      KLLM_LOG_DEBUG << "Build " << input_scale_name << " layer " << layer_idx << " expert " << idx;
      std::string down_idx_input_scale_name = prefix + std::to_string(idx) + ".down_proj.input_scale";
      if (weights_map_.find(down_idx_input_scale_name) == weights_map_.end()) {
        // model is dynamic quantization, no input_scale
        break;
      }
      float* down_idx_input_scale = static_cast<float*>(weights_map_[down_idx_input_scale_name].GetPtr<void>());
      if (idx == 0) {
        tensor_manager_->AddWeightTensor(input_scale_name, {1}, weights_map_[down_idx_input_scale_name].dtype);
        down_input_scale = static_cast<float*>(weights_map_[input_scale_name].GetPtr<void>());
        MemcpyAsync(down_input_scale, down_idx_input_scale, sizeof(float), MEMCPY_DEVICE_TO_DEVICE,
                    context_->GetMemoryManageStreams()[rank_]);
      } else {
        Max(down_input_scale, down_input_scale, down_idx_input_scale, 1, rank_);
      }
    }
    if (weights_map_.find(input_scale_name) != weights_map_.end()) {
      KLLM_LOG_DEBUG << "Binding " << input_scale_name << " to " << weight_name;
      weights_map_[weight_name].input_scales = &(weights_map_[input_scale_name]);
    }
  }
  // down_proj.weight_scale = [(down_proj.input_scale * down_proj.idx.weight_scale)
  //                           for idx in range(0, num_experts)]
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string prefix = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::string name = prefix + "down_proj.";
    std::string weight_name = name + "weight";
    std::string weight_scale_name = name + "weight_scale";
    std::string input_scale_name = name + "input_scale";
    float* down_input_scale = nullptr;
    float* down_weight_scale = nullptr;
    for (int idx = 0; idx < num_experts; ++idx) {
      KLLM_LOG_DEBUG << "Build " << weight_scale_name << " layer " << layer_idx << " expert " << idx;
      std::string down_idx_weight_scale_name = prefix + std::to_string(idx) + ".down_proj.weight_scale";
      float* down_idx_weight_scale = static_cast<float*>(weights_map_[down_idx_weight_scale_name].GetPtr<void>());
      if (idx == 0) {
        tensor_manager_->AddWeightTensor(weight_scale_name, {static_cast<size_t>(num_experts)},
                                         weights_map_[down_idx_weight_scale_name].dtype);
        down_weight_scale = static_cast<float*>(weights_map_[weight_scale_name].GetPtr<void>());
        if (weights_map_.find(input_scale_name) != weights_map_.end()) {
          down_input_scale = static_cast<float*>(weights_map_[input_scale_name].GetPtr<void>());
        }
      }
      if (down_input_scale != nullptr) {
        InvokeMul(down_input_scale, down_idx_weight_scale, down_weight_scale + idx, 1, rank_);
      }
    }
    if (weights_map_.find(weight_scale_name) != weights_map_.end()) {
      KLLM_LOG_DEBUG << "Binding " << weight_scale_name << " to " << weight_name;
      weights_map_[weight_name].weight_scales = &(weights_map_[weight_scale_name]);
    }
    // down_input_scale = 1 / down_input_scale
    if (down_input_scale != nullptr) {
      Reciprocal(down_input_scale, down_input_scale, 1, rank_);
    }
  }
  // up_gate_proj.input_scale = max(max([up_proj.idx.input_scale for idx in range(0, num_experts)]),
  //                                max([gate_proj.idx.input_scale for idx in range(0, num_experts)])
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string prefix = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::string name = prefix + "up_gate_proj.";
    std::string weight_name = name + "weight";
    std::string input_scale_name = name + "input_scale";
    float* up_gate_input_scale = nullptr;
    for (int idx = 0; idx < num_experts; ++idx) {
      KLLM_LOG_DEBUG << "Build " << input_scale_name << " layer " << layer_idx << " expert " << idx;
      std::string up_idx_input_scale_name = prefix + std::to_string(idx) + ".up_proj.input_scale";
      std::string gate_idx_input_scale_name = prefix + std::to_string(idx) + ".gate_proj.input_scale";
      if (weights_map_.find(up_idx_input_scale_name) == weights_map_.end()) {
        // model is dynamic quantization, no input_scale
        break;
      }
      float* up_idx_input_scale = static_cast<float*>(weights_map_[up_idx_input_scale_name].GetPtr<void>());
      float* gate_idx_input_scale = static_cast<float*>(weights_map_[gate_idx_input_scale_name].GetPtr<void>());
      if (idx == 0) {
        tensor_manager_->AddWeightTensor(input_scale_name, {1}, weights_map_[up_idx_input_scale_name].dtype);
        up_gate_input_scale = static_cast<float*>(weights_map_[input_scale_name].GetPtr<void>());
        Max(up_gate_input_scale, up_idx_input_scale, gate_idx_input_scale, 1, rank_);
      } else {
        Max(up_gate_input_scale, up_gate_input_scale, up_idx_input_scale, 1, rank_);
        Max(up_gate_input_scale, up_gate_input_scale, gate_idx_input_scale, 1, rank_);
      }
    }
    if (weights_map_.find(input_scale_name) != weights_map_.end()) {
      KLLM_LOG_DEBUG << "Binding " << input_scale_name << " to " << weight_name;
      weights_map_[weight_name].input_scales = &(weights_map_[input_scale_name]);
    }
  }
  // up_gate_proj.weight_scale = [max(up_proj.idx.weight_scale, gate_proj.idx.weight_scale)
  //                              for idx in range(0, num_experts)]
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string prefix = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::string name = prefix + "up_gate_proj.";
    std::string weight_name = name + "weight";
    std::string weight_scale_name = name + "weight_scale";
    float* up_gate_weight_scale = nullptr;
    for (int idx = 0; idx < num_experts; ++idx) {
      KLLM_LOG_DEBUG << "Build " << weight_scale_name << " layer " << layer_idx << " expert " << idx;
      std::string up_idx_weight_scale_name = prefix + std::to_string(idx) + ".up_proj.weight_scale";
      std::string gate_idx_weight_scale_name = prefix + std::to_string(idx) + ".gate_proj.weight_scale";
      float* up_idx_weight_scale = static_cast<float*>(weights_map_[up_idx_weight_scale_name].GetPtr<void>());
      float* gate_idx_weight_scale = static_cast<float*>(weights_map_[gate_idx_weight_scale_name].GetPtr<void>());
      if (idx == 0) {
        tensor_manager_->AddWeightTensor(weight_scale_name, {static_cast<size_t>(num_experts)},
                                         weights_map_[up_idx_weight_scale_name].dtype);
        up_gate_weight_scale = static_cast<float*>(weights_map_[weight_scale_name].GetPtr<void>());
      }
      Max(up_gate_weight_scale + idx, up_idx_weight_scale, gate_idx_weight_scale, 1, rank_);
    }
  }
  // rescale up_gate_weight with up_gate_proj.weight_scale
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string prefix = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::string name = prefix + "up_gate_proj.";
    std::string weight_name = name + "weight";
    std::string weight_scale_name = name + "weight_scale";
    // [num_experts, moe_inter_size_per_rank * 2, hidden_units]
    std::vector<size_t> up_gate_weight_shape = std::vector<size_t>(weights_map_[weight_name].shape);
    void* up_gate_weight = weights_map_[weight_name].GetPtr<void>();
    float* up_gate_weight_scale = static_cast<float*>(weights_map_[weight_scale_name].GetPtr<void>());
    for (int idx = 0; idx < num_experts; ++idx) {
      KLLM_LOG_DEBUG << name << " layer " << layer_idx << " expert " << idx;
      std::string up_idx_weight_scale_name = prefix + std::to_string(idx) + ".up_proj.weight_scale";
      std::string gate_idx_weight_scale_name = prefix + std::to_string(idx) + ".gate_proj.weight_scale";
      float* up_idx_weight_scale = static_cast<float*>(weights_map_[up_idx_weight_scale_name].GetPtr<void>());
      float* gate_idx_weight_scale = static_cast<float*>(weights_map_[gate_idx_weight_scale_name].GetPtr<void>());
      int n = up_gate_weight_shape[1] / 2 * up_gate_weight_shape[2];
      // up
      void* up_idx_weight = up_gate_weight + idx * up_gate_weight_shape[1] * up_gate_weight_shape[2];
      RescaleFp8E4m3(up_idx_weight, up_idx_weight, n, up_idx_weight_scale, up_gate_weight_scale + idx,
                     context_->GetMemoryManageStreams()[rank_].Get());
      // gate
      void* gate_idx_weight = up_gate_weight + idx * up_gate_weight_shape[1] * up_gate_weight_shape[2] + n;
      RescaleFp8E4m3(gate_idx_weight, gate_idx_weight, n, gate_idx_weight_scale, up_gate_weight_scale + idx,
                     context_->GetMemoryManageStreams()[rank_].Get());
    }
  }
  // up_gate_proj.weight_scale = [(up_gate_proj.input_scale * up_gate_proj.idx.weight_scale)
  for (const auto layer_idx : required_layer_idx_.all) {
    std::string prefix = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::string name = prefix + "up_gate_proj.";
    std::string weight_name = name + "weight";
    std::string weight_scale_name = name + "weight_scale";
    std::string input_scale_name = name + "input_scale";
    float* up_gate_weight_scale = static_cast<float*>(weights_map_[weight_scale_name].GetPtr<void>());
    if (weights_map_.find(input_scale_name) != weights_map_.end()) {
      float* up_gate_input_scale = static_cast<float*>(weights_map_[input_scale_name].GetPtr<void>());
      for (int idx = 0; idx < num_experts; ++idx) {
        KLLM_LOG_DEBUG << "scale " << weight_scale_name << " layer " << layer_idx << " expert " << idx;
        InvokeMul(up_gate_weight_scale + idx, up_gate_input_scale, up_gate_weight_scale + idx, 1, rank_);
      }
    }
    if (weights_map_.find(weight_scale_name) != weights_map_.end()) {
      KLLM_LOG_DEBUG << "Binding " << weight_scale_name << " to " << weight_name;
      weights_map_[weight_name].weight_scales = &(weights_map_[weight_scale_name]);
    }
  }

  return Status();
}

#endif

#ifdef ENABLE_CUDA
template <typename T>
Status QuantWeight<T>::AddWeightFromTorchTensor(const std::string& name, torch::Tensor& tensor) {
  tensor_manager_->AddWeightTensor(name, std::vector<size_t>(tensor.sizes().begin(), tensor.sizes().end()),
                                   GetDataTypeFromTorchType(tensor.scalar_type()));
  MemcpyAsync(weights_map_[name].GetPtr<void>(), tensor.data_ptr(), weights_map_[name].GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);
  StreamSynchronize(context_->GetMemoryManageStreams()[rank_]);
  return Status();
}

template <typename T>
torch::Tensor QuantWeight<T>::GetTorchTensorFromWeight(const std::string& name) {
  auto options = torch::TensorOptions().device(torch::kCUDA).dtype(GetTorchTypeFromDataType(weights_map_[name].dtype));
  std::vector<size_t> tensor_shape = weights_map_[name].shape;
  torch::Tensor tensor_gpu = torch::from_blob(weights_map_[name].GetPtr<void>(),
                                              std::vector<int64_t>(tensor_shape.begin(), tensor_shape.end()), options);
  return tensor_gpu;
}

#endif

// TODO(winminkong): delete this function
template <typename T>
void QuantWeight<T>::GetExpertsScaleIdx(const std::string& expert_scale_name, int& layer_idx, int& expert_idx) {
  // Get the index of the moe layer and the index of each expert
  std::regex re(R"(\d+)");
  std::sregex_iterator next(expert_scale_name.begin(), expert_scale_name.end(), re);
  std::sregex_iterator end;
  if (next != end) {
    std::smatch match = *next;
    layer_idx = std::stoi(match.str());
    next++;
    match = *next;
    expert_idx = std::stoi(match.str());
  } else {
    KLLM_LOG_ERROR << fmt::format("Failed to get Expert ID from tensor name {}", expert_scale_name);
  }
}

template class QuantWeight<float>;
template class QuantWeight<float16>;
#ifdef ENABLE_BFLOAT16
template class QuantWeight<bfloat16>;
#endif

}  // namespace ksana_llm
