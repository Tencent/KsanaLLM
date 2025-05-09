/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/common_moe/common_moe_weight.h"

#include <numeric>
#include <regex>

#include "ksana_llm/utils/singleton.h"

namespace ksana_llm {

template <typename T>
CommonMoeWeight<T>::CommonMoeWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
    : CommonWeight<T>(model_config, rank, context) {
  SetDevice(rank_);
  ExpertParallelConfig expert_parallel_config;
  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(expert_parallel_config);
  size_t expert_node_rank = expert_parallel_config.expert_node_rank;
  size_t num_experts = model_config_.moe_config.num_experts;
  size_t expert_rank_count = expert_para_size_ * expert_world_size_;
  size_t num_experts_per_rank = (num_experts + expert_rank_count - 1) / expert_rank_count;
  expert_map_ = std::vector<int>(num_experts, num_experts_per_rank + 1);
  size_t node_expert_offset = expert_node_rank * expert_para_size_ * num_experts_per_rank;
  size_t expert_offset = (expert_rank_count > 1) ? ((rank % expert_para_size_) * num_experts_per_rank) : 0;
  size_t expert_start_id = node_expert_offset + expert_offset;
  size_t expert_end_id = std::min(num_experts, expert_start_id + num_experts_per_rank);
  KLLM_LOG_INFO << fmt::format(
      "num_experts = {}, machine number = {}, Expert-Parallel in each machine {}, num_experts in each rank {}, rank "
      "node in current machine {}",
      num_experts, expert_world_size_, expert_para_size_, num_experts_per_rank, expert_node_rank);

  for (size_t i = expert_start_id; i < expert_end_id; ++i) {
    expert_map_[i] = i - expert_start_id;
  }
  KLLM_LOG_DEBUG << fmt::format("In Rank {}, valid expert range is from {} to {}", rank, expert_start_id,
                                expert_end_id - 1);
  std::string expert_map_name = "expert_map";
  tensor_manager_->AddWeightTensor(expert_map_name, {num_experts}, TYPE_INT32);
  weights_data_type_map_[expert_map_name] = TYPE_INT32;
  Tensor& expert_map_tensor = weights_map_[expert_map_name];
  MemcpyAsync(expert_map_tensor.GetPtr<void>(), expert_map_.data(), num_experts * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->GetMemoryManageStreams()[rank_]);
}

template <typename T>
Status CommonMoeWeight<T>::GetExpertsIdx(const std::string& expert_name, int& layer_idx, int& expert_idx) {
  // Get the index of the moe layer and the index of each expert
  std::regex re(R"(\d+)");
  std::sregex_iterator next(expert_name.begin(), expert_name.end(), re);
  std::sregex_iterator end;
  if (next != end) {
    std::smatch match = *next;
    layer_idx = std::stoi(match.str());
    next++;
    match = *next;
    expert_idx = std::stoi(match.str());
  } else {
    KLLM_LOG_ERROR << fmt::format("Failed to get Expert ID from tensor name {}", expert_name);
    return Status(RET_INIT_FAILED);
  }
  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::LoadWeightsFromFile(std::shared_ptr<BaseFileTensorLoader>& weights_loader,
                                               std::vector<std::string>& weight_name_list,
                                               std::vector<std::string>& custom_name_list) {
  CommonWeight<T>::LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
  SetDevice(rank_);

  for (size_t idx = 0; idx < weight_name_list.size(); ++idx) {
    // For each layer of the model, experts at the same position in 'up' and 'gate' need to be concatenated together
    // and named 'up_gate.weight. And for each layer, all corresponding experts from 'up_gate' and 'down' need to be
    // stacked to form one expert weight.
    std::string& tensor_name = custom_name_list[idx];
    std::string& weight_name = weight_name_list[idx];

    if (!BaseWeight::IsPipelineNodeWeight(tensor_name)) {
      continue;
    }

    if (quant_weight_solver_->IsEnable()) {
      break;
    }
    void* weight_ptr;
    size_t weight_size;
    std::tie(weight_ptr, weight_size) = weights_loader->GetTensor(weight_name);
    DataType weight_data_type = weights_loader->GetTensorDataType(weight_name);
    std::vector<size_t> weight_shape = weights_loader->GetTensorShape(weight_name);
#ifdef ENABLE_FP8
    if (model_config_.quant_config.is_fp8_blockwise &&
        quant_weight_solver_->LoadMoeFp8E4m3BlockWiseScale(tensor_name, weight_shape, weight_data_type, weight_ptr)) {
      continue;
    }
#endif
    if (model_config_.quant_config.method == QUANT_FP8_E4M3 && tensor_name.find("input_scale") != std::string::npos ||
        tensor_name.find("weight_scale") != std::string::npos) {
      continue;
    }

    if (tensor_name.find(".experts.") != std::string::npos) {
      int layer_idx, expert_idx;
      STATUS_CHECK_RETURN(GetExpertsIdx(tensor_name, layer_idx, expert_idx));
      size_t num_experts = static_cast<size_t>(model_config_.moe_config.num_experts /
                                               (model_config_.expert_para_size * model_config_.expert_world_size));
      if (expert_map_[expert_idx] >= num_experts) {
        // Skip load weight when the expert_id will be not used in current rank.
        continue;
      }
      expert_idx = expert_map_[expert_idx];

      // cast TYPE_FP32 to weight_data_type_.
      torch::Tensor weight_cpu_tensor;
      if (weight_data_type == TYPE_FP32) {
        auto options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
        torch::Tensor in = torch::from_blob(weight_ptr, {(int64_t)(weight_size / sizeof(float))}, options);
        weight_size /= sizeof(float) / GetTypeSize(weight_data_type_);
        if (weight_data_type_ == TYPE_FP16) {
          weight_cpu_tensor = in.to(torch::kFloat16);
          weight_ptr = weight_cpu_tensor.data_ptr();
          weight_data_type = weight_data_type_;
        } else if (weight_data_type_ == TYPE_BF16) {
          weight_cpu_tensor = in.to(torch::kBFloat16);
          weight_ptr = weight_cpu_tensor.data_ptr();
          weight_data_type = weight_data_type_;
        } else {
          KLLM_LOG_WARNING << "Weight " << tensor_name << " data type " << weight_data_type << " can't cast to type "
                           << weight_data_type_;
        }
      } else if (weight_data_type != TYPE_FP16 && weight_data_type != TYPE_BF16 &&
                 (model_config_.quant_config.method != QUANT_GPTQ || weight_data_type != TYPE_INT32) &&
                 weight_data_type != TYPE_FP8_E4M3) {
        KLLM_LOG_WARNING << "Weight " << tensor_name << " data type is " << weight_data_type;
      }

      // determine weight shape
      size_t hidden_units = model_config_.hidden_units;
      bool use_vllm_moe = model_config_.moe_config.use_vllm_moe;

      size_t moe_inter_size_per_rank =
          DivRoundUp(model_config_.moe_config.moe_inter_size, model_config_.moe_tensor_para_size);
      std::vector<size_t> up_gate_experts_shape, down_experts_shape;
      up_gate_experts_shape = {num_experts, moe_inter_size_per_rank * 2, hidden_units};
      down_experts_shape = {num_experts, hidden_units, moe_inter_size_per_rank};
      if (tensor_name.find(".up_proj.") != std::string::npos || tensor_name.find(".gate_proj.") != std::string::npos) {
        std::string up_gate_experts_name =
            "model.layers." + std::to_string(layer_idx) + ".mlp.experts.up_gate_proj.weight";
        // Create up_gate_proj Tensor
        if (weights_map_.find(up_gate_experts_name) == weights_map_.end()) {
          KLLM_LOG_INFO << fmt::format("will create {} in rank {}", up_gate_experts_name, rank_);
          tensor_manager_->AddWeightTensor(up_gate_experts_name, up_gate_experts_shape, weight_data_type);
          weights_data_type_map_[up_gate_experts_name] = weight_data_type;
        }

        size_t expert_pitch = moe_inter_size_per_rank * hidden_units * GetTypeSize(weight_data_type);
        size_t double_expert_pitch = expert_pitch * 2;
        size_t src_upgate_offset =
            model_config_.moe_tensor_para_size > 1 ? (rank_ / expert_para_size_) * expert_pitch : 0;
        Tensor& up_gate_experts_tensor = weights_map_[up_gate_experts_name];
        if (tensor_name.find(".up_proj.") != std::string::npos) {
          MemcpyAsync(up_gate_experts_tensor.GetPtr<void>() + static_cast<size_t>(expert_idx) * double_expert_pitch +
                          (use_vllm_moe ? expert_pitch : 0),
                      weight_ptr + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                      context_->GetMemoryManageStreams()[rank_]);
        } else if (tensor_name.find(".gate_proj.") != std::string::npos) {
          MemcpyAsync(up_gate_experts_tensor.GetPtr<void>() + static_cast<size_t>(expert_idx) * double_expert_pitch +
                          (use_vllm_moe ? 0 : expert_pitch),
                      weight_ptr + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                      context_->GetMemoryManageStreams()[rank_]);
        }
      } else if (tensor_name.find(".down_proj.") != std::string::npos) {
        std::string down_experts_name = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.down_proj.weight";
        if (weights_map_.find(down_experts_name) == weights_map_.end()) {
          tensor_manager_->AddWeightTensor(down_experts_name, down_experts_shape, weight_data_type);
          weights_data_type_map_[down_experts_name] = weight_data_type;
        }
        // get experts.down_proj weight's data ptr
        void* down_weight_ptr;
        size_t down_weight_size;
        std::tie(down_weight_ptr, down_weight_size) = weights_loader->GetTensor(weight_name);

        size_t dst_pitch = moe_inter_size_per_rank * GetTypeSize(weight_data_type);
        size_t src_pitch = moe_inter_size_per_rank * model_config_.moe_tensor_para_size * GetTypeSize(weight_data_type);
        size_t expert_pitch = moe_inter_size_per_rank * hidden_units * GetTypeSize(weight_data_type);
        size_t src_down_offset = model_config_.moe_tensor_para_size > 1 ? (rank_ / expert_para_size_) * dst_pitch : 0;
        Tensor& down_expert_tensor = weights_map_[down_experts_name];
        Memcpy2DAsync(down_expert_tensor.GetPtr<void>() + static_cast<size_t>(expert_idx) * expert_pitch, dst_pitch,
                      down_weight_ptr + src_down_offset, src_pitch, dst_pitch, hidden_units, MEMCPY_HOST_TO_DEVICE,
                      context_->GetMemoryManageStreams()[rank_]);
      }
      KLLM_LOG_DEBUG << "Success load weight:" << tensor_name << " on rank " << rank_;
    }
  }  // end for loop

  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::PermuteGatingWeight(Tensor& last_gating_tensor) {
  SetDevice(rank_);
  for (const auto layer_idx : required_layer_idx_.moe) {
    std::string gating_name = "model.layers." + std::to_string(layer_idx) + ".mlp.gate.weight";
    CommonWeight<T>::CommonPermuteWeight(gating_name, last_gating_tensor);
  }
  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::ConvertShareMLPWeight(bool is_weight_scale) {
  return CommonWeight<T>::ConvertMLPWeight("model.layers.{}.mlp.shared_expert.{}.{}", required_layer_idx_.moe,
                                           is_weight_scale);
}

template <typename T>
void CommonMoeWeight<T>::ProcessWeights() {
  // Permute Gating Weight
  if (!required_layer_idx_.moe.empty()) {
    const auto permute_idx = *(required_layer_idx_.moe.begin());  // a random idx, just for shape
    tensor_manager_->CreateTensorWithSameShape("model.layers." + std::to_string(permute_idx) + ".mlp.gate.weight",
                                               "empty_gating_tensor");
    Tensor& last_gating_tensor = weights_map_["empty_gating_tensor"];
    PermuteGatingWeight(last_gating_tensor);
    weights_map_.erase("empty_gating_tensor");
  }

  if (model_config_.has_shared_experts) {
    // Permute Share MLP Weight
    if (model_config_.quant_config.is_fp8_blockwise) {
#ifdef ENABLE_FP8
      quant_weight_solver_->BindMoeFp8E4m3BlockWiseScaleOfWeight();
#else
      KLLM_THROW("Device not support Fp8");
#endif
    } else if (model_config_.quant_config.method == QUANT_FP8_E4M3 &&
               model_config_.quant_config.is_checkpoint_fp8_serialized) {
      int num_layer = model_config_.num_layer;
      int num_experts = model_config_.moe_config.num_experts;
#ifdef ENABLE_FP8
      quant_weight_solver_->BindFp8E4m3ScaleOfMoeWeight(num_experts);
#else
      KLLM_THROW("Device not support Fp8");
#endif
    } else if (!quant_weight_solver_->IsEnable()) {
      ConvertShareMLPWeight(false);
    }
  }
  StreamSynchronize(context_->GetMemoryManageStreams()[rank_]);
}

template class CommonMoeWeight<float>;
template class CommonMoeWeight<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonMoeWeight<bfloat16>;
#endif

}  // namespace ksana_llm
