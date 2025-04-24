/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/common_moe/common_moe_weight.h"

#include <numeric>
#include <regex>

namespace ksana_llm {

template <typename T>
CommonMoeWeight<T>::CommonMoeWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
    : CommonWeight<T>(model_config, rank, context) {
  SetDevice(rank_);
  int num_experts = model_config_.moe_config.num_experts;
  int num_experts_per_rank = num_experts / expert_para_size_;
  KLLM_LOG_INFO << fmt::format("CommonMoeWeight Init expert num per rank = {}, total num = {}", num_experts_per_rank,
                               num_experts);
  int expert_offset = expert_para_size_ > 1 ? rank * num_experts_per_rank : 0;
  expert_map_ = std::vector<int>(num_experts, expert_para_size_ > 1 ? (num_experts_per_rank + 1) : 0);
  for (int i = 0; i < num_experts_per_rank; ++i) {
    expert_map_[expert_offset + i] = i;
  }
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
      size_t num_experts = static_cast<size_t>(model_config_.moe_config.num_experts / model_config_.expert_para_size);
      if (expert_para_size_ > 1 && expert_map_[expert_idx] >= num_experts) {
        // Skip load weight when using Expert-Parallel and the expert_id will be not used in current rank.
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
        size_t src_upgate_offset = expert_para_size_ > 1 ? 0 : rank_ * expert_pitch;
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
        size_t src_down_offset = expert_para_size_ > 1 ? 0 : rank_ * dst_pitch;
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
Status CommonMoeWeight<T>::PermuteShareMLPWeight(Tensor& last_share_down_up_tensor, Tensor& last_share_gate_tensor,
                                                 bool is_weight_scale) {
  SetDevice(rank_);
  for (const auto layer_idx : required_layer_idx_.moe) {
    std::string share_down_proj_name = "model.layers." + std::to_string(layer_idx) + ".mlp.shared_expert.down_proj" +
                                       (is_weight_scale ? ".weight_scale_inv" : ".weight");
    CommonWeight<T>::CommonPermuteWeight(share_down_proj_name, last_share_down_up_tensor);

    std::string share_gate_proj_name = "model.layers." + std::to_string(layer_idx) + ".mlp.shared_expert.gate_proj" +
                                       (is_weight_scale ? ".weight_scale_inv" : ".weight");
    CommonWeight<T>::CommonPermuteWeight(share_gate_proj_name, last_share_gate_tensor);

    std::string share_up_proj_name = "model.layers." + std::to_string(layer_idx) + ".mlp.shared_expert.up_proj" +
                                     (is_weight_scale ? ".weight_scale_inv" : ".weight");
    // up_proj is optional
    if (weights_map_.find(share_up_proj_name) != weights_map_.end()) {
      CommonWeight<T>::CommonPermuteWeight(share_up_proj_name, last_share_down_up_tensor);
    }
  }
  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::ConvertShareMLPWeight(bool is_weight_scale) {
  if (!required_layer_idx_.moe.empty()) {
    const auto permute_idx = *(required_layer_idx_.moe.begin());  // a random idx, just for shape
    tensor_manager_->CreateTensorWithSameShape("model.layers." + std::to_string(permute_idx) +
                                                   ".mlp.shared_expert.down_proj" +
                                                   (is_weight_scale ? ".weight_scale_inv" : ".weight"),
                                               "empty_share_down_up_tensor");
    tensor_manager_->CreateTensorWithSameShape("model.layers." + std::to_string(permute_idx) +
                                                   ".mlp.shared_expert.gate_proj" +
                                                   (is_weight_scale ? ".weight_scale_inv" : ".weight"),
                                               "empty_share_gate_tensor");
    Tensor& last_share_down_up_tensor = weights_map_["empty_share_down_up_tensor"];
    Tensor& last_share_gate_tensor = weights_map_["empty_share_gate_tensor"];
    PermuteShareMLPWeight(last_share_down_up_tensor, last_share_gate_tensor, is_weight_scale);

    weights_map_.erase("empty_share_down_up_tensor");
    weights_map_.erase("empty_share_gate_tensor");
  }
  return Status();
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
