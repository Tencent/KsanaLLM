/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/common_moe/common_moe_weight.h"
#include <numeric>
#include <regex>

namespace ksana_llm {

template <typename T>
CommonMoeWeight<T>::CommonMoeWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
    : CommonWeight<T>(model_config, rank, context) {}

template <typename T>
Status CommonMoeWeight<T>::GetExpertsIdx(const std::string& expert_name) {
  // Get the index of the moe layer and the index of each expert
  std::regex re(R"(\d+)");
  std::sregex_iterator next(expert_name.begin(), expert_name.end(), re);
  std::sregex_iterator end;
  if (next != end) {
    std::smatch match = *next;
    layer_idx_ = std::stoi(match.str());
    next++;
    match = *next;
    expert_idx_ = std::stoi(match.str());
  }
  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::LoadWeightsFromFile(std::shared_ptr<BaseFileTensorLoader>& weights_loader,
                                               std::vector<std::string>& weight_name_list,
                                               std::vector<std::string>& custom_name_list) {
  CommonWeight<T>::LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
  GetBlockManager()->SetDeviceId(rank_);
  int num_experts = model_config_.moe_config.num_experts;
  first_k_dense_replace_ = model_config_.moe_config.first_k_dense_replace;
  bool use_vllm_moe = model_config_.moe_config.use_vllm_moe;
  size_t moe_inter_size_per_rank = DivRoundUp(model_config_.moe_config.moe_inter_size, tensor_para_size_);
  size_t hidden_units = model_config_.hidden_units;
  std::vector<size_t> up_gate_experts_shape = {size_t(num_experts), moe_inter_size_per_rank * 2, hidden_units};
  std::vector<size_t> down_experts_shape = {size_t(num_experts), hidden_units, moe_inter_size_per_rank};

  for (size_t idx = 0; idx < weight_name_list.size(); ++idx) {
    // moe模型权重加载说明:
    // 模型每一层up和gate相同位置的专家需要cat在一起，命名为up_gate.weight，每一层up_gate和down对应的所有专家需要stack为一个专家权重
    std::string& tensor_name = custom_name_list[idx];
    std::string& weight_name = weight_name_list[idx];

    if (!CommonWeight<T>::IsPipelineNodeWeight(tensor_name)) {
      continue;
    }

    void* weight_ptr;
    size_t weight_size;
    std::tie(weight_ptr, weight_size) = weights_loader->GetTensor(weight_name);
    DataType weight_data_type = weights_loader->GetTensorDataType(weight_name);
    std::vector<size_t> weight_shape = weights_loader->GetTensorShape(weight_name);
#ifdef ENABLE_FP8
    if (quant_weight_slover_->LoadMoeFp8E4m3BlockWiseScale(tensor_name, weight_shape, weight_data_type, weight_ptr)) {
      continue;
    }
#endif
    if (tensor_name.find(".experts.") != std::string::npos) {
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

      if (tensor_name.find(".up_proj.") != std::string::npos || tensor_name.find(".gate_proj.") != std::string::npos) {
        STATUS_CHECK_RETURN(GetExpertsIdx(tensor_name));
        std::string up_gate_experts_name =
            "model.layers." + std::to_string(layer_idx_) + ".mlp.experts.up_gate_proj.weight";
        if (weights_map_.find(up_gate_experts_name) == weights_map_.end()) {
          tensor_manager_->AddWeightTensor(up_gate_experts_name, up_gate_experts_shape, weight_data_type);
          weights_data_type_map_[up_gate_experts_name] = weight_data_type;
        }
        // get experts.up_proj and experts.gate_proj weight's data ptr
        void* weight_ptr;
        size_t weight_size;
        std::tie(weight_ptr, weight_size) = weights_loader->GetTensor(weight_name);

        size_t expert_pitch = moe_inter_size_per_rank * hidden_units * GetTypeSize(weight_data_type);
        size_t double_expert_pitch = expert_pitch * 2;
        size_t src_upgate_offset = rank_;
        src_upgate_offset *= expert_pitch;
        Tensor& up_gate_experts_tensor = weights_map_[up_gate_experts_name];
        if (tensor_name.find(".up_proj.") != std::string::npos) {
          MemcpyAsync(up_gate_experts_tensor.GetPtr<void>() + expert_idx_ * double_expert_pitch +
                          (use_vllm_moe ? expert_pitch : 0),
                      weight_ptr + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                      context_->GetMemoryManageStreams()[rank_]);
        } else if (tensor_name.find(".gate_proj.") != std::string::npos) {
          MemcpyAsync(up_gate_experts_tensor.GetPtr<void>() + expert_idx_ * double_expert_pitch +
                          (use_vllm_moe ? 0 : expert_pitch),
                      weight_ptr + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                      context_->GetMemoryManageStreams()[rank_]);
        }
      }
      if (tensor_name.find(".down_proj.") != std::string::npos) {
        STATUS_CHECK_RETURN(GetExpertsIdx(tensor_name));
        std::string down_experts_name = "model.layers." + std::to_string(layer_idx_) + ".mlp.experts.down_proj.weight";
        if (weights_map_.find(down_experts_name) == weights_map_.end()) {
          tensor_manager_->AddWeightTensor(down_experts_name, down_experts_shape, weight_data_type);
          weights_data_type_map_[down_experts_name] = weight_data_type;
        }
        // get experts.down_proj weight's data ptr
        void* down_weight_ptr;
        size_t down_weight_size;
        std::tie(down_weight_ptr, down_weight_size) = weights_loader->GetTensor(weight_name);

        size_t src_down_offset = rank_;
        size_t dst_pitch = moe_inter_size_per_rank * GetTypeSize(weight_data_type);
        size_t src_pitch = moe_inter_size_per_rank * tensor_para_size_ * GetTypeSize(weight_data_type);
        size_t expert_pitch = moe_inter_size_per_rank * hidden_units * GetTypeSize(weight_data_type);
        src_down_offset *= dst_pitch;
        Tensor& down_expert_tensor = weights_map_[down_experts_name];
        Memcpy2DAsync(down_expert_tensor.GetPtr<void>() + expert_idx_ * expert_pitch, dst_pitch,
                      down_weight_ptr + src_down_offset, src_pitch, dst_pitch, hidden_units, MEMCPY_HOST_TO_DEVICE,
                      context_->GetMemoryManageStreams()[rank_]);
      }
    }
    KLLM_LOG_DEBUG << "Success load weight:" << tensor_name << " on rank " << rank_;
  }  // end for loop

  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::PermuteGatingWeight(Tensor& last_gating_tensor, const int num_layer) {
  GetBlockManager()->SetDeviceId(rank_);
  for (int layer_idx = permute_idx_; layer_idx <= (size_t)pipeline_config_.upper_layer_idx; ++layer_idx) {
    std::string gating_name = "model.layers." + std::to_string(layer_idx) + ".mlp.gate.weight";
    CommonWeight<T>::CommonPermuteWeight(gating_name, last_gating_tensor);
  }
  return Status();
}

template <typename T>
Status CommonMoeWeight<T>::PermuteShareMLPWeight(Tensor& last_share_down_up_tensor, Tensor& last_share_gate_tensor,
                                                 const int num_layer, bool is_weight_scale) {
  GetBlockManager()->SetDeviceId(rank_);
  for (int layer_idx = permute_idx_; layer_idx <= (size_t)pipeline_config_.upper_layer_idx; ++layer_idx) {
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
Status CommonMoeWeight<T>::ConvertShareMLPWeight(const int num_layers, bool is_weight_scale) {
  if (first_k_dense_replace_ <= (size_t)pipeline_config_.upper_layer_idx) {
    tensor_manager_->CreateTensorWithSameShape("model.layers." + std::to_string(permute_idx_) +
                                                   ".mlp.shared_expert.down_proj" +
                                                   (is_weight_scale ? ".weight_scale_inv" : ".weight"),
                                               "empty_share_down_up_tensor");
    tensor_manager_->CreateTensorWithSameShape("model.layers." + std::to_string(permute_idx_) +
                                                   ".mlp.shared_expert.gate_proj" +
                                                   (is_weight_scale ? ".weight_scale_inv" : ".weight"),
                                               "empty_share_gate_tensor");
    Tensor& last_share_down_up_tensor = weights_map_["empty_share_down_up_tensor"];
    Tensor& last_share_gate_tensor = weights_map_["empty_share_gate_tensor"];
    PermuteShareMLPWeight(last_share_down_up_tensor, last_share_gate_tensor, num_layers, is_weight_scale);
    GetBlockManager()->FreeContiguous(last_share_down_up_tensor.GetBlockId());
    GetBlockManager()->FreeContiguous(last_share_gate_tensor.GetBlockId());

    weights_map_.erase("empty_share_down_up_tensor");
    weights_map_.erase("empty_share_gate_tensor");
  }
  return Status();
}

template <typename T>
void CommonMoeWeight<T>::ProcessWeights() {
  int num_layers = model_config_.num_layer;

  // Permute Gating Weight
  permute_idx_ = (size_t)pipeline_config_.lower_layer_idx;
  if (first_k_dense_replace_ >= (size_t)pipeline_config_.lower_layer_idx &&
      first_k_dense_replace_ <= (size_t)pipeline_config_.upper_layer_idx) {
    permute_idx_ = first_k_dense_replace_;
  }
  if (first_k_dense_replace_ <= (size_t)pipeline_config_.upper_layer_idx) {
    tensor_manager_->CreateTensorWithSameShape("model.layers." + std::to_string(permute_idx_) + ".mlp.gate.weight",
                                               "empty_gating_tensor");
    Tensor& last_gating_tensor = weights_map_["empty_gating_tensor"];
    PermuteGatingWeight(last_gating_tensor, num_layers);
    GetBlockManager()->FreeContiguous(last_gating_tensor.GetBlockId());
    weights_map_.erase("empty_gating_tensor");
  }

  if (model_config_.has_shared_experts) {
    // Permute Share MLP Weight
    if (model_config_.quant_config.is_fp8_blockwise) {
#ifdef ENABLE_FP8
      quant_weight_slover_->BindMoeFp8E4m3BlockWiseScaleOfWeight(num_layers);
#else
      KLLM_THROW("Device not support Fp8");
#endif
    } else {
      ConvertShareMLPWeight(num_layers, false);
    }
  }
}

template class CommonMoeWeight<float>;
template class CommonMoeWeight<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonMoeWeight<bfloat16>;
#endif

}  // namespace ksana_llm
