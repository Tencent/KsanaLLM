/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/hunyuan_large/hunyuan_large_model.h"

namespace ksana_llm {

template <typename T>
HunyuanLargeModel<T>::HunyuanLargeModel(const ModelConfig& model_config, const int rank,
                                        std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> base_weight)
    : CommonMoeModel<T>(model_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
  model_run_config.qkv_add_bias = false;
  InitRunConfig(model_run_config, base_weight);
}

template <typename T>
void HunyuanLargeModel<T>::InitRunConfig(const ModelRunConfig& model_run_config,
                                         std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);

  if (model_config_.has_shared_experts) {
    DataType weight_type = model_config_.weight_data_type;
    size_t max_token_num = model_config_.max_scheduler_token_num;
    int size_per_head = model_config_.size_per_head;
    int tensor_para_size = model_config_.tensor_para_size;
    int num_kv_heads_per_tp = model_config_.num_key_value_heads / tensor_para_size;
    int cla_buffer_size = max_token_num * num_kv_heads_per_tp * size_per_head;

    if (model_config_.cla_share_factor) {
      STATUS_CHECK_FAILURE(
          CommonModel<T>::CreateBufferTensor(cla_k_buffer_[0], {static_cast<size_t>(cla_buffer_size)}, weight_type));
      STATUS_CHECK_FAILURE(
          CommonModel<T>::CreateBufferTensor(cla_v_buffer_[0], {static_cast<size_t>(cla_buffer_size)}, weight_type));
    }

    if (model_config_.has_shared_experts) {
      CommonMoeModel<T>::CreateShareProjLayer(base_weight);
    }
  }

  CommonMoeModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status HunyuanLargeModel<T>::QKVClaBufferCopy(const int layer_idx) {
  if (model_config_.cla_share_factor == 0) {
    return Status();
  }
  size_t total_tokens = hidden_buffer_0_[0].shape[0];
  Tensor& cla_k_tensor = cla_k_buffer_[0];
  Tensor& cla_v_tensor = cla_v_buffer_[0];
  Tensor& hidden_tensor_0 = hidden_buffer_0_[0];
  Tensor& hidden_tensor_1 = hidden_buffer_1_[0];
  if (layer_idx % model_config_.cla_share_factor == 0) {
    // qkv -> cla_k, cla_v
    Memcpy2DAsync(cla_k_tensor.GetPtr<void>(), kv_pitch_, hidden_tensor_0.GetPtr<void>() + q_pitch_, qkv_pitch_,
                  kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
    Memcpy2DAsync(cla_v_tensor.GetPtr<void>(), kv_pitch_, hidden_tensor_0.GetPtr<void>() + q_pitch_ + kv_pitch_,
                  qkv_pitch_, kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
  } else {
    // q, cla_k, cla_v -> qkv
    Memcpy2DAsync(hidden_tensor_1.GetPtr<void>(), qkv_pitch_, hidden_tensor_0.GetPtr<void>(), q_pitch_, q_pitch_,
                  total_tokens, MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
    Memcpy2DAsync(hidden_tensor_1.GetPtr<void>() + q_pitch_, qkv_pitch_, cla_k_tensor.GetPtr<void>(), kv_pitch_,
                  kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
    Memcpy2DAsync(hidden_tensor_1.GetPtr<void>() + q_pitch_ + kv_pitch_, qkv_pitch_, cla_v_tensor.GetPtr<void>(),
                  kv_pitch_, kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }
  return Status();
}

template <typename T>
Status HunyuanLargeModel<T>::CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                             const std::vector<Tensor>& attention_input,
                                             const bool is_multi_token_forward) {
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::vector<Tensor> empty_tensors;
  set_torch_stream_layer_->Forward(empty_tensors, empty_tensors);
#endif
  if (model_config_.cla_share_factor != 0 && (layer_idx % model_config_.cla_share_factor == 0)) {
    // Attn proj MatMul
    Tensor attn_proj_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.query_key_value.weight", layer_idx));
    STATUS_CHECK_RETURN(attn_qkv_proj_layer_->Forward({attention_input[0], attn_proj_weight}, hidden_buffer_1_));
  } else {  // For cla
    Tensor attn_proj_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.q_proj.weight", layer_idx));
    STATUS_CHECK_RETURN(attn_qkv_proj_layer_->Forward({attention_input[0], attn_proj_weight}, hidden_buffer_1_));
  }
  std::swap(hidden_buffer_1_, hidden_buffer_0_);
  // For cla
  QKVClaBufferCopy(layer_idx);

  // For q k rmsnorm
  if (model_config_.use_qk_norm) {
    query_layernorm_weight_ =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.query_layernorm.weight", layer_idx));
    key_layernorm_weight_ =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.key_layernorm.weight", layer_idx));
  }
  // MMHA Flash/Paged Attention
  if (!model_input_->is_cudagraph_capture_request && layer_idx == 0) {
    // only need sync in the first layer
    StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->kvcache_offset_event);
    StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->rotary_embedding_event);
  }
  if (model_input_->multi_token_request_num) {
    CommonModel<T>::FlashAttentionForward(layer_idx);
    if (model_input_->single_token_request_num) {
      std::swap(hidden_buffer_1_, hidden_buffer_0_);
    }
  }
  if (model_input_->single_token_request_num) {
    CommonModel<T>::PagedAttentionForward(layer_idx);
  }

  CommonModel<T>::CommonAttnOut(layer_idx, base_weight);
  CommonModel<T>::CommonAllReduce(is_multi_token_forward);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_->Clear();
#endif
  return Status();
}

template <typename T>
Status HunyuanLargeModel<T>::CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                       const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward) {
#ifdef ENABLE_CUDA
  // Expert gating MatMul
  Tensor expert_gating_weight = base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.weight", layer_idx));
  STATUS_CHECK_RETURN(expert_gating_layer_->Forward({mlp_input[0], expert_gating_weight}, gated_buffer_));

  // MOE layer
  Tensor expert_up_gate_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", layer_idx));
  Tensor expert_down_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.down_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(
      moe_layer_->Forward({mlp_input[0], gated_buffer_[0], expert_up_gate_weight, expert_down_weight}, moe_buffer_));

  CommonMoeModel<T>::CommonShareMlp(layer_idx, base_weight, mlp_input);

  // Add moe output and share_expert output
  if (model_communicator_) {
    STATUS_CHECK_RETURN(add_layer_->Forward({reduce_buffer_[0], moe_buffer_[0]}, reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_0_[0], moe_buffer_[0]}, hidden_buffer_0_));
  }

  CommonModel<T>::CommonAllReduce(is_multi_token_forward);
#endif
  return Status();
}

template class HunyuanLargeModel<float>;
template class HunyuanLargeModel<float16>;
#ifdef ENABLE_BFLOAT16
template class HunyuanLargeModel<bfloat16>;
#endif
}  // namespace ksana_llm