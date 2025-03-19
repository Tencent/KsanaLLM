/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/hunyuan_large/new_hunyuan_large_model.h"

namespace ksana_llm {

template <typename T>
HunyuanDecoderLayer<T>::HunyuanDecoderLayer(int layer_idx, std::vector<Tensor>& moe_buffer, int cla_share_factor,
                                            std::vector<Tensor>& cla_k_buffer, std::vector<Tensor>& cla_v_buffer,
                                            LayerCreationContext<T>& creation_context,
                                            ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx),
      moe_buffer_(moe_buffer),
      cla_share_factor_(cla_share_factor),
      cla_k_buffer_(cla_k_buffer),
      cla_v_buffer_(cla_v_buffer) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  // Common blocks
  adds_ = std::make_shared<Add<T>>(creation_context);
  input_layernorms_ = std::make_shared<Layernorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  post_attention_layernorms_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".post_attention_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);
  tp_comm_ = std::make_shared<TpCommunicator<T>>();

  // Attention related blocks
  if (cla_share_factor_ != 0 && (layer_idx % cla_share_factor_ == 0)) {
    attn_qkv_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.query_key_value.weight", creation_context);
  } else {
    // Cla only do q_proj for odd layers when cla_share_factor=2
    attn_qkv_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.q_proj.weight", creation_context);
  }

  bool is_neox = true;
  bool use_qk_norm = true;
  attentions_ =
      std::make_shared<CommonAttention<T>>(layer_idx, is_neox, use_qk_norm, creation_context, model_creation_config);
  std::vector<std::string> shared_expert_weight_names = {".mlp.shared_expert.gate_proj.weight",
                                                         ".mlp.shared_expert.up_proj.weight",
                                                         ".mlp.shared_expert.down_proj.weight"};
  shared_mlps_ =
      std::make_shared<CommonMLP<T>>(layer_idx, creation_context, model_creation_config, shared_expert_weight_names);

  // MoE related blocks
  expert_gates_ = std::make_shared<Linear<T>>(layer_prefix + ".mlp.gate.weight", creation_context);
  moes_ = std::make_shared<MoE<T>>(layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                   layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                                   MoeScaleNormMode::NO_NORM);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_ = std::make_shared<SetTorchStreamLayer<T>>();
  set_torch_stream_layer_->Init({}, creation_context.context, creation_context.rank);
#endif

  // Init variable for QKVClaBufferCopy
  if (cla_share_factor_) {
    auto& model_config = model_creation_config.attn_config.model_config;
    int size_per_head = model_config.size_per_head;
    int tensor_para_size = model_config.tensor_para_size;
    int num_kv_heads_per_tp = model_config.num_key_value_heads / tensor_para_size;
    int head_num_per_tp = model_creation_config.attn_config.head_num_per_tp;
    qkv_pitch_ = (head_num_per_tp + num_kv_heads_per_tp * 2) * size_per_head * sizeof(T);
    q_pitch_ = head_num_per_tp * size_per_head * sizeof(T);
    kv_pitch_ = num_kv_heads_per_tp * size_per_head * sizeof(T);
  }
}

template <typename T>
Status HunyuanDecoderLayer<T>::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                       ForwardingContext<T>& forwarding_context_) {
  // Pre attn layernorm
  // Pre layernorm uses layernorm input for residual connection.
  input_layernorms_->Forward(residual_buffer, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common attention
  STATUS_CHECK_RETURN(
      ForwardAttention(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_));

  STATUS_CHECK_RETURN(
      adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], residual_buffer[0], residual_buffer));

  // Pre mlp layernorm
  // Pre layernorm uses layernorm input for residual connection.
  post_attention_layernorms_->Forward(residual_buffer, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common mlp
  STATUS_CHECK_RETURN(
      ForwardMlp(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_));

  // Mlp residual add
  STATUS_CHECK_RETURN(
      adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], residual_buffer[0], residual_buffer));

  return Status();
}

template <typename T>
Status HunyuanDecoderLayer<T>::QKVClaBufferCopy(ForwardingContext<T>& forwarding_context_) {
  if (cla_share_factor_ == 0) {
    return Status();
  }
  size_t total_tokens = forwarding_context_.f_buffers_.hidden_buffer_0_[0].shape[0];
  Tensor& cla_k_tensor = cla_k_buffer_[0];
  Tensor& cla_v_tensor = cla_v_buffer_[0];
  Tensor& hidden_tensor_0 = forwarding_context_.f_buffers_.hidden_buffer_0_[0];
  Tensor& hidden_tensor_1 = forwarding_context_.f_buffers_.hidden_buffer_1_[0];
  if (layer_idx_ % cla_share_factor_ == 0) {
    // qkv -> cla_k, cla_v
    Memcpy2DAsync(cla_k_tensor.GetPtr<void>(), kv_pitch_, hidden_tensor_0.GetPtr<void>() + q_pitch_, qkv_pitch_,
                  kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    Memcpy2DAsync(cla_v_tensor.GetPtr<void>(), kv_pitch_, hidden_tensor_0.GetPtr<void>() + q_pitch_ + kv_pitch_,
                  qkv_pitch_, kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
  } else {
    // q, cla_k, cla_v -> qkv
    Memcpy2DAsync(hidden_tensor_1.GetPtr<void>(), qkv_pitch_, hidden_tensor_0.GetPtr<void>(), q_pitch_, q_pitch_,
                  total_tokens, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    Memcpy2DAsync(hidden_tensor_1.GetPtr<void>() + q_pitch_, qkv_pitch_, cla_k_tensor.GetPtr<void>(), kv_pitch_,
                  kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    Memcpy2DAsync(hidden_tensor_1.GetPtr<void>() + q_pitch_ + kv_pitch_, qkv_pitch_, cla_v_tensor.GetPtr<void>(),
                  kv_pitch_, kv_pitch_, total_tokens, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);
  }
  return Status();
}

template <typename T>
Status HunyuanDecoderLayer<T>::ForwardAttention(const std::vector<Tensor>& attention_input,
                                                const bool is_multi_token_forward,
                                                ForwardingContext<T>& forwarding_context_) {
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::vector<Tensor> empty_tensors;
  set_torch_stream_layer_->Forward(empty_tensors, empty_tensors);
#endif
  attn_qkv_projs_->Forward(attention_input, forwarding_context_.f_buffers_.hidden_buffer_1_);
  std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);
  // For cla
  QKVClaBufferCopy(forwarding_context_);

  attentions_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_);

  // AllReduce Sum
  tp_comm_->AllReduce(is_multi_token_forward, forwarding_context_);
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_->Clear();
#endif
  return Status();
}

template <typename T>
Status HunyuanDecoderLayer<T>::ForwardMlp(const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward,
                                          ForwardingContext<T>& forwarding_context_) {
  // Expert gating MatMul
  STATUS_CHECK_RETURN(expert_gates_->Forward(mlp_input, forwarding_context_.f_buffers_.gated_buffer_));

  // MOE layer
  moes_->Forward(mlp_input[0], forwarding_context_.f_buffers_.gated_buffer_[0], moe_buffer_);

  shared_mlps_->Forward(mlp_input, is_multi_token_forward, forwarding_context_);

  // Add moe output and share_expert output
  if (forwarding_context_.model_communicator_) {
    STATUS_CHECK_RETURN(adds_->Forward(forwarding_context_.f_buffers_.reduce_buffer_[0], moe_buffer_[0],
                                       forwarding_context_.f_buffers_.reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], moe_buffer_[0],
                                       forwarding_context_.f_buffers_.hidden_buffer_0_));
  }

  // AllReduce Sum
  tp_comm_->AllReduce(is_multi_token_forward, forwarding_context_);
  return Status();
}

/************************************************************************
 * NewHunyuanLargeModel
 ************************************************************************/

template <typename T>
NewHunyuanLargeModel<T>::NewHunyuanLargeModel(const ModelConfig& model_config, const int rank,
                                              std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> base_weight)
    : NewCommonModel<T>(model_config, rank, context), cla_share_factor_(model_config.cla_share_factor) {
  NewModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status NewHunyuanLargeModel<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                             ModelCreationConfig& model_creation_config) {
  auto& model_config = model_creation_config.attn_config.model_config;
  DataType weight_type = model_config.weight_data_type;

  // Create buffers
  GetBlockManager()->SetDeviceId(creation_context.rank);

  size_t max_token_num = model_config.max_scheduler_token_num;
  int size_per_head = model_config.size_per_head;
  int tensor_para_size = model_config.tensor_para_size;
  int num_kv_heads_per_tp = model_config.num_key_value_heads / tensor_para_size;
  int cla_buffer_size = max_token_num * num_kv_heads_per_tp * size_per_head;

  if (cla_share_factor_) {
    // Init buffer to pass kv to next layer
    STATUS_CHECK_FAILURE(
        NewCommonModel<T>::CreateBufferTensor(cla_k_buffer_[0], {static_cast<size_t>(cla_buffer_size)}, weight_type));
    STATUS_CHECK_FAILURE(
        NewCommonModel<T>::CreateBufferTensor(cla_v_buffer_[0], {static_cast<size_t>(cla_buffer_size)}, weight_type));
  }

  size_t moe_buffer_size = max_token_num * model_config.hidden_units;
  STATUS_CHECK_FAILURE(NewCommonModel<T>::CreateBufferTensor(moe_buffer_[0], {moe_buffer_size}, weight_type));

  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] =
        std::make_shared<HunyuanDecoderLayer<T>>(layer_idx, moe_buffer_, cla_share_factor_, cla_k_buffer_,
                                                 cla_v_buffer_, creation_context, model_creation_config);
  }
  return Status();
}

template <typename T>
Status NewHunyuanLargeModel<T>::LayerForward(ForwardingContext<T>& forwarding_context_) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBuffer(forwarding_context_);
  for (int layer_idx = forwarding_context_.pipeline_config_.lower_layer_idx;
       layer_idx <= forwarding_context_.pipeline_config_.upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context_));
  }
  SetHiddenUnitBuffer(residual_buffer, forwarding_context_);

  return Status();
}

template class NewHunyuanLargeModel<float>;
template class NewHunyuanLargeModel<float16>;
#ifdef ENABLE_BFLOAT16
template class NewHunyuanLargeModel<bfloat16>;
#endif
}  // namespace ksana_llm
