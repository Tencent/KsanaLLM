/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/internlm2/internlm2_model.h"

namespace ksana_llm {

template <typename T>
Internlm2Model<T>::Internlm2Model(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                        std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, rank, context) {

  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.qkv_add_bias = false;
  InitRunConfig(model_run_config, base_weight);
}

template <typename T>
void Internlm2Model<T>::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);
#ifdef ENABLE_CUDA
  if (model_config_.type == "internlmxcomposer2") {
    DataType weight_type = model_config_.weight_data_type;
    DataType input_type = weight_type;
    DataType output_type = weight_type;
    size_t vocab_size_pad =
        DivRoundUp(model_config_.vocab_size, model_config_.tensor_para_size) * model_config_.tensor_para_size;

    int head_num = model_config_.head_num;
    int size_per_head = model_config_.size_per_head;
    int hidden_units = size_per_head * head_num;
    int tensor_para_size = model_config_.tensor_para_size;
    int head_num_per_tp = head_num / tensor_para_size;
    int num_kv_heads_per_tp = model_config_.num_key_value_heads / tensor_para_size;

    size_t max_token_num = model_config_.max_scheduler_token_num;
    size_t max_batch_size = model_config_.max_batch_size;

    int inter_size_per_tp = model_config_.inter_size / tensor_para_size;
    int max_dim = std::max(std::max(
        (head_num_per_tp + 2 * num_kv_heads_per_tp) * size_per_head, hidden_units), inter_size_per_tp);
    size_t hidden_buffer_size = std::max(max_batch_size * vocab_size_pad, max_token_num * max_dim);

    STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(plora_a_buffer_[0], {hidden_buffer_size}, weight_type));
    STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(plora_b_buffer_[0], {hidden_buffer_size}, weight_type));

    mlp_up_lora_a_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight,
                                                                       "model.layers.0.mlp.up_proj.Plora_A.weight",
                                                                       weight_type, input_type, output_type, {});
    mlp_up_lora_b_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight,
                                                                       "model.layers.0.mlp.up_proj.Plora_B.weight",
                                                                       weight_type, input_type, output_type, {});
    mlp_down_lora_a_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight,
                                                                         "model.layers.0.mlp.down_proj.Plora_A.weight",
                                                                          weight_type, input_type, output_type, {});
    mlp_down_lora_b_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight,
                                                                         "model.layers.0.mlp.down_proj.Plora_B.weight",
                                                                          weight_type, input_type, output_type, {});
    mlp_gate_lora_a_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight,
                                                                         "model.layers.0.mlp.gate_proj.Plora_A.weight",
                                                                         weight_type, input_type, output_type, {});
    mlp_gate_lora_b_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight,
                                                                         "model.layers.0.mlp.gate_proj.Plora_B.weight",
                                                                          weight_type, input_type, output_type, {});
    attn_qkv_lora_a_proj_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, "model.layers.0.self_attn.qkv_proj.Plora_A.weight",
                                               weight_type, input_type, output_type, {});
    attn_qkv_lora_b_proj_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, "model.layers.0.self_attn.qkv_rproj.Plora_B.weight",
                                                                weight_type, input_type, output_type, {});
    attn_o_lora_a_proj_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, "model.layers.0.self_attn.o_proj.Plora_A.weight",
                                               weight_type, input_type, output_type, {});
    attn_o_lora_b_proj_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, "model.layers.0.self_attn.o_proj.Plora_B.weight",
                                               weight_type, input_type, output_type, {});

    mlp_up_lora_a_proj_layer_->Init({}, context_, rank_);
    mlp_up_lora_b_proj_layer_->Init({}, context_, rank_);
    mlp_down_lora_a_proj_layer_->Init({}, context_, rank_);
    mlp_down_lora_b_proj_layer_->Init({}, context_, rank_);
    mlp_gate_lora_a_proj_layer_->Init({}, context_, rank_);
    mlp_gate_lora_b_proj_layer_->Init({}, context_, rank_);
    attn_qkv_lora_a_proj_layer_->Init({}, context_, rank_);
    attn_qkv_lora_b_proj_layer_->Init({}, context_, rank_);
    attn_o_lora_a_proj_layer_->Init({}, context_, rank_);
    attn_o_lora_b_proj_layer_->Init({}, context_, rank_);

    mask_mul_layer_ = std::make_shared<MulLayer<T>>();
    mask_mul_layer_->Init({}, context_, rank_);
  }
#endif
  CommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status Internlm2Model<T>::CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                     const std::vector<Tensor>& attention_input, const bool is_context_stage) {
#ifdef ENABLE_CUDA
  // Attn proj MatMul
  Tensor attn_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.query_key_value.weight", layer_idx));
  STATUS_CHECK_RETURN(attn_qkv_proj_layer_->Forward({attention_input[0], attn_proj_weight}, hidden_buffer_1_));
  if (model_run_config_.qkv_add_bias) {
    Tensor attn_proj_bias =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.query_key_value.bias", layer_idx));
    STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], attn_proj_bias}, hidden_buffer_1_));
  }

  if (model_input_->multi_token_request_num && model_input_->is_mask) {
    Tensor attn_proj_Plora_A_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.qkv_proj.Plora_A.weight", layer_idx));
    Tensor attn_proj_Plora_B_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.qkv_rproj.Plora_B.weight", layer_idx));

    STATUS_CHECK_RETURN(mask_mul_layer_->Forward(
        {attention_input[0], model_input_->im_mask}, plora_b_buffer_));
    STATUS_CHECK_RETURN(attn_qkv_lora_a_proj_layer_->Forward(
        {plora_b_buffer_[0], attn_proj_Plora_A_weight}, plora_a_buffer_));
    STATUS_CHECK_RETURN(attn_qkv_lora_b_proj_layer_->Forward(
        {plora_a_buffer_[0], attn_proj_Plora_B_weight}, plora_b_buffer_));
    STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], plora_b_buffer_[0]}, hidden_buffer_1_));
  }

  std::swap(hidden_buffer_1_, hidden_buffer_0_);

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

  // Attn o_proj MatMul
  Tensor attn_o_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx));
  if (model_communicator_) {
    // Put output to `reduce_buffer_` to ensure that the input for custom reduce sum is always in `reduce_buffer_`.
    STATUS_CHECK_RETURN(attn_o_proj_layer_->Forward({hidden_buffer_0_[0], attn_o_proj_weight}, reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(attn_o_proj_layer_->Forward({hidden_buffer_0_[0], attn_o_proj_weight}, hidden_buffer_1_));
    // Plora
    if (model_input_->multi_token_request_num && model_input_->is_mask) {
      Tensor attn_o_proj_Plora_A_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.Plora_A.weight", layer_idx));
      Tensor attn_o_proj_Plora_B_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.Plora_B.weight", layer_idx));
      STATUS_CHECK_RETURN(mask_mul_layer_->Forward({hidden_buffer_0_[0], model_input_->im_mask}, plora_b_buffer_));
      STATUS_CHECK_RETURN(attn_o_lora_a_proj_layer_->Forward(
          {plora_b_buffer_[0], attn_o_proj_Plora_A_weight}, plora_a_buffer_));
      STATUS_CHECK_RETURN(attn_o_lora_b_proj_layer_->Forward(
          {plora_a_buffer_[0], attn_o_proj_Plora_B_weight}, plora_b_buffer_));
      STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], plora_b_buffer_[0]}, hidden_buffer_1_));
    }
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], model_output_->compute_ready_event);
  }

  // Attn AllReduceSum
  if (model_communicator_) {
    model_communicator_->ReduceSum(reduce_buffer_, hidden_buffer_0_, is_context_stage, true);
  }
#endif
  return Status();
}

template <typename T>
Status Internlm2Model<T>::CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                               const std::vector<Tensor>& mlp_input, const bool is_context_stage) {
#ifdef ENABLE_CUDA
  // Mlp gate_proj MatMul
  Tensor gate_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(mlp_gate_proj_layer_->Forward({mlp_input[0], gate_proj_weight}, hidden_buffer_1_));
  // Mlp up_proj MatMul 由于 gate_proj 与 up_proj 为并行关系,因此此处使用额外空间存储 matmul 结果
  Tensor up_proj_weight = base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.up_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(mlp_up_proj_layer_->Forward({mlp_input[0], up_proj_weight}, gated_buffer_));

  // Plora
  if (model_input_->multi_token_request_num && model_input_->is_mask) {
    Tensor gate_proj_Plora_A_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate_proj.Plora_A.weight", layer_idx));
    Tensor gate_proj_Plora_B_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate_proj.Plora_B.weight", layer_idx));
    STATUS_CHECK_RETURN(mask_mul_layer_->Forward({mlp_input[0], model_input_->im_mask}, plora_b_buffer_));
    STATUS_CHECK_RETURN(mlp_gate_lora_a_proj_layer_->Forward(
        {plora_b_buffer_[0], gate_proj_Plora_A_weight}, plora_a_buffer_));
    STATUS_CHECK_RETURN(mlp_gate_lora_b_proj_layer_->Forward(
        {plora_a_buffer_[0], gate_proj_Plora_B_weight}, plora_b_buffer_));
    STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], plora_b_buffer_[0]}, hidden_buffer_1_));

    Tensor up_proj_Plora_A_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.up_proj.Plora_A.weight", layer_idx));
    Tensor up_proj_Plora_B_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.up_proj.Plora_B.weight", layer_idx));
    STATUS_CHECK_RETURN(mask_mul_layer_->Forward({mlp_input[0], model_input_->im_mask}, plora_b_buffer_));
    STATUS_CHECK_RETURN(mlp_up_lora_a_proj_layer_->Forward(
        {plora_b_buffer_[0], up_proj_Plora_A_weight}, plora_a_buffer_));
    STATUS_CHECK_RETURN(mlp_up_lora_b_proj_layer_->Forward(
        {plora_a_buffer_[0], up_proj_Plora_B_weight}, plora_b_buffer_));
    STATUS_CHECK_RETURN(add_layer_->Forward({gated_buffer_[0], plora_b_buffer_[0]}, gated_buffer_));
  }
  std::swap(hidden_buffer_1_, hidden_buffer_0_);

  // Activation is an in-place operation, just put the output in `hidden_buffer_0_`, the same as the input.
  STATUS_CHECK_RETURN(silu_mul_layer_->Forward({hidden_buffer_0_[0], gated_buffer_[0]}, hidden_buffer_0_));

  // Mlp down_proj MatMul
  Tensor down_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.down_proj.weight", layer_idx));
  if (model_communicator_) {
    // Put output to `reduce_buffer_` to ensure that the input for custom reduce sum is always in `reduce_buffer_`.
    STATUS_CHECK_RETURN(mlp_down_proj_layer_->Forward({hidden_buffer_0_[0], down_proj_weight}, reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(mlp_down_proj_layer_->Forward({hidden_buffer_0_[0], down_proj_weight}, hidden_buffer_1_));
    // Plora
    if (model_input_->multi_token_request_num && model_input_->is_mask) {
      Tensor down_proj_Plora_A_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.down_proj.Plora_A.weight", layer_idx));
      Tensor down_proj_Plora_B_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.down_proj.Plora_B.weight", layer_idx));
      STATUS_CHECK_RETURN(mask_mul_layer_->Forward({hidden_buffer_0_[0], model_input_->im_mask}, plora_b_buffer_));
      STATUS_CHECK_RETURN(mlp_down_lora_a_proj_layer_->Forward(
          {plora_b_buffer_[0], down_proj_Plora_A_weight}, plora_a_buffer_));
      STATUS_CHECK_RETURN(mlp_down_lora_b_proj_layer_->Forward(
          {plora_a_buffer_[0], down_proj_Plora_B_weight}, plora_b_buffer_));
      STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], plora_b_buffer_[0]}, hidden_buffer_1_));
    }
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], model_output_->compute_ready_event);
  }

  // Mlp AllReduceSum
  if (model_communicator_) {
    model_communicator_->ReduceSum(reduce_buffer_, hidden_buffer_0_, is_context_stage, true);
  }
#endif
  return Status();
}

template class Internlm2Model<float>;
template class Internlm2Model<float16>;
#ifdef ENABLE_BFLOAT16
template class Internlm2Model<bfloat16>;
#endif

}  // namespace ksana_llm
