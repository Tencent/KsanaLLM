/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/bge_reranker_minicpm/bge_reranker_minicpm_model.h"
#include "layers/add_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "layers/input_refit_layer.h"
#include "models/bge_reranker_minicpm/bge_reranker_minicpm_config.h"
#include "modules/basic/linear.h"

namespace ksana_llm {

// Implementation of BgeScaledDecoderLayer
BgeScaledDecoderLayer::BgeScaledDecoderLayer(int layer_idx, bool is_neox, bool add_qkv_bias, float scale_depth,
                                             LayerCreationContext& creation_context,
                                             ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx), scale_depth_(scale_depth) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  input_layernorms_ = std::make_shared<Layernorm>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  post_attention_layernorms_ =
      std::make_shared<Layernorm>(layer_prefix + ".post_attention_layernorm.weight",
                                  model_creation_config.layernorm_config.layernorm_eps, creation_context);

  // Create AddMul instances with scale_depth parameters using MUL_THEN_ADD operation
  // Original logic: output = (input * scale_depth) + residual
  // MUL_THEN_ADD: output = input1 * scale1 + input2 * scale2
  // input1=hidden, input2=residual, scale1=scale_depth, scale2=1.0
  attn_add_layer_ = std::make_shared<AddMul>(scale_depth, 1.0f, creation_context);
  mlp_add_layer_ = std::make_shared<AddMul>(scale_depth, 1.0f, creation_context);

  bool use_qk_norm = model_creation_config.attn_config.layer_info.base_cfg->use_qk_norm;
  mha_ = std::make_shared<MultiHeadAttention>(layer_idx, is_neox, add_qkv_bias, use_qk_norm, creation_context,
                                              model_creation_config);
  mlps_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  tp_comm_ = std::make_shared<TpCommunicator>();
}

Status BgeScaledDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                      ForwardingContext& forwarding_context) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  input_layernorms_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]);

  // MultiHeadAttention
  STATUS_CHECK_RETURN(
      mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  // AllReduce Sum
  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);

  // Attn residual add with scale_depth using MUL_THEN_ADD: hidden * scale_depth + residual * 1.0
  STATUS_CHECK_RETURN(attn_add_layer_->Forward(&hidden_buffer_tensors_0[0], &residual_buffer[0], &residual_buffer[0]));

  // Pre mlp layernorm
  post_attention_layernorms_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]);

  // Common mlp
  STATUS_CHECK_RETURN(
      mlps_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  // AllReduce Sum
  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);

  // Mlp residual add with scale_depth using MUL_THEN_ADD: hidden * scale_depth + residual * 1.0
  STATUS_CHECK_RETURN(mlp_add_layer_->Forward(&hidden_buffer_tensors_0[0], &residual_buffer[0], &residual_buffer[0]));

  return Status();
}

// Implementation of BgeRerankerMinicpm (ModelInterface layer)
Status BgeRerankerMinicpm::GetModelRunConfig(ModelRunConfig& model_run_config) {
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.use_emb_scale = true;
  const auto* bge_cfg =
      static_cast<const BgeRerankerMinicpmConfig*>(Singleton<Environment>::GetInstance()->GetBaseModelConfig().get());
  model_run_config.emb_scale = bge_cfg->emb_scale;
  model_run_config.scale_depth = bge_cfg->scale_depth / std::sqrt(bge_cfg->num_layer);
  return Status();
}

Status BgeRerankerMinicpm::CreateLayers(LayerCreationContext& creation_context,
                                        ModelCreationConfig& model_creation_config) {
  bool is_neox = true;
  bool add_qkv_bias = false;
  const auto* bge_cfg =
      static_cast<const BgeRerankerMinicpmConfig*>(Singleton<Environment>::GetInstance()->GetBaseModelConfig().get());
  float scale_depth = bge_cfg->scale_depth / std::sqrt(bge_cfg->num_layer);

  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] = std::make_shared<BgeScaledDecoderLayer>(layer_idx, is_neox, add_qkv_bias, scale_depth,
                                                                         creation_context, model_creation_config);
  }
  return Status();
}

Status BgeRerankerMinicpm::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  const int cutoff_layer = forwarding_context.GetModelInput()->cutoff_layer;

  int max_layer_to_execute = forwarding_context.GetPipelineConfig().upper_layer_idx;
  if (cutoff_layer != 0) {
    max_layer_to_execute =
        std::min(cutoff_layer - 1, static_cast<int>(forwarding_context.GetPipelineConfig().upper_layer_idx));
  }

  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx; layer_idx <= max_layer_to_execute;
       ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
  }

  return Status();
}

// Implementation of BgeRerankerMinicpmModel (CommonModel layer)
BgeRerankerMinicpmModel::BgeRerankerMinicpmModel(const RuntimeConfig& runtime_config, const int rank,
                                                 std::shared_ptr<Context> context,
                                                 std::shared_ptr<BaseWeight> base_weight,
                                                 std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  bge_reranker_minicpm_.GetModelRunConfig(model_run_config);
  InitRunConfig(model_run_config, base_weight, block_cache_layout);
  KLLM_LOG_DEBUG << "BgeRerankerMinicpmModel constructor called";
}

void BgeRerankerMinicpmModel::InitRunConfig(const ModelRunConfig& model_run_config,
                                            std::shared_ptr<BaseWeight> base_weight,
                                            std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);

  KLLM_LOG_DEBUG << "BgeRerankerMinicpmModel InitRunConfig called";
#ifdef ENABLE_CUDA
  if (!context_->global->IsDistributedWorker() && rank_ == 0) {
    DataType weight_type = Singleton<Environment>::GetInstance()->GetBaseModelConfig()->weight_data_type;
    DataType input_type = weight_type;
    DataType output_type = weight_type;

    lm_head_proj_layer_ = this->layer_creation_context_.matmul_layer_factory->AutoCreateLayer(
        base_weight, "lm_head.0.linear_head.weight", weight_type, input_type, output_type, DEFAULT_LINEAR_BACKEND, {});
    gather_first_dim_layer_ = std::make_unique<GatherFirstDimLayer>();
    gather_first_dim_layer_->Init({}, runtime_config_, context_, rank_);
  }
#endif
}

Status BgeRerankerMinicpmModel::CreateLayers(LayerCreationContext& creation_context,
                                             ModelCreationConfig& model_creation_config) {
  return bge_reranker_minicpm_.CreateLayers(creation_context, model_creation_config);
}

Status BgeRerankerMinicpmModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  STATUS_CHECK_RETURN(bge_reranker_minicpm_.Forward(residual_buffer, forwarding_context));
  return Status();
}

bool BgeRerankerMinicpmModel::BgeRerankerUpdateResponse(std::vector<ForwardRequest>& forward_reqs, Tensor& output,
                                                        const std::string& stage) {
  bool ret = true;
  size_t req_offset = 0;
  for (ForwardRequest& req : forward_reqs) {
    // Validate request_target, stage existence, and token_reduce_mode in one check
    if (!req.request_target) {
      ret = false;
      continue;
    }
    const auto it = req.request_target->find(stage);
    if (it == req.request_target->end() || it->second.token_reduce_mode != TokenReduceMode::GATHER_ALL) {
      ret = false;
      continue;
    }
    // Determine whether to exit early
    ret &= req.request_target->size() == req.response->size();
    if (rank_ != 0) continue;

    if (stage == "lm_head") {
      const size_t output_token_num = req.forwarding_tokens->size();
      const size_t chunk_size = GetTypeSize(output.dtype) * output.shape[1];
      // Update the response tensor with the sliced data.
      PythonTensor& ret_tensor = (*req.response)[stage];
      ret_tensor.shape = {output_token_num, output.shape[1]};
      ret_tensor.dtype = GetTypeString(output.dtype);
      ret_tensor.data.resize(output_token_num * chunk_size);
      MemcpyAsync(ret_tensor.data.data(), output.GetPtr<uint8_t>() + req_offset * chunk_size,
                  output_token_num * chunk_size, MEMCPY_DEVICE_TO_HOST, context_->device->GetPrimaryComputeStream());
      req_offset += output_token_num;
      continue;
    }
    return false;
  }
  return ret;
}

Status BgeRerankerMinicpmModel::LmHead(ForwardingContext& forwarding_context,
                                       std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                       std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  if (rank_ != 0) return Status();

  const auto* bge_cfg =
      static_cast<const BgeRerankerMinicpmConfig*>(Singleton<Environment>::GetInstance()->GetBaseModelConfig().get());
  const int cutoff_layer = forwarding_context.GetModelInput()->cutoff_layer;
  if (cutoff_layer == 0 || cutoff_layer < bge_cfg->start_layer) return Status();

  std::vector<Tensor>& cutoff_hidden_states = this->GetHiddenUnitBufferTensors(forwarding_context);

  this->lm_head_prenorm_->Forward(cutoff_hidden_states[0], cutoff_hidden_states[0]);

  const int layer_idx = cutoff_layer - bge_cfg->start_layer;
  Tensor lm_head_weight = base_weight->GetModelWeights(fmt::format("lm_head.{}.linear_head.weight", layer_idx));
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  STATUS_CHECK_RETURN(
      lm_head_proj_layer_->Forward(&cutoff_hidden_states[0], &lm_head_weight, &hidden_buffer_tensors_0[0]));

  // Restore the batch shared prefix before updating response
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  if (forwarding_context.GetModelInput()->IsBatchSharedActive()) {
    STATUS_CHECK_RETURN(gather_first_dim_layer_->Forward(
        &hidden_buffer_tensors_0[0], &forwarding_context.GetModelInput()->full_idx_from_shared_tensor,
        &hidden_buffer_tensors_1[0]));
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  if (is_multi_token_forward) {
    BgeRerankerUpdateResponse(forward_reqs, hidden_buffer_tensors_0[0], "lm_head");
  }

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  this->input_refit_layer_->Clear();

  return Status();
}

}  // namespace ksana_llm
