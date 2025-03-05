/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/llama/new_llama_model.h"

#include <memory>
#include <vector>

#include "fmt/core.h"
#include "ksana_llm/data_hub/data_hub.h"
#include "ksana_llm/runtime/infer_stage.h"
#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/request.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/string_utils.h"

namespace ksana_llm {

template <typename T>
LlamaDecoderLayer<T>::LlamaDecoderLayer(int layer_idx, LayerCreationContext<T>& creation_context,
                                        ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  input_layernorms_ = std::make_shared<Layernorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  post_attention_layernorms_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".post_attention_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);

  adds_ = std::make_shared<Add<T>>(creation_context);

  bool qkv_add_bais = false;
  bool is_neox = true;
  attentions_ =
      std::make_shared<CommonAttention<T>>(layer_idx, qkv_add_bais, is_neox, creation_context, model_creation_config);
  mlps_ = std::make_shared<CommonMLP<T>>(layer_idx, creation_context, model_creation_config);
}

template <typename T>
Status LlamaDecoderLayer<T>::CommonAllReduce(const bool is_multi_token_forward,
                                             ForwardingContext<T>& forwarding_context_) {
  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!forwarding_context_.context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(forwarding_context_.model_output_->compute_ready_event,
                forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    StreamWaitEvent(forwarding_context_.context_->GetCommStreams()[forwarding_context_.rank_],
                    forwarding_context_.model_output_->compute_ready_event);
  }

  // Attn AllReduceSum
  if (forwarding_context_.model_communicator_) {
    forwarding_context_.model_communicator_->ReduceSum(forwarding_context_.f_buffers_.reduce_buffer_,
                                                       forwarding_context_.f_buffers_.hidden_buffer_0_,
                                                       is_multi_token_forward, true);
  }
  return Status();
}

template <typename T>
Status LlamaDecoderLayer<T>::Forward(const bool is_multi_token_forward, ForwardingContext<T>& forwarding_context_) {
  // Copy to forwarding_context_.f_buffers_.residual_buffer_ if first layer and not chief.
  if (!forwarding_context_.context_->IsChief() && layer_idx_ == forwarding_context_.pipeline_config_.lower_layer_idx) {
    bool is_prefill = forwarding_context_.model_input_->infer_stage == InferStage::STAGE_CONTEXT;
    CopyFromHiddenUnitBuffer(forwarding_context_.f_buffers_.residual_buffer_[0], GetCurrentHiddenUnitBuffer(),
                             forwarding_context_.rank_, is_prefill);
  }

  // Pre attn layernorm
  // Pre layernorm uses layernorm input for residual connection.
  input_layernorms_->Forward(forwarding_context_.f_buffers_.residual_buffer_,
                             forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common attention
  STATUS_CHECK_RETURN(attentions_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward,
                                           forwarding_context_));

  // AllReduce Sum
  CommonAllReduce(is_multi_token_forward, forwarding_context_);  // yy: move out

  // If this is cudagraph request, then graph is replayed, no need to do following steps
  if (forwarding_context_.is_cudagraph_enabled && !is_multi_token_forward &&
      forwarding_context_.model_input_->is_cudagraph_batchsize_matched &&
      !forwarding_context_.model_input_->is_cudagraph_capture_request) {
    return Status();
  }

  // Attn residual add
  // Cudagraph capture request requires fixed address I/O tensor
  if (!forwarding_context_.model_communicator_ && forwarding_context_.is_cudagraph_enabled &&
      forwarding_context_.model_input_->is_cudagraph_batchsize_matched) {
    STATUS_CHECK_RETURN(adds_->Forward(forwarding_context_.f_buffers_.cuda_graph_output_[0],
                                       forwarding_context_.f_buffers_.residual_buffer_[0],
                                       forwarding_context_.f_buffers_.residual_buffer_));
  } else {
    STATUS_CHECK_RETURN(adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0],
                                       forwarding_context_.f_buffers_.residual_buffer_[0],
                                       forwarding_context_.f_buffers_.residual_buffer_));
  }

  // Pre mlp layernorm
  // Pre layernorm uses layernorm input for residual connection.
  post_attention_layernorms_->Forward(forwarding_context_.f_buffers_.residual_buffer_,
                                      forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common mlp
  STATUS_CHECK_RETURN(
      mlps_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_));
  // AllReduce Sum
  CommonAllReduce(is_multi_token_forward, forwarding_context_);  // yy: move out

  // Mlp residual add
  STATUS_CHECK_RETURN(adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0],
                                     forwarding_context_.f_buffers_.residual_buffer_[0],
                                     forwarding_context_.f_buffers_.residual_buffer_));

  // Copy to hidden_unit_buffer if last layer and not standalone.
  if (!forwarding_context_.context_->IsStandalone() &&
      layer_idx_ == forwarding_context_.pipeline_config_.upper_layer_idx) {
    // Must sync before memcpy.
    bool is_prefill = forwarding_context_.model_input_->infer_stage == InferStage::STAGE_CONTEXT;
    StreamSynchronize(forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    CopyToHiddenUnitBuffer(GetCurrentHiddenUnitBuffer(), forwarding_context_.f_buffers_.residual_buffer_[0],
                           forwarding_context_.rank_, is_prefill);
  }

#ifdef ENABLE_CUDA
  if (forwarding_context_.is_cudagraph_enabled && forwarding_context_.cudagraph_runner->is_capturing_graph) {
    cudaGraphExec_t graph_exec = forwarding_context_.cudagraph_runner->EndCapture(
        forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_].Get(), forwarding_context_.rank_);
    std::string cudagraph_batch_size =
        fmt::format("{}_{}", forwarding_context_.model_input_->input_ids.shape[0], layer_idx_);
    KLLM_LOG_DEBUG << "rank: " << forwarding_context_.rank_ << "cudagraph end to capture batch size "
                   << cudagraph_batch_size;
    forwarding_context_.cudagraph_runner->SetGraphInstance(cudagraph_batch_size, graph_exec);
    forwarding_context_.cudagraph_runner->is_capturing_graph = false;
  }
#endif

  return Status();
}

template class LlamaDecoderLayer<float>;
template class LlamaDecoderLayer<float16>;
#ifdef ENABLE_BFLOAT16
template class LlamaDecoderLayer<bfloat16>;
#endif

/**********************************************************
 * NewLlamaModel
 ***********************************************************/
template <typename T>
NewLlamaModel<T>::NewLlamaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                std::shared_ptr<BaseWeight> base_weight)
    : NewCommonModel<T>(model_config, rank, context) {
  NewModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = NewLayerNormPosition::PRE_NORM;
  NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status NewLlamaModel<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                      ModelCreationConfig& model_creation_config) {
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] =
        std::make_shared<LlamaDecoderLayer<T>>(layer_idx, creation_context, model_creation_config);
  }
  return Status();
}

template <typename T>
Status NewLlamaModel<T>::LayerForward(ForwardingContext<T>& forwarding_context_) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;
  for (int layer_idx = forwarding_context_.pipeline_config_.lower_layer_idx;
       layer_idx <= forwarding_context_.pipeline_config_.upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(decoder_layers_[layer_idx]->Forward(is_multi_token_forward, forwarding_context_));
  }
  return Status();
}

template class NewLlamaModel<float>;
template class NewLlamaModel<float16>;
#ifdef ENABLE_BFLOAT16
template class NewLlamaModel<bfloat16>;
#endif

}  // namespace ksana_llm
