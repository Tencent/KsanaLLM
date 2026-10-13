/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_runtime.h"

#include <algorithm>
#include <memory>

#include "configure/environment.h"
#include "fmt/core.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/eagle3/eagle3_decoder_layer.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "models/eagle3/eagle3_draft_weight.h"
#include "models/llama/llama_model_config.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/string_utils.h"

namespace ksana_llm {

Status Eagle3DraftRuntime::Init(LayerCreationContext& target_creation_context,
                                ModelCreationConfig& target_creation_config, const Tensor& compress_cos_sin_cache,
                                Eagle3DraftHead& draft_head) {
  (void)target_creation_config;
  const BaseModelConfig* target_model_config = target_creation_context.base_cfg;
  KLLM_CHECK_WITH_INFO(target_model_config != nullptr && target_model_config->eagle3 != nullptr,
                       "EAGLE3 draft runtime requires a live target config with eagle3 bound.");
  eagle3_config_ = *target_model_config->eagle3;
  draft_cfg_ = std::make_unique<LlamaModelConfig>();
  FillEagle3DraftModelConfig(*target_model_config, *draft_cfg_);
  const RoPEScalingFactor& draft_rope = draft_cfg_->rope_scaling_factor_config;
  const size_t draft_positions = static_cast<size_t>(draft_rope.original_max_position_embeddings * draft_rope.factor);
  TensorBuffer* cos_sin_cache_buffer = target_creation_context.buffer_mgr_->CreateBufferTensor(
      "eagle3_cos_sin_cache_tensor_", {static_cast<size_t>(draft_cfg_->rotary_embedding), draft_positions},
      target_creation_context.runtime_config.inter_data_type);
  cos_sin_cache_ = cos_sin_cache_buffer->GetTensors()[0];
  LayerCreationContext creation_context;
  PipelineConfig draft_pipeline_config = target_creation_context.pipeline_config;
  draft_pipeline_config.lower_layer_idx = kEagle3DraftLocalLayerIdx;
  draft_pipeline_config.upper_layer_idx = kEagle3DraftLocalLayerIdx;
  draft_pipeline_config.lower_nextn_layer_idx = -1;
  draft_pipeline_config.upper_nextn_layer_idx = -1;
  creation_context.Init(std::make_shared<Eagle3DraftWeight>(target_creation_context.base_weight),
                        target_creation_context.context, target_creation_context.rank, draft_pipeline_config,
                        *draft_cfg_, target_creation_context.runtime_config, target_creation_context.buffer_mgr_);
  ModelCreationConfig creation_config;
  creation_config.Init(*draft_cfg_, target_creation_context.runtime_config, cos_sin_cache_, compress_cos_sin_cache,
                       PositionEncoding::ROPE, false, 1, nullptr, nullptr);
  creation_config.attn_config.use_draft_kv_pool = true;
  layer_ = CreateEagle3DecoderLayer(eagle3_config_, kEagle3DraftLocalLayerIdx, creation_context, creation_config);

  if (target_creation_context.context->global->IsSamplingNode()) {
    draft_head.norm = std::make_unique<Layernorm>("eagle3.norm.weight", draft_cfg_->layernorm_eps, creation_context);
    draft_head.lm_head = std::make_shared<Linear>("eagle3.lm_head.weight", creation_context,
                                                  creation_config.attn_config.layer_info.quant_backend);
  }

  gather_layer_ = std::make_unique<AssembleTokensHiddenLayer>();
  gather_layer_->Init({}, target_creation_context.runtime_config, target_creation_context.context,
                      target_creation_context.rank);

  BatchSchedulerConfig batch_scheduler_config;
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);
  // Match ForwardingBuffers' decode-only token budget so the Draft storage does not retain prefill capacity.
  const size_t max_token_num =
      SelectEffectiveStepTokenNum(target_creation_context.runtime_config, batch_scheduler_config);
  const size_t hidden_size = draft_cfg_->hidden_units;
  const size_t aux_width = eagle3_config_.aux_layer_inputs.size() * hidden_size;
  const DataType hidden_dtype = target_model_config->weight_data_type;
  TensorBuffer* aux_buffer = target_creation_context.buffer_mgr_->CreateBufferTensor(
      "eagle3_aux_storage", {max_token_num, aux_width}, hidden_dtype);
  // Gathered must still hold the 2H attention concat after the aux input is consumed.
  TensorBuffer* gathered_buffer = target_creation_context.buffer_mgr_->CreateBufferTensor(
      "eagle3_gathered_storage", {max_token_num, std::max(aux_width, 2 * hidden_size)}, hidden_dtype);
  {
    // Release TensorBuffer's usage flag after retaining shared Tensor handles for the runtime-owned views.
    TensorBufferScope aux_scope(aux_buffer, "Eagle3DraftRuntime::Init aux");
    TensorBufferScope gathered_scope(gathered_buffer, "Eagle3DraftRuntime::Init gathered");
    aux_storage_ = aux_scope.GetTensors()[0];
    gathered_storage_ = gathered_scope.GetTensors()[0];
  }

  KLLM_LOG_INFO << fmt::format("[EAGLE3] draft layer {} captures [{}].", eagle3_config_.draft_layer_idx,
                               Vector2Str(eagle3_config_.aux_layer_inputs));
  return Status();
}

int Eagle3DraftRuntime::GetAuxSlot(int target_layer_idx) const {
  for (size_t slot = 0; slot < eagle3_config_.aux_layer_inputs.size(); ++slot) {
    if (static_cast<int>(eagle3_config_.aux_layer_inputs[slot]) == target_layer_idx) {
      return static_cast<int>(slot);
    }
  }
  return -1;
}

Status Eagle3DraftRuntime::CaptureAuxHidden(int slot, const std::vector<Tensor>& residual_buffer,
                                            ForwardingContext& forwarding_context) {
  const size_t token_num = residual_buffer[0].shape[0];
  const size_t hidden_size = residual_buffer[0].shape[1];
  const size_t row_bytes = hidden_size * GetTypeSize(residual_buffer[0].dtype);
  const size_t aux_row_bytes = eagle3_config_.aux_layer_inputs.size() * row_bytes;
  Tensor aux_hidden = aux_storage_.GetView({token_num, eagle3_config_.aux_layer_inputs.size() * hidden_size});
  Memcpy2DAsync(aux_hidden.GetPtr<void>() + static_cast<size_t>(slot) * row_bytes, aux_row_bytes,
                residual_buffer[0].GetPtr<void>(), row_bytes, row_bytes, token_num, MEMCPY_DEVICE_TO_DEVICE,
                forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  aux_hidden_token_num_ = token_num;
  return Status();
}

Status Eagle3DraftRuntime::Forward(std::vector<Tensor>& residual_buffer, Tensor& nextn_hidden_idx,
                                   bool is_multi_token_forward, ForwardingContext& forwarding_context) {
  const size_t hidden_size = eagle3_config_.hidden_size;
  const size_t aux_width = eagle3_config_.aux_layer_inputs.size() * hidden_size;
  const size_t token_num = nextn_hidden_idx.shape[0];
  const bool consumes_aux_hidden = has_unconsumed_aux_hidden_;
  Tensor gather_source = consumes_aux_hidden ? aux_storage_.GetView({aux_hidden_token_num_, aux_width})
                                             : aux_storage_.GetView({chain_hidden_token_num_, hidden_size});
  Tensor gathered_hidden = gathered_storage_.GetView({token_num, aux_width});
  STATUS_CHECK_RETURN(gather_layer_->Forward(&gather_source, &nextn_hidden_idx, &gathered_hidden));

  // Gather is queued before these aliases overwrite their source allocations on the same primary stream.
  Tensor normed_embed_buffer = aux_storage_.GetView({token_num, hidden_size});
  Tensor attention_input_buffer = gathered_storage_.GetView({token_num, 2 * hidden_size});
  STATUS_CHECK_RETURN(layer_->Forward(residual_buffer, gathered_hidden, normed_embed_buffer, attention_input_buffer,
                                      consumes_aux_hidden, is_multi_token_forward, forwarding_context));
  has_unconsumed_aux_hidden_ = false;

  chain_hidden_token_num_ = residual_buffer[0].shape[0];
  // Contiguous [T, H] prefix, not the first H of every 3H aux row — that stride would be wrong.
  Tensor next_chain_hidden = aux_storage_.GetView({chain_hidden_token_num_, hidden_size});
  // The normed embedding is dead after concat, so its contiguous aux-storage prefix becomes the next-step chain.
  MemcpyAsync(next_chain_hidden.GetPtr<void>(), residual_buffer[0].GetPtr<void>(), residual_buffer[0].GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  return Status();
}

}  // namespace ksana_llm
