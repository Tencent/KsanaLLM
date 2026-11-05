/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_runtime.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>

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

namespace {

// MHA/MLP modules use model.layers.<local index> names. Resolve those names in the
// draft namespace while retaining local layer 0 for the independent KV pool.
class Eagle3DraftWeightView : public BaseWeight {
 public:
  explicit Eagle3DraftWeightView(std::shared_ptr<BaseWeight> target_weight)
      : target_weight_(std::move(target_weight)) {}

  Tensor GetModelWeights(const std::string& weight_name) override {
    return target_weight_->GetModelWeights(weight_name.rfind("model.layers.", 0) == 0 ? "eagle3." + weight_name
                                                                                      : weight_name);
  }

 private:
  std::shared_ptr<BaseWeight> target_weight_;
};

}  // namespace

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
  // Aux capture for id k runs at the end of layer k - 1, so that layer must execute on this pipeline rank;
  // otherwise aux_storage_ columns stay unwritten while the draft FC still reads the full 3H width.
  const int lower_layer_idx = target_creation_context.pipeline_config.lower_layer_idx;
  const int upper_layer_idx = target_creation_context.pipeline_config.upper_layer_idx;
  for (const uint32_t aux_id : eagle3_config_.aux_layer_inputs) {
    KLLM_CHECK_WITH_INFO(
        static_cast<int>(aux_id) > lower_layer_idx && static_cast<int>(aux_id) <= upper_layer_idx + 1,
        fmt::format("EAGLE3 aux layer {} is captured after layer {}, which is outside this rank's pipeline layers "
                    "[{}, {}].",
                    aux_id, static_cast<int>(aux_id) - 1, lower_layer_idx, upper_layer_idx));
  }
  const RoPEScalingFactor& draft_rope = draft_cfg_->rope_scaling_factor_config;
  // YARN expands original_max_position_embeddings by factor. Default keeps the model's own max_position_embeddings.
  const size_t draft_positions =
      draft_rope.type == "yarn" ? static_cast<size_t>(draft_rope.original_max_position_embeddings * draft_rope.factor)
                                : static_cast<size_t>(eagle3_config_.max_position_embeddings);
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
  // A Qwen3-VL target trains its draft with the same M-RoPE layout; stage the already prefix-summed
  // section exactly as CommonModel does for the target.
  if (!draft_rope.mrope_section.empty()) {
    const size_t mrope_section_num = draft_rope.mrope_section.size();
    KLLM_CHECK_WITH_INFO(mrope_section_num == 3,
                         fmt::format("EAGLE3 draft mrope_section must hold 3 entries, got {}.", mrope_section_num));
    mrotary_section_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {mrope_section_num});
    MemcpyAsync(mrotary_section_tensor_.GetPtr<void>(), draft_rope.mrope_section.data(),
                mrope_section_num * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                target_creation_context.context->device->GetMemoryManageStream());
  }

  ModelCreationConfig creation_config;
  creation_config.Init(*draft_cfg_, target_creation_context.runtime_config, target_creation_context.context,
                       cos_sin_cache_, compress_cos_sin_cache, PositionEncoding::ROPE, false, 1,
                       mrotary_section_tensor_.GetPtr<const int>(false), nullptr);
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

  copy_layer_ = std::make_unique<CopyLayer>();
  copy_layer_->Init({}, target_creation_context.runtime_config, target_creation_context.context,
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

Status Eagle3DraftRuntime::CaptureAuxHidden(int slot, const std::vector<Tensor>& residual_buffer) {
  const size_t token_num = residual_buffer[0].shape[0];
  const size_t hidden_size = residual_buffer[0].shape[1];
  const size_t slot_num = eagle3_config_.aux_layer_inputs.size();
  const size_t aux_width = slot_num * hidden_size;
  // Stage the capture at this sub-forward's row base. On KUNLUN kMain is split into a kContext then a
  // kDecode forward; without the base, kDecode's capture would overwrite kContext's at row 0. The aux
  // step reads the capture back at the same base (its own row_offset_), which matches because the aux
  // step's kContext processes the same prompt rows kMain's kContext did. CUDA keeps row_offset_ == 0.
  Tensor aux_hidden = aux_storage_.GetView({token_num, aux_width}, row_offset_ * aux_width);
  // Splice the [T, H] hidden into column block `slot` of the [T, slots * H] aux storage. CopyLayer uses
  // a copy kernel on KUNLUN: the DMA Memcpy2DAsync there is not ordered against the kernel queue and
  // could snapshot the pre-add residual -- nondeterministic per run/rank, collapsing EAGLE3 acceptance.
  // Other backends keep the ordered Memcpy2DAsync.
  STATUS_CHECK_RETURN(copy_layer_->Forward(&residual_buffer[0], &aux_hidden, slot * hidden_size, aux_width));
  return Status();
}

Status Eagle3DraftRuntime::Forward(std::vector<Tensor>& residual_buffer, Tensor& nextn_hidden_idx,
                                   bool is_multi_token_forward, ForwardingContext& forwarding_context) {
  const size_t hidden_size = eagle3_config_.hidden_size;
  const size_t aux_width = eagle3_config_.aux_layer_inputs.size() * hidden_size;
  const size_t token_num = nextn_hidden_idx.shape[0];
  const bool consumes_aux_hidden = has_unconsumed_aux_hidden_;

  // The aux step gathers from the target capture (3H), staged at this sub-forward's own base. Later steps
  // chain from the previous step's output (H). The chain's kDecode base is NOT this step's row_offset_
  // (the aux step wrote at R_ctx_main, this step's kDecode base shrinks to the request count), so a chain
  // read carries forward the base the previous step wrote at. kContext always reads at base 0.
  const size_t source_width = consumes_aux_hidden ? aux_width : hidden_size;
  const size_t read_base = consumes_aux_hidden ? row_offset_ : (row_offset_ == 0 ? 0 : carried_dec_base_);
  KLLM_CHECK_WITH_INFO(
      read_base <= aux_storage_.shape[0],
      fmt::format("EAGLE3 draft read base {} exceeds aux storage rows {}", read_base, aux_storage_.shape[0]));
  // gather uses source rows only as the axis-0 bound; the remainder of the buffer is a safe upper bound and
  // avoids tracking the (fat, step-0) source row count.
  const size_t source_rows = aux_storage_.shape[0] - read_base;
  Tensor gather_source = aux_storage_.GetView({source_rows, source_width}, read_base * source_width);
  Tensor gathered_hidden = gathered_storage_.GetView({token_num, aux_width});
  STATUS_CHECK_RETURN(gather_layer_->Forward(&gather_source, &nextn_hidden_idx, &gathered_hidden));

  // Scratch and the next chain output live at this sub-forward's own row base. Gather is queued before these
  // aliases overwrite their source allocations on the same primary stream.
  KLLM_CHECK_WITH_INFO(row_offset_ + token_num <= aux_storage_.shape[0],
                       fmt::format("EAGLE3 draft normed-embed write range exceeds aux storage: base={}, tokens={}, "
                                   "rows={}",
                                   row_offset_, token_num, aux_storage_.shape[0]));
  Tensor normed_embed_buffer = aux_storage_.GetView({token_num, hidden_size}, row_offset_ * hidden_size);
  Tensor attention_input_buffer = gathered_storage_.GetView({token_num, 2 * hidden_size});
  STATUS_CHECK_RETURN(layer_->Forward(residual_buffer, gathered_hidden, normed_embed_buffer, attention_input_buffer,
                                      consumes_aux_hidden, is_multi_token_forward, forwarding_context));

  const size_t chain_rows = residual_buffer[0].shape[0];
  KLLM_CHECK_WITH_INFO(row_offset_ + chain_rows <= aux_storage_.shape[0],
                       fmt::format("EAGLE3 draft chain write range exceeds aux storage: base={}, chain_rows={}, "
                                   "rows={}",
                                   row_offset_, chain_rows, aux_storage_.shape[0]));
  // Contiguous [T, H] prefix, not the first H of every 3H aux row -- that stride would be wrong.
  Tensor next_chain_hidden = aux_storage_.GetView({chain_rows, hidden_size}, row_offset_ * hidden_size);
  // The normed embedding is dead after concat, so its contiguous aux-storage prefix becomes the next-step
  // chain. CopyLayer launches a copy kernel on KUNLUN so the copy is ordered after both the draft layer's
  // norm/add kernel and the gather above in the same in-stream kernel FIFO.
  STATUS_CHECK_RETURN(copy_layer_->Forward(&residual_buffer[0], &next_chain_hidden));
  // Remember where this stage wrote its chain so the next step's same-lane read hits it. kContext always
  // writes at base 0 (row_offset_ == 0), so only the kDecode lane needs carrying forward.
  if (row_offset_ != 0) {
    carried_dec_base_ = row_offset_;
  }
  return Status();
}

}  // namespace ksana_llm
