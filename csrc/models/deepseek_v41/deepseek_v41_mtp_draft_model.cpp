/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_mtp_draft_model.h"

#include "models/deepseek_v41/deepseek_v41_dspark.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/mhc.h"
#include "utils/logger.h"

namespace ksana_llm {

DeepSeekV41MtpDraftModel::DeepSeekV41MtpDraftModel(
    std::unordered_map<int, std::shared_ptr<DeepSeekV41DSparkLayer>>* dspark_layers, Layernorm* nextn_shared_head_norm,
    Mhc* nextn_final_shift_mhc, int16_t lower_nextn_layer_idx, int16_t upper_nextn_layer_idx)
    : dspark_layers_(dspark_layers),
      nextn_shared_head_norm_(nextn_shared_head_norm),
      nextn_final_shift_mhc_(nextn_final_shift_mhc),
      nextn_layer_idx_(lower_nextn_layer_idx),
      lower_nextn_layer_idx_(lower_nextn_layer_idx),
      upper_nextn_layer_idx_(upper_nextn_layer_idx) {
  KLLM_LOG_INFO << "DeepSeekV41MtpDraftModel created with " << dspark_layers_->size() << " DSpark stages"
                << ", layer range [" << lower_nextn_layer_idx_ << ", " << upper_nextn_layer_idx_ << "]";
}

DeepSeekV41MtpDraftModel::~DeepSeekV41MtpDraftModel() = default;

Status DeepSeekV41MtpDraftModel::ForwardLayer(std::vector<Tensor>& residual_buffer,
                                              ForwardingContext& forwarding_context) {
  auto it = dspark_layers_->find(nextn_layer_idx_);
  if (it == dspark_layers_->end()) {
    return Status(RET_INVALID_ARGUMENT, "DSpark stage not found");
  }

  STATUS_CHECK_RETURN(it->second->Forward(residual_buffer, forwarding_context));

  nextn_layer_idx_++;
  if (nextn_layer_idx_ > upper_nextn_layer_idx_) {
    nextn_layer_idx_ = lower_nextn_layer_idx_;
  }

  return Status();
}

Status DeepSeekV41MtpDraftModel::ForwardMhcNormLmHead(std::vector<Tensor>& residual_buffer,
                                                      std::shared_ptr<BaseWeight>& /*base_weight*/,
                                                      ForwardingContext& forwarding_context) {
  // Shift-mHC fold: DeepSeek-V4.1 has no hc_head weights, so the last sublayer's published
  // pre coefficients collapse the hc copies (no RMSNorm here).
  if (nextn_final_shift_mhc_) {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    nextn_final_shift_mhc_->FinalShiftForward(residual_buffer, residual_buffer, &hidden_buffer_tensors_1[0]);
  }
  if (nextn_shared_head_norm_) {
    nextn_shared_head_norm_->Forward(residual_buffer[0], residual_buffer[0]);
  }
  return Status();
}

}  // namespace ksana_llm
