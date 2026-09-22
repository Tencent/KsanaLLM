/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/glm5_next_mtp_draft_model.h"

#include "models/glm5_next/glm5_next_model.h"
#include "utils/logger.h"

namespace ksana_llm {

Glm5NextMtpDraftModel::Glm5NextMtpDraftModel(std::unordered_map<int, std::shared_ptr<Glm5NextMtpLayer>>* nextn_layers,
                                             Layernorm* nextn_shared_head_norm, int16_t lower_nextn_layer_idx,
                                             int16_t upper_nextn_layer_idx)
    : nextn_layers_(nextn_layers),
      nextn_shared_head_norm_(nextn_shared_head_norm),
      nextn_layer_idx_(lower_nextn_layer_idx),
      lower_nextn_layer_idx_(lower_nextn_layer_idx),
      upper_nextn_layer_idx_(upper_nextn_layer_idx) {
  KLLM_LOG_INFO << "Glm5NextMtpDraftModel created with " << nextn_layers_->size() << " MTP layers"
                << ", layer range [" << lower_nextn_layer_idx_ << ", " << upper_nextn_layer_idx_ << "]";
}

Glm5NextMtpDraftModel::~Glm5NextMtpDraftModel() = default;

Status Glm5NextMtpDraftModel::ForwardLayer(std::vector<Tensor>& residual_buffer,
                                           ForwardingContext& forwarding_context) {
  auto it = nextn_layers_->find(nextn_layer_idx_);
  if (it == nextn_layers_->end()) {
    return Status(RET_INVALID_ARGUMENT, "MTP layer not found");
  }

  STATUS_CHECK_RETURN(it->second->Forward(residual_buffer, forwarding_context));

  nextn_layer_idx_++;
  if (nextn_layer_idx_ > upper_nextn_layer_idx_) {
    nextn_layer_idx_ = lower_nextn_layer_idx_;
  }

  return Status();
}

Status Glm5NextMtpDraftModel::ForwardMhcNormLmHead(std::vector<Tensor>& residual_buffer,
                                                   std::shared_ptr<BaseWeight>& base_weight,
                                                   ForwardingContext& forwarding_context) {
  // NextN has no mHC; apply shared_head.norm before MtpDecoder saves the next-step hidden.
  return nextn_shared_head_norm_->Forward(residual_buffer[0], residual_buffer[0]);
}

}  // namespace ksana_llm
