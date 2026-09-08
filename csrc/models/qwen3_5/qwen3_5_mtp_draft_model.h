/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>

#include "models/base/draft_model_interface.h"
#include "utils/logger.h"

namespace ksana_llm {

// Qwen3.5/3.6 (dense or MoE) draft model encapsulating the MTP forward pipeline.
// The MTP layer runs only the FA decoder layer (mtp.layers.0, remapped to
// model.layers.{num_layer}.*); the final norm + lm_head projection are handled
// by CommonModel::LmHead (run_mode = kNextN applies nextn_shared_head_norm_),
// so ForwardMhcNormLmHead is a no-op (no MHC on Qwen3.5).
//
// Uses a non-owning reference to nextn_layers_ owned by the parent model.
template <typename MtpLayerT>
class Qwen3_5MtpDraftModel : public DraftModelInterface {
 public:
  Qwen3_5MtpDraftModel(std::unordered_map<int, std::shared_ptr<MtpLayerT>>* nextn_layers,
                       int16_t lower_nextn_layer_idx, int16_t upper_nextn_layer_idx)
      : nextn_layers_(nextn_layers),
        nextn_layer_idx_(lower_nextn_layer_idx),
        lower_nextn_layer_idx_(lower_nextn_layer_idx),
        upper_nextn_layer_idx_(upper_nextn_layer_idx) {
    KLLM_LOG_INFO << "Qwen3.5 MTP draft model created with " << nextn_layers_->size() << " MTP layers"
                  << ", layer range [" << lower_nextn_layer_idx_ << ", " << upper_nextn_layer_idx_ << "]";
  }

  ~Qwen3_5MtpDraftModel() override = default;

  Status ForwardLayer(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override {
    if (nextn_layers_->empty()) {
      return Status(RET_INVALID_ARGUMENT, "No MTP layers available");
    }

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

  Status ForwardMhcNormLmHead(std::vector<Tensor>& residual_buffer, std::shared_ptr<BaseWeight>& base_weight,
                              ForwardingContext& forwarding_context) override {
    // Qwen3.5 has no MHC; the MTP final norm (mtp.norm via nextn_shared_head_norm_)
    // and lm_head projection run in CommonModel::LmHead (run_mode = kNextN).
    return Status();
  }

 private:
  std::unordered_map<int, std::shared_ptr<MtpLayerT>>* nextn_layers_;  // non-owning reference
  int16_t nextn_layer_idx_;
  int16_t lower_nextn_layer_idx_;
  int16_t upper_nextn_layer_idx_;
};

}  // namespace ksana_llm
