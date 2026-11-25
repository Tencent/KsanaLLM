/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>

#include "models/base/draft_model_interface.h"
#include "modules/basic/layernorm.h"
#include "utils/logger.h"

namespace ksana_llm {

// Qwen3.5/3.6 (dense or MoE) draft model encapsulating the MTP forward pipeline.
// The MTP layer runs the FA decoder layer (mtp.layers.0, remapped to
// model.layers.{num_layer}.*). ForwardMhcNormLmHead applies the final draft norm;
// CommonModel::LmHeadPost then gathers sampled rows and projects logits.
//
// Uses a non-owning reference to nextn_layers_ owned by the parent model.
template <typename MtpLayerT>
class Qwen35MtpDraftModel : public DraftModelInterface {
 public:
  Qwen35MtpDraftModel(std::unordered_map<int, std::shared_ptr<MtpLayerT>>* nextn_layers, int16_t lower_nextn_layer_idx,
                      int16_t upper_nextn_layer_idx, Layernorm* final_norm)
      : nextn_layers_(nextn_layers),
        final_norm_(final_norm),
        nextn_layer_idx_(lower_nextn_layer_idx),
        lower_nextn_layer_idx_(lower_nextn_layer_idx),
        upper_nextn_layer_idx_(upper_nextn_layer_idx) {
    KLLM_LOG_INFO << "Qwen3.5 MTP draft model created with " << nextn_layers_->size() << " MTP layers"
                  << ", layer range [" << lower_nextn_layer_idx_ << ", " << upper_nextn_layer_idx_ << "]";
  }

  ~Qwen35MtpDraftModel() override = default;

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
    if (final_norm_ == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Qwen MTP final norm is not initialized");
    }
    return final_norm_->Forward(residual_buffer[0], residual_buffer[0]);
  }

 private:
  std::unordered_map<int, std::shared_ptr<MtpLayerT>>* nextn_layers_;  // non-owning reference
  Layernorm* final_norm_;                                              // non-owning; held by the parent CommonModel
  int16_t nextn_layer_idx_;
  int16_t lower_nextn_layer_idx_;
  int16_t upper_nextn_layer_idx_;
};

}  // namespace ksana_llm
