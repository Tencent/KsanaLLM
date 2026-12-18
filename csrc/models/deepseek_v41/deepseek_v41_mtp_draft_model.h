/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>

#include "models/base/draft_model_interface.h"

namespace ksana_llm {

// Forward declarations
class DeepSeekV41DSparkLayer;
class Layernorm;
class Mhc;

// DeepSeek-V4.1 specific draft model: drives the DSpark stages and finishes with the
// shift-mHC fold + shared head norm before lm_head.
class DeepSeekV41MtpDraftModel : public DraftModelInterface {
 public:
  DeepSeekV41MtpDraftModel(std::unordered_map<int, std::shared_ptr<DeepSeekV41DSparkLayer>>* dspark_layers,
                           Layernorm* nextn_shared_head_norm, Mhc* nextn_final_shift_mhc, int16_t lower_nextn_layer_idx,
                           int16_t upper_nextn_layer_idx);

  ~DeepSeekV41MtpDraftModel() override;

  // Runs every DSpark stage of the draft head over `residual_buffer`.
  Status ForwardLayer(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override;

  // Shift-mHC fold (Mhc::FinalShiftForward, the checkpoint has no hc_head weights) plus
  // the draft head's own shared_head.norm.
  Status ForwardMhcNormLmHead(std::vector<Tensor>& residual_buffer, std::shared_ptr<BaseWeight>& base_weight,
                              ForwardingContext& forwarding_context) override;

  size_t GetLayerCount() const { return dspark_layers_->size(); }

 private:
  std::unordered_map<int, std::shared_ptr<DeepSeekV41DSparkLayer>>* dspark_layers_;  // non-owning reference
  Layernorm* nextn_shared_head_norm_;                                                // non-owning reference
  // Constructed with an empty weight name: it only carries the shared MhcBuffers, because
  // FinalShiftForward needs no learned weights.
  Mhc* nextn_final_shift_mhc_;  // non-owning reference
  int16_t nextn_layer_idx_;
  int16_t lower_nextn_layer_idx_;
  int16_t upper_nextn_layer_idx_;
};

}  // namespace ksana_llm
