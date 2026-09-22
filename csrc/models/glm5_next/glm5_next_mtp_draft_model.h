/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>

#include "models/base/draft_model_interface.h"

namespace ksana_llm {

class Glm5NextMtpLayer;
class Layernorm;

class Glm5NextMtpDraftModel : public DraftModelInterface {
 public:
  Glm5NextMtpDraftModel(std::unordered_map<int, std::shared_ptr<Glm5NextMtpLayer>>* nextn_layers,
                        Layernorm* nextn_shared_head_norm, int16_t lower_nextn_layer_idx,
                        int16_t upper_nextn_layer_idx);
  ~Glm5NextMtpDraftModel() override;

  Status ForwardLayer(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override;
  Status ForwardMhcNormLmHead(std::vector<Tensor>& residual_buffer, std::shared_ptr<BaseWeight>& base_weight,
                              ForwardingContext& forwarding_context) override;

  size_t GetLayerCount() const { return nextn_layers_->size(); }

 private:
  std::unordered_map<int, std::shared_ptr<Glm5NextMtpLayer>>* nextn_layers_;  // non-owning reference
  Layernorm* nextn_shared_head_norm_;                                         // non-owning reference
  int16_t nextn_layer_idx_;
  int16_t lower_nextn_layer_idx_;
  int16_t upper_nextn_layer_idx_;
};

}  // namespace ksana_llm
