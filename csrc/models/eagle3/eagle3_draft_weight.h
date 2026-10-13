/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>

#include "models/base/base_weight.h"

namespace ksana_llm {

// Weight lookup handed to the EAGLE3 draft modules. They are built with the draft-local layer index, so they ask
// for `model.layers.0.*`, which are also the Target's first-layer names in the shared weight table.
// Eagle3DraftWeightLoader stores the draft layer as `eagle3.model.layers.0.*`; this class redirects those lookups
// there. Other draft names (`eagle3.fc/norm/lm_head`) are already unique and pass through unchanged.
class Eagle3DraftWeight : public BaseWeight {
 public:
  explicit Eagle3DraftWeight(std::shared_ptr<BaseWeight> target_weight);

  Tensor GetModelWeights(const std::string& weight_name) override;

 private:
  const std::string local_layer_prefix_;
  std::shared_ptr<BaseWeight> target_weight_;
};

}  // namespace ksana_llm
