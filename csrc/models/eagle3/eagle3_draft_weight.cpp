/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_weight.h"

#include <utility>

#include "fmt/core.h"
#include "models/eagle3/eagle3_draft_config.h"

namespace ksana_llm {

Eagle3DraftWeight::Eagle3DraftWeight(std::shared_ptr<BaseWeight> target_weight)
    : local_layer_prefix_(fmt::format("model.layers.{}.", kEagle3DraftLocalLayerIdx)),
      target_weight_(std::move(target_weight)) {}

Tensor Eagle3DraftWeight::GetModelWeights(const std::string& weight_name) {
  if (weight_name.rfind(local_layer_prefix_, 0) == 0) {
    return target_weight_->GetModelWeights("eagle3." + weight_name);
  }
  return target_weight_->GetModelWeights(weight_name);
}

}  // namespace ksana_llm
