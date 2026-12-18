/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/dflash_config.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Projects the K target-model residual checkpoints captured per token into the
// DFlash hidden size.  The creation context must point at the standalone
// DFlash BaseWeight/config, not at the target model's weight/config.
class DFlashContextProjector {
 public:
  DFlashContextProjector(const DFlashConfig& config, const LayerCreationContext& creation_context);

  // input:     [tokens, K * hidden_size]
  // projected: [tokens, hidden_size] scratch for fc output
  // output:    [tokens, hidden_size] normalized result
  Status Forward(const Tensor& input, Tensor& projected, Tensor& output);

  size_t InputFeatureSize() const { return input_feature_size_; }
  size_t HiddenSize() const { return hidden_size_; }

 private:
  size_t input_feature_size_ = 0;
  size_t hidden_size_ = 0;
  std::unique_ptr<Linear> fc_;
  std::unique_ptr<Layernorm> hidden_norm_;
};

}  // namespace ksana_llm
