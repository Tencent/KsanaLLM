/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "configure/dflash_config.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/linear.h"
#include "modules/basic/silu_mul.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Tensor-parallel DFlash SwiGLU MLP.  The down projection result is a partial
// sum; the decoder performs one TP all-reduce after this method returns.
class DFlashMlp {
 public:
  DFlashMlp(size_t layer_idx, const DFlashConfig& config, const LayerCreationContext& creation_context);

  Status Forward(const Tensor& input, Tensor& gate_up, Tensor& activated, Tensor& partial_output);

 private:
  size_t hidden_size_ = 0;
  size_t local_intermediate_size_ = 0;
  std::unique_ptr<Linear> gate_up_proj_;
  std::unique_ptr<Linear> down_proj_;
  std::unique_ptr<SiluMul> silu_mul_;
};

}  // namespace ksana_llm
