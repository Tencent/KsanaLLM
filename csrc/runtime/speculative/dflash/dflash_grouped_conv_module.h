/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>

#include "configure/dflash_config.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// One DFlash dynamic convolution wrapper.  Prepare computes the shared dynamic
// coefficients and applies the input-side kernel; Finish reuses the same
// coefficients for the output-side kernel.
class DFlashGroupedConvModule {
 public:
  DFlashGroupedConvModule(std::string prefix, const DFlashConfig& config, const LayerCreationContext& creation_context);

  // input/output: [tokens, hidden]
  // delta: [tokens, 2 * taps * (hidden / group_size)]
  Status Prepare(const Tensor& input, Tensor& delta, Tensor& output);
  Status Finish(const Tensor& input, const Tensor& delta, Tensor& output);

 private:
  Status Convolve(const Tensor& input, const Tensor& delta, int side, Tensor& output);

  std::shared_ptr<Context> context_;
  std::unique_ptr<Linear> kernel_projection_;
  Tensor base_kernel_;
  size_t hidden_size_ = 0;
  size_t delta_size_ = 0;
  size_t block_size_ = 0;
  size_t group_size_ = 0;
  size_t taps_ = 0;
};

}  // namespace ksana_llm
