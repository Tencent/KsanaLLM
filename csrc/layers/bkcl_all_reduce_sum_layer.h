/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

class BkclAllReduceSumLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
  Status Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

 private:
#ifdef ENABLE_KUNLUN
  bool reduce_in_fp32_{false};
  Tensor reduce_input_fp32_;
  Tensor reduce_output_fp32_;
#endif
};

}  // namespace ksana_llm
