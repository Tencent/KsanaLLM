/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

class DcuCustomCollectives;

class RcclAllReduceSumLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                 bool is_multi_token_forward = false, bool use_custom = true);

  std::shared_ptr<DcuCustomCollectives> GetCustomCollectives() const { return custom_collectives_; }
  bool PrepareDecodeGraphCollective();

 private:
  std::shared_ptr<DcuCustomCollectives> custom_collectives_;
};

}  // namespace ksana_llm
