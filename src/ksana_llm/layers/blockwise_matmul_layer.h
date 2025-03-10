/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#ifdef ENABLE_FP8
#  include "ksana_llm/layers/base_layer.h"

namespace ksana_llm {

template <typename T>
class BlockwiseMatMulLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, std::shared_ptr<Context> context, int rank) override;

  virtual Status Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) override;

  virtual size_t GetWorkSpaceSize() override;

 private:
  size_t max_m_;
  size_t max_k_;
  size_t block_size_;
  size_t workspace_size_;
};

}  // namespace ksana_llm
#endif
