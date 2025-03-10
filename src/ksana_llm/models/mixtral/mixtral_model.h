/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common_moe/common_moe_model.h"
#include "ksana_llm/models/common_moe/common_moe_weight.h"

namespace ksana_llm {

template <typename T>
class __attribute__((visibility("hidden"))) MixtralModel : public CommonMoeModel<T> {
 public:
  MixtralModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
               std::shared_ptr<BaseWeight> base_weight);

  // Initialize the run config.
  void InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight);


 protected:
  using CommonModel<T>::context_;
  using CommonModel<T>::rank_;
};

}  // namespace ksana_llm
