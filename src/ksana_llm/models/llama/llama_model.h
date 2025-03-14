/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common/common_model.h"
#include "ksana_llm/models/common/common_weight.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/utils.h"

namespace ksana_llm {

template <typename T>
class __attribute__((visibility("hidden"))) LlamaModel : public BaseModel {
 public:
  LlamaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
             std::shared_ptr<BaseWeight> base_weight);

  float* GetLogitsPtr();

  Tensor GetHiddenTensor() override;

  // Forward model.
  Status Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight, std::vector<ForwardRequest>& forward_reqs,
                 bool epilogue, RunMode run_mode = RunMode::kMain) override;

 private:
  // The common model instance.
  std::shared_ptr<CommonModel<T>> common_model_ = nullptr;
};

}  // namespace ksana_llm
