/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>

#include "models/base/base_model_config.h"
#include "models/base/common_model_weight_loader.h"

namespace ksana_llm {

class Eagle3DraftWeightLoader {
 public:
  Eagle3DraftWeightLoader(const Eagle3DraftConfig& eagle3_config, ModelFormat model_format,
                          DataType weight_data_type, std::shared_ptr<BaseModelConfig> model_config,
                          std::shared_ptr<Environment> env, std::shared_ptr<Context> context);

  Status Load(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank);

 private:
  Eagle3DraftConfig eagle3_config_;
  ModelFormat model_format_;
  DataType weight_data_type_;
  std::shared_ptr<Context> context_;
  CommonModelWeightLoader common_weight_loader_;
};

}  // namespace ksana_llm
