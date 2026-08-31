/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <memory>
#include <string>

#include "models/qwen3_5/qwen3_5_weight_loader.h"

namespace ksana_llm {

class Qwen3_5MoeWeightLoader : public Qwen3_5WeightLoader {
 public:
  Qwen3_5MoeWeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                         std::shared_ptr<Context> context);

  Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                             int dev_rank,
                             std::unordered_map<std::string, Tensor>& device_model_weights,
                             std::unordered_map<std::string, Tensor>& left_host_weights) override;

  Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                 int dev_rank) override;

 protected:
  size_t GetAttnTp() const override { return attn_tp_; }

 private:
  // MoE 专家合并。
  Status ProcessExpertsProj(std::unordered_map<std::string, Tensor>& device_model_weights,
                            const std::string& weight_prefix_name, int dev_rank);

  size_t attn_tp_;     // attn_tensor_parallel_size（attn_dp > 1 时与 tp_ 不同）
  bool has_shared_experts_ = false;
};

}  // namespace ksana_llm
