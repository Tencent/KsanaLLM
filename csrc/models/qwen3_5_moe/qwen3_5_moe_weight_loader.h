/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/qwen3_5/qwen3_5_weight_loader.h"

namespace ksana_llm {

class Qwen35MoeWeightLoader : public Qwen35WeightLoader {
 public:
  Qwen35MoeWeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                         std::shared_ptr<Context> context);

  Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                             int dev_rank,
                             std::unordered_map<std::string, Tensor>& device_model_weights,
                             std::unordered_map<std::string, Tensor>& left_host_weights) override;

  Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                 int dev_rank) override;

 private:
  // MoE 专家合并。
  Status ProcessExpertsProj(std::unordered_map<std::string, Tensor>& device_model_weights,
                            const std::string& weight_prefix_name, int dev_rank);

  // Append the TP-sharded shared expert as the final expert in the routed
  // AITER weight tensors: [E,...] + [1,...] -> [E+1,...].
  Status FuseSharedExpertWeights(std::unordered_map<std::string, Tensor>& device_model_weights, int layer_idx,
                                 int dev_rank);

  // EPLB expert_map 生成（与 DeepSeekV3/K3 同式）：有 EPLB 配置时存 [num_layers, E] 全局映射，
  // 无 EPLB 时存空占位 tensor（MoeLayer 侧按 enable_load_eplb_config 门控消费）。
  Status InitExpertMap(const size_t num_experts, const size_t expert_start_id, const size_t expert_end_id,
                       int dev_rank, std::vector<std::vector<int>>& expert_map,
                       std::unordered_map<std::string, Tensor>& device_model_weights);

  bool has_shared_experts_ = false;
  bool enable_shared_expert_fusion_ = false;
};

}  // namespace ksana_llm
