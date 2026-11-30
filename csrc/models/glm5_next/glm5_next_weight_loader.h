/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include "models/glm5_next/glm5_next_config.h"
#include "models/kimi_linear/kimi_linear_weight_loader.h"

namespace ksana_llm {

// The GLM-5-next weight loader.
class Glm5NextWeightLoader : public KimiLinearWeightLoader {
 public:
  Glm5NextWeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                       std::shared_ptr<Context> context);

  // Filter + canonicalize weight names (skips vision tower, enforces pipeline
  // layer ranges, master/tail-only weights).
  Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  // Canonicalize names ("model.language_model." prefix, shared_experts →
  // shared_expert) in a cheap Tensor-handle copy.
  Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                             std::unordered_map<std::string, Tensor>& device_model_weights,
                             std::unordered_map<std::string, Tensor>& left_host_weights) override;

  Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank) override;


 protected:
  bool TryProcessCustomWeight(const std::string& name, const Tensor& host_tensor, int dev_rank,
                              std::unordered_map<std::string, Tensor>& device_weights) override;

 private:
  // "model.language_model.X" -> "model.X"; returns the input unchanged otherwise.
  static std::string CanonicalizeName(const std::string& name);

  // The mhc GEMM/kernels and the kpool triton kernels require fp32 storage,
  // but GLM-5.3-Flash ships these weights in bf16. Upload the raw host tensor
  // (sync copy — the host tensor is typically a temporary), then cast on
  // device via the shared loader kernel.
  Tensor CastHostTensorToFp32Device(const Tensor& host_tensor, const std::string& name, int dev_rank);

  // Kunlun MatMul reads Linear weights as [N, K]. Store the KDA GEMMs that way.
  // conv / A_log / dt_bias / o_norm stay on KimiLinearWeightLoader.
  bool TryStoreKunlunKdaGemm(const std::string& name, const Tensor& host_tensor, int dev_rank,
                             std::unordered_map<std::string, Tensor>& device_weights);

  std::shared_ptr<Glm5NextConfig> config_;
};

}  // namespace ksana_llm
