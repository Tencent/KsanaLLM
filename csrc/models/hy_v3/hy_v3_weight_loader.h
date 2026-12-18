/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "configure/schedule_config_parser.h"
#include "models/base/base_model_weight_loader.h"
#include "models/base/common_model_weight_loader.h"
#include "models/weight_method/weight_method.h"

namespace ksana_llm {

// Weight loader for HunYuan V3 (hy_v3). BF16, FP8-E4M3 static per-tensor, and Kunlun
// w8a8_int8.
//
// hy_v3 = Qwen3-MoE attention (GQA + pre-RoPE QK-Norm, no QKV bias) + DeepSeek-V3
// style MoE gating. Supports:
//   - BF16 checkpoints (weights only, no scales)
//   - FP8-E4M3 static per-tensor (weight_scale + input_scale per-projection scalar)
//   - w8a8_int8 per-channel (Kunlun only: INT8 weights + FP32 max-abs scales)
//   - MTP head at layer index num_layer (num_nextn_predict_layers=1 typical; not supported
//     on the w8a8_int8 path)
class HyV3WeightLoader : public BaseModelWeightLoader {
 public:
  HyV3WeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                   std::shared_ptr<Context> context);

  virtual Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  virtual Status PreProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights) override;

  virtual Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                                     std::unordered_map<std::string, Tensor>& device_model_weights,
                                     std::unordered_map<std::string, Tensor>& left_host_weights) override;

  virtual Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                         int dev_rank) override;

 private:
  Status ComputeExpertPartition(int dev_rank, size_t num_experts, size_t& num_experts_per_rank, size_t& expert_start,
                                size_t& expert_end, size_t& moe_tp_size, size_t& tp_rank) const;

  Status load_mlp_gate_up_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                              const std::string& weight_name, const Tensor& weight_tensor, int dev_rank);

  Status load_mlp_down_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                           const std::string& weight_name, const Tensor& weight_tensor, int dev_rank);

  Status LoadW8A8MlpWeight(std::unordered_map<std::string, Tensor>& device_model_weights,
                         const std::string& weight_name, const Tensor& weight_tensor, int dev_rank,
                         TensorParallelMode tp_mode);

  // Merge per-expert gate/up and down projections into batched [num_experts, ...] tensors.
  // Dispatch to the checkpoint-specific weight method or the non-quantized loader.
  Status process_experts_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                              const std::string& weight_prefix_name, int dev_rank);

  // Post-process one decoder-shaped layer (main-model layers and MTP nextn layers alike):
  // fuse QKV, permute o_proj, fuse gate_up / permute down for MoE (routed experts, shared expert)
  // or dense MLP prefix.
  Status PostProcessDecoderLayer(std::unordered_map<std::string, Tensor>& dev_weights_map, int layer_idx, int dev_rank,
                                 int first_k_dense_replace);

  bool IsFp8() const;

  bool IsW8A8() const;

  // w8a8_int8 checkpoints ship every non-quantized parameter (norms, embedding, lm_head, router
  // gate) in BF16 while activations run in weight_data_type. Convert those tensors once, after
  // all merges. Quantized INT8 weights and the FP32 e_score_correction_bias are left untouched.
  Status CastW8A8WeightsToComputeType(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank);

  PipelineConfig pipeline_config_;
  RuntimeConfig runtime_config_;
  std::shared_ptr<CommonModelWeightLoader> common_weight_loader_;
  std::shared_ptr<WeightMethod> weight_method_;
  size_t tp_;
};

}  // namespace ksana_llm
