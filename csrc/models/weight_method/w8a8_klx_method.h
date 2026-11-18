/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include "models/base/common_model_weight_loader.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

/**
 * W8A8KlxMethod: weight loading method for Kunlun w8a8_int8 checkpoints.
 * Not thread-safe; loader hooks run serially during model loading.
 *
 * Checkpoint layout of every quantized Linear / expert projection:
 *   - weight: INT8 [out, in] (kept un-transposed, matching the Kunlun klx GEMM layout)
 *   - scale:  FP32 [out] or [out, 1] holding absmax / 127
 * The Kunlun kernels take the max-abs scale, so it is multiplied by exactly 127 once, when
 * it is loaded by MakeKernelScaleTensor (before splitting). Activation quantization is dynamic per token at runtime.
 *
 * Expert ownership, parallel configuration and expert stacking are handled by the model weight loader.
 */
class W8A8KlxMethod {
 public:
  W8A8KlxMethod(std::shared_ptr<CommonModelWeightLoader> common_weight_loader, int tp);

  // ============ Weight Loading ============

  Status LoadW8Weight(std::unordered_map<std::string, Tensor>& device_model_weights, const std::string& weight_name,
                      const Tensor& weight_tensor, int dev_rank, TensorParallelMode tp_mode, size_t para_size,
                      size_t para_rank);

  Status load_attn_q_k_v_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                              const std::string& weight_name, const Tensor& weight_tensor, int dev_rank);

  Status load_attn_o_proj(std::unordered_map<std::string, Tensor>& device_model_weights, const std::string& weight_name,
                          const Tensor& weight_tensor, int dev_rank);

  Status load_mlp_gate_up_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                               const std::string& weight_name, const Tensor& weight_tensor, int dev_rank);

  Status load_mlp_down_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                            const std::string& weight_name, const Tensor& weight_tensor, int dev_rank);

  // ============ Post-processing ============

  // Fuse q/k/v (weights and scales) into query_key_value, then bind the scale.
  Status process_attn_qkv_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                               const std::string& weight_prefix_name, int dev_rank);

  Status process_attn_o_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                             const std::string& weight_prefix_name, int dev_rank);

  // Fuse gate/up (weights and scales) into gate_up_proj, then bind the scale.
  Status process_mlp_gate_up_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                                  const std::string& weight_prefix_name, int dev_rank);

  Status process_mlp_down_proj(std::unordered_map<std::string, Tensor>& device_model_weights,
                               const std::string& weight_prefix_name, int dev_rank);

  Status ProcessW8ExpertStackedWeight(std::unordered_map<std::string, Tensor>& device_model_weights,
                                     const std::string& weight_name, int dev_rank);

  // ============ Helpers ============

  // Check if a tensor name is a per-channel weight scale.
  static bool IsWeightScale(const std::string& weight_name);

  // Get the scale name for a given weight name.
  static std::string GetScaleName(const std::string& weight_name);

 private:
  // Validate the scale channel count and attach it to the weight. The checkpoint scale
  // was already converted by MakeKernelScaleTensor during loading; binding only aliases it.
  Status BindWeightScale(std::unordered_map<std::string, Tensor>& device_model_weights, const std::string& weight_name,
                         const std::string& scale_name, int dev_rank);

  std::shared_ptr<CommonModelWeightLoader> common_weight_loader_;
  int tp_;
};

}  // namespace ksana_llm
