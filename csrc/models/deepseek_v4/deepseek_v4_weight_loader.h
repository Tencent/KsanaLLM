/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "models/base/common_model_weight_loader.h"
#include "models/deepseek_v3/deepseek_v3_weight_loader.h"
#include "models/deepseek_v4/deepseek_v4_config.h"

namespace ksana_llm {
// The deepseek v4 weight loader.
// Inherits from DeepSeekV3WeightLoader for shared infrastructure (weight_impl_, pipeline/runtime config, etc.)
// but implements its own ProcessModelWeights and PostProcessModelWeights independently.
class DeepSeekV4WeightLoader : public DeepSeekV3WeightLoader {
 public:
  DeepSeekV4WeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                         std::shared_ptr<Context> context);
  virtual ~DeepSeekV4WeightLoader() override;

  // Do some filter on model weight names.
  virtual Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  // Process weights independently (does NOT call V3 parent's ProcessModelWeights).
  virtual Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                                     std::unordered_map<std::string, Tensor>& device_model_weights,
                                     std::unordered_map<std::string, Tensor>& left_host_weights) override;

  // Post-process weights independently.
  virtual Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                         int dev_rank) override;

  // Pre-process: convert E8M0 weight_scale_inv to FP32 before main loading.
  virtual Status PreProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights) override;

 protected:
  // V4/V4.1 opt into host processing.
  CommonModelWeightLoader common_weight_loader_;

  // Matches the shared-expert reduction domain: V4 uses the CP-group width, V4.1 the node width.
  // Replicated shared experts use one shard in either model.
  virtual size_t GetSharedExpertTensorParallelSize() const;

  // Whether the loaded checkpoint targets the KUNLUN platform. Currently the quant method is the only evidence.
  bool IsKunlunModel() const;

 private:
  // Fuse two weights along dim=0 into a single tensor.
  void CombineWeightByRow(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                          const std::string& first_name, const std::string& second_name, const std::string& final_name,
                          std::unordered_map<std::string, Tensor>& device_model_weights, int dev_rank,
                          size_t fused_dim0 = 0);

  // Load FP4 MoE expert weights (weight and weight_scale_inv) for a single expert.
  // Returns true if the weight was handled, false otherwise.
  bool LoadFp4MoeWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                        int layer_idx, int expert_idx_, std::unordered_map<std::string, Tensor>& device_model_weights);

  // Load one W4A8_KLX routed expert tensor into its stacked slot. The weight is INT4 packed into INT8, so its column
  // dimension comes from the tensor, not hidden_size; the per-row fp32 scale goes to `*.weight_scale_inv`, never into
  // the weight slot. Tensors that are neither weight nor scale are skipped.
  void LoadW4A8KlxMoeWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                            int layer_idx, int expert_idx_, size_t layer_num_experts_per_rank,
                            std::unordered_map<std::string, Tensor>& device_model_weights);

  // Fills expert_map (layer x backbone expert -> local slot, -1 when not on this rank) and this rank's window.
  // Layers that route over the backbone count share one window; a DSpark stage with fewer routed experts gets
  // per-layer windows, which EPLB cannot express.
  void BuildExpertMap(int dev_rank, size_t num_layers, std::vector<std::vector<int>>& expert_map,
                      std::unordered_map<std::string, Tensor>& device_model_weights);

  // Per-section helpers for the ProcessModelWeights dispatch loop. Each stores one weight family into
  // device_model_weights. ProcessMoeExpertWeight sets `handled` only when it consumes the tensor; otherwise the
  // caller falls through to the later sections, as the single loop did before the split.
  //
  // W4A8_KLX is the documented exception: it owns every tensor GetExpertsIdx recognises, so all of them set
  // `handled`. A routed tensor it cannot place is therefore not left for a later section -- LoadW4A8KlxMoeWeight
  // throws instead of dropping it. The exception is deliberate: no later section knows how to store a
  // W4A8_KLX expert, so falling through would only mask the gap.
  Status ProcessMoeExpertWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                                size_t moe_inter_size_per_rank, size_t hidden_units, bool use_vllm_moe,
                                const std::vector<std::vector<int>>& expert_map,
                                std::unordered_map<std::string, Tensor>& device_model_weights, bool& handled);
  void ProcessSharedExpertGateUpWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                       int dev_rank, std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessSharedExpertDownWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                     int dev_rank, std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessWqAWkvWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                           size_t q_lora_rank, size_t head_dim, bool has_block_size, size_t block_n,
                           int extracted_layer_idx, std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessWqBWoAWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                           size_t attn_tp_size, size_t o_local_groups, size_t o_lora_rank,
                           std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessWoBWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                        size_t attn_tp_size, std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessGateWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                         std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessHcWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                       size_t hc_mult, std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessEmbedTokensWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                                std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessLmHeadWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                           std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessMtpProjWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                            std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessDsparkMainProjWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                                   std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessDsparkMarkovW1Weight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                                   std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessDsparkMarkovW2Weight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                                   std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessDsparkConfidenceHeadWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                         int dev_rank, std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessApeWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                        std::unordered_map<std::string, Tensor>& device_model_weights);
  void ProcessCsaHcaWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
                           size_t attn_tp_size, std::unordered_map<std::string, Tensor>& device_model_weights);

#ifdef ENABLE_KUNLUN
  // W4A8_KLX: convert every dequant scale to the Kunlun kernel form (routed experts *7, true INT8
  // *127), bind each INT8 weight to its `<name>_scale_inv`, and publish WeightStatus so
  // MatMulLayerFactory routes the bound weights to KunlunInt8MatMulLayer.
  Status CreateW4A8KlxScales(std::unordered_set<std::string>& post_processed_weights,
                             std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank);
#endif  // ENABLE_KUNLUN

#ifdef ENABLE_CUDA
  // Quantizes FP8 shared_expert weights into expert slot `routed_per_rank` on `experts.*`
  // before Humming repack, or shrinks fallback layers cleanly back to `routed_per_rank`.
  Status AbsorbSharedExpertWeights(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank);
#endif  // ENABLE_CUDA

  // Number of routed experts `layer_idx` routes over. `layer_idx` must be the *absolute* decoder
  // layer index: ProcessModelWeights rewrites MTP stages to `num_layer + stage` before the expert
  // tensors are sized, so a DSpark stage resolves to its own (possibly smaller) expert count instead
  // of the backbone's. Sizing the stage tensors from the backbone would allocate ~3x the memory the
  // stage can ever use (DeepSeek-V4.1: 128 experts filled into 384 slots).
  size_t GetLayerNumRoutedExperts(int layer_idx) const;

  // True when TP-sharded FP8 shared_expert weights can be quantized into an extra
  // MXFP4 slot (`routed_per_rank`) on `experts.*` for Decode-only absorption.
  bool CanAbsorbSharedExpertWeights(std::string* reject_reason = nullptr) const;

  // Cached V4 config pointer, initialized once in constructor.
  std::shared_ptr<DeepSeekV4Config> deepseek_v4_config_;

  // Set once the W4A8_KLX scale conversion in PostProcessModelWeights has run. The conversion multiplies each
  // `*_scale_inv` in place by 7 or 127, so a second pass over the same buffers would compound it (49x / 16129x)
  // and silently corrupt every dequantized weight. Guarding on a flag turns that from an invisible misload into
  // an explicit failure, because the multiply itself cannot tell a converted scale from a fresh one.
  bool w4a8_klx_scales_converted_ = false;
};
}  // namespace ksana_llm
