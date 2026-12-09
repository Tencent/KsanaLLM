/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_map>

#include "models/deepseek_v4/deepseek_v4_weight_loader.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/deepseek_v41/deepseek_v41_weight_utils.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
// Build decode head/group views from final, post-processed PCP weights. Only wo_b's
// non-contiguous input-column shard needs its own allocation. Also used by synthetic tests.
Status CreateDsv41DecodeTpWeights(std::unordered_map<std::string, Tensor>& weights, int cp_rank, int cp_size,
                                  Context& context);
#endif

// The deepseek v4.1 weight loader.
//
// DeepSeek-V4.1 reuses the DeepSeek-V4 weight envelope (DSv4 attention, MHC, MoE with FP4
// experts, DSpark MTP) so this loader derives from DeepSeekV4WeightLoader and only adds what V4.1
// brings on top of it:
//   * Engram n-gram memory weights (`*.engram.*`), which V4 does not have at all. The hash table
//     `engram.embed.*` (~98 GB per layer) always stays on host: its names are dropped in
//     FilterWeightNames before staging, and the Engram module mmaps the safetensors files itself
//     (DeepSeekV41Model::CreateEngram -> LoadEngramLayerWeights), row-sharding and gathering from
//     host internally (see EngramEmbeddingTable).
//   * A text-only filter: the released checkpoint also ships the VL tower, whose weights V4 would
//     fall through to its direct-copy fallback.
//   * Kunlun PCP decode-TP views, published after the V4 post-process has finalized
//     weight layout and scales. Prefill retains the original full PCP weights.
// Everything else is delegated to DeepSeekV4WeightLoader::ProcessModelWeights.

// DSpark MTP checkpoint names are also normalized by the weight map: V4.1's
// `mtp.N.markov_head.{embed,head}.weight` are mapped onto V4's `markov_{w1,w2}` slots so the shared
// DSpark loading path consumes them unchanged (the two spellings are the V4 / V4.1 generations of
// the same tensor and never coexist in one checkpoint).
class DeepSeekV41WeightLoader : public DeepSeekV4WeightLoader {
 public:
  DeepSeekV41WeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                          std::shared_ptr<Context> context);
  virtual ~DeepSeekV41WeightLoader() override;

  // Do some filter on model weight names: drop the VL tower (text-only adaptation) and the
  // Engram hash table (`engram.embed.*`, host-resident — the Engram module mmaps it itself).
  virtual Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  // Process weights: peel off the V4.1-only Engram weights, delegate the rest to the V4 loader.
  virtual Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                                     std::unordered_map<std::string, Tensor>& device_model_weights,
                                     std::unordered_map<std::string, Tensor>& left_host_weights) override;

  Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& device_model_weights, int dev_rank) override;

 protected:
  size_t GetSharedExpertTensorParallelSize() const override;

 private:
  // Weights this loader handles itself instead of delegating to the V4 loader
  // (see IsV41OwnedWeightName in deepseek_v41_weight_utils.h).
  bool IsV41OwnedWeight(const std::string& weight_name) const;

  bool ShouldQuantizeLmHeadFromHost(const std::string& weight_name, DataType dtype) const;
  Status ProcessLmHeadWeightFromHost(const Tensor& host_weight, int dev_rank,
                                     std::unordered_map<std::string, Tensor>& device_model_weights);

  // Load the weights claimed by IsV41OwnedWeight (Engram + un-fused compressor `wkv`).
  Status ProcessV41OwnedWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                                std::unordered_map<std::string, Tensor>& device_model_weights);

  // Replicate a weight on every rank (no split, no transform).
  void CopyReplicatedWeightToDevice(const std::string& weight_name, const Tensor& host_weight_tensor,
                                    std::unordered_map<std::string, Tensor>& device_model_weights);

  // Cached V4.1 config pointer (carries the Engram layout), initialized once in the constructor.
  std::shared_ptr<DeepSeekV41Config> deepseek_v41_config_;
};

}  // namespace ksana_llm
