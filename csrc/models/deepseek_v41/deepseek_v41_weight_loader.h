/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_map>

#include "models/deepseek_v4/deepseek_v4_weight_loader.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/deepseek_v41/deepseek_v41_weight_utils.h"

namespace ksana_llm {

// The deepseek v4.1 weight loader.
//
// DeepSeek-V4.1 reuses the DeepSeek-V4 weight envelope (DSv4 attention, MHC, MoE with FP4
// experts, DSpark MTP) so this loader derives from DeepSeekV4WeightLoader and only adds what V4.1
// brings on top of it:
//   * Engram n-gram memory weights (`*.engram.*`), which V4 does not have at all. The hash table
//     `engram.embed.{weight,weight_scale_inv}` is row-range sharded across TP ranks; the remaining
//     Engram weights (wkv / q_weight / k_weight) are replicated.
//     Sharding contract: every TP rank stores `ceil(num_embeddings / tp)` consecutive source rows
//     starting at `rank * part_rows`, and the tail of the last rank is zero padding that is never
//     looked up (see ComputeRowShard in deepseek_v41_weight_utils.h). The device copy of the table is
//     opt-in via `ENABLE_DSV41_ENGRAM_DEVICE_TABLE=1` (see enable_engram_device_table_).
//   * A text-only filter: the released checkpoint also ships the VL tower, whose weights V4 would
//     fall through to its direct-copy fallback.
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

  // Do some filter on model weight names.
  virtual Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  // Process weights: peel off the V4.1-only Engram weights, delegate the rest to the V4 loader.
  virtual Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                                     std::unordered_map<std::string, Tensor>& device_model_weights,
                                     std::unordered_map<std::string, Tensor>& left_host_weights) override;

 private:
  // Weights this loader handles itself instead of delegating to the V4 loader
  // (see IsV41OwnedWeightName in deepseek_v41_weight_utils.h).
  bool IsV41OwnedWeight(const std::string& weight_name) const;

  // Load the weights claimed by IsV41OwnedWeight (Engram + un-fused compressor `wkv`).
  Status ProcessV41OwnedWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                                std::unordered_map<std::string, Tensor>& device_model_weights);

  // Row-range shard of `engram.embed.weight` / `engram.embed.weight_scale_inv`: each rank keeps
  // ceil(num_embeddings / tp) consecutive rows starting at rank * part_rows, zero padded at the end.
  void ShardEngramEmbeddingRows(const std::string& weight_name, const Tensor& host_weight_tensor, int layer_idx,
                                int dev_rank, std::unordered_map<std::string, Tensor>& device_model_weights);

  // Replicate a weight on every rank (no split, no transform).
  void CopyReplicatedWeightToDevice(const std::string& weight_name, const Tensor& host_weight_tensor,
                                    std::unordered_map<std::string, Tensor>& device_model_weights);

  // Whether the Engram hash table (`engram.embed.{weight,weight_scale_inv}`) is copied to device.
  // The table is ~98 GB per layer and the Engram module itself is not implemented yet (Step 4/5), so
  // resident device memory for it is pure waste: the copy is opt-in via the
  // `ENABLE_DSV41_ENGRAM_DEVICE_TABLE` environment variable. Classification, config cross-checks and
  // every other V4.1 weight are unaffected by this switch.
  bool enable_engram_device_table_ = false;

  // Cached V4.1 config pointer (carries the Engram layout), initialized once in the constructor.
  std::shared_ptr<DeepSeekV41Config> deepseek_v41_config_;
};

}  // namespace ksana_llm
